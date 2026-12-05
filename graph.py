"""LangGraph workflow + deterministic audit engine.

Design principle
----------------
The LLM is used ONLY for (a) reading documents into Pydantic schemas, (b) semantically mapping an
invoice line to a contract rate, and (c) polishing the vendor email. Every number, comparison and
date check is computed by pure Python (`Decimal` arithmetic) in the functions below.

Pipeline:
    extract_contract -> extract_invoice -> deterministic_math_and_db -> compliance_audit -> report_generator
"""
import base64
import difflib
import io
import json
import logging
import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Optional, TypedDict

from pydantic import BaseModel, ValidationError

import database
from schemas import (
    AuditReport,
    AuditStatus,
    ContractSchema,
    Clause,
    Discrepancy,
    ISSUE_LABELS,
    InvoiceSchema,
    IssueType,
    LineMappingResult,
    Severity,
)

log = logging.getLogger("invoice_auditor")

DEFAULT_MODEL = ""  # supplied via the LLM_MODEL environment variable
MIN_TEXT_CHARS = 80  # below this we assume a scanned PDF and send the PDF natively to the model

CENT = Decimal("0.01")
LINE_TOLERANCE = Decimal("0.01")  # rounding tolerance for arithmetic checks
PRICE_TOLERANCE = Decimal("0.005")  # tolerance when comparing unit prices
TAX_MATCH_TOLERANCE = Decimal("0.02")
REJECT_OVERCHARGE_PERCENT = Decimal("10")  # overcharge >= 10% of billed total => REJECTED
FUZZY_THRESHOLD = 0.8  # conservative: offline matching must not confuse e.g. Senior vs Junior roles

LINE_LEVEL_ISSUES = {
    IssueType.LINE_MATH_ERROR,
    IssueType.RATE_OVERCHARGE,
    IssueType.MISSING_VOLUME_DISCOUNT,
    IssueType.UNAPPROVED_LINE_ITEM,
}
HARD_REJECT_ISSUES = {
    IssueType.DUPLICATE_INVOICE,
    IssueType.OUT_OF_CONTRACT_PERIOD,
    IssueType.VENDOR_MISMATCH,
}


class ExtractionError(RuntimeError):
    """Raised when the LLM cannot produce a schema-valid extraction."""


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def D(x: Any) -> Decimal:
    return Decimal(str(x))


def money(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def fmt(x: Any) -> str:
    return f"${float(x):,.2f}"


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s.lower())).strip()


def similarity(a: str, b: str) -> float:
    na, nb = _norm_text(a), _norm_text(b)
    if not na or not nb:
        return 0.0
    if na == nb or (len(na) > 3 and na in nb) or (len(nb) > 3 and nb in na):
        return 0.95
    return difflib.SequenceMatcher(None, na, nb).ratio()


_CORP_SUFFIXES = {"inc", "llc", "ltd", "corp", "corporation", "co", "company", "limited", "gmbh", "plc", "llp"}


def vendor_names_match(a: str, b: str) -> bool:
    def core(s: str) -> str:
        return " ".join(t for t in _norm_text(s).split() if t not in _CORP_SUFFIXES)

    ca, cb = core(a), core(b)
    return ca == cb or difflib.SequenceMatcher(None, ca, cb).ratio() >= 0.85


def clause_cite(clause: Optional[Clause], fallback: str) -> str:
    return clause.cite() if clause else fallback


# --------------------------------------------------------------------------- #
# PDF + LLM plumbing
# --------------------------------------------------------------------------- #
def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract text with pdfplumber, falling back to pypdf."""
    text = ""
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            text = "\n\n".join((page.extract_text() or "") for page in pdf.pages)
    except Exception as exc:  # noqa: BLE001
        log.warning("pdfplumber failed: %s", exc)
    if len(text.strip()) < MIN_TEXT_CHARS:
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(pdf_bytes))
            alt = "\n\n".join((page.extract_text() or "") for page in reader.pages)
            if len(alt.strip()) > len(text.strip()):
                text = alt
        except Exception as exc:  # noqa: BLE001
            log.warning("pypdf failed: %s", exc)
    return text


def pdf_to_content_blocks(pdf_bytes: bytes, label: str) -> list[dict]:
    """Return LLM content blocks: extracted text, or the raw PDF for scanned/image-only files."""
    text = extract_pdf_text(pdf_bytes)
    if len(text.strip()) >= MIN_TEXT_CHARS:
        return [{"type": "text", "text": f"<{label}>\n{text}\n</{label}>"}]
    return [
        {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": base64.standard_b64encode(pdf_bytes).decode("ascii"),
            },
        },
        {"type": "text", "text": f"The attached PDF is the {label}."},
    ]


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    return re.sub(r"\s*```$", "", text).strip()


class LLMClient:
    """Thin provider wrapper (Gemini or Anthropic) exposing the two calls the pipeline needs.

    * generate_json(...)  -> validated Pydantic object (structured extraction / mapping)
    * generate_text(...)  -> plain text (email polishing)
    Content parts use a neutral format: {"type": "text", "text": ...} or
    {"type": "document", "source": {"data": <base64 pdf>}}.
    """

    def __init__(self, provider: str, api_key: str, model: str):
        self.provider, self.api_key, self.model = provider, api_key, model
        if provider == "gemini":
            from google import genai

            self._gemini = genai.Client(api_key=api_key)
        else:
            import os

            os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)  # a stray bearer token would override the key
            from anthropic import Anthropic

            self._anthropic = Anthropic(
                api_key=api_key, base_url=os.getenv("LLM_BASE_URL") or "https://api.anthropic.com"
            )

    # ---------------------------------------------------------------- Gemini
    def _gemini_contents(self, blocks: list[dict]) -> list:
        from google.genai import types

        contents: list = []
        for b in blocks:
            if b["type"] == "text":
                contents.append(b["text"])
            else:
                contents.append(
                    types.Part.from_bytes(data=base64.b64decode(b["source"]["data"]), mime_type="application/pdf")
                )
        return contents

    def _gemini_json(self, system: str, blocks: list[dict], schema_model: type[BaseModel], attempts: int):
        from google.genai import types

        schema = json.dumps(schema_model.model_json_schema())
        contents = self._gemini_contents(blocks)
        contents.append(
            "Respond with ONE JSON object only (no markdown, no commentary) that validates against this "
            f"JSON Schema. Dates must be ISO YYYY-MM-DD strings.\nJSON Schema:\n{schema}"
        )
        config = types.GenerateContentConfig(system_instruction=system, response_mime_type="application/json")
        last_error: Optional[Exception] = None
        for _ in range(attempts):
            resp = self._gemini.models.generate_content(model=self.model, contents=contents, config=config)
            raw = resp.text or ""
            try:
                return schema_model.model_validate(json.loads(_strip_json_fences(raw)))
            except (ValueError, ValidationError) as exc:
                last_error = exc
                contents = [*contents, raw, f"That output failed validation:\n{exc}\nReturn the corrected JSON object only."]
        raise ExtractionError(f"Could not obtain a schema-valid {schema_model.__name__}: {last_error}")

    # ------------------------------------------------------------- Anthropic
    def _anthropic_json(self, system, blocks, schema_model, attempts, tool_name, tool_description):
        tool = {"name": tool_name, "description": tool_description, "input_schema": schema_model.model_json_schema()}
        messages: list[dict] = [{"role": "user", "content": blocks}]
        last_error: Optional[Exception] = None
        for _ in range(attempts):
            resp = self._anthropic.messages.create(
                model=self.model, max_tokens=4096, system=system, tools=[tool],
                tool_choice={"type": "tool", "name": tool_name}, messages=messages,
            )
            block = next((b for b in resp.content if getattr(b, "type", "") == "tool_use"), None)
            if block is None:
                last_error = ExtractionError("Model returned no tool call.")
                continue
            try:
                return schema_model.model_validate(block.input)
            except ValidationError as exc:
                last_error = exc
                messages.append({"role": "assistant", "content": resp.content})
                messages.append({"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": block.id, "is_error": True,
                    "content": f"Schema validation failed. Fix these errors and call the tool again:\n{exc}",
                }]})
        raise ExtractionError(f"Could not obtain a schema-valid {schema_model.__name__}: {last_error}")

    # ---------------------------------------------------------------- public
    def generate_json(self, system, blocks, schema_model, tool_name="record", tool_description="Record the result.", attempts=2):
        if self.provider == "gemini":
            return self._gemini_json(system, blocks, schema_model, attempts)
        return self._anthropic_json(system, blocks, schema_model, attempts, tool_name, tool_description)

    def generate_text(self, system: str, prompt: str, max_tokens: int = 1800) -> str:
        if self.provider == "gemini":
            from google.genai import types

            resp = self._gemini.models.generate_content(
                model=self.model, contents=prompt, config=types.GenerateContentConfig(system_instruction=system)
            )
            return (resp.text or "").strip()
        resp = self._anthropic.messages.create(
            model=self.model, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": prompt}]
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()


def detect_provider(api_key: str, model: str) -> str:
    """LLM_PROVIDER wins; otherwise infer from the model name or key prefix."""
    import os

    explicit = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    if explicit in {"gemini", "anthropic"}:
        return explicit
    if model.lower().startswith("gemini"):
        return "gemini"
    if model.lower().startswith("claude") or api_key.startswith("sk-ant-"):
        return "anthropic"
    return "gemini"


def create_client(api_key: Optional[str], model: str = ""):
    """Return an LLMClient, or None when no key is available (offline/demo mode)."""
    api_key = (api_key or "").strip().strip("\"'")
    if not api_key:
        return None
    return LLMClient(detect_provider(api_key, model), api_key, model)


def call_structured(
    client: "LLMClient",
    model: str,
    system: str,
    user_content: list[dict],
    tool_name: str,
    tool_description: str,
    schema_model: type[BaseModel],
    max_attempts: int = 2,
) -> BaseModel:
    """Structured extraction through whichever provider the client wraps; result is always Pydantic-validated."""
    return client.generate_json(system, user_content, schema_model, tool_name, tool_description, max_attempts)


CONTRACT_SYSTEM = (
    "You are a meticulous contracts analyst. Extract the requested fields from the vendor contract.\n"
    "Rules: copy values exactly as written; dates in ISO format YYYY-MM-DD; money as plain numbers without "
    "symbols or thousands separators; percentages as plain numbers (8.25 means 8.25%); for every rate, discount "
    "tier and tax rule include the clause reference and a VERBATIM excerpt of the supporting clause text. "
    "Never calculate or infer values that are not stated. Always respond by calling the provided tool."
)
INVOICE_SYSTEM = (
    "You are an accounts-payable data-entry specialist. Extract the invoice fields exactly as printed.\n"
    "Rules: dates in ISO format YYYY-MM-DD; money as plain numbers without symbols or thousands separators; "
    "copy quantity, unit_price and line_total exactly as printed, even if they look arithmetically wrong; "
    "do NOT recompute, correct or normalize any figure. Always respond by calling the provided tool."
)
MAPPING_SYSTEM = (
    "You map invoice line items to contract rate-schedule entries by meaning (names may be abbreviated or "
    "re-worded). Map a line only if it is clearly the same service; otherwise use null. Do not perform any "
    "arithmetic. Always respond by calling the provided tool."
)


# --------------------------------------------------------------------------- #
# Deterministic engine (NO LLM)
# --------------------------------------------------------------------------- #
def run_math_checks(contract: ContractSchema, invoice: InvoiceSchema, db_path: str) -> list[Discrepancy]:
    findings: list[Discrepancy] = []

    # Vendor identity
    if not vendor_names_match(contract.vendor_name, invoice.vendor_name):
        findings.append(
            Discrepancy(
                issue_type=IssueType.VENDOR_MISMATCH,
                severity=Severity.HIGH,
                item="Vendor name",
                expected_value=contract.vendor_name,
                billed_value=invoice.vendor_name,
                variance=0.0,
                citation=f"Contract parties: {contract.vendor_name}",
                explanation="The invoicing entity does not match the vendor named in the contract.",
            )
        )

    # Per-line arithmetic: quantity * unit_price == line_total (+/- $0.01)
    for i, li in enumerate(invoice.line_items, start=1):
        expected = money(D(li.quantity) * D(li.unit_price))
        diff = D(li.line_total) - expected
        if abs(diff) > LINE_TOLERANCE:
            findings.append(
                Discrepancy(
                    issue_type=IssueType.LINE_MATH_ERROR,
                    severity=Severity.MEDIUM,
                    item=f"Line {i}: {li.description}",
                    expected_value=f"{fmt(expected)} ({li.quantity:g} x {fmt(li.unit_price)})",
                    billed_value=fmt(li.line_total),
                    variance=float(money(diff)),
                    citation="Arithmetic rule: quantity x unit price must equal line total (tolerance $0.01).",
                    explanation=f"Line total differs from quantity x unit price by {fmt(abs(diff))}.",
                )
            )

    # Invoice total: sum(line_totals) + tax == grand_total
    computed = money(sum((D(li.line_total) for li in invoice.line_items), Decimal(0)) + D(invoice.tax_amount))
    total_diff = D(invoice.grand_total) - computed
    if abs(total_diff) > LINE_TOLERANCE:
        findings.append(
            Discrepancy(
                issue_type=IssueType.TOTAL_MISMATCH,
                severity=Severity.HIGH,
                item="Grand total",
                expected_value=f"{fmt(computed)} (line items + tax)",
                billed_value=fmt(invoice.grand_total),
                variance=float(money(total_diff)),
                citation="Arithmetic rule: sum of line items + tax must equal grand total (tolerance $0.01).",
                explanation=f"Grand total differs from the sum of its parts by {fmt(abs(total_diff))}.",
            )
        )

    # Dates vs contract term
    term = f"{contract.start_date.isoformat()} to {contract.end_date.isoformat()}"
    if not (contract.start_date <= invoice.invoice_date <= contract.end_date):
        findings.append(
            Discrepancy(
                issue_type=IssueType.OUT_OF_CONTRACT_PERIOD,
                severity=Severity.HIGH,
                item="Invoice date",
                expected_value=f"Within {term}",
                billed_value=invoice.invoice_date.isoformat(),
                variance=0.0,
                citation=f"Contract term: {term}",
                explanation="The invoice date falls outside the contract's effective period.",
            )
        )
    ps, pe = invoice.billing_period_start, invoice.billing_period_end
    if ps and pe and (ps < contract.start_date or pe > contract.end_date):
        findings.append(
            Discrepancy(
                issue_type=IssueType.OUT_OF_CONTRACT_PERIOD,
                severity=Severity.HIGH,
                item="Billing period",
                expected_value=f"Within {term}",
                billed_value=f"{ps.isoformat()} to {pe.isoformat()}",
                variance=0.0,
                citation=f"Contract term: {term}",
                explanation="Part of the billed service period is outside the contract's effective period.",
            )
        )

    # Database checks
    dup = database.find_duplicate(db_path, invoice.vendor_name, invoice.invoice_number)
    if dup:
        findings.append(
            Discrepancy(
                issue_type=IssueType.DUPLICATE_INVOICE,
                severity=Severity.HIGH,
                item=f"Invoice {invoice.invoice_number}",
                expected_value="Invoice number not previously processed",
                billed_value=f"Already audited (audit #{dup['id']} on {dup['created_at']}, status {dup['status']})",
                variance=0.0,
                citation=f"Audit log record #{dup['id']}",
                explanation="An invoice with this number from the same vendor has already been processed.",
            )
        )
    for row in database.find_overlapping_periods(db_path, invoice):
        findings.append(
            Discrepancy(
                issue_type=IssueType.OVERLAPPING_PERIOD,
                severity=Severity.MEDIUM,
                item="Billing period",
                expected_value="No overlap with previously audited invoices",
                billed_value=(
                    f"{ps.isoformat()} to {pe.isoformat()} overlaps invoice {row['invoice_number']} "
                    f"({row['period_start']} to {row['period_end']})"
                ),
                variance=0.0,
                citation=f"Audit log record #{row['id']}",
                explanation="The billed service period overlaps one that was already invoiced and audited.",
            )
        )
    return findings


def fuzzy_map_lines(contract: ContractSchema, invoice: InvoiceSchema) -> dict[int, Optional[int]]:
    """Offline fallback for clause mapping: best string-similarity match above a threshold."""
    mapping: dict[int, Optional[int]] = {}
    for i, li in enumerate(invoice.line_items):
        scored = [(similarity(li.description, r.description), j) for j, r in enumerate(contract.approved_rates)]
        best_score, best_idx = max(scored)
        mapping[i] = best_idx if best_score >= FUZZY_THRESHOLD else None
    return mapping


def llm_map_lines(client: Any, model: str, contract: ContractSchema, invoice: InvoiceSchema) -> dict[int, Optional[int]]:
    """LLM semantic mapping, validated and completed by the fuzzy matcher where the model is silent/invalid."""
    rates = [{"index": j, "description": r.description, "unit": r.unit} for j, r in enumerate(contract.approved_rates)]
    lines = [{"index": i, "description": li.description} for i, li in enumerate(invoice.line_items)]
    prompt = (
        "Contract rate schedule:\n" + json.dumps(rates, indent=2) + "\n\nInvoice line items:\n"
        + json.dumps(lines, indent=2) + "\n\nReturn one mapping per invoice line."
    )
    result = call_structured(
        client, model, MAPPING_SYSTEM, [{"type": "text", "text": prompt}],
        "map_invoice_lines", "Record the contract rate matching each invoice line.", LineMappingResult,
    )
    fallback = fuzzy_map_lines(contract, invoice)
    mapping: dict[int, Optional[int]] = {}
    for m in result.mappings:
        if 0 <= m.invoice_line_index < len(invoice.line_items):
            ok = m.contract_rate_index is None or 0 <= m.contract_rate_index < len(contract.approved_rates)
            if ok:
                mapping[m.invoice_line_index] = m.contract_rate_index
    for i in range(len(invoice.line_items)):
        mapping.setdefault(i, fallback[i])
    return mapping


def best_discount_tier(contract: ContractSchema, rate_index: int, quantity: Decimal):
    """Highest qualifying discount for a rate. A tier belongs to the single rate it most resembles."""
    best = None
    for tier in contract.volume_discounts:
        if tier.applies_to is not None:
            scored = [(similarity(tier.applies_to, r.description), j) for j, r in enumerate(contract.approved_rates)]
            top_score, top_idx = max(scored)
            if top_score < FUZZY_THRESHOLD or top_idx != rate_index:
                continue
        if quantity >= D(tier.min_quantity) and (best is None or tier.discount_percent > best.discount_percent):
            best = tier
    return best


def run_compliance_checks(
    contract: ContractSchema,
    invoice: InvoiceSchema,
    mapping: dict[int, Optional[int]],
    math_findings: list[Discrepancy],
) -> list[Discrepancy]:
    """Compare invoice to contract: rate overcharges, unapproved items, missing discounts, tax."""
    findings: list[Discrepancy] = []
    rate_refs = ", ".join(r.clause.ref for r in contract.approved_rates)

    for i, li in enumerate(invoice.line_items):
        label = f"Line {i + 1}: {li.description}"
        qty, price = D(li.quantity), D(li.unit_price)
        idx = mapping.get(i)

        if idx is None:
            amount = money(qty * price)
            findings.append(
                Discrepancy(
                    issue_type=IssueType.UNAPPROVED_LINE_ITEM,
                    severity=Severity.HIGH,
                    item=label,
                    expected_value="Not in contract rate schedule",
                    billed_value=f"{li.quantity:g} x {fmt(li.unit_price)} = {fmt(amount)}",
                    variance=float(amount),
                    citation=clause_cite(
                        contract.unlisted_services_clause,
                        f"Approved rate schedule ({rate_refs}) does not list this service.",
                    ),
                    explanation="This service is not part of the contracted rate schedule.",
                )
            )
            continue

        rate_obj = contract.approved_rates[idx]
        rate = D(rate_obj.unit_rate)

        if price - rate > PRICE_TOLERANCE:
            var = money((price - rate) * qty)
            findings.append(
                Discrepancy(
                    issue_type=IssueType.RATE_OVERCHARGE,
                    severity=Severity.HIGH if var >= Decimal("500") else Severity.MEDIUM,
                    item=label,
                    expected_value=f"{fmt(rate)} per {rate_obj.unit}",
                    billed_value=f"{fmt(price)} per {rate_obj.unit}",
                    variance=float(var),
                    citation=rate_obj.clause.cite(),
                    explanation=(
                        f"Unit price exceeds the contracted rate by {fmt(price - rate)} "
                        f"across {li.quantity:g} {rate_obj.unit}(s)."
                    ),
                )
            )

        tier = best_discount_tier(contract, idx, qty)
        if tier:
            discounted = rate * (Decimal(1) - D(tier.discount_percent) / Decimal(100))
            charged = min(price, rate)  # any overage above contract rate is already reported above
            if charged - discounted > PRICE_TOLERANCE:
                var = money((charged - discounted) * qty)
                findings.append(
                    Discrepancy(
                        issue_type=IssueType.MISSING_VOLUME_DISCOUNT,
                        severity=Severity.MEDIUM,
                        item=label,
                        expected_value=(
                            f"{fmt(discounted)} per {rate_obj.unit} "
                            f"({tier.discount_percent:g}% off at >= {tier.min_quantity:g})"
                        ),
                        billed_value=f"{fmt(charged)} per {rate_obj.unit} for {li.quantity:g} {rate_obj.unit}(s)",
                        variance=float(var),
                        citation=tier.clause.cite(),
                        explanation=(
                            f"Quantity of {li.quantity:g} qualifies for a {tier.discount_percent:g}% volume "
                            "discount that was not applied."
                        ),
                    )
                )

    # ---- Tax ---------------------------------------------------------------
    line_level = [
        d.variance for d in (*math_findings, *findings) if d.issue_type in LINE_LEVEL_ISSUES and d.variance > 0
    ]
    line_overcharge = sum((D(v) for v in line_level), Decimal(0))
    billed_sub = sum((D(li.line_total) for li in invoice.line_items), Decimal(0))
    verified_sub = billed_sub - line_overcharge
    tax = D(invoice.tax_amount)

    if contract.allowed_tax_rates and billed_sub > 0:
        tax_fallback = f"Contract allows tax rate(s): {', '.join(f'{r:g}%' for r in contract.allowed_tax_rates)}."
        tax_cite = clause_cite(contract.tax_clause, tax_fallback)
        matching = [
            r for r in contract.allowed_tax_rates
            if abs(tax - money(billed_sub * D(r) / Decimal(100))) <= TAX_MATCH_TOLERANCE
        ]
        if matching:
            rate_pct = D(matching[0])
            expected_tax = money(verified_sub * rate_pct / Decimal(100))
            var = tax - expected_tax
            if var > LINE_TOLERANCE:
                findings.append(
                    Discrepancy(
                        issue_type=IssueType.TAX_ON_DISPUTED_AMOUNTS,
                        severity=Severity.LOW,
                        item="Tax amount",
                        expected_value=f"{fmt(expected_tax)} ({matching[0]:g}% of verified subtotal {fmt(verified_sub)})",
                        billed_value=fmt(tax),
                        variance=float(money(var)),
                        citation=tax_cite,
                        explanation="Tax was charged on amounts that are disputed above; it should be recalculated.",
                    )
                )
        else:
            effective = tax / billed_sub * Decimal(100)
            nearest = min(contract.allowed_tax_rates, key=lambda r: abs(D(r) - effective))
            expected_tax = money(verified_sub * D(nearest) / Decimal(100))
            findings.append(
                Discrepancy(
                    issue_type=IssueType.INVALID_TAX_RATE,
                    severity=Severity.MEDIUM,
                    item="Tax amount",
                    expected_value=f"{fmt(expected_tax)} ({nearest:g}% of verified subtotal {fmt(verified_sub)})",
                    billed_value=f"{fmt(tax)} (effective rate {effective:.2f}%)",
                    variance=float(money(tax - expected_tax)),
                    citation=tax_cite,
                    explanation="The effective tax rate on the invoice is not one of the rates permitted by the contract.",
                )
            )
    return findings


_SEVERITY_ORDER = {Severity.HIGH: 0, Severity.MEDIUM: 1, Severity.LOW: 2}


def build_report(contract: ContractSchema, invoice: InvoiceSchema, findings: list[Discrepancy]) -> AuditReport:
    findings = sorted(findings, key=lambda d: (_SEVERITY_ORDER[d.severity], -d.variance))
    billed = D(invoice.grand_total)
    overcharge = money(sum((D(d.variance) for d in findings if d.variance > 0), Decimal(0)))
    verified = max(Decimal(0), billed - overcharge)
    pct = (overcharge / billed * Decimal(100)) if billed > 0 else Decimal(0)

    if any(d.issue_type in HARD_REJECT_ISSUES for d in findings) or pct >= REJECT_OVERCHARGE_PERCENT:
        status = AuditStatus.REJECTED
    elif findings:
        status = AuditStatus.FLAGGED_FOR_REVIEW
    else:
        status = AuditStatus.APPROVED

    if not findings:
        summary = "No discrepancies found. The invoice matches the contract terms and all arithmetic checks passed."
    else:
        kinds = sorted({ISSUE_LABELS[d.issue_type] for d in findings})
        summary = (
            f"{len(findings)} discrepanc{'y' if len(findings) == 1 else 'ies'} found ({', '.join(kinds)}). "
            f"Total overcharge: {fmt(overcharge)} ({pct:.1f}% of billed total)."
        )
        if status is AuditStatus.REJECTED:
            summary += " Invoice should be rejected pending a corrected version."

    return AuditReport(
        status=status,
        invoice_number=invoice.invoice_number,
        vendor_name=invoice.vendor_name,
        billed_total=float(money(billed)),
        verified_total=float(money(verified)),
        total_overcharge_amount=float(overcharge),
        overcharge_percent=float(pct.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
        discrepancies=findings,
        summary=summary,
    )


# --------------------------------------------------------------------------- #
# Vendor dispute email
# --------------------------------------------------------------------------- #
def template_email(contract: ContractSchema, invoice: InvoiceSchema, report: AuditReport) -> str:
    lines = []
    for n, d in enumerate(report.discrepancies, start=1):
        amount = f" - variance {fmt(d.variance)}" if d.variance else ""
        lines.append(
            f"{n}. {ISSUE_LABELS[d.issue_type]} ({d.item}){amount}\n"
            f"   Contract/Rule: {d.citation}\n"
            f"   Expected: {d.expected_value}\n"
            f"   Billed: {d.billed_value}"
        )
    ask = (
        f"Please issue a credit note for {fmt(report.total_overcharge_amount)} and send a corrected invoice, "
        f"which should total {fmt(report.verified_total)}."
        if report.total_overcharge_amount > 0
        else "Please review the items above and send a corrected invoice."
    )
    return (
        f"Subject: Invoice {invoice.invoice_number} - Billing Discrepancies Under Our Agreement\n\n"
        f"Dear {contract.vendor_name} Accounts Receivable Team,\n\n"
        f"We have completed our review of invoice {invoice.invoice_number} dated {invoice.invoice_date.isoformat()} "
        f"(billed total {fmt(report.billed_total)}) against the terms of our agreement "
        f"effective {contract.start_date.isoformat()} through {contract.end_date.isoformat()}. "
        f"We identified the following discrepancies:\n\n" + "\n\n".join(lines) + "\n\n"
        f"{ask} Payment of the disputed amount is on hold until the corrected invoice is received; "
        f"undisputed amounts will be processed under the agreed payment terms ({contract.payment_terms}).\n\n"
        "Please reply with the corrected invoice or supporting documentation at your earliest convenience.\n\n"
        "Kind regards,\nAccounts Payable Department"
    )


def llm_email(client: Any, model: str, contract: ContractSchema, invoice: InvoiceSchema, report: AuditReport) -> Optional[str]:
    """Let the LLM polish tone only. All figures are supplied; the result is rejected if the key figure is missing."""
    facts = {
        "vendor": contract.vendor_name,
        "invoice_number": invoice.invoice_number,
        "invoice_date": invoice.invoice_date.isoformat(),
        "billed_total": f"{report.billed_total:,.2f}",
        "verified_total": f"{report.verified_total:,.2f}",
        "total_overcharge_amount": f"{report.total_overcharge_amount:,.2f}",
        "payment_terms": contract.payment_terms,
        "discrepancies": [
            {
                "type": ISSUE_LABELS[d.issue_type],
                "item": d.item,
                "expected": d.expected_value,
                "billed": d.billed_value,
                "variance": f"{d.variance:,.2f}",
                "contract_citation": d.citation,
            }
            for d in report.discrepancies
        ],
    }
    system = (
        "You write professional, firm-but-courteous accounts-payable dispute emails. Use ONLY the facts and "
        "figures provided; never recalculate or alter any number. Cite the contract clause for each issue, "
        "request a credit note and corrected invoice, and sign off as 'Accounts Payable Department'. "
        "Output plain text starting with a 'Subject:' line. No markdown."
    )
    try:
        text = client.generate_text(system, json.dumps(facts, indent=2))
    except Exception as exc:  # noqa: BLE001
        log.warning("Email drafting via LLM failed: %s", exc)
        return None
    if text.startswith("Subject:") and facts["total_overcharge_amount"] in text:
        return text
    return None


# --------------------------------------------------------------------------- #
# LangGraph workflow
# --------------------------------------------------------------------------- #
class AuditState(TypedDict, total=False):
    contract_pdf: bytes
    invoice_pdf: bytes
    contract: ContractSchema  # may be pre-populated (demo mode) to skip extraction
    invoice: InvoiceSchema
    math_findings: list[Discrepancy]
    compliance_findings: list[Discrepancy]
    persist: bool
    report: AuditReport
    error: str


def build_graph(client: Any = None, model: str = DEFAULT_MODEL, db_path: str = "audit_history.db"):
    """Compile the audit state machine. `client=None` runs fully offline (requires pre-extracted schemas)."""
    from langgraph.graph import END, START, StateGraph

    database.init_db(db_path)

    def extract_contract_node(state: AuditState) -> dict:
        if state.get("contract") is not None:
            return {}
        if client is None or not state.get("contract_pdf"):
            return {"error": "An API key and a contract PDF are required for extraction."}
        try:
            blocks = pdf_to_content_blocks(state["contract_pdf"], "vendor_contract")
            blocks.append({"type": "text", "text": "Extract the contract terms."})
            contract = call_structured(
                client, model, CONTRACT_SYSTEM, blocks,
                "record_contract", "Record the structured contract terms.", ContractSchema,
            )
            return {"contract": contract}
        except Exception as exc:  # noqa: BLE001
            return {"error": f"Contract extraction failed: {exc}"}

    def extract_invoice_node(state: AuditState) -> dict:
        if state.get("invoice") is not None:
            return {}
        if client is None or not state.get("invoice_pdf"):
            return {"error": "An API key and an invoice PDF are required for extraction."}
        try:
            blocks = pdf_to_content_blocks(state["invoice_pdf"], "vendor_invoice")
            blocks.append({"type": "text", "text": "Extract the invoice."})
            invoice = call_structured(
                client, model, INVOICE_SYSTEM, blocks,
                "record_invoice", "Record the structured invoice data.", InvoiceSchema,
            )
            return {"invoice": invoice}
        except Exception as exc:  # noqa: BLE001
            return {"error": f"Invoice extraction failed: {exc}"}

    def deterministic_math_and_db_node(state: AuditState) -> dict:
        return {"math_findings": run_math_checks(state["contract"], state["invoice"], db_path)}

    def compliance_audit_node(state: AuditState) -> dict:
        contract, invoice = state["contract"], state["invoice"]
        mapping = None
        if client is not None:
            try:
                mapping = llm_map_lines(client, model, contract, invoice)
            except Exception as exc:  # noqa: BLE001
                log.warning("LLM clause mapping failed, using fuzzy matching: %s", exc)
        if mapping is None:
            mapping = fuzzy_map_lines(contract, invoice)
        return {"compliance_findings": run_compliance_checks(contract, invoice, mapping, state.get("math_findings", []))}

    def report_generator_node(state: AuditState) -> dict:
        contract, invoice = state["contract"], state["invoice"]
        findings = [*state.get("math_findings", []), *state.get("compliance_findings", [])]
        report = build_report(contract, invoice, findings)
        if report.discrepancies:
            email = llm_email(client, model, contract, invoice, report) if client is not None else None
            report.vendor_email = email or template_email(contract, invoice, report)
        if state.get("persist", True):
            report.audit_id = database.log_audit(db_path, invoice, report)
        return {"report": report}

    def stop_on_error(state: AuditState) -> str:
        return "stop" if state.get("error") else "continue"

    graph = StateGraph(AuditState)
    graph.add_node("extract_contract_node", extract_contract_node)
    graph.add_node("extract_invoice_node", extract_invoice_node)
    graph.add_node("deterministic_math_and_db_node", deterministic_math_and_db_node)
    graph.add_node("compliance_audit_node", compliance_audit_node)
    graph.add_node("report_generator_node", report_generator_node)

    graph.add_edge(START, "extract_contract_node")
    graph.add_conditional_edges("extract_contract_node", stop_on_error, {"continue": "extract_invoice_node", "stop": END})
    graph.add_conditional_edges(
        "extract_invoice_node", stop_on_error, {"continue": "deterministic_math_and_db_node", "stop": END}
    )
    graph.add_edge("deterministic_math_and_db_node", "compliance_audit_node")
    graph.add_edge("compliance_audit_node", "report_generator_node")
    graph.add_edge("report_generator_node", END)
    return graph.compile()