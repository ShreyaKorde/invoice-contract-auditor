# Automated Invoice & Contract Discrepancy Auditor

Ingests a **vendor contract PDF** and an **invoice PDF**, extracts structured terms with an LLM
(Pydantic-validated tool use), runs **deterministic Python** math/date/database checks, audits the invoice
against contract clauses, and shows an interactive Streamlit dashboard with an auto-drafted dispute email.

> **Core principle:** the LLM never does arithmetic. It reads documents, maps invoice lines to contract
> clauses, and polishes email wording. All sums, tolerances, discounts, tax and date comparisons use
> Python `Decimal` in `graph.py`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # add LLM_API_KEY for PDF extraction
streamlit run app.py
```

Click **Load Demo Data** in the sidebar, pick a sample invoice and **Run Demo Audit**. The demo uses
pre-extracted schemas, so it needs no API key. You can also download the sample PDFs from the demo panel and
upload them to exercise the full LLM extraction path.

Expected demo results:

| Invoice | Status | Billed | Verified | Overcharge |
|---|---|---|---|---|
| INV-2025-0142 (clean) | APPROVED | $31,011.46 | $31,011.46 | $0.00 |
| INV-2025-0187 (overcharges) | FLAGGED_FOR_REVIEW | $32,938.31 | $30,064.27 | $2,874.04 |

Overcharges in the second invoice: missing 10% senior-engineer volume discount ($1,650.00), junior rate $98 vs
$95 ($255.00), unapproved on-call surcharge ($750.00), and tax on those amounts ($219.04).
Running the same invoice twice with history logging on correctly raises a duplicate (use **Clear history**).

## Architecture

```mermaid
flowchart LR
    A[Contract PDF] --> B[extract_contract_node<br/>LLM tool use + Pydantic]
    C[Invoice PDF] --> D[extract_invoice_node<br/>LLM tool use + Pydantic]
    B --> D --> E[deterministic_math_and_db_node<br/>pure Python + SQLite]
    E --> F[compliance_audit_node<br/>LLM clause mapping + Python rules]
    F --> G[report_generator_node<br/>status, overcharge, dispute email]
    G --> H[(SQLite audit log)]
    G --> I[Streamlit dashboard]
```

| Node | Uses LLM? | What it does |
|---|---|---|
| `extract_contract_node` | Yes | Contract to `ContractSchema` (rates, tiers, tax, term, verbatim clause excerpts). |
| `extract_invoice_node` | Yes | Invoice to `InvoiceSchema`, figures copied as printed. |
| `deterministic_math_and_db_node` | **No** | Line math, grand total, date-in-term, vendor match, duplicate invoice, overlapping periods. |
| `compliance_audit_node` | Mapping only | LLM maps lines to rates (fuzzy-match fallback offline); Python finds rate overcharges, unapproved items, missing discounts, tax issues, each with a clause citation. |
| `report_generator_node` | Email wording only | Status, `total_overcharge_amount`, vendor email (template fallback; LLM output rejected if it omits the computed figure). |

Extraction failures route straight to `END` with an error shown in the UI.

## Status rules

* **REJECTED**: duplicate invoice, invoice/period outside contract term, vendor mismatch, or overcharge >= 10% of billed total.
* **FLAGGED_FOR_REVIEW**: any other discrepancy.
* **APPROVED**: none.

Thresholds are constants at the top of `graph.py`. Verified total = billed total minus all positive variances.

## Files

`schemas.py` Pydantic models | `database.py` SQLite log and duplicate/overlap queries | `graph.py` LangGraph workflow and
math engine | `demo_data.py` fixtures and PDF generator | `app.py` Streamlit UI.

## Notes

* Duplicate detection is scoped to the same vendor + invoice number (case/punctuation-insensitive).
* Scanned PDFs with no text layer are sent to the model natively as PDF documents.
* Set `LLM_MODEL` in `.env` to the model you want to use (required for PDF extraction).
* Review all LLM-extracted values in the JSON Inspector before acting on a dispute.
