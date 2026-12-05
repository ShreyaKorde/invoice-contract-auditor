"""Pydantic v2 models shared by every layer of the Invoice & Contract Auditor.

Three groups live here:
  1. Extraction schemas   - ContractSchema / InvoiceSchema (LLM output, strictly validated)
  2. LLM helper schemas   - LineMappingResult (semantic clause mapping, no arithmetic)
  3. Audit output schemas - Discrepancy / AuditReport (produced by deterministic Python)
"""
from datetime import date, datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, model_validator


# --------------------------------------------------------------------------- #
# Contract
# --------------------------------------------------------------------------- #
class Clause(BaseModel):
    """A citable contract clause."""

    ref: str = Field(description="Clause number or heading exactly as printed, e.g. 'Section 3.1'.")
    text: str = Field(description="Verbatim excerpt of the clause that supports the extracted value.")

    def cite(self) -> str:
        return f'{self.ref}: "{self.text}"'


class ContractRate(BaseModel):
    description: str = Field(description="Service / item name as written in the contract.")
    unit: str = Field(default="unit", description="Billing unit, e.g. hour, month, instance-month, license.")
    unit_rate: float = Field(ge=0, description="Approved price per unit as a plain number (no currency symbol).")
    clause: Clause


class VolumeDiscountTier(BaseModel):
    applies_to: Optional[str] = Field(
        default=None,
        description="Service the tier applies to (as named in the contract). null if it applies to every item.",
    )
    min_quantity: float = Field(gt=0, description="Minimum quantity on a single invoice that unlocks the discount.")
    discount_percent: float = Field(ge=0, le=100, description="Discount as a percentage, e.g. 10 for 10%.")
    clause: Clause


class ContractSchema(BaseModel):
    vendor_name: str
    client_name: Optional[str] = None
    start_date: date = Field(description="Effective start date, ISO format YYYY-MM-DD.")
    end_date: date = Field(description="Expiration date, ISO format YYYY-MM-DD.")
    payment_terms: str = Field(description="Payment terms as written, e.g. 'Net 30'.")
    payment_terms_days: Optional[int] = Field(default=None, ge=0, description="Number of days to pay, if stated.")
    payment_clause: Optional[Clause] = None
    currency: str = "USD"
    approved_rates: list[ContractRate] = Field(min_length=1)
    volume_discounts: list[VolumeDiscountTier] = Field(default_factory=list)
    allowed_tax_rates: list[float] = Field(
        default_factory=list, description="Permitted tax rates as percentages, e.g. [8.25]. Empty if not specified."
    )
    tax_clause: Optional[Clause] = None
    unlisted_services_clause: Optional[Clause] = Field(
        default=None, description="Clause governing services not listed in the rate schedule, if any."
    )

    @model_validator(mode="after")
    def _check_dates(self) -> "ContractSchema":
        if self.end_date < self.start_date:
            raise ValueError("end_date must not be earlier than start_date")
        return self


# --------------------------------------------------------------------------- #
# Invoice
# --------------------------------------------------------------------------- #
class InvoiceLineItem(BaseModel):
    description: str
    quantity: float = Field(ge=0)
    unit_price: float = Field(ge=0)
    line_total: float = Field(description="Line total exactly as printed on the invoice.")


class InvoiceSchema(BaseModel):
    invoice_number: str
    vendor_name: str
    invoice_date: date = Field(description="ISO format YYYY-MM-DD.")
    billing_period_start: Optional[date] = None
    billing_period_end: Optional[date] = None
    line_items: list[InvoiceLineItem] = Field(min_length=1)
    tax_amount: float = Field(default=0.0, ge=0, description="Total tax amount in currency, as printed.")
    grand_total: float = Field(description="Grand total exactly as printed on the invoice.")
    currency: str = "USD"

    @model_validator(mode="after")
    def _check_period(self) -> "InvoiceSchema":
        s, e = self.billing_period_start, self.billing_period_end
        if s and e and e < s:
            raise ValueError("billing_period_end must not be earlier than billing_period_start")
        return self


# --------------------------------------------------------------------------- #
# LLM helper schema: semantic mapping of invoice lines to contract rates
# --------------------------------------------------------------------------- #
class LineMapping(BaseModel):
    invoice_line_index: int = Field(description="Zero-based index of the invoice line item.")
    contract_rate_index: Optional[int] = Field(
        description="Zero-based index of the matching contract rate, or null if the contract has no such service."
    )
    reasoning: str = Field(description="One short sentence explaining the match (or why none exists).")


class LineMappingResult(BaseModel):
    mappings: list[LineMapping]


# --------------------------------------------------------------------------- #
# Audit output
# --------------------------------------------------------------------------- #
class IssueType(str, Enum):
    RATE_OVERCHARGE = "RATE_OVERCHARGE"
    UNAPPROVED_LINE_ITEM = "UNAPPROVED_LINE_ITEM"
    MISSING_VOLUME_DISCOUNT = "MISSING_VOLUME_DISCOUNT"
    LINE_MATH_ERROR = "LINE_MATH_ERROR"
    TOTAL_MISMATCH = "TOTAL_MISMATCH"
    INVALID_TAX_RATE = "INVALID_TAX_RATE"
    TAX_ON_DISPUTED_AMOUNTS = "TAX_ON_DISPUTED_AMOUNTS"
    OUT_OF_CONTRACT_PERIOD = "OUT_OF_CONTRACT_PERIOD"
    DUPLICATE_INVOICE = "DUPLICATE_INVOICE"
    OVERLAPPING_PERIOD = "OVERLAPPING_PERIOD"
    VENDOR_MISMATCH = "VENDOR_MISMATCH"


ISSUE_LABELS: dict[IssueType, str] = {
    IssueType.RATE_OVERCHARGE: "Rate Overcharge",
    IssueType.UNAPPROVED_LINE_ITEM: "Unapproved Line Item",
    IssueType.MISSING_VOLUME_DISCOUNT: "Missing Volume Discount",
    IssueType.LINE_MATH_ERROR: "Line Math Error",
    IssueType.TOTAL_MISMATCH: "Invoice Total Mismatch",
    IssueType.INVALID_TAX_RATE: "Invalid Tax Rate",
    IssueType.TAX_ON_DISPUTED_AMOUNTS: "Tax on Disputed Amounts",
    IssueType.OUT_OF_CONTRACT_PERIOD: "Outside Contract Term",
    IssueType.DUPLICATE_INVOICE: "Duplicate Invoice",
    IssueType.OVERLAPPING_PERIOD: "Overlapping Billing Period",
    IssueType.VENDOR_MISMATCH: "Vendor Mismatch",
}


class Severity(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Discrepancy(BaseModel):
    issue_type: IssueType
    severity: Severity
    item: str = Field(description="Which invoice line / field the finding refers to.")
    expected_value: str
    billed_value: str
    variance: float = Field(description="Signed dollar variance (billed minus expected). 0 for non-monetary findings.")
    citation: str = Field(min_length=1, description="Contract clause citation or the deterministic rule that was violated.")
    explanation: str


class AuditStatus(str, Enum):
    APPROVED = "APPROVED"
    FLAGGED_FOR_REVIEW = "FLAGGED_FOR_REVIEW"
    REJECTED = "REJECTED"


class AuditReport(BaseModel):
    status: AuditStatus
    invoice_number: str
    vendor_name: str
    billed_total: float
    verified_total: float
    total_overcharge_amount: float
    overcharge_percent: float
    discrepancies: list[Discrepancy] = Field(default_factory=list)
    summary: str
    vendor_email: Optional[str] = None
    audit_id: Optional[int] = None
    created_at: datetime = Field(default_factory=datetime.now)
