"""Synthetic fixtures for instant testing: 1 contract + 2 invoices (1 clean, 1 with subtle overcharges).

The structured objects below are the "pre-extracted" form of the sample documents, so the demo runs the
full deterministic audit with no API key. `build_pdf()` renders the same content as real PDFs so the
upload + LLM-extraction path can be tried too.
"""
from datetime import date
from xml.sax.saxutils import escape

from schemas import (
    Clause,
    ContractRate,
    ContractSchema,
    InvoiceLineItem,
    InvoiceSchema,
    VolumeDiscountTier,
)

# --------------------------------------------------------------------------- #
# Clauses (single source of truth for both the schema and the rendered PDF text)
# --------------------------------------------------------------------------- #
C_PAY = Clause(ref="Section 2.1", text="Client shall pay each undisputed invoice within thirty (30) days of the invoice date (Net 30).")
C_SENIOR = Clause(ref="Section 3.1", text="Senior Software Engineer services shall be billed at a rate of $150.00 per hour.")
C_JUNIOR = Clause(ref="Section 3.2", text="Junior Software Engineer services shall be billed at a rate of $95.00 per hour.")
C_HOST = Clause(ref="Section 3.3", text="Cloud Hosting - Standard Instance shall be billed at a rate of $320.00 per instance-month.")
C_SUPPORT = Clause(ref="Section 3.4", text="Technical Support Pack (24x7) shall be billed at a rate of $1,200.00 per month.")
C_VD_SENIOR = Clause(
    ref="Section 4.1",
    text="Where 100 or more Senior Software Engineer hours are billed on a single invoice, a 10% discount shall apply to the hourly rate for all such hours.",
)
C_VD_HOST = Clause(
    ref="Section 4.2",
    text="Where 10 or more Cloud Hosting - Standard Instance instance-months are billed on a single invoice, a 5% discount shall apply to the monthly rate for all such instance-months.",
)
C_TAX = Clause(ref="Section 5.1", text="Sales tax shall be charged at 8.25%, which is the only tax rate permitted under this Agreement.")
C_UNLISTED = Clause(ref="Section 6.1", text="Services not listed in Section 3 may not be billed without a written change order signed by both parties.")

VENDOR = "Northwind Digital Solutions LLC"
CLIENT = "Contoso Manufacturing Inc."

DEMO_CONTRACT = ContractSchema(
    vendor_name=VENDOR,
    client_name=CLIENT,
    start_date=date(2025, 1, 1),
    end_date=date(2025, 12, 31),
    payment_terms="Net 30",
    payment_terms_days=30,
    payment_clause=C_PAY,
    currency="USD",
    approved_rates=[
        ContractRate(description="Senior Software Engineer", unit="hour", unit_rate=150.00, clause=C_SENIOR),
        ContractRate(description="Junior Software Engineer", unit="hour", unit_rate=95.00, clause=C_JUNIOR),
        ContractRate(description="Cloud Hosting - Standard Instance", unit="instance-month", unit_rate=320.00, clause=C_HOST),
        ContractRate(description="Technical Support Pack (24x7)", unit="month", unit_rate=1200.00, clause=C_SUPPORT),
    ],
    volume_discounts=[
        VolumeDiscountTier(applies_to="Senior Software Engineer", min_quantity=100, discount_percent=10, clause=C_VD_SENIOR),
        VolumeDiscountTier(applies_to="Cloud Hosting - Standard Instance", min_quantity=10, discount_percent=5, clause=C_VD_HOST),
    ],
    allowed_tax_rates=[8.25],
    tax_clause=C_TAX,
    unlisted_services_clause=C_UNLISTED,
)

# Clean invoice: discounts applied correctly, 8.25% tax on 28,648.00 = 2,363.46
DEMO_INVOICE_CLEAN = InvoiceSchema(
    invoice_number="INV-2025-0142",
    vendor_name=VENDOR,
    invoice_date=date(2025, 2, 3),
    billing_period_start=date(2025, 1, 1),
    billing_period_end=date(2025, 1, 31),
    line_items=[
        InvoiceLineItem(description="Senior Software Engineer", quantity=120, unit_price=135.00, line_total=16200.00),
        InvoiceLineItem(description="Junior Software Engineer", quantity=80, unit_price=95.00, line_total=7600.00),
        InvoiceLineItem(description="Cloud Hosting - Standard Instance", quantity=12, unit_price=304.00, line_total=3648.00),
        InvoiceLineItem(description="Technical Support Pack (24x7)", quantity=1, unit_price=1200.00, line_total=1200.00),
    ],
    tax_amount=2363.46,
    grand_total=31011.46,
)

# Subtle overcharges: missing senior-hours discount, junior rate $98 vs $95, unlisted on-call surcharge.
DEMO_INVOICE_OVERCHARGE = InvoiceSchema(
    invoice_number="INV-2025-0187",
    vendor_name=VENDOR,
    invoice_date=date(2025, 3, 4),
    billing_period_start=date(2025, 2, 1),
    billing_period_end=date(2025, 2, 28),
    line_items=[
        InvoiceLineItem(description="Senior Software Engineer", quantity=110, unit_price=150.00, line_total=16500.00),
        InvoiceLineItem(description="Junior Software Engineer", quantity=85, unit_price=98.00, line_total=8330.00),
        InvoiceLineItem(description="Cloud Hosting - Standard Instance", quantity=12, unit_price=304.00, line_total=3648.00),
        InvoiceLineItem(description="Technical Support Pack (24x7)", quantity=1, unit_price=1200.00, line_total=1200.00),
        InvoiceLineItem(description="Emergency On-Call Surcharge", quantity=1, unit_price=750.00, line_total=750.00),
    ],
    tax_amount=2510.31,
    grand_total=32938.31,
)

DEMO_INVOICES = {
    "Invoice 1 - INV-2025-0142 (clean)": DEMO_INVOICE_CLEAN,
    "Invoice 2 - INV-2025-0187 (subtle overcharges)": DEMO_INVOICE_OVERCHARGE,
}

# --------------------------------------------------------------------------- #
# Document text (rendered to PDF)
# --------------------------------------------------------------------------- #
CONTRACT_TEXT = f"""MASTER SERVICES AGREEMENT
Between {CLIENT} ("Client") and {VENDOR} ("Vendor")
Effective Date: January 1, 2025
Expiration Date: December 31, 2025

{C_PAY.ref} Payment Terms. {C_PAY.text}

Section 3 Approved Rate Schedule
{C_SENIOR.ref} {C_SENIOR.text}
{C_JUNIOR.ref} {C_JUNIOR.text}
{C_HOST.ref} {C_HOST.text}
{C_SUPPORT.ref} {C_SUPPORT.text}

Section 4 Volume Discounts
{C_VD_SENIOR.ref} {C_VD_SENIOR.text}
{C_VD_HOST.ref} {C_VD_HOST.text}

{C_TAX.ref} Taxes. {C_TAX.text}

{C_UNLISTED.ref} Unlisted Services. {C_UNLISTED.text}
"""


def invoice_text(inv: InvoiceSchema) -> str:
    rows = "\n".join(
        f"{li.description} | Qty {li.quantity:g} | Unit ${li.unit_price:,.2f} | Total ${li.line_total:,.2f}"
        for li in inv.line_items
    )
    subtotal = sum(li.line_total for li in inv.line_items)
    return f"""INVOICE
Invoice Number: {inv.invoice_number}
Vendor: {inv.vendor_name}
Bill To: {CLIENT}
Invoice Date: {inv.invoice_date.isoformat()}
Billing Period: {inv.billing_period_start.isoformat()} to {inv.billing_period_end.isoformat()}

{rows}

Subtotal: ${subtotal:,.2f}
Sales Tax (8.25%): ${inv.tax_amount:,.2f}
Grand Total: ${inv.grand_total:,.2f}
Payment Terms: Net 30
"""


def build_pdf(text: str) -> bytes:
    """Render plain text to a simple PDF (requires reportlab)."""
    from io import BytesIO

    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=54, rightMargin=54, topMargin=54, bottomMargin=54)
    styles = getSampleStyleSheet()
    story = []
    for line in text.splitlines():
        if not line.strip():
            story.append(Spacer(1, 8))
        else:
            style = styles["Heading2"] if line.isupper() else styles["BodyText"]
            story.append(Paragraph(escape(line), style))
    doc.build(story)
    return buf.getvalue()


def demo_pdfs() -> dict[str, bytes]:
    """Return {filename: pdf_bytes} for the sample contract and both invoices."""
    return {
        "demo_contract.pdf": build_pdf(CONTRACT_TEXT),
        "demo_invoice_clean.pdf": build_pdf(invoice_text(DEMO_INVOICE_CLEAN)),
        "demo_invoice_overcharge.pdf": build_pdf(invoice_text(DEMO_INVOICE_OVERCHARGE)),
    }
