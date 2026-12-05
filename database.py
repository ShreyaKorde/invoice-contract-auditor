"""SQLite persistence: audit log, duplicate-invoice detection, overlapping-period detection."""
import re
import sqlite3
from contextlib import contextmanager
from typing import Iterator, Optional

from schemas import AuditReport, InvoiceSchema

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audits (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    invoice_number   TEXT NOT NULL,
    invoice_key      TEXT NOT NULL,
    vendor_name      TEXT NOT NULL,
    vendor_key       TEXT NOT NULL,
    invoice_date     TEXT NOT NULL,
    period_start     TEXT,
    period_end       TEXT,
    billed_total     REAL NOT NULL,
    verified_total   REAL NOT NULL,
    overcharge       REAL NOT NULL,
    status           TEXT NOT NULL,
    report_json      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audits_invoice ON audits(vendor_key, invoice_key);
CREATE INDEX IF NOT EXISTS idx_audits_period  ON audits(vendor_key, period_start, period_end);
"""


def normalize_key(value: str) -> str:
    """Case/whitespace/punctuation-insensitive key used for matching vendors and invoice numbers."""
    return re.sub(r"[^a-z0-9]", "", value.lower())


@contextmanager
def _connect(db_path: str) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: str) -> None:
    with _connect(db_path) as conn:
        conn.executescript(_SCHEMA)


def find_duplicate(db_path: str, vendor_name: str, invoice_number: str) -> Optional[dict]:
    """Return the most recent earlier audit with the same vendor + invoice number, if any."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT id, created_at, invoice_number, status FROM audits "
            "WHERE vendor_key = ? AND invoice_key = ? ORDER BY id DESC LIMIT 1",
            (normalize_key(vendor_name), normalize_key(invoice_number)),
        ).fetchone()
    return dict(row) if row else None


def find_overlapping_periods(db_path: str, invoice: InvoiceSchema) -> list[dict]:
    """Return earlier audits for the same vendor whose billing period overlaps this invoice's period.

    Audits with the same invoice number are excluded (those are reported as duplicates instead).
    """
    if not (invoice.billing_period_start and invoice.billing_period_end):
        return []
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, invoice_number, period_start, period_end FROM audits "
            "WHERE vendor_key = ? AND invoice_key != ? "
            "AND period_start IS NOT NULL AND period_end IS NOT NULL "
            "AND period_start <= ? AND period_end >= ? ORDER BY id",
            (
                normalize_key(invoice.vendor_name),
                normalize_key(invoice.invoice_number),
                invoice.billing_period_end.isoformat(),
                invoice.billing_period_start.isoformat(),
            ),
        ).fetchall()
    return [dict(r) for r in rows]


def log_audit(db_path: str, invoice: InvoiceSchema, report: AuditReport) -> int:
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO audits (created_at, invoice_number, invoice_key, vendor_name, vendor_key, invoice_date, "
            "period_start, period_end, billed_total, verified_total, overcharge, status, report_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                report.created_at.isoformat(timespec="seconds"),
                invoice.invoice_number,
                normalize_key(invoice.invoice_number),
                invoice.vendor_name,
                normalize_key(invoice.vendor_name),
                invoice.invoice_date.isoformat(),
                invoice.billing_period_start.isoformat() if invoice.billing_period_start else None,
                invoice.billing_period_end.isoformat() if invoice.billing_period_end else None,
                report.billed_total,
                report.verified_total,
                report.total_overcharge_amount,
                report.status.value,
                report.model_dump_json(),
            ),
        )
        return int(cur.lastrowid)


def get_history(db_path: str, limit: int = 200) -> list[dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, created_at, invoice_number, vendor_name, period_start, period_end, "
            "billed_total, overcharge, status FROM audits ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def clear_history(db_path: str) -> None:
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM audits")
