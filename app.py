"""Streamlit dashboard for the Automated Invoice & Contract Discrepancy Auditor."""
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import database
import demo_data
from graph import DEFAULT_MODEL, build_graph, create_client
from schemas import AuditReport, AuditStatus, ISSUE_LABELS, Severity

load_dotenv()

DB_PATH = os.getenv("DB_PATH", "audit_history.db")
MODEL = os.getenv("LLM_MODEL") or os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL

st.set_page_config(page_title="Invoice & Contract Auditor", page_icon="🧾", layout="wide")
st.markdown(
    "<style>[data-testid='stAppDeployButton'], .stDeployButton {display: none !important;}</style>",
    unsafe_allow_html=True,
)
database.init_db(DB_PATH)

STATUS_STYLE = {
    AuditStatus.APPROVED: ("#16a34a", "✅ APPROVED"),
    AuditStatus.FLAGGED_FOR_REVIEW: ("#d97706", "⚠️ FLAGGED FOR REVIEW"),
    AuditStatus.REJECTED: ("#dc2626", "⛔ REJECTED"),
}
SEVERITY_BG = {Severity.HIGH: "#fde2e2", Severity.MEDIUM: "#fff3cd", Severity.LOW: "#e0efff"}

for key, default in {"result": None, "demo_loaded": False}.items():
    st.session_state.setdefault(key, default)


def money(x: float) -> str:
    return f"${x:,.2f}"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Settings")
    env_key = os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
    if env_key:
        api_key = env_key
    else:
        api_key = st.text_input("AI service API key", type="password", help="Not needed for the offline demo.")
    persist = st.checkbox("Log audits to history (enables duplicate detection)", value=True)

    st.divider()
    st.subheader("🧪 Demo")
    if st.button("Load Demo Data", type="primary"):
        st.session_state.demo_loaded = True
        st.session_state.result = None
    st.caption("1 contract + 2 invoices (clean / overcharged). Runs offline, no API key required.")

    st.divider()
    st.subheader("🗂️ Audit history")
    history = database.get_history(DB_PATH)
    if history:
        hist_df = pd.DataFrame(history).rename(
            columns={
                "id": "ID", "created_at": "When", "invoice_number": "Invoice", "vendor_name": "Vendor",
                "period_start": "From", "period_end": "To", "billed_total": "Billed",
                "overcharge": "Overcharge", "status": "Status",
            }
        )
        st.dataframe(hist_df, hide_index=True, width="stretch")
        if st.button("Clear history"):
            database.clear_history(DB_PATH)
            st.rerun()
    else:
        st.caption("No audits logged yet.")


# --------------------------------------------------------------------------- #
# Pipeline runner
# --------------------------------------------------------------------------- #
def run_pipeline(initial_state: dict) -> None:
    is_demo = "contract" in initial_state
    try:
        client = create_client(api_key, MODEL)
    except Exception as exc:  # noqa: BLE001  (e.g. provider library not installed)
        if not is_demo:
            st.session_state.result = {"error": f"Could not start the AI service: {exc}"}
            return
        st.warning(f"AI service unavailable ({exc}). Running the demo offline instead.")
        client = None
    graph = build_graph(client=client, model=MODEL, db_path=DB_PATH)
    with st.spinner("Running audit pipeline..."):
        st.session_state.result = graph.invoke({**initial_state, "persist": persist})


# --------------------------------------------------------------------------- #
# Main view
# --------------------------------------------------------------------------- #
st.title("🧾 Invoice & Contract Discrepancy Auditor")
st.caption("LLM for extraction and drafting. Pure Python for every calculation and date check.")

if st.session_state.demo_loaded:
    with st.container(border=True):
        st.subheader("Demo data loaded")
        choice = st.selectbox("Sample invoice", list(demo_data.DEMO_INVOICES.keys()))
        c1, c2 = st.columns([1, 3])
        if c1.button("Run Demo Audit", type="primary"):
            run_pipeline({"contract": demo_data.DEMO_CONTRACT, "invoice": demo_data.DEMO_INVOICES[choice]})
        with c2.expander("Download the sample PDFs to test the upload + LLM extraction path"):
            try:
                for fname, data in demo_data.demo_pdfs().items():
                    st.download_button(f"⬇️ {fname}", data, file_name=fname, mime="application/pdf", key=f"dl_{fname}")
            except ImportError:
                st.info("Install `reportlab` to generate the sample PDFs.")

up1, up2 = st.columns(2)
contract_file = up1.file_uploader("Upload Contract PDF", type=["pdf"])
invoice_file = up2.file_uploader("Upload Invoice PDF", type=["pdf"])

if st.button("Run Audit", disabled=not (contract_file and invoice_file)):
    if not api_key:
        st.error("Enter an API key in the sidebar (or set LLM_API_KEY in .env) to extract from PDFs.")
    elif not MODEL:
        st.error("Set LLM_MODEL in your .env file to the model name you want to use.")
    else:
        run_pipeline({"contract_pdf": contract_file.getvalue(), "invoice_pdf": invoice_file.getvalue()})

# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
result = st.session_state.result
if result:
    if result.get("error"):
        st.error(result["error"])
        st.stop()

    report: AuditReport = result["report"]
    color, label = STATUS_STYLE[report.status]

    st.divider()
    st.subheader(f"Audit result - {report.vendor_name} / {report.invoice_number}")
    k1, k2, k3, k4 = st.columns(4)
    with k1.container(border=True):
        st.caption("Audit Status")
        st.markdown(f"<div style='font-size:1.35rem;font-weight:700;color:{color}'>{label}</div>", unsafe_allow_html=True)
    k2.container(border=True).metric("Billed Total", money(report.billed_total))
    k3.container(border=True).metric("Verified Total", money(report.verified_total))
    k4.container(border=True).metric(
        "Potential Savings / Overcharge",
        money(report.total_overcharge_amount),
        delta=f"{report.overcharge_percent:.1f}% of billed" if report.total_overcharge_amount else None,
        delta_color="inverse",
    )
    st.info(report.summary)
    if report.audit_id:
        st.caption(f"Logged as audit #{report.audit_id}")

    st.subheader("Discrepancies")
    if report.discrepancies:
        df = pd.DataFrame(
            [
                {
                    "Severity": d.severity.value,
                    "Issue Type": ISSUE_LABELS[d.issue_type],
                    "Item": d.item,
                    "Expected Value (Contract)": d.expected_value,
                    "Billed Value (Invoice)": d.billed_value,
                    "Variance ($)": d.variance,
                    "Contract Citation": d.citation,
                }
                for d in report.discrepancies
            ]
        )
        bg = [SEVERITY_BG[d.severity] for d in report.discrepancies]
        styled = (
            df.style.apply(lambda row: [f"background-color: {bg[row.name]}; color: #1f2937"] * len(row), axis=1)
            .format({"Variance ($)": lambda v: "-" if v == 0 else f"{v:+,.2f}"})
        )
        st.dataframe(
            styled,
            hide_index=True,
            width="stretch",
            column_config={
                "Contract Citation": st.column_config.TextColumn(width="large"),
                "Expected Value (Contract)": st.column_config.TextColumn(width="medium"),
                "Billed Value (Invoice)": st.column_config.TextColumn(width="medium"),
            },
        )
    else:
        st.success("No discrepancies. The invoice is fully compliant with the contract.")

    with st.expander("🔍 JSON Inspector (extracted Pydantic schemas)"):
        t1, t2, t3 = st.tabs(["ContractSchema", "InvoiceSchema", "AuditReport"])
        t1.json(result["contract"].model_dump(mode="json"))
        t2.json(result["invoice"].model_dump(mode="json"))
        t3.json(report.model_dump(mode="json"))

    if report.vendor_email:
        st.subheader("✉️ Auto-drafted Vendor Dispute Email")
        st.code(report.vendor_email, language=None, wrap_lines=True)  # built-in copy button
        d1, d2 = st.columns(2)
        d1.download_button("Download email (.txt)", report.vendor_email, file_name=f"dispute_{report.invoice_number}.txt")
        d2.download_button(
            "Download audit report (.json)",
            report.model_dump_json(indent=2),
            file_name=f"audit_{report.invoice_number}.json",
            mime="application/json",
        )