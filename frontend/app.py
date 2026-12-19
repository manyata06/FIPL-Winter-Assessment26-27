"""Minimal Streamlit UI: `streamlit run frontend/app.py`. Uses the same Assistant and access rules as the CLI/API."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from solution.pipeline import Assistant  # noqa: E402
from solution.security.access import render_view  # noqa: E402


@st.cache_resource
def get_assistant() -> Assistant:
    return Assistant()


st.title("ERP Support Ticket Assistant")
a = get_assistant()
st.caption("Mode: " + ("LLM generation" if a.s.llm_enabled else "local extractive fallback (no LLM used)"))

with st.form("ticket"):
    tid = st.text_input("Ticket ID", "T-95001")
    subject = st.text_input("Subject")
    desc = st.text_area("Description")
    module = st.selectbox("Module selected in portal (optional)", ["", "finance", "inventory", "sales", "procurement", "hr_payroll", "other"])
    priority = st.selectbox("Priority", ["P3", "P1", "P2", "P4"])
    go = st.form_submit_button("Analyze")

if go:
    ticket = {"ticket_id": tid, "created_at": "2026-01-01T00:00:00Z", "client_id": "C-UI", "priority": priority,
              "module": module or None, "subject": subject, "description": desc, "attachments_text": None}
    st.session_state["pred"] = a.predict(ticket)

pred = st.session_state.get("pred")
if pred:
    st.subheader("Viewer")
    # The UI has no authentication, so it never offers the developer role (a typed-in identity would prove nothing).
    # Developer views: `python -m solution view ...` (operator-run) or the API with a server-issued bearer token.
    role = st.selectbox("Viewer role", ["client", "support", "functional"])
    user = assigned = None
    v = render_view(pred, role, user, assigned)  # only the filtered view is ever rendered
    st.subheader("Result")
    st.write(f"**Solvable by AI:** {v['solvable_by_ai']['value']} (confidence {v['solvable_by_ai']['confidence']}) – {v['solvable_by_ai']['reason']}")
    st.write(f"**Module:** {v['classification']['module']}")
    c = v.get("clarity") or {"is_clear": True, "missing_information": [], "suggested_rewrite": None}
    st.write(f"**Clear:** {c['is_clear']}")
    if c["missing_information"]:
        st.write("**Missing information:** " + "; ".join(c["missing_information"]))
        st.write("**Suggested rewrite:** " + (c["suggested_rewrite"] or ""))
    st.write(f"**Developer escalation:** {v['requires_technical_team']}  |  **Visibility:** {v['visibility']}")
    if v.get("status"):
        st.info(v["status"])
    if v.get("solution"):
        st.write("**Suggested solution:** " + v["solution"]["summary"])
        for s in v["solution"]["steps"]:
            st.write("- " + s)
    st.write(f"**Confidence:** {v['confidence']}")
    st.write("**Citations:** " + (", ".join(c["id"] for c in v["citations"]) or "none (no sufficient evidence)"))
    st.write(f"**Processing time:** {v['telemetry']['latency_ms']} ms  |  tokens in/out: "
             f"{v['telemetry']['input_tokens']}/{v['telemetry']['output_tokens']}  |  cost: ${v['telemetry']['cost_usd']}  |  model: {v['telemetry']['model']}")
