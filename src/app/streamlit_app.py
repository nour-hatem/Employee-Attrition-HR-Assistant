"""Streamlit UI entry point for the Employee Attrition HR Assistant."""
from __future__ import annotations

import json
import time
from typing import Any

import streamlit as st

from src.agent.graph import build_graph
from src.app.chat_service import (
    extract_ask_user_prompt,
    extract_limitations,
    extract_sources,
    run_agent_turn,
)

SYNTHETIC_PROFILES: dict[str, dict[str, Any]] = {
    "Empty (no employee loaded)": {},
    "Sample High-Risk (IBM HR synthetic)": {
        "Age": 41,
        "BusinessTravel": "Travel_Rarely",
        "DailyRate": 1102,
        "Department": "Sales",
        "DistanceFromHome": 1,
        "Education": 2,
        "EducationField": "Life Sciences",
        "EnvironmentSatisfaction": 2,
        "Gender": "Female",
        "HourlyRate": 94,
        "JobInvolvement": 3,
        "JobLevel": 2,
        "JobRole": "Sales Executive",
        "JobSatisfaction": 4,
        "MaritalStatus": "Single",
        "MonthlyIncome": 5993,
        "MonthlyRate": 19479,
        "NumCompaniesWorked": 8,
        "OverTime": "Yes",
        "PercentSalaryHike": 11,
        "PerformanceRating": 3,
        "RelationshipSatisfaction": 1,
        "StockOptionLevel": 0,
        "TotalWorkingYears": 8,
        "TrainingTimesLastYear": 0,
        "WorkLifeBalance": 1,
        "YearsAtCompany": 6,
        "YearsInCurrentRole": 4,
        "YearsSinceLastPromotion": 0,
        "YearsWithCurrManager": 5,
    },
    "Sample Low-Risk (IBM HR synthetic)": {
        "Age": 52,
        "BusinessTravel": "Travel_Rarely",
        "DailyRate": 1102,
        "Department": "Sales",
        "DistanceFromHome": 1,
        "Education": 2,
        "EducationField": "Life Sciences",
        "EnvironmentSatisfaction": 2,
        "Gender": "Female",
        "HourlyRate": 94,
        "JobInvolvement": 3,
        "JobLevel": 2,
        "JobRole": "Sales Executive",
        "JobSatisfaction": 4,
        "MaritalStatus": "Single",
        "MonthlyIncome": 15000,
        "MonthlyRate": 19479,
        "NumCompaniesWorked": 8,
        "OverTime": "No",
        "PercentSalaryHike": 11,
        "PerformanceRating": 3,
        "RelationshipSatisfaction": 1,
        "StockOptionLevel": 0,
        "TotalWorkingYears": 8,
        "TrainingTimesLastYear": 0,
        "WorkLifeBalance": 4,
        "YearsAtCompany": 15,
        "YearsInCurrentRole": 4,
        "YearsSinceLastPromotion": 0,
        "YearsWithCurrManager": 5,
    },
}

DEPARTMENT_OPTIONS = ["Sales", "Research & Development", "Human Resources"]
JOB_ROLE_OPTIONS = [
    "Sales Executive",
    "Sales Representative",
    "Research Scientist",
    "Laboratory Technician",
    "Manufacturing Director",
    "Healthcare Representative",
    "Research Director",
    "Human Resources",
    "Manager",
]
TRAVEL_OPTIONS = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
OVERTIME_OPTIONS = ["No", "Yes"]


def get_preset_features(preset_name: str) -> dict[str, Any]:
    """Return a copy of the selected synthetic employee preset."""
    return dict(SYNTHETIC_PROFILES.get(preset_name, {}))


def parse_employee_json(raw_json: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse and validate a raw employee feature JSON object."""
    text = raw_json.strip()
    if not text:
        return {}, None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc}"
    if not isinstance(parsed, dict):
        return None, "Employee features JSON must be an object ({...})."
    return parsed, None


def extract_ml_prediction(tool_results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the latest successful ML prediction payload from tool_results."""
    for entry in reversed(tool_results):
        if entry.get("tool") == "ml_prediction":
            result = entry.get("result") or {}
            if result.get("success") and isinstance(result.get("data"), dict):
                return result["data"]
    return None


def extract_tool_errors(tool_results: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Return non-skipped tool errors for UI transparency."""
    errors: list[dict[str, str]] = []
    for entry in tool_results:
        result = entry.get("result") or {}
        if result.get("success") is False:
            err = result.get("error") or {}
            code = str(err.get("code", "unknown_error"))
            if code != "skipped":
                errors.append(
                    {
                        "tool": str(entry.get("tool", "unknown")),
                        "code": code,
                        "message": str(err.get("message", "Execution failed.")),
                    }
                )
    return errors


def format_latency_caption(
    latency_seconds: float | None,
    tool_results: list[dict[str, Any]],
    iteration_count: int = 0,
) -> str:
    """Format a concise per-turn latency and tool execution summary."""
    if latency_seconds is None:
        return ""
    tools_used: list[str] = []
    for entry in tool_results:
        name = str(entry.get("tool") or "").strip()
        if name and name not in tools_used:
            tools_used.append(name)
    if tools_used:
        return (
            f"⏱️ Response time: {latency_seconds:.2f}s · "
            f"Tools: {', '.join(tools_used)} · Steps: {iteration_count}"
        )
    return f"⏱️ Response time: {latency_seconds:.2f}s · Direct response (no tools)"


@st.cache_resource
def get_cached_graph():
    """Compile and cache the LangGraph assistant workflow once per server."""
    return build_graph()


def _init_session_state() -> None:
    if "agent_state" not in st.session_state:
        st.session_state["agent_state"] = None
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "employee_features" not in st.session_state:
        st.session_state["employee_features"] = {}
    if "selected_preset" not in st.session_state:
        st.session_state["selected_preset"] = "Empty (no employee loaded)"
    if "reviews" not in st.session_state:
        st.session_state["reviews"] = {}


def _render_sidebar() -> None:
    with st.sidebar:
        st.header("Employee Profile (Synthetic / Session)")
        st.caption(
            "Presets are synthetic IBM HR dataset examples for testing only—not real employee records."
        )

        preset_names = list(SYNTHETIC_PROFILES.keys())
        preset = st.selectbox(
            "Load synthetic profile",
            preset_names,
            index=preset_names.index(st.session_state["selected_preset"]),
        )
        if preset != st.session_state["selected_preset"]:
            st.session_state["selected_preset"] = preset
            st.session_state["employee_features"] = get_preset_features(preset)

        features = dict(st.session_state["employee_features"])
        if features:
            st.subheader("Quick Feature Controls")
            features["Age"] = int(
                st.number_input("Age", min_value=18, max_value=100, value=int(features.get("Age", 35)))
            )
            dept_val = features.get("Department", DEPARTMENT_OPTIONS[0])
            features["Department"] = st.selectbox(
                "Department",
                DEPARTMENT_OPTIONS,
                index=DEPARTMENT_OPTIONS.index(dept_val) if dept_val in DEPARTMENT_OPTIONS else 0,
            )
            role_val = features.get("JobRole", JOB_ROLE_OPTIONS[0])
            features["JobRole"] = st.selectbox(
                "JobRole",
                JOB_ROLE_OPTIONS,
                index=JOB_ROLE_OPTIONS.index(role_val) if role_val in JOB_ROLE_OPTIONS else 0,
            )
            ot_val = features.get("OverTime", OVERTIME_OPTIONS[0])
            features["OverTime"] = st.selectbox(
                "OverTime",
                OVERTIME_OPTIONS,
                index=OVERTIME_OPTIONS.index(ot_val) if ot_val in OVERTIME_OPTIONS else 0,
            )
            travel_val = features.get("BusinessTravel", TRAVEL_OPTIONS[1])
            features["BusinessTravel"] = st.selectbox(
                "BusinessTravel",
                TRAVEL_OPTIONS,
                index=TRAVEL_OPTIONS.index(travel_val) if travel_val in TRAVEL_OPTIONS else 1,
            )
            features["MonthlyIncome"] = int(
                st.number_input(
                    "MonthlyIncome",
                    min_value=0,
                    max_value=100000,
                    value=int(features.get("MonthlyIncome", 5000)),
                    step=250,
                )
            )
            features["JobSatisfaction"] = int(
                st.slider("JobSatisfaction (1-4)", 1, 4, int(features.get("JobSatisfaction", 3)))
            )
            features["WorkLifeBalance"] = int(
                st.slider("WorkLifeBalance (1-4)", 1, 4, int(features.get("WorkLifeBalance", 3)))
            )
            features["YearsAtCompany"] = int(
                st.number_input("YearsAtCompany", min_value=0, max_value=60, value=int(features.get("YearsAtCompany", 3)))
            )
            features["DistanceFromHome"] = int(
                st.number_input("DistanceFromHome", min_value=0, max_value=100, value=int(features.get("DistanceFromHome", 5)))
            )
            st.session_state["employee_features"] = features

        with st.expander("Raw JSON Editor / Uploader"):
            uploaded = st.file_uploader("Upload employee JSON", type=["json"])
            if uploaded is not None:
                parsed, err = parse_employee_json(uploaded.read().decode("utf-8", errors="replace"))
                if err:
                    st.error(err)
                elif parsed is not None:
                    st.session_state["employee_features"] = parsed
                    st.success(f"Loaded {len(parsed)} feature(s) from file.")

            raw_text = st.text_area(
                "Employee features JSON",
                value=json.dumps(st.session_state["employee_features"], indent=2),
                height=180,
            )
            if st.button("Apply JSON"):
                parsed, err = parse_employee_json(raw_text)
                if err:
                    st.error(err)
                elif parsed is not None:
                    st.session_state["employee_features"] = parsed
                    st.success(f"Applied {len(parsed)} feature(s).")

        if st.button("Reset Conversation", type="secondary", use_container_width=True):
            st.session_state["agent_state"] = None
            st.session_state["chat_history"] = []
            st.session_state["reviews"] = {}
            st.rerun()

        st.divider()
        st.info(
            "**Responsible Use**: Model outputs are statistical signals for supportive human review—not causal claims and never automated employment decisions."
        )


def _render_turn(turn_idx: int, entry: dict[str, Any]) -> None:
    with st.chat_message("user"):
        st.markdown(entry["question"])

    with st.chat_message("assistant"):
        tool_results = entry.get("tool_results", [])
        latency_caption = format_latency_caption(
            entry.get("latency_seconds"),
            tool_results,
            int(entry.get("iteration_count") or 0),
        )
        if latency_caption:
            st.caption(latency_caption)

        if entry.get("answer"):
            st.markdown(entry["answer"])
        elif entry.get("awaiting_user"):
            follow_up = entry.get("follow_up") or extract_ask_user_prompt(tool_results)
            if follow_up and follow_up.get("question"):
                st.info(follow_up["question"])
                missing = follow_up.get("missing_fields") or []
                if missing:
                    st.caption(
                        f"Missing fields ({len(missing)}): {', '.join(missing[:10])}"
                        + (" ..." if len(missing) > 10 else "")
                    )
                st.caption(
                    "Tip: Describe the employee in plain English, paste JSON below, or select a synthetic profile in the left sidebar."
                )
            else:
                st.info("Waiting for additional input to continue this request.")

        ml_data = extract_ml_prediction(tool_results)
        if ml_data:
            col1, col2 = st.columns(2)
            col1.metric("Predicted Attrition Signal", str(ml_data.get("attrition", "N/A")))
            prob = ml_data.get("probability")
            col2.metric(
                "Estimated Probability",
                f"{prob:.1%}" if isinstance(prob, (int, float)) else str(prob),
            )
            top_factors = ml_data.get("top_factors") or []
            if top_factors:
                st.caption(
                    "Top local perturbation sensitivity factors (model sensitivity only, not causality):"
                )
                normalized_factors = [
                    {**row, "value": str(row.get("value", ""))} for row in top_factors
                ]
                st.table(normalized_factors)

        sources = entry.get("sources", [])
        if sources:
            with st.expander("Sources & Evidence"):
                for src in sources:
                    if src["type"] == "rag":
                        st.markdown(
                            f"- **RAG**: `{src.get('source')}` | section: `{src.get('section')}` | "
                            f"policy_id: `{src.get('policy_id')}` | sample: `{src.get('is_sample')}`"
                        )
                    else:
                        st.markdown(
                            f"- **Graph ({src.get('question_type')})**: `{src.get('entity')}` "
                            f"via `{src.get('relationship')}` | policy_id: `{src.get('policy_id')}` | "
                            f"basis: `{src.get('basis')}`"
                        )

        limitations = entry.get("limitations", [])
        tool_errors = extract_tool_errors(tool_results)
        with st.expander("Limitations, Uncertainty & Human Review"):
            if limitations:
                for note in limitations:
                    st.markdown(f"- {note}")
            else:
                st.markdown("- No special limitations flagged for this turn.")

            if tool_errors:
                st.warning("Unresolved tool errors:")
                for err in tool_errors:
                    st.markdown(f"- `{err['tool']}` (`{err['code']}`): {err['message']}")

            review_state = st.session_state["reviews"].get(
                turn_idx, {"status": "Pending Review", "notes": ""}
            )
            status = st.selectbox(
                "Human review status",
                ["Pending Review", "Reviewed", "Needs Correction / Flagged"],
                index=["Pending Review", "Reviewed", "Needs Correction / Flagged"].index(
                    review_state["status"]
                ),
                key=f"review_status_{turn_idx}",
            )
            notes = st.text_input(
                "Reviewer notes / correction",
                value=review_state["notes"],
                key=f"review_notes_{turn_idx}",
            )
            st.session_state["reviews"][turn_idx] = {"status": status, "notes": notes}


def _execute_turn(user_text: str, extra_features: dict[str, Any] | None = None) -> None:
    graph = get_cached_graph()
    merged = dict(st.session_state["employee_features"])
    if extra_features:
        merged.update(extra_features)
        st.session_state["employee_features"] = merged

    with st.chat_message("user"):
        st.markdown(user_text)

    with st.chat_message("assistant"):
        with st.spinner("Processing your request..."):
            started = time.perf_counter()
            state = run_agent_turn(
                question=user_text,
                employee_features=merged,
                state=st.session_state["agent_state"],
                graph=graph,
            )
            latency_seconds = round(time.perf_counter() - started, 2)

    st.session_state["agent_state"] = state
    if state.get("employee_features"):
        st.session_state["employee_features"] = dict(state["employee_features"])

    tool_results = list(state.get("tool_results") or [])
    iteration_count = int(state.get("iteration_count") or 0)
    awaiting = bool(state.get("awaiting_user"))
    st.session_state["chat_history"].append(
        {
            "question": user_text,
            "answer": str(state.get("final_answer") or ""),
            "awaiting_user": awaiting,
            "follow_up": extract_ask_user_prompt(tool_results) if awaiting else None,
            "sources": extract_sources(tool_results),
            "limitations": extract_limitations(tool_results, iteration_count),
            "tool_results": tool_results,
            "latency_seconds": latency_seconds,
            "iteration_count": iteration_count,
        }
    )


def render_app() -> None:
    st.set_page_config(page_title="Employee Attrition HR Assistant", page_icon="◌", layout="wide")
    _init_session_state()
    _render_sidebar()

    st.title("Employee Attrition HR Assistant")
    st.caption(
        "Human-centered decision support combining attrition risk signals, HR handbook retrieval, and knowledge graph queries — not an automated employment decision."
    )

    for idx, entry in enumerate(st.session_state["chat_history"]):
        _render_turn(idx, entry)

    agent_state = st.session_state.get("agent_state")
    if agent_state and agent_state.get("awaiting_user") and not agent_state.get("final_answer"):
        follow_up = extract_ask_user_prompt(agent_state.get("tool_results", []))
        prompt_text = (
            follow_up["question"] if follow_up else "Please provide the missing information:"
        )
        missing_fields = follow_up.get("missing_fields", []) if follow_up else []

        with st.container(border=True):
            st.subheader("Additional Information Needed")
            st.markdown(prompt_text)
            if missing_fields:
                st.caption(f"Missing fields ({len(missing_fields)}): {', '.join(missing_fields)}")
            with st.form("ask_user_resume_form"):
                reply_text = st.text_area(
                    "Describe the employee in plain English or paste a JSON feature object",
                    height=120,
                )
                col_submit, col_cancel = st.columns([1, 1])
                submitted = col_submit.form_submit_button("Submit & Continue")
                cancelled = col_cancel.form_submit_button("Cancel Follow-up")
            if cancelled:
                st.session_state["agent_state"] = {**agent_state, "awaiting_user": False}
                st.rerun()
            if submitted and reply_text.strip():
                parsed, err = parse_employee_json(reply_text)
                if err is None and parsed:
                    _execute_turn(reply_text.strip(), extra_features=parsed)
                else:
                    _execute_turn(reply_text.strip())
                st.rerun()

    question = st.chat_input(
        "Ask about attrition risk, HR policies, benefits, roles, or training..."
    )
    if question and question.strip():
        text = question.strip()
        if agent_state and agent_state.get("awaiting_user") and text.lower() == "cancel":
            st.session_state["agent_state"] = {**agent_state, "awaiting_user": False}
            st.rerun()
        parsed, err = parse_employee_json(text)
        if agent_state and agent_state.get("awaiting_user") and err is None and parsed:
            _execute_turn(text, extra_features=parsed)
        else:
            _execute_turn(text)
        st.rerun()


if __name__ == "__main__":
    render_app()
