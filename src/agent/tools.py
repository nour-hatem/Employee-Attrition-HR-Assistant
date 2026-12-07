"""Agent-callable tool wrappers and LangChain tool registrations."""
from langchain_core.tools import tool

from src.graph_db.queries import query_hr_graph
from src.ml.predict import predict_attrition
from src.vector_db.retriever import search_hr_policies


def error_response(code: str, message: str) -> dict:
    return {"success": False, "data": None, "error": {"code": code, "message": message}}


def run_ml_prediction(
    employee: dict,
    include_explanation: bool = False,
    allow_defaults: bool = False,
) -> dict:
    try:
        return predict_attrition(
            employee,
            include_explanation=include_explanation,
            allow_defaults=allow_defaults,
        )
    except Exception:
        return error_response("tool_error", "Prediction failed.")


def run_vector_search(query: str, k: int = 3, filters: dict | None = None) -> dict:
    try:
        result = search_hr_policies(query=query, filters=filters, k=k)
        if not result["success"] and result["error"]["code"] == "retrieval_failed":
            return error_response("retrieval_failed", "Policy search failed.")
        return result
    except Exception:
        return error_response("tool_error", "Policy search failed.")


def run_graph_search(question_type: str, parameters: dict | None = None) -> dict:
    try:
        return query_hr_graph(question_type=question_type, parameters=parameters)
    except Exception:
        return error_response("tool_error", "Graph search failed.")


@tool
def ml_prediction() -> dict:
    """Predict attrition risk (label and probability) for the current employee.

    Use when the user asks about attrition risk for the employee whose features
    are already stored by the application. Takes no arguments; never ask the
    model to supply employee features. The probability is a risk signal, not a
    cause or employment decision.
    """
    return error_response(
        "tool_error", "Employee features come from the application state."
    )


@tool
def vector_search(query: str, k: int = 3) -> dict:
    """Search HR handbook and policy documents for benefits, policies, and retention rules.

    Use for policy wording or general HR guidance. Provide a non-empty query
    string and k >= 1 (default 3). Limitation: the corpus is sample data
    (Basecamp/37signals handbook), not the employer's real policy.
    """
    return run_vector_search(query=query, k=k)


@tool
def graph_search(question_type: str, parameters: dict) -> dict:
    """Query roles, departments, benefits, training, and HR policies in the knowledge graph.

    Use for structured entity relationships. Allowed question_type(parameters):
    training_for_department(department), training_for_role(job_role),
    benefits_for_department(department), roles_in_department(department),
    policies_for_strategy(strategy), retention_resources_for_department(department),
    policies_for_department(department), policy_details(policy_id).
    Limitation: relationships such as SUPPORTS are synthetic/inferred.
    """
    return run_graph_search(question_type=question_type, parameters=parameters)


@tool
def ask_user(question: str, missing_fields: list[str] | None = None) -> dict:
    """Ask the user for missing information, mainly missing employee features.

    Use only when required input is missing and cannot be obtained from tools.
    Provide a clear question and optional missing_fields names.
    Limitation: returns a prompt for user input and executes no action.
    """
    fields = missing_fields or []
    return {
        "success": True,
        "data": {"question": question, "missing_fields": fields},
        "error": None,
    }


tools = [ml_prediction, vector_search, graph_search, ask_user]
tools_by_name = {t.name: t for t in tools}
