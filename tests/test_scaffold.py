from src.agent.routing import MAX_ITERATIONS, should_continue
from src.vector_db.chunking import chunk_text
from src.ml.predict import predict_attrition


def test_iteration_limit_routes_to_finalize():
    assert MAX_ITERATIONS == 5
    assert should_continue(5, True) == "finalize"
    assert should_continue(2, True) == "tools"


def test_empty_prediction_input_is_safe():
    result = predict_attrition({})
    assert result["success"] is False
    assert result["error"]["code"] == "missing_features"


def test_chunking_returns_overlap_safe_chunks():
    assert chunk_text("abcdef", chunk_size=4, overlap=1) == ["abcd", "def"]
