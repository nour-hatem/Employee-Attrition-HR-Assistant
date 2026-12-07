"""Small tests for the RAG pipeline."""
import json

from src.vector_db import ingestion, retriever
from src.vector_db.chunking import chunk_text


def test_chunks_overlap():
    assert chunk_text("abcdef", chunk_size=4, overlap=1) == ["abcd", "def"]


def test_markdown_keeps_heading_with_section(tmp_path):
    path = tmp_path / "policy.md"
    path.write_text("# Benefits\nSome overview.\n## Training\nEmployees can request training.", encoding="utf-8")

    parts = ingestion.read_file(path)

    assert parts[0][2] == "Benefits"
    assert parts[1][2] == "Training"
    assert "Employees can request training." in parts[1][0]


def test_empty_search_query_returns_error():
    result = retriever.search_hr_policies("   ")

    assert result["success"] is False
    assert result["error"]["code"] == "empty_query"


def test_ingest_and_search_returns_source(tmp_path, monkeypatch):
    # Use a temporary database so this test never changes the project's real index.
    documents = tmp_path / "documents"
    sample_folder = documents / "sample" / "demo"
    sample_folder.mkdir(parents=True)
    (sample_folder / "benefits.md").write_text(
        "# Benefits\nEmployees can request an annual career development training allowance.",
        encoding="utf-8",
    )
    (documents / "sources.json").write_text(
        json.dumps({
            "sample/demo": {
                "corpus": "Demo HR policy",
                "is_sample": True,
                "source_url_prefix": "https://example.com/handbook/blob/main",
            }
        }),
        encoding="utf-8",
    )

    database = tmp_path / "chroma"
    monkeypatch.setattr(ingestion, "CHROMA_COLLECTION_NAME", "rag_test")
    monkeypatch.setattr(retriever, "CHROMA_COLLECTION_NAME", "rag_test")
    monkeypatch.setattr(retriever, "CHROMA_PERSIST_DIRECTORY", str(database))

    indexed = ingestion.ingest_documents(documents, database)
    results = retriever.search_hr_policies("career development training", filters={"is_sample": True})

    assert indexed["success"] is True
    assert indexed["indexed_chunks"] > 0
    assert results["success"] is True
    passage = results["data"]["documents"][0]
    assert passage["source"] == "sample/demo/benefits.md"
    assert passage["policy_id"] is None
    assert "policy_id" not in passage["metadata"]
    assert passage["metadata"]["is_sample"] is True
    assert passage["metadata"]["source_url"].startswith("https://example.com/handbook/blob/main/")


def test_load_policy_section_index_has_all_36_entries():
    index = ingestion.load_policy_section_index()
    assert len(index) == 36
    assert index[("sample/basecamp-handbook/benefits-and-perks.md", "paid time off")]["policy_id"] == "RAG-37S-010"


def test_ingest_attaches_policy_id_from_registry(tmp_path, monkeypatch):
    documents = tmp_path / "documents"
    handbook_dir = documents / "sample" / "basecamp-handbook"
    handbook_dir.mkdir(parents=True)
    (handbook_dir / "benefits-and-perks.md").write_text(
        "## Paid Time Off\nEmployees get 20 vacation days.\n\n"
        "### Sabbatical\nEvery three years employees may take a 6-week sabbatical.\n\n"
        "## Unregistered Section\nCustom note not in the registry.\n",
        encoding="utf-8",
    )

    database = tmp_path / "chroma"
    monkeypatch.setattr(ingestion, "CHROMA_COLLECTION_NAME", "rag_policy_test")
    monkeypatch.setattr(retriever, "CHROMA_COLLECTION_NAME", "rag_policy_test")
    monkeypatch.setattr(retriever, "CHROMA_PERSIST_DIRECTORY", str(database))

    indexed = ingestion.ingest_documents(documents, database)
    assert indexed["success"] is True

    pto = retriever.search_hr_policies("vacation days", k=1)
    assert pto["success"] is True
    assert pto["data"]["documents"][0]["policy_id"] == "RAG-37S-010"
    assert pto["data"]["documents"][0]["metadata"]["policy_id"] == "RAG-37S-010"

    sabbatical = retriever.search_hr_policies("6-week sabbatical", k=1)
    assert sabbatical["success"] is True
    assert sabbatical["data"]["documents"][0]["policy_id"] == "RAG-37S-011"

    unregistered = retriever.search_hr_policies("Custom note not in the registry", k=1)
    assert unregistered["success"] is True
    assert unregistered["data"]["documents"][0]["policy_id"] is None
    assert "policy_id" not in unregistered["data"]["documents"][0]["metadata"]
