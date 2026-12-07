"""Load HR files, split them into chunks, and save them in ChromaDB."""
import argparse
import json
import re
from pathlib import Path

import chromadb
import pymupdf

from src.utils.config import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIRECTORY
from src.vector_db.chunking import chunk_text
from src.vector_db.embeddings import get_embedding_model

SUPPORTED = {".md", ".markdown", ".txt", ".pdf"}
DEFAULT_POLICY_REGISTRY_PATH = (
    Path(__file__).resolve().parents[2] / "docs" / "rag-policy-sections.json"
)


def _normalize_heading(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def load_policy_section_index(
    registry_path: str | Path | None = DEFAULT_POLICY_REGISTRY_PATH,
) -> dict[tuple[str, str], dict[str, str]]:
    """Map (source_file, normalized_heading) to policy metadata from the registry."""
    if registry_path is None:
        return {}
    path = Path(registry_path)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    index: dict[tuple[str, str], dict[str, str]] = {}
    for row in data.get("sections", []):
        source_file = str(row.get("source_file", "")).strip().lower()
        heading = _normalize_heading(str(row.get("section_heading", "")))
        policy_id = str(row.get("policy_id", "")).strip()
        if not source_file or not heading or not policy_id:
            continue
        index[(source_file, heading)] = {
            "policy_id": policy_id,
            "policy_title": str(row.get("title", "")).strip(),
            "policy_topics": ",".join(str(t) for t in row.get("topics", [])),
        }
    return index


def read_file(path: Path) -> list[tuple[str, int | None, str | None]]:
    """Return text, page number, and heading for each part of a document."""
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as pdf:
            return [(page.get_text(), i, None) for i, page in enumerate(pdf, 1) if page.get_text().strip()]

    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() not in {".md", ".markdown"}:
        return [(text, None, None)]

    # Keep each Markdown heading with the text that follows it.
    sections, heading, lines = [], "", []
    for line in text.splitlines():
        if re.match(r"^#{1,6}\s", line):
            if "\n".join(lines).strip():
                sections.append(("\n".join(lines).strip(), None, heading or None))
            heading, lines = line.lstrip("# ").strip(), []
        else:
            lines.append(line)
    if "\n".join(lines).strip():
        sections.append(("\n".join(lines).strip(), None, heading or None))
    return sections or [(text, None, None)]


def ingest_documents(
    input_dir: str | Path,
    persist_directory: str | Path = CHROMA_PERSIST_DIRECTORY,
    chunk_size: int = 800,
    overlap: int = 120,
    policy_registry_path: str | Path | None = DEFAULT_POLICY_REGISTRY_PATH,
) -> dict:
    """Index supported files and attach source details to every chunk."""
    folder = Path(input_dir)
    if not folder.is_dir():
        return {"success": False, "error": {"code": "input_directory_not_found", "message": str(folder)}}

    manifest_path = folder / "sources.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    policy_index = load_policy_section_index(policy_registry_path)
    client = chromadb.PersistentClient(path=str(persist_directory))
    collection = client.get_or_create_collection(
        CHROMA_COLLECTION_NAME, embedding_function=get_embedding_model(), metadata={"hnsw:space": "cosine"}
    )

    count = 0
    errors = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        source = path.relative_to(folder).as_posix()
        title = path.stem.replace("-", " ").replace("_", " ")
        parts = path.relative_to(folder).parts
        sample = any(part.lower() in {"sample", "samples", "demo"} for part in parts)
        base_metadata = {
            "source": source,
            "doc_type": path.suffix.lower().lstrip("."),
            "category": path.parent.name if path.parent != folder else "general",
            "document_title": title,
            "is_sample": sample,
        }

        # Optional source metadata adds a pinned URL to passages from a corpus.
        for prefix, details in manifest.items():
            if source.startswith(prefix.rstrip("/") + "/"):
                base_metadata.update({k: v for k, v in details.items() if k != "source_url_prefix"})
                url_prefix = details.get("source_url_prefix")
                if url_prefix:
                    base_metadata["source_url"] = f"{url_prefix.rstrip('/')}/{source[len(prefix):].lstrip('/')}"
                break

        try:
            ids, documents, metadatas = [], [], []
            for text, page, heading in read_file(path):
                policy_entry = (
                    policy_index.get((source.lower(), _normalize_heading(heading)))
                    if heading
                    else None
                )
                for chunk in chunk_text(text, chunk_size, overlap):
                    number = len(ids)
                    context_lines = [f"Document: {title}"]
                    if heading:
                        context_lines.append(f"Section: {heading}")
                    if policy_entry:
                        context_lines.append(f"Policy ID: {policy_entry['policy_id']}")
                    context = "\n".join(context_lines)
                    metadata = {**base_metadata, "chunk_index": number}
                    if page is not None:
                        metadata["page_number"] = page
                    if heading:
                        metadata["section"] = heading
                    if policy_entry:
                        metadata.update(policy_entry)
                    ids.append(f"{source}:{page or 0}:{number}")
                    documents.append(f"{context}\n\n{chunk}")
                    metadatas.append(metadata)

            collection.delete(where={"source": source})
            if documents:
                collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
                count += len(documents)
        except Exception as error:
            errors.append({"source": source, "message": str(error)})

    return {"success": not errors, "indexed_chunks": count, "collection": CHROMA_COLLECTION_NAME, "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description="Index HR documents in ChromaDB.")
    parser.add_argument("--input-dir", default="data/hr_documents")
    parser.add_argument("--persist-directory", default=CHROMA_PERSIST_DIRECTORY)
    parser.add_argument("--policy-registry", default=str(DEFAULT_POLICY_REGISTRY_PATH))
    args = parser.parse_args()
    result = ingest_documents(
        args.input_dir,
        args.persist_directory,
        policy_registry_path=args.policy_registry,
    )
    print(result)
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
