# RAG: quick guide

## How to explain it

1. **Load** Markdown, text, and PDF files.
2. **Split** them into 800-character chunks with 120 characters repeated between chunks.
3. **Embed** each chunk with Chroma's default `all-MiniLM-L6-v2` model.
4. **Store** each vector with its source file, section, and page when available.
5. **Search** by embedding the question and returning the closest chunks with their sources.

The assistant should answer from those passages and say when the documents do not
contain the answer. The Basecamp handbook is sample data, not our employer's policy.
The current checked-in ingestion code adds source metadata but does not attach the
`policy_id` values from the policy registry. The ignored local collection may contain
some pre-existing IDs; a newly built index cannot currently guarantee the ChromaDB to
Neo4j policy lookup described in the architecture guide.

## Run it

Install the project requirements, then build or refresh the local index:

```powershell
pip install -r requirements.txt
python -m src.vector_db.ingestion --input-dir data/hr_documents
```

Ask a question from Python:

```python
from src.vector_db.retriever import search_hr_policies

result = search_hr_policies("What benefits are available?", k=3)
print(result)
```

Run the RAG tests with:

```powershell
python -m pytest tests/rag/test_rag.py -q
```

## HTTP endpoint

Start the API with `uvicorn src.app.api:app --reload`. Then open
`http://127.0.0.1:8000/docs`, or send a question from PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/search -ContentType 'application/json' -Body '{"query":"What benefits are available?","k":3}'
```

`GET /health` checks that the API is running. `POST /search` accepts `query`,
optional `k`, and optional Chroma `filters`; it returns passages with source metadata.

Use `filters={"is_sample": True}` to search sample data only. Chroma and its model
are saved under `chroma_db/`. The model downloads the first time it is used.
