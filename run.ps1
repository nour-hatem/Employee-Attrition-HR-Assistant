param(
    [ValidateSet("ui", "cli", "api", "ml-api")]
    [string]$Mode = "ui",
    [switch]$Reindex,
    [switch]$Seed
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Python = ".\.venv\Scripts\python.exe"

# 1. Check .env
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Warning ".env created from .env.example — add your GOOGLE_API_KEY and NEO4J_PASSWORD before using Gemini/Neo4j."
}

# 2. Start Neo4j via Docker Compose (if Docker Desktop is running)
$dockerRunning = $false
try {
    docker info *> $null
    if ($LASTEXITCODE -eq 0) { $dockerRunning = $true }
} catch {}

if ($dockerRunning) {
    Write-Host "Starting Neo4j container..." -ForegroundColor Cyan
    docker compose up -d
    if ($Seed) {
        Write-Host "Seeding Neo4j knowledge graph..." -ForegroundColor Cyan
        & $Python -m src.graph_db.seed
    }
} else {
    Write-Warning "Docker Desktop is not running — skipping Neo4j (ML + RAG will still work)."
}

# 3. Index ChromaDB if missing or -Reindex passed
if ($Reindex -or -not (Test-Path "chroma_db\chroma.sqlite3")) {
    Write-Host "Indexing HR documents into ChromaDB..." -ForegroundColor Cyan
    & $Python -m src.vector_db.ingestion
}

# 4. Launch selected interface
switch ($Mode) {
    "ui"     { & $Python -m streamlit run src/app/streamlit_app.py }
    "cli"    { & $Python -m src.app.cli }
    "api"    { & $Python -m uvicorn src.app.api:app --reload }
    "ml-api" { & $Python -m uvicorn app:app --app-dir src/ml/attrition-api --port 8001 --reload }
}
