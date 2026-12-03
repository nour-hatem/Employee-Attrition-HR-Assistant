"""Environment-backed configuration."""
import os
from dotenv import load_dotenv

load_dotenv()

MAX_AGENT_ITERATIONS = int(os.getenv("MAX_AGENT_ITERATIONS", "5"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "hr_documents")
CHROMA_MODEL_CACHE_DIRECTORY = os.getenv(
    "CHROMA_MODEL_CACHE_DIRECTORY", "./chroma_db/model_cache"
)
