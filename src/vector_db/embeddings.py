"""Embedding model configuration."""
from pathlib import Path

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction, ONNXMiniLM_L6_V2

from src.utils.config import CHROMA_MODEL_CACHE_DIRECTORY


def get_embedding_model() -> DefaultEmbeddingFunction:
    """Use Chroma's all-MiniLM-L6-v2 model with a workspace-local cache."""
    ONNXMiniLM_L6_V2.DOWNLOAD_PATH = Path(CHROMA_MODEL_CACHE_DIRECTORY)
    return DefaultEmbeddingFunction()
