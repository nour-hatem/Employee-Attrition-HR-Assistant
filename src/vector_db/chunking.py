"""Text chunking helpers for HR documents."""


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Return deterministic overlapping chunks."""
    if not text:
        return []
    return [text[i:i + chunk_size] for i in range(0, len(text), max(1, chunk_size - overlap))]
