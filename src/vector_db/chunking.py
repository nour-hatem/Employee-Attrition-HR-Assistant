"""Split text into simple, overlapping character chunks."""


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Use a positive chunk size and overlap smaller than the chunk size")
    step = chunk_size - overlap
    return [text[i:i + chunk_size].strip() for i in range(0, len(text), step) if text[i:i + chunk_size].strip()]
