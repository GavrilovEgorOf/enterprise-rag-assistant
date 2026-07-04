import hashlib
import re

from rag_eval.models import Chunk


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(
    text: str,
    document_id: str,
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    normalized = _normalize_whitespace(text)
    if not normalized:
        return []

    if chunk_overlap >= chunk_size:
        msg = "chunk_overlap must be smaller than chunk_size"
        raise ValueError(msg)

    chunks: list[Chunk] = []
    start = 0
    index = 0
    step = chunk_size - chunk_overlap

    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        piece = normalized[start:end]
        chunk_id = _make_chunk_id(document_id, index, piece)
        chunks.append(
            Chunk(
                id=chunk_id,
                document_id=document_id,
                text=piece,
                chunk_index=index,
                metadata={"char_start": start, "char_end": end},
            )
        )
        if end >= len(normalized):
            break
        start += step
        index += 1

    return chunks


def _make_chunk_id(document_id: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{document_id}:{index}:{text[:64]}".encode()).hexdigest()[:12]
    return f"{document_id}__chunk_{index}__{digest}"
