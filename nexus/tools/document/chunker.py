"""Document chunker: splits text into overlapping chunks for analysis."""
from __future__ import annotations

import uuid
from typing import Any

from nexus.core.context import count_tokens
from nexus.core.logging import get_logger

log = get_logger(__name__)


async def chunk_document(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 100,
    source_url: str = "",
) -> dict[str, Any]:
    """
    Split text into overlapping token-sized chunks.
    Output is consumed by document.summarise, document.extract_claims, etc.
    This is a key composable step in the web.fetch → document.chunk pipeline.
    """
    if not text.strip():
        return {"chunks": [], "total_chunks": 0}

    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)

    # Approximate: 1 token ≈ 0.75 words
    word_chunk = int(chunk_size * 0.75)
    word_step = int(step * 0.75)

    i = 0
    while i < len(words):
        chunk_words = words[i : i + word_chunk]
        chunk_text = " ".join(chunk_words)
        token_count = count_tokens(chunk_text)
        chunk_id = f"chunk-{str(uuid.uuid4())[:8]}"
        chunks.append({
            "chunk_id": chunk_id,
            "text": chunk_text,
            "token_count": token_count,
            "source_url": source_url,
            "word_start": i,
            "word_end": i + len(chunk_words),
        })
        i += word_step
        if i >= len(words):
            break

    log.debug("document.chunk", total_chunks=len(chunks), source_url=source_url[:60])
    return {"chunks": chunks, "total_chunks": len(chunks)}
