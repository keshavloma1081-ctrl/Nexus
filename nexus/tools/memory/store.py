"""
In-process session memory store.

For the hackathon, memory is kept in-process (dict-based) with
cosine similarity search using numpy for semantic retrieval.
A production upgrade would swap this backend for a vector DB
(Pinecone, Qdrant, pgvector) without changing the tool interface.

Each session gets its own MemoryStore instance injected via context.
The global accessor _get_store() returns the active store, which is
set at session start by the orchestrator.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from nexus.core.logging import get_logger

log = get_logger(__name__)

# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class Memory:
    memory_id: str
    content: str
    memory_type: str          # finding | fact | hypothesis | source | contradiction | todo
    tags: list[str]
    source_url: str
    confidence: float
    stored_at: float          # unix timestamp
    embedding: list[float] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("embedding", None)
        return d


# ── Simple TF-IDF-like embedding (no external model needed) ──────────────────

def _bag_of_words(text: str, vocab: dict[str, int]) -> list[float]:
    """Produce a sparse BoW vector over a shared vocabulary."""
    tokens = text.lower().split()
    vec = [0.0] * len(vocab)
    for tok in tokens:
        if tok in vocab:
            vec[vocab[tok]] += 1.0
    norm = sum(x * x for x in vec) ** 0.5
    if norm > 0:
        vec = [x / norm for x in vec]
    return vec


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    return dot  # vectors are pre-normalised


# ── Store ─────────────────────────────────────────────────────────────────────

class MemoryStore:
    def __init__(self) -> None:
        self._memories: dict[str, Memory] = {}
        self._vocab: dict[str, int] = {}
        self._next_vocab_id = 0

    def _update_vocab(self, text: str) -> None:
        for tok in text.lower().split():
            if tok not in self._vocab:
                self._vocab[tok] = self._next_vocab_id
                self._next_vocab_id += 1

    def _embed(self, text: str) -> list[float]:
        self._update_vocab(text)
        # Re-embed all memories when vocab grows (small store, acceptable cost)
        return _bag_of_words(text, self._vocab)

    def _re_embed_all(self) -> None:
        for m in self._memories.values():
            m.embedding = _bag_of_words(m.content, self._vocab)

    def store(
        self,
        content: str,
        memory_type: str = "finding",
        tags: list[str] | None = None,
        source_url: str = "",
        confidence: float = 1.0,
    ) -> Memory:
        memory_id = str(uuid.uuid4())[:12]
        self._update_vocab(content)
        self._re_embed_all()
        embedding = _bag_of_words(content, self._vocab)
        mem = Memory(
            memory_id=memory_id,
            content=content,
            memory_type=memory_type,
            tags=tags or [],
            source_url=source_url,
            confidence=confidence,
            stored_at=time.time(),
            embedding=embedding,
        )
        self._memories[memory_id] = mem
        log.debug("memory.stored", memory_id=memory_id, type=memory_type, confidence=confidence)
        return mem

    def retrieve(
        self,
        query: str,
        memory_types: list[str] | None = None,
        tags: list[str] | None = None,
        max_results: int = 10,
        min_confidence: float = 0.0,
    ) -> list[Memory]:
        self._update_vocab(query)
        q_vec = _bag_of_words(query, self._vocab)

        scored = []
        for mem in self._memories.values():
            if memory_types and mem.memory_type not in memory_types:
                continue
            if tags and not any(t in mem.tags for t in tags):
                continue
            if mem.confidence < min_confidence:
                continue
            score = _cosine(q_vec, mem.embedding)
            scored.append((score, mem))

        scored.sort(key=lambda x: -x[0])
        return [m for _, m in scored[:max_results]]

    def update(
        self,
        memory_id: str,
        content: str | None = None,
        confidence: float | None = None,
        tags: list[str] | None = None,
    ) -> bool:
        if memory_id not in self._memories:
            return False
        mem = self._memories[memory_id]
        if content is not None:
            mem.content = content
            self._update_vocab(content)
            self._re_embed_all()
        if confidence is not None:
            mem.confidence = confidence
        if tags is not None:
            mem.tags = tags
        return True

    def delete(self, memory_id: str) -> bool:
        if memory_id in self._memories:
            del self._memories[memory_id]
            return True
        return False

    def list_all(
        self,
        memory_type: str | None = None,
        tags: list[str] | None = None,
        sort_by: str = "recency",
    ) -> list[Memory]:
        mems = list(self._memories.values())
        if memory_type:
            mems = [m for m in mems if m.memory_type == memory_type]
        if tags:
            mems = [m for m in mems if any(t in m.tags for t in tags)]
        if sort_by == "confidence":
            mems.sort(key=lambda m: -m.confidence)
        else:
            mems.sort(key=lambda m: -m.stored_at)
        return mems

    def search_by_source(self, source_url: str) -> list[Memory]:
        return [m for m in self._memories.values() if m.source_url == source_url]

    def get_contradictions(self) -> list[dict[str, Any]]:
        return [
            m.to_dict()
            for m in self._memories.values()
            if m.memory_type == "contradiction"
        ]

    def export(self) -> list[dict[str, Any]]:
        return [m.to_dict() for m in self._memories.values()]

    def __len__(self) -> int:
        return len(self._memories)


# ── Global session store ──────────────────────────────────────────────────────

_ACTIVE_STORE: MemoryStore = MemoryStore()


def get_store() -> MemoryStore:
    return _ACTIVE_STORE


def reset_store() -> MemoryStore:
    global _ACTIVE_STORE
    _ACTIVE_STORE = MemoryStore()
    return _ACTIVE_STORE


# ── Tool handlers ─────────────────────────────────────────────────────────────

async def memory_store(
    content: str,
    memory_type: str = "finding",
    tags: list[str] | None = None,
    source_url: str = "",
    confidence: float = 1.0,
) -> dict[str, Any]:
    store = get_store()
    mem = store.store(content, memory_type, tags, source_url, confidence)
    return {"memory_id": mem.memory_id, "stored_at": str(mem.stored_at)}


async def memory_retrieve(
    query: str,
    memory_types: list[str] | None = None,
    tags: list[str] | None = None,
    max_results: int = 10,
    min_confidence: float = 0.0,
) -> dict[str, Any]:
    store = get_store()
    mems = store.retrieve(query, memory_types, tags, max_results, min_confidence)
    return {"memories": [m.to_dict() for m in mems]}


async def memory_update(
    memory_id: str,
    content: str | None = None,
    confidence: float | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    store = get_store()
    success = store.update(memory_id, content, confidence, tags)
    return {"success": success, "memory_id": memory_id}


async def memory_delete(memory_id: str) -> dict[str, Any]:
    store = get_store()
    return {"deleted": store.delete(memory_id)}


async def memory_list_all(
    memory_type: str | None = None,
    tags: list[str] | None = None,
    sort_by: str = "recency",
) -> dict[str, Any]:
    store = get_store()
    mems = store.list_all(memory_type, tags, sort_by)
    return {"memories": [m.to_dict() for m in mems], "total": len(mems)}


async def create_hypothesis(
    hypothesis: str,
    supporting_evidence: list[str] | None = None,
    contradicting_evidence: list[str] | None = None,
) -> dict[str, Any]:
    store = get_store()
    content = f"HYPOTHESIS: {hypothesis}"
    if supporting_evidence:
        content += f"\nSupporting: {'; '.join(supporting_evidence)}"
    if contradicting_evidence:
        content += f"\nContradicting: {'; '.join(contradicting_evidence)}"
    mem = store.store(content, "hypothesis", ["hypothesis"])
    return {"hypothesis_id": mem.memory_id}


async def get_contradictions() -> dict[str, Any]:
    store = get_store()
    return {"contradictions": store.get_contradictions()}


async def export_session_memories(include_metadata: bool = True) -> dict[str, Any]:
    import pathlib
    store = get_store()
    data = store.export()
    artifact_id = str(uuid.uuid4())[:8]
    path = str(pathlib.Path(get_store.__module__.split(".")[0]) / f"memories_{artifact_id}.json")
    pathlib.Path(path).parent.mkdir(exist_ok=True)
    pathlib.Path(path).write_text(json.dumps(data, indent=2))
    return {"artifact_id": artifact_id, "path": path}


async def search_by_source(source_url: str) -> dict[str, Any]:
    store = get_store()
    mems = store.search_by_source(source_url)
    return {"memories": [m.to_dict() for m in mems]}
