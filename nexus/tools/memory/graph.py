"""Build a simple entity-relation graph from session memories."""
from __future__ import annotations
from typing import Any


async def build_knowledge_graph() -> dict[str, Any]:
    from nexus.tools.memory.store import get_store
    store = get_store()
    mems = store.list_all()

    nodes = [{"id": m.memory_id, "label": m.content[:60], "type": m.memory_type} for m in mems]
    edges = []

    # Simple co-occurrence edges: memories sharing tags
    tag_index: dict[str, list[str]] = {}
    for m in mems:
        for tag in m.tags:
            tag_index.setdefault(tag, []).append(m.memory_id)

    seen_edges: set[tuple] = set()
    for tag, ids in tag_index.items():
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                edge = tuple(sorted([ids[i], ids[j]]))
                if edge not in seen_edges:
                    edges.append({"source": ids[i], "target": ids[j], "relation": tag})
                    seen_edges.add(edge)

    return {"nodes": nodes[:100], "edges": edges[:200]}
