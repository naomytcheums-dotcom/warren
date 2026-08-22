"""
Multi-hop retrieval over a KnowledgeGraph -- find entities mentioned in
a query, walk outward a bounded number of hops, and render the
resulting subgraph as text a downstream LLM prompt can use as context.
Entity matching is deliberately simple (case-insensitive, word-boundary
match against each entity's id/name) rather than embedding-based: it's
meant to be exact and debuggable for structured entity names, not a
replacement for semantic search over free text.
"""

import re


def find_entities(graph, query):
    """Entities whose id or `name` attribute appears in `query` as a
    whole word or phrase (case-insensitive), longest match first -- so
    a full name matches before a shorter substring of it would. Word
    boundaries matter: an id like "ai" shouldn't match inside "said"."""
    query_lower = query.lower()
    matches = []
    for entity in graph.entities():
        candidates = [entity["id"], entity.get("name", "")]
        for candidate in candidates:
            if not candidate:
                continue
            pattern = r"\b" + re.escape(candidate.lower()) + r"\b"
            if re.search(pattern, query_lower):
                matches.append(entity["id"])
                break
    return sorted(set(matches), key=len, reverse=True)


def traverse(graph, seed_ids, max_hops=1):
    """Breadth-first walk outward from `seed_ids` up to `max_hops`
    relation hops in either direction. Returns `{"entities", "relations"}`
    -- every visited entity id (including the seeds) and every relation
    with both endpoints inside that set."""
    if max_hops < 0:
        raise ValueError("max_hops must be >= 0")

    visited = set(seed_ids)
    frontier = set(seed_ids)
    for _ in range(max_hops):
        next_frontier = set()
        for entity_id in frontier:
            next_frontier.update(graph.neighbors(entity_id, direction="both"))
        next_frontier -= visited
        if not next_frontier:
            break
        visited.update(next_frontier)
        frontier = next_frontier

    relations = []
    seen_keys = set()
    for entity_id in visited:
        for relation in graph.relations_from(entity_id):
            if relation["target"] in visited:
                key = (relation["source"], relation["target"], relation["type"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    relations.append(relation)

    return {"entities": sorted(visited), "relations": relations}


def subgraph_to_context(graph, subgraph):
    """Render a `traverse()` result as short "A -[TYPE]-> B" lines --
    the plain-text form a downstream LLM prompt would actually receive
    as retrieved context."""
    lines = []
    for relation in subgraph["relations"]:
        source_name = graph.entity(relation["source"]).get("name", relation["source"])
        target_name = graph.entity(relation["target"]).get("name", relation["target"])
        lines.append(f"{source_name} -[{relation['type']}]-> {target_name}")
    return "\n".join(lines)


def explain_path(graph, source, target):
    """The shortest chain of relations connecting two entities, or
    `None` if they're in different components -- the "why are these
    related" answer a flat vector search can't give."""
    path = graph.shortest_path(source, target)
    if path is None:
        return None

    steps = []
    for a, b in zip(path, path[1:]):
        forward = [r for r in graph.relations_from(a) if r["target"] == b]
        if forward:
            steps.append(forward[0])
            continue
        steps.append(next(r for r in graph.relations_from(b) if r["target"] == a))

    return {"path": path, "steps": steps}
