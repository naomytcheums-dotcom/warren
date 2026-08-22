"""
Score how relevant a traversed relation is to a query -- plain term
overlap between the query and the relation's endpoints/type/note, no
embedding model needed. Useful for trimming a wide traversal down to
the handful of facts actually worth putting in an LLM's context window.
"""

import re

_WORD = re.compile(r"[a-z0-9]+")


def _terms(text):
    return set(_WORD.findall(text.lower()))


def score_relation(relation, graph, query):
    query_terms = _terms(query)
    if not query_terms:
        return 0.0

    source_name = graph.entity(relation["source"]).get("name", relation["source"])
    target_name = graph.entity(relation["target"]).get("name", relation["target"])
    text = " ".join([source_name, target_name, relation["type"], relation.get("note", "")])
    relation_terms = _terms(text)

    if not relation_terms:
        return 0.0
    return len(query_terms & relation_terms) / len(query_terms)


def rank_relations(relations, graph, query):
    """`relations` sorted by `score_relation`, highest first, ties
    broken by original order (Python's sort is stable)."""
    scored = [(score_relation(r, graph, query), r) for r in relations]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [r for _, r in scored]
