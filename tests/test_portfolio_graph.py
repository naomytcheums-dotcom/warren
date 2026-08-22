"""
Validates data/portfolio_graph.json -- the real (not synthetic) demo
dataset -- loads cleanly and every relation's endpoints actually exist
as entities. This is data validation, not a test of warren's own code:
a broken demo graph should fail here, at load time, not surface as a
confusing KeyError three calls deep in demo.py.
"""

from pathlib import Path

from warren.graph import KnowledgeGraph

GRAPH_PATH = Path(__file__).parent.parent / "data" / "portfolio_graph.json"

VALID_RELATION_TYPES = {
    "EXTRACTED_FROM",
    "DEPENDS_ON",
    "GENERALIZED_FROM",
    "ATTACKS",
    "BUILT_ON",
    "INTEGRATES_WITH",
    "SIBLING_OF",
}


def test_portfolio_graph_loads():
    graph = KnowledgeGraph.load(GRAPH_PATH)
    assert len(graph) > 0


def test_every_relation_endpoint_is_a_known_entity():
    graph = KnowledgeGraph.load(GRAPH_PATH)
    entity_ids = {e["id"] for e in graph.entities()}
    for entity in graph.entities():
        for relation in graph.relations_from(entity["id"]):
            assert relation["source"] in entity_ids
            assert relation["target"] in entity_ids


def test_every_relation_has_a_known_type_and_a_note():
    graph = KnowledgeGraph.load(GRAPH_PATH)
    for entity in graph.entities():
        for relation in graph.relations_from(entity["id"]):
            assert relation["type"] in VALID_RELATION_TYPES
            assert relation.get("note"), f"relation {relation} is missing its verifying note"


def test_no_duplicate_entity_ids():
    graph = KnowledgeGraph.load(GRAPH_PATH)
    ids = [e["id"] for e in graph.entities()]
    assert len(ids) == len(set(ids))


def test_rag_fastapi_assistant_has_downstream_dependents():
    # a specific, checkable fact: at least agentfixture and ragfixture
    # both trace back to rag-fastapi-assistant in some direction.
    graph = KnowledgeGraph.load(GRAPH_PATH)
    connected = {r["source"] for r in graph.relations_to("rag-fastapi-assistant")}
    connected |= {r["target"] for r in graph.relations_from("rag-fastapi-assistant")}
    assert "agentfixture" in connected
    assert "ragfixture" in connected
