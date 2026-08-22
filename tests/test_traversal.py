import pytest

from warren.graph import KnowledgeGraph
from warren.traversal import explain_path, find_entities, subgraph_to_context, traverse


@pytest.fixture
def sample_graph():
    graph = KnowledgeGraph()
    graph.add_entity("proj-alpha", type="project", name="Alpha")
    graph.add_entity("proj-beta", type="project", name="Beta")
    graph.add_entity("proj-gamma", type="project", name="Gamma")
    graph.add_entity("proj-delta", type="project", name="Delta")
    graph.add_relation("proj-alpha", "proj-beta", "DEPENDS_ON", note="alpha needs beta")
    graph.add_relation("proj-beta", "proj-gamma", "BUILT_ON", note="beta built on gamma")
    return graph


def test_find_entities_matches_by_name(sample_graph):
    assert find_entities(sample_graph, "how does Alpha relate to Beta?") == [
        "proj-alpha",
        "proj-beta",
    ]


def test_find_entities_no_match_returns_empty():
    graph = KnowledgeGraph()
    graph.add_entity("proj-alpha", name="Alpha")
    assert find_entities(graph, "what is the weather today?") == []


def test_find_entities_does_not_false_positive_on_short_substrings():
    graph = KnowledgeGraph()
    graph.add_entity("ai", name="AI")
    assert find_entities(graph, "she said it plainly") == []


def test_traverse_one_hop_from_seed(sample_graph):
    result = traverse(sample_graph, ["proj-alpha"], max_hops=1)
    assert result["entities"] == ["proj-alpha", "proj-beta"]
    assert len(result["relations"]) == 1
    assert result["relations"][0]["type"] == "DEPENDS_ON"


def test_traverse_two_hops_reaches_further_entity(sample_graph):
    result = traverse(sample_graph, ["proj-alpha"], max_hops=2)
    assert result["entities"] == ["proj-alpha", "proj-beta", "proj-gamma"]
    assert {r["type"] for r in result["relations"]} == {"DEPENDS_ON", "BUILT_ON"}


def test_traverse_zero_hops_returns_only_seeds(sample_graph):
    result = traverse(sample_graph, ["proj-alpha"], max_hops=0)
    assert result["entities"] == ["proj-alpha"]
    assert result["relations"] == []


def test_traverse_rejects_negative_hops(sample_graph):
    with pytest.raises(ValueError, match="max_hops"):
        traverse(sample_graph, ["proj-alpha"], max_hops=-1)


def test_subgraph_to_context_renders_readable_lines(sample_graph):
    subgraph = traverse(sample_graph, ["proj-alpha"], max_hops=1)
    context = subgraph_to_context(sample_graph, subgraph)
    assert context == "Alpha -[DEPENDS_ON]-> Beta"


def test_explain_path_finds_connection(sample_graph):
    result = explain_path(sample_graph, "proj-alpha", "proj-gamma")
    assert result["path"] == ["proj-alpha", "proj-beta", "proj-gamma"]
    assert [s["type"] for s in result["steps"]] == ["DEPENDS_ON", "BUILT_ON"]


def test_explain_path_returns_none_when_disconnected(sample_graph):
    assert explain_path(sample_graph, "proj-alpha", "proj-delta") is None
