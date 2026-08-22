import pytest

from warren.graph import KnowledgeGraph
from warren.rank import rank_relations, score_relation


@pytest.fixture
def sample_graph():
    graph = KnowledgeGraph()
    graph.add_entity("a", name="Alpha")
    graph.add_entity("b", name="Beta")
    graph.add_relation("a", "b", "DEPENDS_ON", note="alpha needs beta for retries")
    return graph


def test_score_relation_counts_matching_terms(sample_graph):
    relation = sample_graph.relations_from("a")[0]
    score = score_relation(relation, sample_graph, "why does alpha need beta")
    # query terms: why, does, alpha, need, beta (5) -- "alpha" and "beta" match
    # ("need" doesn't match "needs" in the relation's note -- exact token overlap only)
    assert score == pytest.approx(2 / 5)


def test_score_relation_no_overlap_is_zero(sample_graph):
    relation = sample_graph.relations_from("a")[0]
    assert score_relation(relation, sample_graph, "completely unrelated words") == 0.0


def test_score_relation_empty_query_is_zero(sample_graph):
    relation = sample_graph.relations_from("a")[0]
    assert score_relation(relation, sample_graph, "") == 0.0


def test_rank_relations_orders_by_score():
    graph = KnowledgeGraph()
    graph.add_entity("a", name="Alpha")
    graph.add_entity("b", name="Beta")
    graph.add_entity("c", name="Gamma")
    graph.add_relation("a", "b", "DEPENDS_ON", note="alpha and beta")
    graph.add_relation("a", "c", "DEPENDS_ON", note="unrelated entirely")

    relations = graph.relations_from("a")
    ranked = rank_relations(relations, graph, "tell me about alpha and beta")

    assert ranked[0]["target"] == "b"
    assert ranked[1]["target"] == "c"
