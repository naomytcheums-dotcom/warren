import json

import pytest

from warren.graph import EntityNotFoundError, KnowledgeGraph


def test_add_entity_and_read_it_back():
    graph = KnowledgeGraph()
    graph.add_entity("a", type="project", name="Alpha")
    assert graph.entity("a") == {"id": "a", "type": "project", "name": "Alpha"}


def test_entity_raises_for_unknown_id():
    graph = KnowledgeGraph()
    with pytest.raises(EntityNotFoundError):
        graph.entity("missing")


def test_add_relation_raises_for_unknown_source():
    graph = KnowledgeGraph()
    graph.add_entity("b")
    with pytest.raises(EntityNotFoundError):
        graph.add_relation("missing", "b", "DEPENDS_ON")


def test_add_relation_raises_for_unknown_target():
    graph = KnowledgeGraph()
    graph.add_entity("a")
    with pytest.raises(EntityNotFoundError):
        graph.add_relation("a", "missing", "DEPENDS_ON")


def test_relations_from_and_to():
    graph = KnowledgeGraph()
    graph.add_entity("a")
    graph.add_entity("b")
    graph.add_relation("a", "b", "DEPENDS_ON", note="a needs b")

    assert graph.relations_from("a") == [
        {"source": "a", "target": "b", "type": "DEPENDS_ON", "note": "a needs b"}
    ]
    assert graph.relations_to("b") == [
        {"source": "a", "target": "b", "type": "DEPENDS_ON", "note": "a needs b"}
    ]
    assert graph.relations_from("b") == []


def test_neighbors_respects_direction():
    graph = KnowledgeGraph()
    graph.add_entity("a")
    graph.add_entity("b")
    graph.add_entity("c")
    graph.add_relation("a", "b", "DEPENDS_ON")
    graph.add_relation("c", "a", "BUILT_ON")

    assert graph.neighbors("a", direction="out") == ["b"]
    assert graph.neighbors("a", direction="in") == ["c"]
    assert graph.neighbors("a", direction="both") == ["b", "c"]


def test_shortest_path_found_across_hops():
    graph = KnowledgeGraph()
    for entity_id in ("a", "b", "c"):
        graph.add_entity(entity_id)
    graph.add_relation("a", "b", "DEPENDS_ON")
    graph.add_relation("b", "c", "DEPENDS_ON")

    assert graph.shortest_path("a", "c") == ["a", "b", "c"]


def test_shortest_path_none_when_disconnected():
    graph = KnowledgeGraph()
    graph.add_entity("a")
    graph.add_entity("b")
    assert graph.shortest_path("a", "b") is None


def test_to_dict_from_dict_round_trip():
    graph = KnowledgeGraph()
    graph.add_entity("a", type="project", name="Alpha")
    graph.add_entity("b", type="project", name="Beta")
    graph.add_relation("a", "b", "DEPENDS_ON", note="a needs b")

    restored = KnowledgeGraph.from_dict(graph.to_dict())

    assert restored.entity("a") == graph.entity("a")
    assert restored.relations_from("a") == graph.relations_from("a")


def test_load_save_round_trip(tmp_path):
    graph = KnowledgeGraph()
    graph.add_entity("a", type="project", name="Alpha")
    path = tmp_path / "graph.json"

    graph.save(path)
    loaded = KnowledgeGraph.load(path)

    assert loaded.entity("a") == graph.entity("a")
    assert json.loads(path.read_text(encoding="utf-8"))["entities"][0]["id"] == "a"


def test_len_counts_entities():
    graph = KnowledgeGraph()
    graph.add_entity("a")
    graph.add_entity("b")
    assert len(graph) == 2
