import pytest

from warren.extraction import ExtractionError, LLMExtractor, Triple, triples_to_graph
from warren.graph import KnowledgeGraph


class _FakeTextBlock:
    def __init__(self, text):
        self.text = text


class _FakeResponse:
    def __init__(self, text):
        self.content = [_FakeTextBlock(text)]


class _FakeMessages:
    def __init__(self, response_text):
        self.response_text = response_text
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResponse(self.response_text)


class _FakeClient:
    def __init__(self, response_text):
        self.messages = _FakeMessages(response_text)


def test_llm_extractor_parses_valid_triples():
    client = _FakeClient('[{"subject": "A", "relation": "DEPENDS_ON", "object": "B"}]')
    extractor = LLMExtractor(client, model="claude-test")

    triples = extractor("A depends on B.")

    assert triples == [Triple("A", "DEPENDS_ON", "B")]
    assert client.messages.calls[0]["model"] == "claude-test"


def test_llm_extractor_raises_on_invalid_json():
    client = _FakeClient("not json")
    extractor = LLMExtractor(client)
    with pytest.raises(ExtractionError, match="valid JSON"):
        extractor("some text")


def test_llm_extractor_raises_on_malformed_triples():
    client = _FakeClient('[{"subject": "A"}]')
    extractor = LLMExtractor(client)
    with pytest.raises(ExtractionError, match="triple list"):
        extractor("some text")


def test_triples_to_graph_adds_entities_and_relation():
    graph = KnowledgeGraph()
    result = triples_to_graph([Triple("A", "DEPENDS_ON", "B")], graph)

    assert result is graph
    assert graph.has_entity("A")
    assert graph.has_entity("B")
    assert graph.relations_from("A")[0]["target"] == "B"


def test_triples_to_graph_reuses_existing_entities():
    graph = KnowledgeGraph()
    graph.add_entity("A", type="project", name="Alpha")

    triples_to_graph([Triple("A", "DEPENDS_ON", "B")], graph)

    assert graph.entity("A") == {"id": "A", "type": "project", "name": "Alpha"}
