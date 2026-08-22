from warren.extraction import Triple
from warren.fakes import FakeExtractor


def test_fake_extractor_returns_scripted_triples():
    triples = [Triple("A", "DEPENDS_ON", "B")]
    extractor = FakeExtractor({"A depends on B.": triples})
    assert extractor("A depends on B.") == triples


def test_fake_extractor_unknown_text_returns_empty_list():
    extractor = FakeExtractor({"A depends on B.": [Triple("A", "DEPENDS_ON", "B")]})
    assert extractor("something else entirely") == []


def test_fake_extractor_records_calls():
    extractor = FakeExtractor({})
    extractor("first")
    extractor("second")
    assert extractor.calls == ["first", "second"]
