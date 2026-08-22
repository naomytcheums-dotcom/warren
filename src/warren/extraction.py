"""
Extract (subject, relation, object) triples from raw text -- the step
that turns unstructured documents into graph edges. `LLMExtractor`
needs a live model call to actually run; it's structurally complete
and unit-tested against a scripted fake client, but not yet exercised
against a funded API key (see the README's known limitations).
`fakes.FakeExtractor` exercises every other module in this package
without one.
"""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    object: str


EXTRACTION_PROMPT = """Extract factual (subject, relation, object) triples from the text below.
Return ONLY a JSON array of objects, each with "subject", "relation", "object" keys.
Use short, consistent relation names in SCREAMING_SNAKE_CASE (e.g. "DEPENDS_ON", "BUILT_ON").
Do not invent facts not stated in the text.

Text:
{text}"""


class ExtractionError(ValueError):
    """Raised when the model's response can't be parsed as a triple list."""


class LLMExtractor:
    """Extracts triples via a Claude call. `client` is any object
    exposing `.messages.create(...)` shaped like `anthropic.Anthropic()`
    -- inject a real client in production, a scripted fake in tests."""

    def __init__(self, client, model="claude-sonnet-5"):
        self.client = client
        self.model = model

    def __call__(self, text):
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": EXTRACTION_PROMPT.format(text=text)}],
        )
        raw = "".join(block.text for block in response.content if hasattr(block, "text"))

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ExtractionError(f"model response wasn't valid JSON: {raw!r}") from exc

        try:
            return [Triple(t["subject"], t["relation"], t["object"]) for t in parsed]
        except (KeyError, TypeError) as exc:
            raise ExtractionError(f"model response wasn't a triple list: {parsed!r}") from exc


def triples_to_graph(triples, graph):
    """Add every triple's subject/object as entities (if not already
    present) and the relation as an edge. Mutates and returns `graph`,
    so extraction output can be folded into an existing graph instead
    of always starting a fresh one."""
    for triple in triples:
        for entity_id in (triple.subject, triple.object):
            if not graph.has_entity(entity_id):
                graph.add_entity(entity_id, type="extracted")
        graph.add_relation(triple.subject, triple.object, triple.relation)
    return graph
