"""
A scriptable stand-in for an extractor, so pipeline code (extract ->
add to graph -> traverse -> rank) can be tested end-to-end without a
live LLM call.
"""


class FakeExtractor:
    """`responses` maps `text -> list[Triple]`. Text not in `responses`
    returns an empty list rather than raising -- a real extractor
    finding nothing in a passage is a normal outcome a test may want to
    score, not a bug in the fake."""

    def __init__(self, responses):
        self.responses = dict(responses)
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        return list(self.responses.get(text, []))
