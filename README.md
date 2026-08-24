# warren

[![Tests](https://github.com/naomytcheums-dotcom/warren/actions/workflows/tests.yml/badge.svg)](https://github.com/naomytcheums-dotcom/warren/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Multi-hop retrieval over a typed knowledge graph — for questions a flat
vector search structurally can't answer.

## The gap this fills

A vector store finds documents *similar* to a query. It has no notion
of a relation between two entities, so "what depends on X?", "how are
A and B connected?", or "what would break if Y changed?" aren't
similarity searches at all — they're graph traversals. warren is the
graph, the traversal, and the extraction step that builds the graph
from text.

## Install

```bash
pip install warren
```

(Not yet published to PyPI — for now, install from source: `pip install -e .` after cloning.)

## The four pieces

### 1. A typed, directed knowledge graph

```python
from warren import KnowledgeGraph

graph = KnowledgeGraph()
graph.add_entity("voxbridge", type="project", name="Voxbridge")
graph.add_entity("foothold", type="project", name="Foothold")
graph.add_relation("foothold", "voxbridge", "ATTACKS", note="foothold red-teams voxbridge's real system prompt")

graph.shortest_path("foothold", "voxbridge")  # ["foothold", "voxbridge"]
```

Built on `networkx` rather than hand-rolling graph algorithms that
already exist and are already correct.

### 2. Extract triples from text (needs a live LLM call)

```python
from warren import LLMExtractor

extractor = LLMExtractor(client)  # any object shaped like anthropic.Anthropic()
triples = extractor("Foothold red-teams Voxbridge's real system prompt.")
# [Triple(subject="Foothold", relation="ATTACKS", object="Voxbridge")]
```

### 3. Multi-hop retrieval

```python
from warren import find_entities, traverse, subgraph_to_context

seeds = find_entities(graph, "what would be affected if I changed skein?")
subgraph = traverse(graph, seeds, max_hops=2)
context = subgraph_to_context(graph, subgraph)
# hand `context` to an LLM prompt as retrieved facts, same shape as chunk text from a vector store
```

### 4. Explain *why* two entities are related

```python
from warren import explain_path

explain_path(graph, "llm-observatory", "code-fix-agent")
# {"path": [...], "steps": [{"source": ..., "type": "INTEGRATES_WITH", "target": ...}]}
# or None if they're in different components -- a real answer, not a guess
```

## The demo graph isn't synthetic

`data/portfolio_graph.json` is the real dependency graph between this
author's other portfolio projects — not made-up test data. Every
relation was added only after reading the source project's own README
and carries a `note` field pointing at the specific claim it comes
from (`test_portfolio_graph.py` enforces that every relation has one).
Run it:

```bash
python demo.py
```

```
Q: what depends on rag-fastapi-assistant?
  entities matched: ['rag-fastapi-assistant']
  context an LLM prompt would receive:
    rag-fastapi-assistant (Nova) -[DEPENDS_ON]-> agentfixture
    llm-observatory -[GENERALIZED_FROM]-> rag-fastapi-assistant (Nova)
    agentfixture -[EXTRACTED_FROM]-> rag-fastapi-assistant (Nova)
    ragfixture -[GENERALIZED_FROM]-> rag-fastapi-assistant (Nova)
    agentfixture -[SIBLING_OF]-> ragfixture
    ragfixture -[SIBLING_OF]-> agentfixture

Q: what would be affected if skein changed?
  entities matched: ['skein']
  context an LLM prompt would receive:
    crucible -[BUILT_ON]-> skein

Q: how are foothold and voxbridge connected?
  entities matched: ['voxbridge', 'foothold']
  context an LLM prompt would receive:
    foothold -[ATTACKS]-> voxbridge

Q: shortest path explaining how llm-observatory relates to skein
  no path found -- these two aren't connected in this graph
```

That last line is the honest answer the graph actually gives — warren
doesn't invent a connection that isn't there.

## Design choices, stated plainly

- **Entity matching is word-boundary, not embedding-based.** `find_entities` looks for an entity's id or name
  as a whole word/phrase in the query. It's exact and debuggable for structured names, and deliberately doesn't
  pretend to be semantic search over free text — pair it with a real vector store for that half of the problem.
- **`rank.py` uses term overlap, not a reranker model.** Enough to trim a wide traversal down to the relations
  actually worth putting in a context window, without adding a model dependency to a module that's otherwise
  pure graph math.
- **A relation with a missing `note` in the demo graph fails a test, not just a review.** Every edge in
  `portfolio_graph.json` is a checkable claim; the test suite enforces that discipline instead of trusting it stays true by convention.

## Known limitations

- **`LLMExtractor` is structurally complete and unit-tested against a scripted fake client, but not yet run
  against a funded Anthropic API key** — same blocker as the rest of this portfolio. The graph, traversal, and
  ranking layers don't depend on it: they're fully exercised, deterministically, against the real portfolio
  graph and a fake extractor.
- **No conflict resolution.** If two extracted triples disagree (`A DEPENDS_ON B` from one document, `A
  DOES_NOT_DEPEND_ON B` from another), both land in the graph as separate edges — nothing here reconciles
  contradictions.
- **`find_entities` needs the query to name an entity by its actual id or name.** A query about "the voice
  agent" won't match `voxbridge` unless "voxbridge" or "Voxbridge" literally appears — no alias table yet.

## Tests

```bash
pytest tests/ -v
```

38 tests, all offline: graph construction and traversal, the LLM extractor's parsing (against a scripted fake
client, not a live one), multi-hop retrieval and ranking, and structural validation of the real portfolio graph
itself.

## Where this came from

Sibling to [agentfixture](https://github.com/naomytcheums-dotcom/agentfixture) and
[ragfixture](https://github.com/naomytcheums-dotcom/ragfixture) in spirit — deterministic, dependency-injected,
honest about what needs a live API call and what doesn't — applied to graph-based retrieval instead of tool-routing
or vector-retrieval quality.

## Status

Early (`v0.1.0`, alpha). Graph, traversal, ranking, and extraction-parsing are complete and tested; the demo runs
end-to-end against a real, verified dataset. Live LLM-based extraction is the one path not yet run against a
funded key. Not yet published to PyPI. Feedback and issues welcome.

## License

MIT
