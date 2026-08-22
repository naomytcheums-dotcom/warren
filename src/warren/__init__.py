"""
warren -- multi-hop retrieval over a typed knowledge graph, for
questions a flat vector search structurally can't answer: "what
depends on X", "how are A and B connected", "what breaks if Y changes."

A vector store finds documents that are *similar* to a query. It has
no notion of a relation between two entities, so a question like "what
would be affected if I changed skein?" isn't a similarity search at
all -- it's a graph traversal. warren is the graph, the traversal, and
the extraction step that builds the graph from text.

Four pieces:
- `graph`      -- a typed, directed knowledge graph (entities + typed
                  relations), built on networkx.
- `extraction` -- turn raw text into (subject, relation, object)
                  triples via a live LLM call (`LLMExtractor`) or fold
                  already-known triples into a graph directly.
- `traversal`  -- match a query to graph entities, walk outward a
                  bounded number of hops, and render the result as
                  text an LLM prompt can use as context.
- `rank`       -- score which of a traversal's relations are actually
                  relevant to the query, term-overlap based, no
                  embedding model needed.

The demo graph (`data/portfolio_graph.json`) isn't synthetic: it's the
real dependency graph between this author's own portfolio projects --
agentfixture extracted from rag-fastapi-assistant, foothold attacking
voxbridge's real system prompt, crucible built on skein -- each edge
traceable to a line in that project's own README. See `demo.py`.
"""

from warren.extraction import ExtractionError, LLMExtractor, Triple, triples_to_graph
from warren.fakes import FakeExtractor
from warren.graph import EntityNotFoundError, KnowledgeGraph
from warren.rank import rank_relations, score_relation
from warren.traversal import explain_path, find_entities, subgraph_to_context, traverse

__all__ = [
    "KnowledgeGraph",
    "EntityNotFoundError",
    "Triple",
    "ExtractionError",
    "LLMExtractor",
    "triples_to_graph",
    "FakeExtractor",
    "find_entities",
    "traverse",
    "subgraph_to_context",
    "explain_path",
    "score_relation",
    "rank_relations",
]

__version__ = "0.1.0"
