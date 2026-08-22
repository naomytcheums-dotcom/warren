"""
Answers a few multi-hop questions against data/portfolio_graph.json --
the real dependency graph between this author's own portfolio projects,
not synthetic data. Every relation traversed here was verified by
reading the source project's own README before being added to the
graph; see that file's "note" field on each relation for the receipt.

Run: python demo.py
"""

from pathlib import Path

from warren.graph import KnowledgeGraph
from warren.rank import rank_relations
from warren.traversal import explain_path, find_entities, subgraph_to_context, traverse

GRAPH_PATH = Path(__file__).parent / "data" / "portfolio_graph.json"


def ask(graph, query, max_hops=1):
    print(f"\nQ: {query}")
    seeds = find_entities(graph, query)
    if not seeds:
        print("  (no known entity mentioned in this query)")
        return

    subgraph = traverse(graph, seeds, max_hops=max_hops)
    ranked = rank_relations(subgraph["relations"], graph, query)
    context = subgraph_to_context(graph, {"relations": ranked})
    print(f"  entities matched: {seeds}")
    print("  context an LLM prompt would receive:")
    for line in context.splitlines():
        print(f"    {line}")


def main():
    graph = KnowledgeGraph.load(GRAPH_PATH)
    print(f"Loaded {len(graph)} entities from {GRAPH_PATH.name}")

    ask(graph, "what depends on rag-fastapi-assistant?", max_hops=1)
    ask(graph, "what would be affected if skein changed?", max_hops=1)
    ask(graph, "how are foothold and voxbridge connected?", max_hops=1)

    print("\nQ: shortest path explaining how llm-observatory relates to skein")
    explanation = explain_path(graph, "llm-observatory", "skein")
    if explanation is None:
        print("  no path found -- these two aren't connected in this graph")
    else:
        print(f"  path: {' -> '.join(explanation['path'])}")
        for step in explanation["steps"]:
            print(f"    {step['source']} -[{step['type']}]-> {step['target']}")


if __name__ == "__main__":
    main()
