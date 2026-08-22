"""
A directed, typed knowledge graph -- entities as nodes, relations as
typed directed edges -- built on networkx rather than hand-rolling
graph algorithms (shortest path, neighborhoods) that already exist and
are already correct.
"""

import json

import networkx as nx


class EntityNotFoundError(KeyError):
    """Raised when an operation references an entity id the graph doesn't have."""


class KnowledgeGraph:
    def __init__(self):
        self._graph = nx.MultiDiGraph()

    def add_entity(self, entity_id, **attrs):
        self._graph.add_node(entity_id, **attrs)

    def add_relation(self, source, target, relation_type, **attrs):
        for entity_id in (source, target):
            if entity_id not in self._graph:
                raise EntityNotFoundError(f"unknown entity: {entity_id!r}")
        self._graph.add_edge(source, target, type=relation_type, **attrs)

    def has_entity(self, entity_id):
        return entity_id in self._graph

    def entity(self, entity_id):
        if entity_id not in self._graph:
            raise EntityNotFoundError(entity_id)
        return {"id": entity_id, **self._graph.nodes[entity_id]}

    def entities(self):
        return [{"id": n, **d} for n, d in self._graph.nodes(data=True)]

    def relations_from(self, entity_id):
        if entity_id not in self._graph:
            raise EntityNotFoundError(entity_id)
        return [
            {"source": entity_id, "target": target, **data}
            for _, target, data in self._graph.out_edges(entity_id, data=True)
        ]

    def relations_to(self, entity_id):
        if entity_id not in self._graph:
            raise EntityNotFoundError(entity_id)
        return [
            {"source": source, "target": entity_id, **data}
            for source, _, data in self._graph.in_edges(entity_id, data=True)
        ]

    def neighbors(self, entity_id, direction="both"):
        if entity_id not in self._graph:
            raise EntityNotFoundError(entity_id)
        out_ids = set(self._graph.successors(entity_id)) if direction in ("out", "both") else set()
        in_ids = set(self._graph.predecessors(entity_id)) if direction in ("in", "both") else set()
        return sorted(out_ids | in_ids)

    def shortest_path(self, source, target):
        for entity_id in (source, target):
            if entity_id not in self._graph:
                raise EntityNotFoundError(entity_id)
        undirected = self._graph.to_undirected(as_view=True)
        try:
            return nx.shortest_path(undirected, source, target)
        except nx.NetworkXNoPath:
            return None

    def to_dict(self):
        return {
            "entities": self.entities(),
            "relations": [{"source": s, "target": t, **d} for s, t, d in self._graph.edges(data=True)],
        }

    @classmethod
    def from_dict(cls, data):
        graph = cls()
        for entity in data.get("entities", []):
            entity = dict(entity)
            entity_id = entity.pop("id")
            graph.add_entity(entity_id, **entity)
        for relation in data.get("relations", []):
            relation = dict(relation)
            source = relation.pop("source")
            target = relation.pop("target")
            relation_type = relation.pop("type")
            graph.add_relation(source, target, relation_type, **relation)
        return graph

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def __len__(self):
        return self._graph.number_of_nodes()
