"""Core causal memory graph backed by NetworkX."""

import uuid
import time
import networkx as nx
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class MemoryNode:
    id: str
    content: str
    timestamp: float
    source: str
    importance: float = 1.0
    access_count: int = 0
    metadata: dict = field(default_factory=dict)


CAUSAL_RELATIONS = {"caused_by", "derived_from"}
ALL_RELATIONS = {"caused_by", "derived_from", "related_to", "follows", "contradicts", "supports"}


class CausalMemoryGraph:
    """Directed graph of memories with typed, weighted edges."""

    def __init__(self):
        self.graph = nx.DiGraph()
        self._embedder = None

    def set_embedder(self, embedder):
        self._embedder = embedder

    def add_memory(
        self,
        content: str,
        source: str = "observation",
        importance: float = 1.0,
        relations: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[dict] = None,
        timestamp: Optional[float] = None,
    ) -> str:
        node_id = uuid.uuid4().hex[:8]
        node = MemoryNode(
            id=node_id,
            content=content,
            timestamp=timestamp if timestamp is not None else time.time(),
            source=source,
            importance=importance,
            metadata=metadata or {},
        )

        embedding = None
        if self._embedder is not None:
            embedding = self._embedder.encode(content)

        self.graph.add_node(node_id, data=node, embedding=embedding)

        if relations:
            for rel in relations:
                target_id = rel["target"]
                rel_type = rel.get("type", "related_to")
                weight = rel.get("weight", 1.0)
                if target_id in self.graph:
                    self.graph.add_edge(
                        node_id, target_id, relation=rel_type, weight=weight
                    )

        return node_id

    def get_memory(self, node_id: str) -> Optional[MemoryNode]:
        if node_id not in self.graph:
            return None
        node_data = self.graph.nodes[node_id]["data"]
        node_data.access_count += 1
        return node_data

    def get_causal_chain(self, node_id: str, max_depth: int = 5) -> List[dict]:
        """Follow causal/derivation edges backward from a node."""
        if node_id not in self.graph:
            return []

        chain: List[dict] = []
        visited: set = set()
        queue = [(node_id, 0)]

        while queue:
            current, depth = queue.pop(0)
            if current in visited or depth > max_depth:
                continue
            visited.add(current)

            node_data = self.graph.nodes[current]["data"]
            chain.append(
                {
                    "id": current,
                    "content": node_data.content,
                    "depth": depth,
                    "source": node_data.source,
                }
            )

            for _, successor in self.graph.out_edges(current):
                edge_data = self.graph.edges[current, successor]
                if edge_data["relation"] in CAUSAL_RELATIONS:
                    queue.append((successor, depth + 1))

        return chain

    def get_neighborhood(self, node_id: str, radius: int = 2) -> List[dict]:
        """Expand outward from a node in both edge directions."""
        if node_id not in self.graph:
            return []

        neighbors: List[dict] = []
        visited: set = set()
        queue = [(node_id, 0)]

        while queue:
            current, depth = queue.pop(0)
            if current in visited or depth > radius:
                continue
            visited.add(current)

            node_data = self.graph.nodes[current]["data"]
            neighbors.append(
                {
                    "id": current,
                    "content": node_data.content,
                    "depth": depth,
                    "source": node_data.source,
                    "importance": node_data.importance,
                }
            )

            for _, successor in self.graph.out_edges(current):
                queue.append((successor, depth + 1))
            for predecessor, _ in self.graph.in_edges(current):
                queue.append((predecessor, depth + 1))

        return neighbors

    def get_causal_neighborhood(self, node_id: str, max_depth: int = 8) -> List[dict]:
        """Bidirectional traversal following ONLY causal/derivation edges.

        Unlike get_neighborhood (which follows all edge types and both edge
        directions), this restricts traversal to caused_by and derived_from
        edges, allowing it to safely use a larger depth without pulling in
        topically unrelated nodes.
        """
        if node_id not in self.graph:
            return []

        results: List[dict] = []
        visited: set = set()
        queue = [(node_id, 0)]

        while queue:
            current, depth = queue.pop(0)
            if current in visited or depth > max_depth:
                continue
            visited.add(current)

            node_data = self.graph.nodes[current]["data"]
            results.append(
                {
                    "id": current,
                    "content": node_data.content,
                    "depth": depth,
                    "source": node_data.source,
                    "importance": node_data.importance,
                }
            )

            # out-edges: this node "caused_by" / "derived_from" target
            for _, successor in self.graph.out_edges(current):
                edge = self.graph.edges[current, successor]
                if edge["relation"] in CAUSAL_RELATIONS:
                    queue.append((successor, depth + 1))

            # in-edges: predecessor "caused_by" / "derived_from" this node
            for predecessor, _ in self.graph.in_edges(current):
                edge = self.graph.edges[predecessor, current]
                if edge["relation"] in CAUSAL_RELATIONS:
                    queue.append((predecessor, depth + 1))

        return results

    def get_provenance(self, node_id: str) -> List[dict]:
        """Full backward provenance trace."""
        return self.get_causal_chain(node_id, max_depth=10)

    @property
    def size(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self.graph.number_of_edges()
