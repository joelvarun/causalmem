"""Memory consolidation: merge redundant nodes and prune low-value ones."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from causalmem.graph import CausalMemoryGraph
    from causalmem.embeddings import TfidfEmbedder


class MemoryConsolidator:
    """Find and merge semantically redundant memory nodes."""

    def __init__(
        self,
        memory_graph: "CausalMemoryGraph",
        embedder: "TfidfEmbedder",
        similarity_threshold: float = 0.85,
    ):
        self.graph = memory_graph
        self.embedder = embedder
        self.threshold = similarity_threshold

    def find_redundant_pairs(self) -> list:
        nodes = list(self.graph.graph.nodes())
        pairs = []
        for i in range(len(nodes)):
            emb_i = self.graph.graph.nodes[nodes[i]].get("embedding")
            if emb_i is None:
                continue
            for j in range(i + 1, len(nodes)):
                emb_j = self.graph.graph.nodes[nodes[j]].get("embedding")
                if emb_j is None:
                    continue
                sim = self.embedder.similarity(emb_i, emb_j)
                if sim > self.threshold:
                    pairs.append((nodes[i], nodes[j], sim))
        return pairs

    def consolidate(self) -> int:
        """Merge redundant pairs, keeping the higher-value node. Returns merge count."""
        pairs = self.find_redundant_pairs()
        merged = 0
        removed: set = set()

        for node_a, node_b, _sim in sorted(pairs, key=lambda x: x[2], reverse=True):
            if node_a in removed or node_b in removed:
                continue

            data_a = self.graph.graph.nodes[node_a]["data"]
            data_b = self.graph.graph.nodes[node_b]["data"]

            score_a = data_a.importance * (1 + data_a.access_count)
            score_b = data_b.importance * (1 + data_b.access_count)
            keep, remove = (node_a, node_b) if score_a >= score_b else (node_b, node_a)

            # re-wire edges from the removed node to the kept node
            for pred, _ in list(self.graph.graph.in_edges(remove)):
                if pred != keep and pred not in removed:
                    edge_data = dict(self.graph.graph.edges[pred, remove])
                    self.graph.graph.add_edge(pred, keep, **edge_data)

            for _, succ in list(self.graph.graph.out_edges(remove)):
                if succ != keep and succ not in removed:
                    edge_data = dict(self.graph.graph.edges[remove, succ])
                    self.graph.graph.add_edge(keep, succ, **edge_data)

            self.graph.graph.remove_node(remove)
            removed.add(remove)
            merged += 1

        return merged

    def prune_below(self, importance_threshold: float) -> int:
        """Remove nodes whose importance falls below the threshold. Returns prune count."""
        to_remove = [
            nid
            for nid in self.graph.graph.nodes()
            if self.graph.graph.nodes[nid]["data"].importance < importance_threshold
        ]
        for nid in to_remove:
            self.graph.graph.remove_node(nid)
        return len(to_remove)
