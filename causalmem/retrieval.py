"""Graph-aware and flat retrieval implementations."""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine


class GraphRetriever:
    """Retriever that supplements embedding similarity with causal-chain bonuses.

    Algorithm:
    1. Score every memory by cosine similarity to the query.
    2. Pick the top seeds (highest similarity).
    3. From each seed, traverse the causal subgraph bidirectionally
       (caused_by and derived_from edges only) to find structurally
       related memories that may share little vocabulary with the query.
    4. Assign each reached node an additive bonus that decays
       exponentially with graph depth.
    5. Final score = similarity + causal_weight * bonus + recency_weight * recency.
    """

    def __init__(self, memory_graph, embedder, decay_fn=None):
        self.memory_graph = memory_graph
        self.embedder = embedder
        self.decay_fn = decay_fn

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        causal_weight: float = 1.0,
        recency_weight: float = 0.1,
        depth_decay: float = 0.9,
        max_chain_depth: int = 8,
    ) -> list:
        query_embedding = self.embedder.encode(query)

        # Step 1: base similarity for every node
        sims: dict[str, float] = {}
        for node_id in self.memory_graph.graph.nodes():
            emb = self.memory_graph.graph.nodes[node_id].get("embedding")
            if emb is not None:
                sims[node_id] = self.embedder.similarity(query_embedding, emb)
            else:
                sims[node_id] = 0.0

        # Step 2: seed selection
        sorted_nodes = sorted(sims.items(), key=lambda x: x[1], reverse=True)
        seeds = sorted_nodes[: top_k * 2]

        # Step 3: causal neighbourhood expansion from each seed
        bonuses: dict[str, float] = {}
        for seed_id, seed_sim in seeds:
            neighbourhood = self.memory_graph.get_causal_neighborhood(
                seed_id, max_depth=max_chain_depth
            )
            for node in neighbourhood:
                bonus = seed_sim * (depth_decay ** node["depth"])
                bonuses[node["id"]] = max(bonuses.get(node["id"], 0.0), bonus)

        # Step 4: additive final score
        results = []
        for node_id, sim in sims.items():
            node_data = self.memory_graph.graph.nodes[node_id]["data"]
            recency = 1.0
            if self.decay_fn is not None:
                recency = self.decay_fn(node_data.timestamp)

            bonus = bonuses.get(node_id, 0.0)
            score = sim + causal_weight * bonus + recency_weight * recency

            chain = self.memory_graph.get_causal_chain(node_id, max_depth=3)
            results.append(
                {
                    "id": node_id,
                    "content": node_data.content,
                    "score": score,
                    "similarity": sim,
                    "graph_bonus": bonus,
                    "recency": recency,
                    "provenance": chain,
                    "metadata": node_data.metadata,
                }
            )

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]


class FlatRetriever:
    """Baseline: pure cosine-similarity retrieval over stored embeddings."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.memories: list = []
        self._embeddings: list = []

    def add_memory(self, content: str, metadata: dict | None = None):
        embedding = self.embedder.encode(content)
        self.memories.append(
            {"content": content, "metadata": metadata or {}, "embedding": embedding}
        )
        self._embeddings.append(embedding)

    def retrieve(self, query: str, top_k: int = 5) -> list:
        if not self._embeddings:
            return []

        query_embedding = self.embedder.encode(query).reshape(1, -1)
        all_embeddings = np.array(self._embeddings)
        similarities = sklearn_cosine(query_embedding, all_embeddings)[0]

        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = []
        for idx in top_indices:
            results.append(
                {
                    "content": self.memories[idx]["content"],
                    "score": float(similarities[idx]),
                    "similarity": float(similarities[idx]),
                    "metadata": self.memories[idx]["metadata"],
                }
            )
        return results
