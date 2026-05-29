#!/usr/bin/env python3
"""
Interactive demo of causalmem.

Builds a small memory graph from a debugging scenario and shows
how graph-aware retrieval surfaces causally related memories that
flat vector search misses.
"""

from causalmem.graph import CausalMemoryGraph
from causalmem.embeddings import TfidfEmbedder
from causalmem.retrieval import GraphRetriever, FlatRetriever
from causalmem.decay import SimulatedDecay


def main():
    # -----------------------------------------------------------
    # 1. Prepare a small debugging memory trace
    # -----------------------------------------------------------
    memories = [
        "API response time increased to 2 seconds, customers reporting slowness",
        "Latency spike correlates with deployment deploy-7842 at 09:14 UTC",
        "Deploy-7842 reduced PostgreSQL max connections from 100 to 20",
        "Connection pool was reduced because database memory hit 94 percent",
        "Database memory consumed by analytics query in deploy-7838 using 12GB",
        "Analytics query scans 450 million rows with GROUP BY on 8 dimensions",
        "Session tokens have 3 percent hash mismatch due to race condition",
        "Race condition caused by read-modify-write in new OAuth2 handler",
        "Redis lock TTL of 100ms expires under high DB load from analytics",
        "Health check times out when connection pool is exhausted",
    ]

    relations_map = {
        1: [{"target_idx": 0, "type": "caused_by"}],
        2: [{"target_idx": 1, "type": "caused_by"}],
        3: [{"target_idx": 2, "type": "caused_by"}],
        4: [{"target_idx": 3, "type": "caused_by"}],
        5: [{"target_idx": 4, "type": "derived_from"}],
        7: [{"target_idx": 6, "type": "caused_by"}],
        8: [
            {"target_idx": 7, "type": "caused_by"},
            {"target_idx": 4, "type": "caused_by"},
        ],
        9: [
            {"target_idx": 3, "type": "caused_by"},
            {"target_idx": 4, "type": "related_to"},
        ],
    }

    # Fit embedder on the full corpus
    embedder = TfidfEmbedder(max_features=3000)
    embedder.fit(memories)

    # -----------------------------------------------------------
    # 2. Build graph store
    # -----------------------------------------------------------
    graph = CausalMemoryGraph()
    graph.set_embedder(embedder)
    idx_to_id: dict = {}
    base_time = 1000.0

    for i, content in enumerate(memories):
        rels = []
        for r in relations_map.get(i, []):
            tid = idx_to_id.get(r["target_idx"])
            if tid:
                rels.append({"target": tid, "type": r["type"], "weight": 1.0})
        nid = graph.add_memory(
            content=content,
            source="tool",
            relations=rels,
            metadata={"index": i},
            timestamp=base_time + i * 60,
        )
        idx_to_id[i] = nid

    # -----------------------------------------------------------
    # 3. Build flat store (baseline)
    # -----------------------------------------------------------
    flat = FlatRetriever(embedder)
    for i, content in enumerate(memories):
        flat.add_memory(content, metadata={"index": i})

    # -----------------------------------------------------------
    # 4. Query and compare
    # -----------------------------------------------------------
    decay = SimulatedDecay(current_time=base_time + len(memories) * 60 + 60, half_life=600.0)
    graph_retriever = GraphRetriever(graph, embedder, decay_fn=decay)

    query = "Why is the API slow and what is the root cause?"
    print(f"Query: {query}\n")

    print("=== Flat Vector Store (top 5) ===")
    flat_results = flat.retrieve(query, top_k=5)
    for i, r in enumerate(flat_results, 1):
        print(f"  {i}. [sim={r['similarity']:.3f}] {r['content'][:90]}")

    print()
    print("=== Causal Memory Graph (top 5) ===")
    graph_results = graph_retriever.retrieve(query, top_k=5)
    for i, r in enumerate(graph_results, 1):
        chain_len = len(r["provenance"])
        print(
            f"  {i}. [score={r['score']:.3f} sim={r['similarity']:.3f} "
            f"graph={r['graph_bonus']:.3f}] {r['content'][:80]}"
        )
        if chain_len > 1:
            print(f"     provenance chain ({chain_len} nodes):")
            for node in r["provenance"][:4]:
                print(f"       depth {node['depth']}: {node['content'][:70]}")

    # -----------------------------------------------------------
    # 5. Show provenance trace for the deepest root cause
    # -----------------------------------------------------------
    print()
    print("=== Provenance Trace: analytics query memory ===")
    analytics_id = idx_to_id[4]
    chain = graph.get_provenance(analytics_id)
    for node in chain:
        indent = "  " * node["depth"]
        print(f"  {indent}[depth {node['depth']}] {node['content'][:75]}")


if __name__ == "__main__":
    main()
