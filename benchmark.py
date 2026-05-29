#!/usr/bin/env python3
"""
Benchmark: Causal Memory Graph vs Flat Vector Store.

Builds both stores from a synthetic 26-turn DevOps incident investigation,
evaluates 8 retrieval queries with ground-truth labels, and writes
docs/before_after.png with real precision, recall, and MRR numbers.
"""

import os
import sys
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from causalmem.graph import CausalMemoryGraph
from causalmem.embeddings import TfidfEmbedder
from causalmem.retrieval import GraphRetriever, FlatRetriever
from causalmem.decay import SimulatedDecay

# -----------------------------------------------------------------------
# Synthetic conversation: DevOps agent investigating a production incident
# -----------------------------------------------------------------------

CONVERSATION = [
    {
        "turn": 0,
        "content": (
            "User reports that API response times have degraded from 50ms p95 "
            "to 2000ms p95 since yesterday morning. Multiple customer complaints "
            "about slow page loads and timeouts."
        ),
        "source": "user",
        "relations": [],
    },
    {
        "turn": 1,
        "content": (
            "Checked API gateway access logs. The p95 latency spike began at "
            "09:14 UTC, jumping from 48ms to 1850ms within five minutes. The "
            "spike correlates exactly with deployment deploy-7842."
        ),
        "source": "tool",
        "relations": [{"target_turn": 0, "type": "caused_by"}],
    },
    {
        "turn": 2,
        "content": (
            "Deployment deploy-7842 modified the PostgreSQL connection pooling "
            "configuration in the API service. Max connections was reduced from "
            "100 to 20 and idle timeout was reduced from 300s to 30s."
        ),
        "source": "tool",
        "relations": [{"target_turn": 1, "type": "caused_by"}],
    },
    {
        "turn": 3,
        "content": (
            "The connection pool reduction in deploy-7842 was intentional. The "
            "database server was throwing out-of-memory warnings. DB host memory "
            "utilization was at 94 percent before the pool change."
        ),
        "source": "tool",
        "relations": [{"target_turn": 2, "type": "caused_by"}],
    },
    {
        "turn": 4,
        "content": (
            "Root cause of database memory pressure: a new analytics aggregation "
            "query introduced in deploy-7838 three days ago. The query creates "
            "temporary tables consuming 12GB of RAM on every execution cycle."
        ),
        "source": "tool",
        "relations": [{"target_turn": 3, "type": "caused_by"}],
    },
    {
        "turn": 5,
        "content": (
            "The analytics query in deploy-7838 was added by the data team to "
            "generate hourly user engagement reports. It runs a full table scan "
            "on the events table (450 million rows) with GROUP BY across eight "
            "dimensions."
        ),
        "source": "tool",
        "relations": [{"target_turn": 4, "type": "derived_from"}],
    },
    {
        "turn": 6,
        "content": (
            "While investigating the database, discovered data inconsistency in "
            "the user_sessions table. Approximately 3 percent of active sessions "
            "have mismatched token hashes."
        ),
        "source": "tool",
        "relations": [],
    },
    {
        "turn": 7,
        "content": (
            "The session token hash mismatch is caused by a race condition in "
            "the new session handler. Two concurrent requests can update the "
            "same session row, and the last write wins without conflict detection."
        ),
        "source": "inference",
        "relations": [{"target_turn": 6, "type": "caused_by"}],
    },
    {
        "turn": 8,
        "content": (
            "The session handler was rewritten in deploy-7840 to support the "
            "new OAuth2 PKCE authentication flow. The rewrite replaced the old "
            "atomic compare-and-swap with a read-modify-write pattern."
        ),
        "source": "tool",
        "relations": [{"target_turn": 7, "type": "caused_by"}],
    },
    {
        "turn": 9,
        "content": (
            "The new OAuth2 session handler uses distributed Redis locks for "
            "session updates, but the lock TTL is set to 100ms. Under high "
            "database load, the read-modify-write cycle exceeds 100ms, causing "
            "lock expiry and race conditions."
        ),
        "source": "inference",
        "relations": [
            {"target_turn": 8, "type": "derived_from"},
            {"target_turn": 7, "type": "supports"},
        ],
    },
    {
        "turn": 10,
        "content": (
            "The high database load that triggers the Redis lock timeout is "
            "directly caused by the analytics query from deploy-7838. The query "
            "holds row-level locks on the events table, blocking session table "
            "operations through shared buffer pool contention."
        ),
        "source": "inference",
        "relations": [
            {"target_turn": 9, "type": "caused_by"},
            {"target_turn": 4, "type": "caused_by"},
        ],
    },
    {
        "turn": 11,
        "content": (
            "No PagerDuty alert was triggered for the API latency spike despite "
            "the threshold being configured for 500ms p95. Investigating the "
            "alert configuration."
        ),
        "source": "observation",
        "relations": [{"target_turn": 0, "type": "related_to"}],
    },
    {
        "turn": 12,
        "content": (
            "The PagerDuty latency alert threshold was raised from 200ms to "
            "5000ms last week by the oncall engineer to reduce alert fatigue. "
            "The change was committed in the monitoring-config repository."
        ),
        "source": "tool",
        "relations": [{"target_turn": 11, "type": "caused_by"}],
    },
    {
        "turn": 13,
        "content": (
            "The alert noise that prompted the threshold increase was caused by "
            "a flaky /healthz endpoint. The health check was intermittently "
            "timing out, producing false positive latency alerts every two to "
            "three hours."
        ),
        "source": "tool",
        "relations": [{"target_turn": 12, "type": "caused_by"}],
    },
    {
        "turn": 14,
        "content": (
            "The health check endpoint timeout was itself caused by database "
            "connection pool exhaustion. Under memory pressure from the "
            "analytics query, the pool-reduced configuration could not service "
            "both application traffic and health checks simultaneously."
        ),
        "source": "inference",
        "relations": [
            {"target_turn": 13, "type": "caused_by"},
            {"target_turn": 3, "type": "caused_by"},
            {"target_turn": 4, "type": "related_to"},
        ],
    },
    {
        "turn": 15,
        "content": (
            "Proposed remediation plan: (1) optimize the analytics query with "
            "proper indexing, (2) restore connection pool to 100 connections, "
            "(3) fix Redis lock TTL, (4) restore alert thresholds, (5) add "
            "query-level memory monitoring."
        ),
        "source": "inference",
        "relations": [
            {"target_turn": 4, "type": "related_to"},
            {"target_turn": 2, "type": "related_to"},
            {"target_turn": 9, "type": "related_to"},
            {"target_turn": 12, "type": "related_to"},
        ],
    },
    {
        "turn": 16,
        "content": (
            "Added composite index on events(user_id, event_type, created_at) "
            "and rewrote the analytics query to use incremental aggregation "
            "instead of full table scans. Memory usage dropped from 12GB to "
            "180MB per execution."
        ),
        "source": "tool",
        "relations": [
            {"target_turn": 4, "type": "related_to"},
            {"target_turn": 15, "type": "derived_from"},
        ],
    },
    {
        "turn": 17,
        "content": (
            "Restored PostgreSQL connection pool to max_connections=100, "
            "idle_timeout=300s. Connection wait time dropped from 1200ms to "
            "2ms immediately."
        ),
        "source": "tool",
        "relations": [
            {"target_turn": 2, "type": "related_to"},
            {"target_turn": 15, "type": "derived_from"},
        ],
    },
    {
        "turn": 18,
        "content": (
            "Increased Redis distributed lock TTL from 100ms to 5000ms with "
            "automatic renewal. Session token hash mismatch rate dropped from "
            "3 percent to 0 percent."
        ),
        "source": "tool",
        "relations": [
            {"target_turn": 9, "type": "related_to"},
            {"target_turn": 15, "type": "derived_from"},
        ],
    },
    {
        "turn": 19,
        "content": (
            "API p95 latency returned to 52ms after applying all fixes. "
            "Customer complaints have been resolved. Post-incident review is "
            "scheduled for Thursday."
        ),
        "source": "observation",
        "relations": [
            {"target_turn": 0, "type": "related_to"},
            {"target_turn": 15, "type": "derived_from"},
        ],
    },
    {
        "turn": 20,
        "content": (
            "Restored PagerDuty alert threshold to p95 greater than 200ms. "
            "Added a separate alert rule for the health check endpoint with "
            "its own threshold to prevent future alert fatigue."
        ),
        "source": "tool",
        "relations": [
            {"target_turn": 12, "type": "related_to"},
            {"target_turn": 15, "type": "derived_from"},
        ],
    },
    {
        "turn": 21,
        "content": (
            "Added Prometheus metrics for per-query memory consumption and "
            "temporary table size. Grafana dashboard created at "
            "grafana.internal/d/db-query-health."
        ),
        "source": "tool",
        "relations": [{"target_turn": 15, "type": "derived_from"}],
    },
    {
        "turn": 22,
        "content": (
            "Team standup notes: discussed upcoming feature for user activity "
            "feed. Estimated two weeks of frontend and backend work. No "
            "relation to the current incident."
        ),
        "source": "user",
        "relations": [],
    },
    {
        "turn": 23,
        "content": (
            "Code review feedback on PR-1204: the new caching layer in the "
            "recommendation service needs better error handling for Redis "
            "connection timeouts."
        ),
        "source": "user",
        "relations": [],
    },
    {
        "turn": 24,
        "content": (
            "Technical debt discussion: the logging module uses a custom "
            "format that is incompatible with the new observability platform. "
            "Migration planned for next quarter."
        ),
        "source": "user",
        "relations": [],
    },
    {
        "turn": 25,
        "content": (
            "Post-incident review summary: the root cause chain was analytics "
            "query creating memory pressure, which led to connection pool "
            "reduction, which caused the API latency spike. The same memory "
            "pressure triggered session handler race conditions and masked "
            "monitoring alerts through health check timeouts."
        ),
        "source": "inference",
        "relations": [
            {"target_turn": 4, "type": "related_to"},
            {"target_turn": 3, "type": "related_to"},
            {"target_turn": 2, "type": "related_to"},
            {"target_turn": 0, "type": "related_to"},
            {"target_turn": 10, "type": "related_to"},
            {"target_turn": 14, "type": "related_to"},
        ],
    },
]


QUERIES = [
    {
        "query": "Why did the API response times degrade to 2 seconds?",
        "relevant_turns": [0, 1, 2, 3, 4, 5],
        "label": "Full causal chain",
    },
    {
        "query": (
            "What caused the session token hash mismatch in the "
            "user_sessions table?"
        ),
        "relevant_turns": [6, 7, 8, 9, 10, 4],
        "label": "Cross-chain (session to analytics)",
    },
    {
        "query": "Why was no PagerDuty alert triggered when latency spiked?",
        "relevant_turns": [11, 12, 13, 14, 3, 4],
        "label": "Monitoring chain",
    },
    {
        "query": (
            "What was the full impact of the analytics aggregation query "
            "from deploy-7838?"
        ),
        "relevant_turns": [4, 5, 3, 2, 1, 0, 10, 14, 16],
        "label": "Reverse impact tracing",
    },
    {
        "query": "How was the production incident resolved and what was fixed?",
        "relevant_turns": [15, 16, 17, 18, 19, 20, 21],
        "label": "Resolution (topical)",
    },
    {
        "query": "What changes were made to the database connection pooling?",
        "relevant_turns": [2, 3, 17],
        "label": "Narrow topical",
    },
    {
        "query": "Why did the health check endpoint start timing out?",
        "relevant_turns": [13, 14, 3, 4, 2],
        "label": "Indirect causation",
    },
    {
        "query": (
            "What is the relationship between deploy-7838 and the session "
            "race condition?"
        ),
        "relevant_turns": [4, 10, 9, 7, 8],
        "label": "Cross-chain relationship",
    },
]


# -----------------------------------------------------------------------
# Evaluation helpers
# -----------------------------------------------------------------------

def precision_at_k(retrieved, relevant, k):
    top = retrieved[:k]
    rel = set(relevant)
    return sum(1 for t in top if t in rel) / k if k else 0.0


def recall_at_k(retrieved, relevant, k):
    top = set(retrieved[:k])
    rel = set(relevant)
    return len(top & rel) / len(rel) if rel else 0.0


def mrr(retrieved, relevant):
    rel = set(relevant)
    for i, t in enumerate(retrieved):
        if t in rel:
            return 1.0 / (i + 1)
    return 0.0


# -----------------------------------------------------------------------
# Build stores
# -----------------------------------------------------------------------

def build_stores(embedder):
    """Return (flat_retriever, graph, turn_to_node_id)."""
    flat = FlatRetriever(embedder)
    graph = CausalMemoryGraph()
    graph.set_embedder(embedder)

    turn_to_id: dict = {}
    base_time = 1000.0

    for entry in CONVERSATION:
        t = entry["turn"]
        content = entry["content"]
        timestamp = base_time + t * 60.0

        # flat store
        flat.add_memory(content, metadata={"turn": t})

        # graph store: resolve relation targets to node ids
        relations = []
        for rel in entry["relations"]:
            target_turn = rel["target_turn"]
            if target_turn in turn_to_id:
                relations.append(
                    {
                        "target": turn_to_id[target_turn],
                        "type": rel["type"],
                        "weight": 1.0,
                    }
                )

        node_id = graph.add_memory(
            content=content,
            source=entry["source"],
            importance=1.0,
            relations=relations,
            metadata={"turn": t},
            timestamp=timestamp,
        )
        turn_to_id[t] = node_id

    return flat, graph, turn_to_id


# -----------------------------------------------------------------------
# Evaluate
# -----------------------------------------------------------------------

def evaluate(flat, graph, turn_to_id, embedder):
    id_to_turn = {v: k for k, v in turn_to_id.items()}

    max_ts = 1000.0 + max(e["turn"] for e in CONVERSATION) * 60.0
    decay = SimulatedDecay(current_time=max_ts + 60.0, half_life=900.0)
    graph_retriever = GraphRetriever(graph, embedder, decay_fn=decay)

    top_k = 5
    flat_m = {"Precision@3": [], "Precision@5": [], "Recall@5": [], "MRR": []}
    graph_m = {"Precision@3": [], "Precision@5": [], "Recall@5": [], "MRR": []}

    print(f"\n{'Query':<55} {'Metric':<14} {'Flat':>6} {'Graph':>6}")
    print("-" * 85)

    for q in QUERIES:
        flat_results = flat.retrieve(q["query"], top_k=top_k)
        flat_turns = [r["metadata"]["turn"] for r in flat_results]

        graph_results = graph_retriever.retrieve(q["query"], top_k=top_k)
        graph_turns = [id_to_turn.get(r["id"], -1) for r in graph_results]

        for name, fn, k in [
            ("Precision@3", precision_at_k, 3),
            ("Precision@5", precision_at_k, 5),
            ("Recall@5", recall_at_k, 5),
        ]:
            fv = fn(flat_turns, q["relevant_turns"], k)
            gv = fn(graph_turns, q["relevant_turns"], k)
            flat_m[name].append(fv)
            graph_m[name].append(gv)

        fv = mrr(flat_turns, q["relevant_turns"])
        gv = mrr(graph_turns, q["relevant_turns"])
        flat_m["MRR"].append(fv)
        graph_m["MRR"].append(gv)

        short_q = q["query"][:52] + "..." if len(q["query"]) > 55 else q["query"]
        print(f"{short_q:<55} {'MRR':<14} {fv:>6.3f} {gv:>6.3f}")

    flat_avg = {k: float(np.mean(v)) for k, v in flat_m.items()}
    graph_avg = {k: float(np.mean(v)) for k, v in graph_m.items()}

    print("-" * 85)
    print(f"\n{'Metric':<16} {'Flat':>8} {'Graph':>8} {'Delta':>8}")
    print("-" * 44)
    for m in flat_avg:
        delta = graph_avg[m] - flat_avg[m]
        print(f"{m:<16} {flat_avg[m]:>8.3f} {graph_avg[m]:>8.3f} {delta:>+8.3f}")

    return flat_avg, graph_avg


# -----------------------------------------------------------------------
# Chart
# -----------------------------------------------------------------------

def generate_chart(flat_avg, graph_avg, out_path):
    metrics = list(flat_avg.keys())
    flat_vals = [flat_avg[m] for m in metrics]
    graph_vals = [graph_avg[m] for m in metrics]

    x = np.arange(len(metrics))
    w = 0.32

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars_f = ax.bar(x - w / 2, flat_vals, w, label="Flat Vector Store", color="#7092BE")
    bars_g = ax.bar(x + w / 2, graph_vals, w, label="Causal Memory Graph", color="#5BA55B")

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(
        "Memory Retrieval Quality: Flat Vector Store vs Causal Memory Graph",
        fontsize=13,
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11, loc="upper left")
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)

    for bar_group in (bars_f, bars_g):
        for bar in bar_group:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
            )

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nChart saved to {out_path}")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    print("causalmem benchmark")
    print("=" * 85)

    # fit embedder on conversation corpus
    corpus = [e["content"] for e in CONVERSATION]
    embedder = TfidfEmbedder(max_features=5000)
    embedder.fit(corpus)
    print(f"Fitted TF-IDF on {len(corpus)} turns")

    # build both stores
    flat, graph, turn_to_id = build_stores(embedder)
    print(
        f"Graph: {graph.size} nodes, {graph.edge_count} edges  |  "
        f"Flat: {len(flat.memories)} entries"
    )

    # evaluate
    flat_avg, graph_avg = evaluate(flat, graph, turn_to_id, embedder)

    # generate chart
    chart_path = os.path.join(os.path.dirname(__file__), "docs", "before_after.png")
    generate_chart(flat_avg, graph_avg, chart_path)

    # summary
    print("\n--- Summary ---")
    for m in flat_avg:
        pct = (
            ((graph_avg[m] - flat_avg[m]) / flat_avg[m] * 100)
            if flat_avg[m] > 0
            else 0
        )
        print(f"{m}: {flat_avg[m]:.3f} -> {graph_avg[m]:.3f} ({pct:+.1f}%)")


if __name__ == "__main__":
    main()
