# causalmem

Graph-structured causal memory with provenance tracking for LLM agents.

## Problem

LLM agents lose context between turns and sessions. The standard solution is a flat vector store: embed each memory, retrieve by cosine similarity. This works for topical lookups ("find memories about databases") but fails when the relevant context is connected through a chain of cause and effect rather than shared vocabulary.

Consider an agent investigating a production incident. The user asks "Why did API latency spike?" The root cause is an analytics query that consumed 12GB of RAM, which triggered a connection pool reduction, which starved the API of database connections. A flat vector store retrieves memories containing the words "API" and "latency" but misses the analytics query memory entirely because it shares no vocabulary with the query. The causal chain connecting them is invisible to embedding similarity.

## What It Does

causalmem stores agent memories as nodes in a directed graph with typed, weighted edges representing causal, derivation, and associative relationships. When retrieving memories, it combines embedding similarity with bidirectional causal chain traversal: starting from semantically similar seed nodes, it follows caused_by and derived_from edges to discover structurally related memories that pure vector search would miss.

The retrieval algorithm:

1. Compute cosine similarity between the query and every memory (base score).
2. Select the top seeds by similarity.
3. From each seed, traverse the causal subgraph bidirectionally (following caused_by and derived_from edges only) with exponential depth decay.
4. Score each memory additively: `similarity + causal_weight * chain_bonus + recency_weight * decay`.
5. Return the top-k results with full provenance chains attached.

Additional capabilities:
- Time-based relevance decay (exponential forgetting curve)
- Memory consolidation (merge semantically redundant nodes, re-wire edges)
- Provenance tracking (trace any memory back to its original source)
- Importance-based pruning (remove low-value memories to bound graph size)

## Why It Is Interesting

Most agent memory systems treat memories as independent documents. causalmem treats them as nodes in a causal graph, which changes what retrieval can find:

- **Cross-chain discovery**: a query about session token bugs surfaces the analytics query that caused database load that caused lock timeouts that caused the race condition. Flat search cannot make this connection.
- **Provenance tracing**: every retrieved memory comes with its full causal ancestry, so the agent (or a human reviewer) can verify why a piece of context is relevant.
- **Selective traversal**: only causal/derivation edges are followed during retrieval expansion, so topically unrelated nodes connected by weak "related_to" edges do not pollute results.

The core insight is that relevance in agent memory is not always semantic similarity. Two memories can be highly relevant to each other while sharing zero vocabulary, as long as a causal chain connects them.

## Architecture

[FigJam architecture diagram](https://www.figma.com/board/HafkXcNDCK43mQ5sWBKqX3)

The diagram shows the full data flow: agent turns and tool outputs are embedded via TF-IDF, stored as nodes in a NetworkX directed graph with typed edges, and retrieved through a three-signal scoring pipeline (cosine similarity, causal chain bonus, recency decay) that produces ranked results with provenance chains.

```mermaid
graph LR
    Q["Query"] --> S["Seed Selection\n(top-k by cosine sim)"]
    S --> CT["Causal Traversal\n(bidirectional, depth-decayed)"]
    S --> BS["Base Similarity Score"]
    CT --> AB["Additive Bonus"]
    BS --> FS["Final Score =\nsim + causal + recency"]
    AB --> FS
    RD["Recency Decay"] --> FS
    FS --> R["Ranked Results\n+ Provenance Chains"]
```

## Results

![Before vs After](docs/before_after.png)

The benchmark builds a 26-turn synthetic agent conversation simulating a production incident investigation with four interconnected causal chains (API latency, session bugs, monitoring gaps, resolution). Eight retrieval queries with ground-truth labels test different retrieval scenarios: full causal chain following, cross-chain discovery, indirect causation, reverse impact tracing, and straightforward topical lookups.

| Metric | Flat Vector Store | Causal Memory Graph | Improvement |
|---|---|---|---|
| Precision@3 | 0.625 | 0.875 | +40.0% |
| Precision@5 | 0.575 | 0.775 | +34.8% |
| Recall@5 | 0.536 | 0.667 | +24.5% |
| MRR | 1.000 | 1.000 | +0.0% |

The graph retriever shows the largest gains on cross-chain and indirect causation queries, where the relevant memories share little vocabulary with the query but are connected through causal edges. On straightforward topical queries (where keywords align), both methods perform similarly, confirming that the causal bonus supplements rather than interferes with semantic matching.

MRR is equal because both methods successfully place at least one relevant memory first for every query. The difference shows up in the depth of the result set: the graph retriever fills the remaining top-k slots with causally connected context instead of semantically similar but irrelevant memories.

## How to Run

Requirements: Python 3.10+

```bash
# Clone and install
git clone https://github.com/joelvarun/causalmem.git
cd causalmem
pip install -r requirements.txt

# Run the benchmark (generates docs/before_after.png)
python benchmark.py

# Run the interactive demo
python demo.py
```

## Example Output

Running `python demo.py` queries the memory graph with "Why is the API slow and what is the root cause?":

**Flat Vector Store (top 5):**
```
1. [sim=0.258] API response time increased to 2 seconds, customers reporting slowness
2. [sim=0.000] Health check times out when connection pool is exhausted
3. [sim=0.000] Redis lock TTL of 100ms expires under high DB load from analytics
4. [sim=0.000] Race condition caused by read-modify-write in new OAuth2 handler
5. [sim=0.000] Session tokens have 3 percent hash mismatch due to race condition
```

The flat store finds the one memory that shares vocabulary with the query. The remaining results are effectively random (cosine similarity rounds to zero).

**Causal Memory Graph (top 5):**
```
1. [score=0.563 sim=0.258 graph=0.258] API response time increased to 2 seconds...
2. [score=0.282 sim=0.000 graph=0.232] Latency spike correlates with deploy-7842...
     provenance: deploy-7842 -> API response time
3. [score=0.263 sim=0.000 graph=0.209] Deploy-7842 reduced PostgreSQL max connections...
     provenance: pool reduction -> deploy-7842 -> API response time
4. [score=0.256 sim=0.000 graph=0.169] Health check times out when pool is exhausted...
     provenance: health check -> pool reduction -> deploy-7842 -> API response time
5. [score=0.246 sim=0.000 graph=0.188] Connection pool reduced because memory hit 94%...
     provenance: memory pressure -> pool reduction -> deploy-7842 -> API response time
```

The graph store traces the full causal chain from the API slowness symptom through the deployment, connection pool change, and memory pressure. Each result includes its provenance chain showing exactly why it was surfaced.
