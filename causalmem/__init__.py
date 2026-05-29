"""causalmem: Graph-structured causal memory with provenance tracking for LLM agents."""

from causalmem.graph import CausalMemoryGraph, MemoryNode
from causalmem.retrieval import GraphRetriever, FlatRetriever
from causalmem.embeddings import TfidfEmbedder
from causalmem.decay import SimulatedDecay, exponential_decay
from causalmem.consolidation import MemoryConsolidator

__version__ = "0.1.0"
