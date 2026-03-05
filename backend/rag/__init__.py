"""
RAG (Retrieval-Augmented Generation) Module

Provides vector storage, case retrieval, and LLM-based explanation
generation for fraud detection.
"""

from backend.rag.vector_store import (
    VectorStore,
    VectorStoreType,
    FraudCase,
    create_vector_store,
)

from backend.rag.retriever import (
    CaseRetriever,
    RetrievedCase,
    RetrievalStrategy,
    RetrievalConfig,
    create_case_retriever,
)

from backend.rag.explainer import (
    RAGExplainer,
    ExplanationResult,
    LLMProvider,
    create_rag_explainer,
)

__all__ = [
    # Vector Store
    "VectorStore",
    "VectorStoreType",
    "FraudCase",
    "create_vector_store",
    # Retriever
    "CaseRetriever",
    "RetrievedCase",
    "RetrievalStrategy",
    "RetrievalConfig",
    "create_case_retriever",
    # Explainer
    "RAGExplainer",
    "ExplanationResult",
    "LLMProvider",
    "create_rag_explainer",
]
