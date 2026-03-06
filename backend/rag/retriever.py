"""
Case Retriever Module for RAG System

Retrieves similar historical fraud cases using embedding-based search.
Supports multiple retrieval strategies and result ranking.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum

import numpy as np

from backend.rag.vector_store import VectorStore, FraudCase, VectorStoreType

logger = logging.getLogger(__name__)


class RetrievalStrategy(str, Enum):
    """Strategies for retrieving similar cases."""
    SIMILARITY = "similarity"  # Pure similarity search
    HYBRID = "hybrid"  # Similarity + metadata filters
    DIVERSE = "diverse"  # Maximal marginal relevance (MMR)
    TEMPORAL = "temporal"  # Recent cases weighted higher


@dataclass
class RetrievedCase:
    """
    A retrieved fraud case with relevance information.

    Attributes:
        case: The fraud case data
        similarity_score: Similarity to query [0, 1]
        relevance_score: Final relevance score (may incorporate other factors)
        retrieval_method: How the case was retrieved
        timestamp: When it was retrieved
    """
    case: FraudCase
    similarity_score: float
    relevance_score: float
    retrieval_method: str
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "case": self.case.to_dict(),
            "similarity_score": round(self.similarity_score, 4),
            "relevance_score": round(self.relevance_score, 4),
            "retrieval_method": self.retrieval_method,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class RetrievalConfig:
    """
    Configuration for case retrieval.

    Attributes:
        k: Number of cases to retrieve
        min_similarity: Minimum similarity threshold
        strategy: Retrieval strategy to use
        diversity_lambda: Diversity factor for MMR (0=similar, 1=diverse)
        recency_days: Weight recent cases within this window
        pattern_weights: Weight different fraud patterns
        outcome_filter: Only retrieve specific outcomes
    """
    k: int = 5
    min_similarity: float = 0.3
    strategy: RetrievalStrategy = RetrievalStrategy.SIMILARITY
    diversity_lambda: float = 0.5
    recency_days: Optional[int] = None
    pattern_weights: Dict[str, float] = field(default_factory=lambda: {
        "staged_accident": 1.0,
        "false_injury": 1.0,
        "repair_shop_fraud": 1.0,
        "witness_fraud": 1.0,
        "premium_fraud": 1.0,
    })
    outcome_filter: Optional[List[str]] = None


class CaseRetriever:
    """
    Retrieves similar historical fraud cases for RAG.

    Uses embedding-based similarity search to find relevant historical
    cases that can inform fraud detection and explanation generation.

    Args:
        vector_store: The vector store to search
        embedding_model: Model for generating embeddings (name or function)
        config: Default retrieval configuration
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: Optional[str] = None,
        config: Optional[RetrievalConfig] = None,
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model or "all-MiniLM-L6-v2"
        self.config = config or RetrievalConfig()

        # Initialize embedding model
        self._embedding_fn = None
        self._init_embedding_model()

        # Cache for repeated queries
        self._query_cache: Dict[str, List[RetrievedCase]] = {}
        self._cache_ttl = timedelta(minutes=5)

    def _init_embedding_model(self):
        """Initialize the embedding model."""
        try:
            from sentence_transformers import SentenceTransformer

            self._embedding_fn = SentenceTransformer(self.embedding_model)
            logger.info(f"Loaded embedding model: {self.embedding_model}")

        except ImportError:
            logger.warning(
                "sentence-transformers not installed. "
                "Embeddings must be provided explicitly."
            )
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")

    def retrieve_similar_cases(
        self,
        claim_features: Dict[str, float],
        claim_description: Optional[str] = None,
        k: Optional[int] = None,
        config: Optional[RetrievalConfig] = None,
    ) -> List[RetrievedCase]:
        """
        Retrieve similar cases for a claim.

        Args:
            claim_features: Feature dictionary for the claim
            claim_description: Optional text description of the claim
            k: Number of cases to retrieve (overrides config)
            config: Retrieval configuration (overrides instance config)

        Returns:
            List of RetrievedCase objects, sorted by relevance
        """
        # Use provided config or instance config
        retrieval_config = config or self.config
        if k is not None:
            retrieval_config.k = k

        # Generate embedding for query
        query_embedding = self._embed_claim_features(
            claim_features,
            claim_description
        )

        # Check cache
        cache_key = self._cache_key(query_embedding, retrieval_config)
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        # Retrieve based on strategy
        try:
            if retrieval_config.strategy == RetrievalStrategy.SIMILARITY:
                results = self._similarity_retrieval(query_embedding, retrieval_config)
            elif retrieval_config.strategy == RetrievalStrategy.HYBRID:
                results = self._hybrid_retrieval(query_embedding, retrieval_config)
            elif retrieval_config.strategy == RetrievalStrategy.DIVERSE:
                results = self._diverse_retrieval(query_embedding, retrieval_config)
            elif retrieval_config.strategy == RetrievalStrategy.TEMPORAL:
                results = self._temporal_retrieval(query_embedding, retrieval_config)
            else:
                results = self._similarity_retrieval(query_embedding, retrieval_config)

            # Filter by minimum similarity
            results = [
                r for r in results
                if r.similarity_score >= retrieval_config.min_similarity
            ]

            # Sort by relevance score
            results.sort(key=lambda x: x.relevance_score, reverse=True)

            # Limit to k results
            results = results[:retrieval_config.k]

            # Cache results
            self._cache_set(cache_key, results)

            return results

        except Exception as e:
            logger.error(f"Error retrieving similar cases: {e}")
            return []

    def retrieve_by_pattern(
        self,
        pattern_type: str,
        k: int = 10,
    ) -> List[RetrievedCase]:
        """
        Retrieve cases matching a specific fraud pattern.

        Args:
            pattern_type: The fraud pattern type to search for
            k: Maximum number of cases to return

        Returns:
            List of matching cases
        """
        try:
            # Use a random query embedding for pattern-based search
            # (actual similarity doesn't matter, we're filtering by pattern)
            dummy_embedding = np.zeros(self.vector_store.embedding_dim).tolist()

            filters = {"pattern_type": pattern_type}
            raw_results = self.vector_store.similarity_search(
                dummy_embedding,
                k=k,
                filters=filters,
            )

            results = []
            for case_id, similarity, metadata in raw_results:
                case = FraudCase(
                    case_id=case_id,
                    pattern_type=metadata.get("pattern_type", ""),
                    description=metadata.get("description", ""),
                    outcome=metadata.get("outcome", ""),
                    indicators=metadata.get("indicators", []),
                )
                results.append(RetrievedCase(
                    case=case,
                    similarity_score=1.0,  # Perfect match for pattern
                    relevance_score=1.0,
                    retrieval_method="pattern",
                ))

            return results[:k]

        except Exception as e:
            logger.error(f"Error retrieving by pattern: {e}")
            return []

    def retrieve_by_date_range(
        self,
        start_date: datetime,
        end_date: datetime,
        k: int = 100,
    ) -> List[RetrievedCase]:
        """
        Retrieve cases within a date range.

        Args:
            start_date: Start of date range
            end_date: End of date range
            k: Maximum number of cases to return

        Returns:
            List of cases in date range
        """
        try:
            dummy_embedding = np.zeros(self.vector_store.embedding_dim).tolist()

            # Note: Date filtering depends on vector store capabilities
            # For now, we'll retrieve and filter manually
            raw_results = self.vector_store.similarity_search(
                dummy_embedding,
                k=k,
                filters=None,
            )

            results = []
            for case_id, similarity, metadata in raw_results:
                case_date_str = metadata.get("date", "")
                if case_date_str:
                    try:
                        case_date = datetime.fromisoformat(case_date_str)
                        if start_date <= case_date <= end_date:
                            case = FraudCase(
                                case_id=case_id,
                                pattern_type=metadata.get("pattern_type", ""),
                                description=metadata.get("description", ""),
                                outcome=metadata.get("outcome", ""),
                                indicators=metadata.get("indicators", []),
                            )
                            results.append(RetrievedCase(
                                case=case,
                                similarity_score=similarity,
                                relevance_score=similarity,
                                retrieval_method="date_range",
                            ))
                    except ValueError:
                        continue

            return results

        except Exception as e:
            logger.error(f"Error retrieving by date range: {e}")
            return []

    def _embed_claim_features(
        self,
        features: Dict[str, float],
        description: Optional[str] = None,
    ) -> List[float]:
        """
        Generate embedding for claim features.

        Args:
            features: Feature dictionary
            description: Optional text description

        Returns:
            Embedding vector
        """
        if description and self._embedding_fn is not None:
            # Use text embedding
            embedding = self._embedding_fn.encode(description)
        elif self._embedding_fn is not None:
            # Convert features to text for embedding
            feature_text = self._features_to_text(features)
            embedding = self._embedding_fn.encode(feature_text)
        else:
            # Create a simple embedding from features
            embedding = self._features_to_vector(features)

        # Ensure correct dimension
        expected_dim = self.vector_store.embedding_dim
        if len(embedding) != expected_dim:
            # Pad or truncate
            if len(embedding) < expected_dim:
                embedding = np.pad(embedding, (0, expected_dim - len(embedding)))
            else:
                embedding = embedding[:expected_dim]

        return embedding.tolist()

    def _features_to_text(self, features: Dict[str, float]) -> str:
        """Convert features to text description."""
        parts = []

        # Key features
        if features.get("amount"):
            parts.append(f"Claim amount ${features['amount']:.2f}")

        if features.get("component_size"):
            parts.append(f"Network of {features['component_size']} entities")

        if features.get("cycles_involving_node", 0) > 0:
            parts.append("Part of suspicious cycles")

        if features.get("connected_to_high_fraud_shop"):
            parts.append("Connected to high-risk repair shop")

        # Risk indicators
        risk_factors = []
        if features.get("betweenness_centrality", 0) > 0.2:
            risk_factors.append("bridge node")
        if features.get("clique_size", 0) > 3:
            risk_factors.append("tight clique")
        if features.get("shared_driver_count", 0) > 2:
            risk_factors.append("shared drivers")

        if risk_factors:
            parts.append(f"Risk factors: {', '.join(risk_factors)}")

        return " | ".join(parts) if parts else "Insurance claim"

    def _features_to_vector(self, features: Dict[str, float]) -> np.ndarray:
        """Convert features to a simple vector embedding."""
        # Extract and normalize key features
        key_features = [
            features.get("amount_normalized", 0),
            features.get("component_size", 0) / 50,
            features.get("clique_size", 0) / 10,
            features.get("betweenness_centrality", 0),
            features.get("pagerank", 0),
            features.get("cycles_involving_node", 0) / 5,
            features.get("connected_to_high_fraud_shop", 0),
            features.get("shared_driver_count", 0) / 10,
            features.get("shared_vehicle_count", 0) / 10,
            features.get("clustering_coefficient", 0),
        ]

        # Pad to expected dimension
        expected_dim = self.vector_store.embedding_dim
        if len(key_features) < expected_dim:
            key_features.extend([0.0] * (expected_dim - len(key_features)))

        return np.array(key_features[:expected_dim])

    def _similarity_retrieval(
        self,
        query_embedding: List[float],
        config: RetrievalConfig,
    ) -> List[RetrievedCase]:
        """Pure similarity-based retrieval."""
        raw_results = self.vector_store.similarity_search(
            query_embedding,
            k=config.k * 2,  # Retrieve more for filtering
        )

        results = []
        for case_id, similarity, metadata in raw_results:
            # Apply outcome filter if specified
            if config.outcome_filter:
                outcome = metadata.get("outcome", "")
                if outcome not in config.outcome_filter:
                    continue

            case = FraudCase(
                case_id=case_id,
                pattern_type=metadata.get("pattern_type", ""),
                description=metadata.get("description", ""),
                outcome=metadata.get("outcome", ""),
                indicators=metadata.get("indicators", []),
            )

            # Apply pattern weights
            pattern = case.pattern_type
            weight = config.pattern_weights.get(pattern, 1.0)
            relevance = similarity * weight

            results.append(RetrievedCase(
                case=case,
                similarity_score=similarity,
                relevance_score=relevance,
                retrieval_method="similarity",
            ))

        return results

    def _hybrid_retrieval(
        self,
        query_embedding: List[float],
        config: RetrievalConfig,
    ) -> List[RetrievedCase]:
        """Hybrid retrieval combining similarity and metadata."""
        # First get similar cases
        similar_cases = self._similarity_retrieval(query_embedding, config)

        # Boost scores based on metadata
        for result in similar_cases:
            boost = 1.0

            # Boost recent cases if recency is configured
            if config.recency_days and result.case.date:
                days_old = (datetime.utcnow() - result.case.date).days
                if days_old <= config.recency_days:
                    boost *= 1.2

            # Boost high-fraud patterns
            if result.case.pattern_type in config.pattern_weights:
                boost *= config.pattern_weights[result.case.pattern_type]

            result.relevance_score = min(result.similarity_score * boost, 1.0)

        return similar_cases

    def _diverse_retrieval(
        self,
        query_embedding: List[float],
        config: RetrievalConfig,
    ) -> List[RetrievedCase]:
        """
        Diverse retrieval using Maximal Marginal Relevance (MMR).

        Balances similarity to query with diversity among results.
        """
        # Get candidate pool
        candidates = self._similarity_retrieval(query_embedding, config)

        if not candidates:
            return []

        selected = []
        query_vec = np.array(query_embedding)

        while candidates and len(selected) < config.k:
            # Find best candidate using MMR
            best_idx = 0
            best_score = -1

            for i, candidate in enumerate(candidates):
                # Relevance to query
                relevance = candidate.similarity_score

                # Diversity from selected (penalty for similarity)
                diversity_penalty = 0
                if selected:
                    # Compare to already selected cases
                    for s in selected:
                        # Simple cosine similarity proxy using similarity scores
                        overlap = min(candidate.similarity_score, s.similarity_score)
                        diversity_penalty += config.diversity_lambda * overlap

                mmr_score = relevance - diversity_penalty

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            # Add best candidate to selected
            selected.append(candidates[best_idx])
            candidates.pop(best_idx)

        return selected

    def _temporal_retrieval(
        self,
        query_embedding: List[float],
        config: RetrievalConfig,
    ) -> List[RetrievedCase]:
        """Retrieval with temporal weighting for recent cases."""
        results = self._similarity_retrieval(query_embedding, config)

        # Re-weight based on recency
        for result in results:
            if result.case.date:
                days_old = (datetime.utcnow() - result.case.date).days

                # Exponential decay over time
                recency_weight = np.exp(-days_old / 365)  # 1-year half-life

                result.relevance_score = (
                    result.similarity_score * 0.7 +
                    recency_weight * 0.3
                )
            else:
                result.relevance_score = result.similarity_score * 0.7

        results.sort(key=lambda x: x.relevance_score, reverse=True)
        return results

    def _cache_key(self, query_embedding: List[float], config: RetrievalConfig) -> str:
        """Generate cache key for query."""
        import hashlib
        key_data = f"{query_embedding[:10]}_{config.k}_{config.strategy.value}"
        return hashlib.sha256(key_data.encode()).hexdigest()

    def _get_cached(self, key: str) -> Optional[List[RetrievedCase]]:
        """Get cached results if valid."""
        if key not in self._query_cache:
            return None

        # Check age
        cached = self._query_cache[key]
        if not cached:
            return None

        age = datetime.utcnow() - cached[0].timestamp
        if age > self._cache_ttl:
            del self._query_cache[key]
            return None

        return cached

    def _cache_set(self, key: str, results: List[RetrievedCase]):
        """Cache results."""
        self._query_cache[key] = results

        # Clean old cache entries
        if len(self._query_cache) > 100:
            oldest_key = min(
                self._query_cache.keys(),
                key=lambda k: self._query_cache[k][0].timestamp
            )
            del self._query_cache[oldest_key]


def create_case_retriever(
    vector_store: Optional[VectorStore] = None,
    embedding_model: str = "all-MiniLM-L6-v2",
    **kwargs
) -> CaseRetriever:
    """
    Factory function to create a CaseRetriever.

    Args:
        vector_store: Vector store instance (created if None)
        embedding_model: Name of sentence-transformers model
        **kwargs: Additional arguments for VectorStore

    Returns:
        Initialized CaseRetriever instance
    """
    if vector_store is None:
        vector_store = VectorStore(**kwargs)
        vector_store.initialize()

    retriever = CaseRetriever(
        vector_store=vector_store,
        embedding_model=embedding_model,
    )
    return retriever
