"""
Unit tests for RAG retriever module

Tests CaseRetriever, RetrievedCase, and related classes.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timedelta

from backend.rag.retriever import (
    CaseRetriever,
    RetrievedCase,
    RetrievalStrategy,
    RetrievalConfig,
    create_case_retriever,
)
from backend.rag.vector_store import VectorStore, FraudCase


@pytest.fixture
def mock_vector_store():
    """Create a mock vector store."""
    store = Mock(spec=VectorStore)
    store.embedding_dim = 384
    store._initialized = True

    # Mock similarity search results
    store.similarity_search.return_value = [
        ("FC-001", 0.85, {"pattern_type": "staged_accident", "description": "Test case 1"}),
        ("FC-002", 0.75, {"pattern_type": "false_injury", "description": "Test case 2"}),
        ("FC-003", 0.65, {"pattern_type": "repair_shop_fraud", "description": "Test case 3"}),
    ]

    return store


@pytest.fixture
def sample_cases():
    """Create sample fraud cases."""
    return [
        FraudCase(
            case_id="FC-001",
            pattern_type="staged_accident",
            description="Staged accident case",
            outcome="denied",
            indicators=["multiple_claims_same_location"],
            claim_features={"component_size": 15},
        ),
        FraudCase(
            case_id="FC-002",
            pattern_type="false_injury",
            description="False injury case",
            outcome="denied",
            indicators=["delayed_medical_reporting"],
            claim_features={"component_size": 3},
        ),
    ]


class TestRetrievedCase:
    """Tests for RetrievedCase dataclass."""

    def test_retrieved_case_creation(self):
        """Test creating a RetrievedCase."""
        case = FraudCase(
            case_id="FC-001",
            pattern_type="staged_accident",
            description="Test",
            outcome="denied",
            indicators=[],
        )

        retrieved = RetrievedCase(
            case=case,
            similarity_score=0.85,
            relevance_score=0.90,
            retrieval_method="similarity",
        )

        assert retrieved.case.case_id == "FC-001"
        assert retrieved.similarity_score == 0.85
        assert retrieved.relevance_score == 0.90
        assert retrieved.retrieval_method == "similarity"

    def test_retrieved_case_to_dict(self):
        """Test converting RetrievedCase to dictionary."""
        case = FraudCase(
            case_id="FC-001",
            pattern_type="staged_accident",
            description="Test",
            outcome="denied",
            indicators=[],
        )

        retrieved = RetrievedCase(
            case=case,
            similarity_score=0.85,
            relevance_score=0.90,
            retrieval_method="similarity",
        )

        result_dict = retrieved.to_dict()

        assert "case" in result_dict
        assert "similarity_score" in result_dict
        assert result_dict["similarity_score"] == 0.85


class TestRetrievalConfig:
    """Tests for RetrievalConfig dataclass."""

    def test_default_config(self):
        """Test default configuration values."""
        config = RetrievalConfig()

        assert config.k == 5
        assert config.min_similarity == 0.3
        assert config.strategy == RetrievalStrategy.SIMILARITY
        assert config.diversity_lambda == 0.5

    def test_custom_config(self):
        """Test custom configuration values."""
        config = RetrievalConfig(
            k=10,
            min_similarity=0.5,
            strategy=RetrievalStrategy.DIVERSE,
            diversity_lambda=0.7,
        )

        assert config.k == 10
        assert config.min_similarity == 0.5
        assert config.strategy == RetrievalStrategy.DIVERSE
        assert config.diversity_lambda == 0.7


class TestCaseRetriever:
    """Tests for CaseRetriever class."""

    def test_initialization(self, mock_vector_store):
        """Test retriever initialization."""
        retriever = CaseRetriever(
            vector_store=mock_vector_store,
            embedding_model="test-model",
        )

        assert retriever.vector_store == mock_vector_store
        assert retriever.embedding_model == "test-model"
        assert retriever.config is not None

    @patch('backend.rag.retriever.SentenceTransformer')
    def test_retrieve_similar_cases(self, mock_model, mock_vector_store):
        """Test retrieving similar cases."""
        mock_model.return_value.encode.return_value = np.random.rand(384)

        retriever = CaseRetriever(
            vector_store=mock_vector_store,
            embedding_model="test-model",
        )

        features = {"component_size": 10, "clique_size": 3}
        results = retriever.retrieve_similar_cases(
            claim_features=features,
            claim_description="Test claim",
            k=5,
        )

        # Check results structure
        assert isinstance(results, list)
        assert len(results) <= 5
        assert all(isinstance(r, RetrievedCase) for r in results)

    @patch('backend.rag.retriever.SentenceTransformer')
    def test_retrieve_by_pattern(self, mock_model, mock_vector_store):
        """Test retrieving cases by pattern type."""
        mock_model.return_value.encode.return_value = np.random.rand(384)
        mock_vector_store.similarity_search.return_value = [
            ("FC-001", 1.0, {"pattern_type": "staged_accident", "description": "Test"}),
        ]

        retriever = CaseRetriever(
            vector_store=mock_vector_store,
            embedding_model="test-model",
        )

        results = retriever.retrieve_by_pattern("staged_accident", k=10)

        assert isinstance(results, list)
        assert all(isinstance(r, RetrievedCase) for r in results)
        if results:
            assert results[0].case.pattern_type == "staged_accident"

    @patch('backend.rag.retriever.SentenceTransformer')
    def test_cache_behavior(self, mock_model, mock_vector_store):
        """Test that query caching works."""
        mock_model.return_value.encode.return_value = np.random.rand(384)

        retriever = CaseRetriever(
            vector_store=mock_vector_store,
            embedding_model="test-model",
        )

        # Add to cache
        retriever._query_cache["test_key"] = [
            RetrievedCase(
                case=FraudCase(
                    case_id="FC-001",
                    pattern_type="test",
                    description="Test",
                    outcome="denied",
                    indicators=[],
                ),
                similarity_score=0.9,
                relevance_score=0.9,
                retrieval_method="cached",
            )
        ]

        # Should return cached results
        assert len(retriever._get_cached("test_key")) == 1

        # Clear cache
        retriever._query_cache["test_key"][0].timestamp = datetime.utcnow() - timedelta(minutes=10)
        assert retriever._get_cached("test_key") is None

    @patch('backend.rag.retriever.SentenceTransformer')
    def test_embed_claim_features(self, mock_model):
        """Test claim feature embedding."""
        mock_encoder = MagicMock()
        mock_model.return_value = mock_encoder
        mock_encoder.encode.return_value = np.random.rand(384)

        retriever = CaseRetriever(
            vector_store=Mock(),
            embedding_model="test-model",
        )

        # Test with description
        features = {"component_size": 10}
        description = "This is a test claim"
        embedding = retriever._embed_claim_features(features, description)

        assert isinstance(embedding, list)
        assert len(embedding) == 384
        mock_encoder.encode.assert_called()

    def test_features_to_text(self, mock_vector_store):
        """Test converting features to text description."""
        retriever = CaseRetriever(vector_store=mock_vector_store)

        features = {
            "amount": 15000,
            "component_size": 20,
            "cycles_involving_node": 2,
            "connected_to_high_fraud_shop": 1,
            "betweenness_centrality": 0.25,
        }

        text = retriever._features_to_text(features)

        assert isinstance(text, str)
        assert "$15,000" in text or "15000" in text
        assert "20" in text  # component size
        assert "2" in text  # cycles

    @patch('backend.rag.retriever.SentenceTransformer')
    def test_diverse_retrieval_mmr(self, mock_model, mock_vector_store):
        """Test diverse retrieval using MMR."""
        mock_model.return_value.encode.return_value = np.random.rand(384)

        retriever = CaseRetriever(
            vector_store=mock_vector_store,
            embedding_model="test-model",
        )

        config = RetrievalConfig(
            strategy=RetrievalStrategy.DIVERSE,
            k=3,
            diversity_lambda=0.5,
        )

        results = retriever.retrieve_similar_cases(
            claim_features={},
            config=config,
        )

        # Check that diverse retrieval was used
        assert isinstance(results, list)

    @patch('backend.rag.retriever.SentenceTransformer')
    def test_temporal_retrieval(self, mock_model, mock_vector_store):
        """Test temporal retrieval with recency weighting."""
        mock_model.return_value.encode.return_value = np.random.rand(384)

        retriever = CaseRetriever(
            vector_store=mock_vector_store,
            embedding_model="test-model",
        )

        config = RetrievalConfig(
            strategy=RetrievalStrategy.TEMPORAL,
            recency_days=180,
        )

        results = retriever.retrieve_similar_cases(
            claim_features={},
            config=config,
        )

        # Check temporal retrieval was executed
        assert isinstance(results, list)


class TestCreateCaseRetriever:
    """Tests for create_case_retriever factory function."""

    def test_create_with_defaults(self):
        """Test creating retriever with default settings."""
        with patch('backend.rag.retriever.VectorStore') as mock_store:
            mock_store.return_value = Mock()
            retriever = create_case_retriever()

            assert retriever.embedding_model == "all-MiniLM-L6-v2"
            mock_store.return_value.initialize.assert_called_once()

    def test_create_with_custom_model(self):
        """Test creating retriever with custom model."""
        with patch('backend.rag.retriever.VectorStore') as mock_store:
            mock_store.return_value = Mock()
            retriever = create_case_retriever(
                embedding_model="custom-model",
            )

            assert retriever.embedding_model == "custom-model"

    def test_create_with_kwargs(self):
        """Test that kwargs are passed through."""
        with patch('backend.rag.retriever.VectorStore') as mock_store:
            mock_store_instance = Mock()
            mock_store.return_value = mock_store_instance

            retriever = create_case_retriever(
                embedding_model="test-model",
                store_type="weaviate",
            )

            assert retriever.embedding_model == "test-model"
