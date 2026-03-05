"""
Integration tests for RAG (Retrieval-Augmented Generation) pipeline.

Tests the complete flow from case indexing to explanation generation.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from backend.rag.vector_store import VectorStore, FraudCase
from backend.rag.retriever import CaseRetriever, RetrievedCase, RetrievalConfig
from backend.rag.explainer import RAGExplainer, ExplanationResult, LLMProvider


@pytest.fixture
def sample_fraud_cases():
    """Create sample fraud cases for testing."""
    return [
        FraudCase(
            case_id="FC-001",
            pattern_type="staged_accident",
            description="Multiple claims from same location within short timeframe",
            outcome="denied",
            indicators=["multiple_claims_same_location", "witness_inconsistencies"],
            claim_features={"amount": 15000, "location_claims": 5},
            network_summary={"component_size": 10},
            date="2024-01-01",
            region="northeast",
            amount=15000,
            metadata={"investigator": "Agent Smith"},
        ),
        FraudCase(
            case_id="FC-002",
            pattern_type="repair_shop_fraud",
            description="Excessive billing from C-tier repair shop",
            outcome="denied",
            indicators=["high_amount", "c_tier_shop", "inconsistent_damage"],
            claim_features={"amount": 25000, "shop_tier": "C"},
            network_summary={"high_fraud_shop": 1},
            date="2024-01-15",
            region="midwest",
            amount=25000,
            metadata={"investigator": "Agent Johnson"},
        ),
        FraudCase(
            case_id="FC-003",
            pattern_type="false_injury",
            description="Delayed medical reporting with vague injury description",
            outcome="denied",
            indicators=["delayed_medical_reporting", "vague_injury"],
            claim_features={"amount": 8000, "injury_type": "soft_tissue"},
            network_summary={"component_size": 3},
            date="2024-02-01",
            region="west",
            amount=8000,
            metadata={"investigator": "Agent Williams"},
        ),
    ]


@pytest.fixture
def sample_embeddings():
    """Create sample embeddings for testing."""
    # Create random embeddings normalized to unit length
    embeddings = []
    for _ in range(3):
        vec = np.random.randn(384)
        vec = vec / np.linalg.norm(vec)
        embeddings.append(vec.tolist())
    return embeddings


@pytest.fixture
def mock_vector_store(sample_fraud_cases, sample_embeddings):
    """Create a mock vector store with sample data."""
    with patch('backend.rag.vector_store.chromadb'):
        store = VectorStore(store_type="chromadb", collection_name="test_cases")
        store._initialized = True
        store._collection = Mock()

        # Mock count
        store._collection.count.return_value = len(sample_fraud_cases)

        # Mock query results
        def mock_query(query_embeddings, n_results, where=None):
            results = {
                "ids": [[case.case_id for case in sample_fraud_cases[:n_results]]],
                "distances": [[0.1, 0.2, 0.3][:n_results]],
                "metadatas": [[{
                    "case_id": case.case_id,
                    "pattern_type": case.pattern_type,
                    "description": case.description,
                    "outcome": case.outcome,
                    "indicators": ",".join(case.indicators),
                } for case in sample_fraud_cases[:n_results]]],
                "documents": [[case.description for case in sample_fraud_cases[:n_results]]],
            }
            return results

        store._collection.query.side_effect = mock_query

        # Mock add
        store._collection.add.return_value = None

        # Mock get
        def mock_get(ids=None, where=None):
            if ids:
                cases = [c for c in sample_fraud_cases if c.case_id in ids]
            else:
                cases = sample_fraud_cases

            return {
                "ids": [c.case_id for c in cases],
                "metadatas": [{
                    "case_id": c.case_id,
                    "pattern_type": c.pattern_type,
                    "description": c.description,
                } for c in cases],
            }

        store._collection.get.side_effect = mock_get

        return store


@pytest.fixture
def case_retriever(mock_vector_store):
    """Create a case retriever."""
    config = RetrievalConfig(top_k=3, similarity_threshold=0.5)
    return CaseRetriever(vector_store=mock_vector_store, config=config)


@pytest.fixture
def rag_explainer():
    """Create a RAG explainer with mock LLM."""
    return RAGExplainer(llm_provider=LLMProvider.MOCK)


class TestVectorStoreIntegration:
    """Integration tests for vector store."""

    def test_add_cases(self, mock_vector_store, sample_fraud_cases, sample_embeddings):
        """Test adding cases to vector store."""
        for i, case in enumerate(sample_fraud_cases):
            case_id = mock_vector_store.add_case(case, sample_embeddings[i])
            assert case_id == case.case_id or case_id is not None

    @pytest.mark.skipif(True, reason="Requires sentence-transformers")
    def test_bulk_import(self, mock_vector_store, sample_fraud_cases):
        """Test bulk import of cases."""
        # This would test actual embedding generation
        pass

    def test_search_cases(self, mock_vector_store):
        """Test searching for similar cases."""
        query_embedding = np.random.randn(384).tolist()
        results = mock_vector_store.search(query_embedding, top_k=2)

        assert len(results) <= 2
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)


class TestCaseRetrieverIntegration:
    """Integration tests for case retrieval."""

    def test_similarity_search(self, case_retriever):
        """Test similarity-based retrieval."""
        query_embedding = np.random.randn(384).tolist()
        results = case_retriever.retrieve_similar(query_embedding, top_k=2)

        assert isinstance(results, list)
        assert len(results) <= 2
        assert all(isinstance(r, RetrievedCase) for r in results)

    def test_hybrid_search(self, case_retriever):
        """Test hybrid retrieval with filters."""
        query_embedding = np.random.randn(384).tolist()
        results = case_retriever.retrieve_hybrid(
            query_embedding,
            filters={"pattern_type": "staged_accident"},
            top_k=2,
        )

        assert isinstance(results, list)

    def test_diverse_search(self, case_retriever):
        """Test diverse retrieval (MMR)."""
        query_embedding = np.random.randn(384).tolist()
        results = case_retriever.retrieve_diverse(query_embedding, top_k=3)

        assert isinstance(results, list)
        assert len(results) <= 3

    def test_temporal_search(self, case_retriever):
        """Test temporally-biased retrieval."""
        query_embedding = np.random.randn(384).tolist()
        results = case_retriever.retrieve_temporal(
            query_embedding,
            start_date="2024-01-01",
            end_date="2024-01-31",
            top_k=2,
        )

        assert isinstance(results, list)

    def test_retrieval_with_metadata(self, case_retriever):
        """Test retrieval respects metadata configuration."""
        config = RetrievalConfig(top_k=2, include_metadata=True)
        case_retriever.config = config

        query_embedding = np.random.randn(384).tolist()
        results = case_retriever.retrieve_similar(query_embedding)

        # Results should include metadata
        if results:
            assert hasattr(results[0], 'case')


class TestRAGExplainerIntegration:
    """Integration tests for RAG explanation generation."""

    def test_generate_explanation_mock(self, rag_explainer, case_retriever):
        """Test explanation generation with mock LLM."""
        query_embedding = np.random.randn(384).tolist()
        similar_cases = case_retriever.retrieve_similar(query_embedding, top_k=2)

        result = rag_explainer.generate_explanation(
            claim_id="TEST-001",
            fraud_probability=0.75,
            similar_cases=similar_cases,
            features={"component_size": 15, "amount": 12000},
        )

        assert isinstance(result, ExplanationResult)
        assert len(result.explanation) > 0
        assert 0 <= result.confidence <= 1
        assert result.model_used == "mock"

    def test_explanation_with_high_risk(self, rag_explainer, case_retriever):
        """Test explanation for high-risk claim."""
        query_embedding = np.random.randn(384).tolist()
        similar_cases = case_retriever.retrieve_similar(query_embedding)

        result = rag_explainer.generate_explanation(
            claim_id="HIGH-RISK-001",
            fraud_probability=0.85,
            similar_cases=similar_cases,
            features={"cycles_involving_node": 3, "amount": 25000},
        )

        assert isinstance(result, ExplanationResult)
        # High risk should be reflected in explanation
        assert "HIGH" in rag_explainer._probability_to_risk(0.85)

    def test_explanation_with_low_risk(self, rag_explainer, case_retriever):
        """Test explanation for low-risk claim."""
        query_embedding = np.random.randn(384).tolist()
        similar_cases = case_retriever.retrieve_similar(query_embedding)

        result = rag_explainer.generate_explanation(
            claim_id="LOW-RISK-001",
            fraud_probability=0.03,
            similar_cases=similar_cases,
            features={"component_size": 2, "amount": 2000},
        )

        assert isinstance(result, ExplanationResult)
        # Low risk should be reflected
        assert "LOW" in rag_explainer._probability_to_risk(0.03)

    def test_investigation_brief(self, rag_explainer, case_retriever):
        """Test investigation brief generation."""
        query_embedding = np.random.randn(384).tolist()
        similar_cases = case_retriever.retrieve_similar(query_embedding)

        brief = rag_explainer.generate_investigation_brief(
            claim_id="BRIEF-001",
            fraud_probability=0.65,
            similar_cases=similar_cases,
            features={"connected_to_high_fraud_shop": 1},
            network_summary={"component_size": 8},
        )

        assert isinstance(brief, str)
        assert len(brief) > 0
        assert "BRIEF-001" in brief
        assert "INVESTIGATION BRIEF" in brief

    def test_explanation_with_no_similar_cases(self, rag_explainer):
        """Test explanation when no similar cases found."""
        result = rag_explainer.generate_explanation(
            claim_id="NO-MATCH-001",
            fraud_probability=0.50,
            similar_cases=[],
            features={"component_size": 1},
        )

        assert isinstance(result, ExplanationResult)
        # Should still generate an explanation
        assert len(result.explanation) > 0


class TestFullRAGPipeline:
    """Integration tests for complete RAG pipeline."""

    def test_index_and_retrieve(self, mock_vector_store, case_retriever, sample_fraud_cases, sample_embeddings):
        """Test indexing cases and retrieving them."""
        # Index cases
        for i, case in enumerate(sample_fraud_cases):
            mock_vector_store.add_case(case, sample_embeddings[i])

        # Retrieve
        query_embedding = sample_embeddings[0]
        results = case_retriever.retrieve_similar(query_embedding, top_k=2)

        assert isinstance(results, list)

    def test_end_to_end_explanation(self, mock_vector_store, rag_explainer, sample_fraud_cases, sample_embeddings):
        """Test complete pipeline from case to explanation."""
        # Index cases
        for i, case in enumerate(sample_fraud_cases):
            mock_vector_store.add_case(case, sample_embeddings[i])

        # Create retriever
        retriever = CaseRetriever(vector_store=mock_vector_store)

        # Retrieve similar cases
        query_embedding = sample_embeddings[0]
        similar_cases = retriever.retrieve_similar(query_embedding)

        # Generate explanation
        result = rag_explainer.generate_explanation(
            claim_id="PIPELINE-001",
            fraud_probability=0.70,
            similar_cases=similar_cases,
            features={"amount": 15000, "high_fraud_shop": 1},
        )

        assert isinstance(result, ExplanationResult)
        assert len(result.explanation) > 0
        assert result.similar_cases is not None

    def test_pipeline_with_filters(self, mock_vector_store, case_retriever, sample_fraud_cases, sample_embeddings):
        """Test pipeline with result filtering."""
        # Index cases
        for i, case in enumerate(sample_fraud_cases):
            mock_vector_store.add_case(case, sample_embeddings[i])

        # Retrieve with filters
        query_embedding = sample_embeddings[0]
        results = case_retriever.retrieve_hybrid(
            query_embedding,
            filters={"region": "northeast"},
            top_k=2,
        )

        assert isinstance(results, list)

    def test_multi_query_retrieval(self, mock_vector_store, case_retriever):
        """Test retrieving for multiple queries."""
        queries = [np.random.randn(384).tolist() for _ in range(3)]

        all_results = []
        for query in queries:
            results = case_retriever.retrieve_similar(query, top_k=2)
            all_results.append(results)

        assert len(all_results) == 3
        assert all(isinstance(r, list) for r in all_results)


class TestRAGEdgeCases:
    """Integration tests for RAG edge cases."""

    def test_empty_vector_store(self, rag_explainer):
        """Test behavior with empty vector store."""
        result = rag_explainer.generate_explanation(
            claim_id="EMPTY-001",
            fraud_probability=0.30,
            similar_cases=[],
            features={},
        )

        assert isinstance(result, ExplanationResult)
        # Should use fallback explanation
        assert len(result.explanation) > 0

    def test_very_long_description(self, rag_explainer, case_retriever):
        """Test handling of very long case descriptions."""
        long_description = "Fraud " * 100
        long_case = RetrievedCase(
            case=FraudCase(
                case_id="LONG-001",
                pattern_type="other",
                description=long_description,
                outcome="denied",
                indicators=[],
            ),
            similarity_score=0.9,
            relevance_score=0.9,
            retrieval_method="similarity",
        )

        result = rag_explainer.generate_explanation(
            claim_id="TEST-001",
            fraud_probability=0.50,
            similar_cases=[long_case],
            features={},
        )

        assert isinstance(result, ExplanationResult)

    def test_special_characters_in_description(self, rag_explainer, case_retriever):
        """Test handling of special characters."""
        special_case = RetrievedCase(
            case=FraudCase(
                case_id="SPECIAL-001",
                pattern_type="other",
                description="Fraud with special chars: <>&\"'\\n\\t",
                outcome="denied",
                indicators=[],
            ),
            similarity_score=0.8,
            relevance_score=0.8,
            retrieval_method="similarity",
        )

        result = rag_explainer.generate_explanation(
            claim_id="TEST-001",
            fraud_probability=0.50,
            similar_cases=[special_case],
            features={},
        )

        assert isinstance(result, ExplanationResult)

    def test_extreme_probabilities(self, rag_explainer, case_retriever):
        """Test handling of extreme probability values."""
        query_embedding = np.random.randn(384).tolist()
        similar_cases = case_retriever.retrieve_similar(query_embedding)

        # Very high probability
        result_high = rag_explainer.generate_explanation(
            claim_id="EXTREME-001",
            fraud_probability=0.99,
            similar_cases=similar_cases,
            features={},
        )
        assert isinstance(result_high, ExplanationResult)

        # Very low probability
        result_low = rag_explainer.generate_explanation(
            claim_id="EXTREME-002",
            fraud_probability=0.01,
            similar_cases=similar_cases,
            features={},
        )
        assert isinstance(result_low, ExplanationResult)

        # Edge case: exactly 0.5
        result_mid = rag_explainer.generate_explanation(
            claim_id="EXTREME-003",
            fraud_probability=0.50,
            similar_cases=similar_cases,
            features={},
        )
        assert isinstance(result_mid, ExplanationResult)
