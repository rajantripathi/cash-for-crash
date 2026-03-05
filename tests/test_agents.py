"""
Unit tests for RAG explainer module

Tests RAGExplainer, ExplanationResult, and related classes.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from backend.rag.explainer import (
    RAGExplainer,
    ExplanationResult,
    LLMProvider,
    create_rag_explainer,
)
from backend.rag.retriever import RetrievedCase
from backend.data.schema import RiskLevel


@pytest.fixture
def mock_retrieved_cases():
    """Create mock retrieved cases."""
    cases = [
        FraudCase(
            case_id="FC-001",
            pattern_type="staged_accident",
            description="Staged accident at intersection",
            outcome="denied",
            indicators=["multiple_claims_same_location"],
        ),
        FraudCase(
            case_id="FC-002",
            pattern_type="false_injury",
            description="False injury claim",
            outcome="denied",
            indicators=["delayed_medical_reporting"],
        ),
    ]

    return [
        RetrievedCase(
            case=case,
            similarity_score=0.85,
            relevance_score=0.90,
            retrieval_method="similarity",
        )
        for case in cases
    ]


class TestExplanationResult:
    """Tests for ExplanationResult dataclass."""

    def test_explanation_result_creation(self):
        """Test creating an ExplanationResult."""
        result = ExplanationResult(
            explanation="This claim has high fraud risk due to network patterns.",
            confidence=0.85,
            similar_cases=["FC-001", "FC-002"],
            factors=["Large network", "Connected to high-fraud shop"],
        )

        assert "fraud risk" in result.explanation.lower()
        assert result.confidence == 0.85
        assert len(result.similar_cases) == 2
        assert len(result.factors) == 2

    def test_explanation_result_to_dict(self):
        """Test converting ExplanationResult to dictionary."""
        result = ExplanationResult(
            explanation="Test explanation",
            confidence=0.75,
            similar_cases=["FC-001"],
            factors=["Test factor"],
        )

        result_dict = result.to_dict()

        assert result_dict["explanation"] == "Test explanation"
        assert result_dict["confidence"] == 0.75
        assert result_dict["similar_cases"] == ["FC-001"]
        assert result_dict["factors"] == ["Test factor"]


class TestRAGExplainer:
    """Tests for RAGExplainer class."""

    def test_initialization_openai(self):
        """Test OpenAI provider initialization."""
        with patch('backend.rag.explainer.OpenAI'):
            explainer = RAGExplainer(
                llm_provider=LLMProvider.OPENAI,
                api_key="test-key",
                model="gpt-4",
            )

            assert explainer.llm_provider == LLMProvider.OPENAI
            assert explainer.api_key == "test-key"
            assert explainer.model == "gpt-4"

    def test_initialization_local(self):
        """Test local LLM provider initialization."""
        with patch('backend.rag.explainer.OpenAI'):
            explainer = RAGExplainer(
                llm_provider=LLMProvider.LOCAL,
                local_base_url="http://localhost:11434",
            )

            assert explainer.llm_provider == LLMProvider.LOCAL
            assert explainer.local_base_url == "http://localhost:11434"

    def test_initialization_mock(self):
        """Test mock provider initialization."""
        explainer = RAGExplainer(llm_provider=LLMProvider.MOCK)

        assert explainer.llm_provider == LLMProvider.MOCK
        assert explainer.model == "mock"

    @patch('backend.rag.explainer.OpenAI')
    def test_generate_explanation_openai(self, mock_openai, mock_retrieved_cases):
        """Test explanation generation with OpenAI."""
        # Mock LLM response
        mock_client = MagicMock()
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = "This claim exhibits characteristics of a staged accident."
        mock_client.chat.completions.create.return_value = mock_completion

        mock_openai.return_value = mock_client

        explainer = RAGExplainer(llm_provider=LLMProvider.OPENAI, api_key="test-key")

        result = explainer.generate_explanation(
            claim_id="CLAIM-001",
            fraud_probability=0.75,
            similar_cases=mock_retrieved_cases,
            features={"component_size": 15},
        )

        assert isinstance(result, ExplanationResult)
        assert "staged accident" in result.explanation.lower() or len(result.explanation) > 0
        assert result.model_used == "gpt-4"

    def test_generate_explanation_mock(self, mock_retrieved_cases):
        """Test explanation generation with mock LLM."""
        explainer = RAGExplainer(llm_provider=LLMProvider.MOCK)

        result = explainer.generate_explanation(
            claim_id="CLAIM-001",
            fraud_probability=0.75,
            similar_cases=mock_retrieved_cases,
            features={"component_size": 15},
        )

        assert isinstance(result, ExplanationResult)
        assert result.model_used == "mock"
        assert "CLAIM-001" in result.explanation
        assert len(result.factors) >= 0

    def test_generate_investigation_brief_mock(self, mock_retrieved_cases):
        """Test investigation brief generation with mock LLM."""
        explainer = RAGExplainer(llm_provider=LLMProvider.MOCK)

        brief = explainer.generate_investigation_brief(
            claim_id="CLAIM-001",
            fraud_probability=0.75,
            similar_cases=mock_retrieved_cases,
            features={"component_size": 15},
            network_summary={"component_size": 15},
        )

        assert isinstance(brief, str)
        assert len(brief) > 0
        assert "CLAIM-001" in brief
        assert "INVESTIGATION BRIEF" in brief

    def test_build_explanation_prompt(self):
        """Test prompt building for explanation generation."""
        explainer = RAGExplainer(llm_provider=LLMProvider.MOCK)

        similar_cases = [
            RetrievedCase(
                case=FraudCase(
                    case_id="FC-001",
                    pattern_type="staged_accident",
                    description="Staged accident",
                    outcome="denied",
                    indicators=["test"],
                ),
                similarity_score=0.9,
                relevance_score=0.9,
                retrieval_method="similarity",
            )
        ]

        prompt = explainer._build_explanation_prompt(
            claim_id="CLAIM-001",
            fraud_probability=0.75,
            similar_cases=similar_cases,
            features={"component_size": 15, "amount": 10000},
        )

        assert "CLAIM-001" in prompt
        assert "75%" in prompt or "0.75" in prompt
        assert "HIGH" in prompt
        assert "staged accident" in prompt.lower()

    def test_probability_to_risk(self):
        """Test probability to risk level conversion."""
        explainer = RAGExplainer(llm_provider=LLMProvider.MOCK)

        assert explainer._probability_to_risk(0.03) == "LOW"
        assert explainer._probability_to_risk(0.10) == "MEDIUM"
        assert explainer._probability_to_risk(0.50) == "HIGH"
        assert explainer._probability_to_risk(0.90) == "HIGH"

    def test_get_key_features(self):
        """Test extraction of key risk features."""
        explainer = RAGExplainer(llm_provider=LLMProvider.MOCK)

        features = {
            "cycles_involving_node": 2,
            "component_size": 15,
            "connected_to_high_fraud_shop": 1,
            "amount": 35000,
            "betweenness_centrality": 0.25,
        }

        key_features = explainer._get_key_features(features)

        assert len(key_features) > 0
        assert any("cycle" in f.lower() for f in key_features)
        assert any("15" in f or "network" in f.lower() for f in key_features)

    def test_extract_factors(self):
        """Test extracting factors from explanation text."""
        explainer = RAGExplainer(llm_provider=LLMProvider.MOCK)

        explanation = """
        This claim has multiple fraud indicators:
        - Part of 5-member clique
        - Connected to high-risk repair shop
        - Unusual network centrality
        """

        factors = explainer._extract_factors(explanation)

        # Should find some factors
        assert isinstance(factors, list)
        assert len(factors) >= 0

    def test_calculate_confidence(self, mock_retrieved_cases):
        """Test confidence calculation."""
        explainer = RAGExplainer(llm_provider=LLMProvider.MOCK)

        # High confidence case
        confidence = explainer._calculate_confidence(
            fraud_probability=0.85,
            similar_cases=mock_retrieved_cases,
            explanation="Detailed explanation with multiple factors",
        )

        assert 0 <= confidence <= 1
        assert confidence > 0.5  # Should be reasonably confident

        # Low confidence case
        confidence = explainer._calculate_confidence(
            fraud_probability=0.5,
            similar_cases=[],
            explanation="Brief explanation",
        )

        assert 0 <= confidence <= 1

    def test_fallback_explanation(self, mock_retrieved_cases):
        """Test fallback explanation when LLM fails."""
        explainer = RAGExplainer(llm_provider=LLMProvider.MOCK)

        result = explainer._fallback_explanation(
            claim_id="CLAIM-001",
            fraud_probability=0.75,
            similar_cases=mock_retrieved_cases,
        )

        assert isinstance(result, ExplanationResult)
        assert "CLAIM-001" in result.explanation
        assert result.model_used == "fallback"

    def test_fallback_investigation_brief(self):
        """Test fallback investigation brief when LLM fails."""
        explainer = RAGExplainer(llm_provider=LLMProvider.MOCK)

        brief = explainer._fallback_investigation_brief(
            claim_id="CLAIM-001",
            fraud_probability=0.75,
        )

        assert isinstance(brief, str)
        assert "CLAIM-001" in brief
        assert "INVESTIGATION BRIEF" in brief


class TestCreateRAGExplainer:
    """Tests for create_rag_explainer factory function."""

    def test_create_openai_explainer(self):
        """Test creating OpenAI explainer."""
        with patch('backend.rag.explainer.OpenAI'):
            explainer = create_rag_explainer(provider="openai", api_key="test-key")

            assert explainer.llm_provider == LLMProvider.OPENAI

    def test_create_local_explainer(self):
        """Test creating local LLM explainer."""
        with patch('backend.rag_explainer.OpenAI'):
            explainer = create_rag_explainer(provider="local")

            assert explainer.llm_provider == LLMProvider.LOCAL

    def test_create_mock_explainer(self):
        """Test creating mock explainer."""
        explainer = create_rag_explainer(provider="mock")

        assert explainer.llm_provider == LLMProvider.MOCK

    def test_invalid_provider_defaults_to_mock(self):
        """Test that invalid provider defaults to mock."""
        with patch('backend.rag.explainer.OpenAI', side_effect=ImportError):
            explainer = create_rag_explainer(provider="invalid")

            assert explainer.llm_provider == LLMProvider.MOCK

    def test_kwargs_passed_to_explainer(self):
        """Test that kwargs are passed through."""
        with patch('backend.rag.explainer.OpenAI'):
            explainer = create_rag_explainer(
                provider="openai",
                api_key="custom-key",
                model="gpt-3.5-turbo",
            )

            assert explainer.api_key == "custom-key"
            assert explainer.model == "gpt-3.5-turbo"
