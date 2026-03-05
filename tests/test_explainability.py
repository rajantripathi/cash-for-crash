"""
Tests for the explainability module.

Tests SHAP-based explanations for fraud detection predictions.
"""

import pytest
import numpy as np
import torch
import torch.nn as nn
from unittest.mock import Mock, patch

from backend.core.explainability import (
    FeatureContribution,
    LocalExplanation,
    GlobalFeatureImportance,
    Explainer,
    MockExplainer,
    create_explainer,
)


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self, input_dim: int = 20):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.linear(x))


@pytest.fixture
def sample_model():
    """Create a sample model for testing."""
    torch.manual_seed(42)
    return SimpleModel()


@pytest.fixture
def sample_features():
    """Create sample feature data."""
    np.random.seed(42)
    return np.random.rand(100, 20)


@pytest.fixture
def sample_claim_features():
    """Create single claim features."""
    np.random.seed(42)
    return np.random.rand(20)


class TestFeatureContribution:
    """Tests for FeatureContribution dataclass."""

    def test_to_dict(self):
        """Test conversion to dictionary."""
        fc = FeatureContribution(
            feature_name="degree_centrality",
            feature_value=0.5,
            shap_value=0.1,
            contribution_percent=15.0,
        )

        result = fc.to_dict()

        assert result["feature_name"] == "degree_centrality"
        assert result["feature_value"] == 0.5
        assert result["shap_value"] == 0.1
        assert result["contribution_percent"] == 15.0


class TestLocalExplanation:
    """Tests for LocalExplanation dataclass."""

    def test_to_dict(self):
        """Test conversion to dictionary."""
        explanation = LocalExplanation(
            claim_id="TEST-001",
            predicted_probability=0.75,
            base_value=0.5,
            feature_contributions=[
                FeatureContribution("f1", 0.5, 0.1, 10.0),
                FeatureContribution("f2", 0.3, -0.05, 5.0),
            ],
            top_factors=["High degree centrality increases fraud risk"],
            centrality_contribution=0.15,
            network_contribution=0.05,
            claim_contribution=-0.02,
        )

        result = explanation.to_dict()

        assert result["claim_id"] == "TEST-001"
        assert result["predicted_probability"] == 0.75
        assert result["base_value"] == 0.5
        assert len(result["feature_contributions"]) == 2
        assert result["centrality_contribution"] == 0.15


class TestGlobalFeatureImportance:
    """Tests for GlobalFeatureImportance dataclass."""

    def test_to_dict(self):
        """Test conversion to dictionary."""
        importance = GlobalFeatureImportance(
            feature_name="degree_centrality",
            mean_abs_shap=0.15,
            importance_rank=1,
            min_shap=-0.2,
            max_shap=0.3,
            std_shap=0.1,
        )

        result = importance.to_dict()

        assert result["feature_name"] == "degree_centrality"
        assert result["mean_abs_shap"] == 0.15
        assert result["importance_rank"] == 1
        assert result["min_shap"] == -0.2
        assert result["max_shap"] == 0.3
        assert result["std_shap"] == 0.1


class TestExplainer:
    """Tests for Explainer class."""

    def test_initialization(self, sample_model):
        """Test explainer initialization."""
        explainer = Explainer(
            sample_model,
            use_kernel_shap=True,
            background_samples=50,
        )

        assert explainer.model == sample_model
        assert explainer.use_kernel_shap is True
        assert explainer.background_samples == 50
        assert len(explainer.feature_names) == 18  # 18 features defined

    def test_model_predict(self, sample_model, sample_features):
        """Test model prediction wrapper."""
        explainer = Explainer(sample_model)
        explainer.model.eval()

        predictions = explainer._model_predict(sample_features[:10])

        # Model returns (10, 1) shape, flatten to (10,)
        predictions = predictions.flatten()
        assert predictions.shape == (10,)
        assert all(0 <= p <= 1 for p in predictions)

    @patch('backend.core.explainability.SHAP_AVAILABLE', True)
    def test_fit_with_shap(self, sample_model, sample_features):
        """Test fitting explainer with SHAP."""
        with patch('backend.core.explainability.shap') as mock_shap:
            mock_kernel_explainer = Mock()
            mock_shap.KernelExplainer.return_value = mock_kernel_explainer

            explainer = Explainer(sample_model, use_kernel_shap=True)
            explainer.fit(sample_features)

            assert explainer.background_data is not None
            assert explainer.background_data.shape[0] == 50  # Default background_samples

    @patch('backend.core.explainability.SHAP_AVAILABLE', False)
    def test_fit_without_shap(self, sample_model, sample_features):
        """Test fitting explainer without SHAP."""
        explainer = Explainer(sample_model)
        explainer.fit(sample_features)

        assert explainer.shap_available is False
        assert explainer.explainer is None

    def test_explain_local_without_shap(
        self,
        sample_model,
        sample_claim_features,
    ):
        """Test local explanation without SHAP."""
        explainer = Explainer(sample_model)
        explainer.shap_available = False

        explanation = explainer.explain_local(
            sample_claim_features,
            "TEST-001",
            0.75,
        )

        assert explanation.claim_id == "TEST-001"
        assert explanation.predicted_probability == 0.75
        assert len(explanation.feature_contributions) == 0

    @patch('backend.core.explainability.SHAP_AVAILABLE', True)
    def test_explain_local_with_shap(
        self,
        sample_model,
        sample_claim_features,
    ):
        """Test local explanation with SHAP."""
        explainer = Explainer(sample_model)

        # Mock explainer
        mock_shap_explainer = Mock()
        mock_shap_explainer.shap_values.return_value = np.random.rand(1, 20)
        mock_shap_explainer.expected_value = 0.5
        explainer.explainer = mock_shap_explainer
        explainer.shap_available = True

        explanation = explainer.explain_local(
            sample_claim_features,
            "TEST-001",
            0.75,
        )

        assert explanation.claim_id == "TEST-001"
        assert explanation.predicted_probability == 0.75
        assert len(explanation.feature_contributions) == 18  # 18 features
        assert len(explanation.top_factors) > 0

    def test_explain_global_without_shap(
        self,
        sample_model,
        sample_features,
    ):
        """Test global explanation without SHAP."""
        explainer = Explainer(sample_model)
        explainer.shap_available = False

        importance = explainer.explain_global(sample_features)

        assert importance == []

    @patch('backend.core.explainability.SHAP_AVAILABLE', True)
    def test_explain_global_with_shap(
        self,
        sample_model,
        sample_features,
    ):
        """Test global explanation with SHAP."""
        explainer = Explainer(sample_model)

        # Mock explainer
        mock_shap_values = np.random.randn(100, 20)
        mock_shap_explainer = Mock()
        mock_shap_explainer.shap_values.return_value = mock_shap_values
        explainer.explainer = mock_shap_explainer
        explainer.shap_available = True

        importance = explainer.explain_global(sample_features)

        assert len(importance) == 18  # 18 features
        assert importance[0].importance_rank == 1
        assert importance[17].importance_rank == 18

    def test_generate_top_factors(self, sample_model):
        """Test generation of human-readable factors."""
        explainer = Explainer(sample_model)

        contributions = [
            FeatureContribution("degree_centrality", 0.8, 0.15, 30.0),
            FeatureContribution("claim_amount", 0.3, -0.12, 25.0),
            FeatureContribution("component_size", 5.0, 0.08, 20.0),
        ]

        factors = explainer._generate_top_factors(contributions)

        assert len(factors) > 0
        assert any("centrality" in f.lower() for f in factors)

    def test_get_summary_plot_data_without_shap(
        self,
        sample_model,
        sample_features,
    ):
        """Test plot data generation without SHAP."""
        explainer = Explainer(sample_model)
        explainer.shap_available = False

        plot_data = explainer.get_summary_plot_data(sample_features)

        assert plot_data == {}


class TestMockExplainer:
    """Tests for MockExplainer class."""

    def test_explain_local(self, sample_model, sample_claim_features):
        """Test mock explainer local explanation."""
        explainer = MockExplainer(sample_model)

        explanation = explainer.explain_local(
            sample_claim_features,
            "TEST-001",
            0.75,
        )

        assert explanation.claim_id == "TEST-001"
        assert explanation.predicted_probability == 0.75
        assert explanation.base_value == 0.5
        # Mock explainer returns contributions sorted by absolute value
        # Should have 18 features
        assert len(explanation.feature_contributions) == 18


class TestCreateExplainer:
    """Tests for create_explainer factory function."""

    def test_create_with_shap_available(self, sample_model):
        """Test creating explainer with SHAP available."""
        with patch('backend.core.explainability.SHAP_AVAILABLE', True):
            explainer = create_explainer(sample_model, use_shap=True)

            assert isinstance(explainer, Explainer)
            assert not isinstance(explainer, MockExplainer)

    def test_create_with_shap_unavailable(self, sample_model):
        """Test creating explainer without SHAP."""
        with patch('backend.core.explainability.SHAP_AVAILABLE', False):
            explainer = create_explainer(sample_model, use_shap=True)

            assert isinstance(explainer, MockExplainer)

    def test_create_mock_explicitly(self, sample_model):
        """Test explicitly creating mock explainer."""
        explainer = create_explainer(sample_model, use_shap=False)

        assert isinstance(explainer, MockExplainer)


class TestIntegration:
    """Integration tests for explainability module."""

    def test_full_explanation_workflow(self, sample_model, sample_features):
        """Test complete workflow from fit to explain."""
        explainer = MockExplainer(sample_model)

        # Fit (no-op for mock)
        explainer.fit(sample_features)

        # Explain single prediction
        single_features = sample_features[0]
        explanation = explainer.explain_local(
            single_features,
            "TEST-001",
            0.75,
        )

        assert explanation.claim_id == "TEST-001"
        assert len(explanation.feature_contributions) == 18  # 18 features

        # Explain globally
        global_importance = explainer.explain_global(sample_features[:50])

        assert len(global_importance) == 18  # 18 features

    def test_explanation_serialization(self, sample_model, sample_claim_features):
        """Test that explanations can be serialized to JSON."""
        explainer = MockExplainer(sample_model)

        explanation = explainer.explain_local(
            sample_claim_features,
            "TEST-001",
            0.75,
        )

        # Convert to dict (should be JSON-serializable)
        explanation_dict = explanation.to_dict()

        assert "claim_id" in explanation_dict
        assert "predicted_probability" in explanation_dict
        assert "feature_contributions" in explanation_dict

        # Verify nested objects are also dicts
        for fc in explanation_dict["feature_contributions"]:
            assert isinstance(fc, dict)
            assert "feature_name" in fc
            assert "shap_value" in fc
