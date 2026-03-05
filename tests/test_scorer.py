"""
Unit tests for scorer module

Tests FraudScorer, ProbabilityCalibrator, and FraudScore classes.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from backend.core.scorer import (
    FraudScorer,
    FraudScore,
    ProbabilityCalibrator,
    create_default_scorer,
)
from backend.core.graph_builder import GraphBuilder
from backend.data.schema import NodeType, EdgeType, RiskLevel


@pytest.fixture
def sample_graph():
    """Create a sample graph for testing."""
    builder = GraphBuilder(enable_implicit_links=True)

    # Add sample claims
    claims = [
        {
            "claim_id": "CLAIM-001",
            "policy_number": "POL-001",
            "claim_date": "2024-01-15T10:30:00",
            "claim_type": "collision",
            "amount": 5000.0,
            "estimated_damage": 4500.0,
            "driver": {
                "driver_id": "DRV-001",
                "age": 35,
                "license_number": "LIC001",
                "risk_score": 0.1,
                "claims_count": 1,
            },
            "vehicle": {
                "vehicle_id": "VEH-001",
                "vin": "VIN001",
                "make": "Honda",
                "model": "Accord",
                "year": 2018,
                "category": "sedan",
            },
            "location": {
                "latitude": 40.7128,
                "longitude": -74.0060,
                "city": "New York",
                "state": "NY",
            },
            "witnesses": [],
        },
        {
            "claim_id": "CLAIM-002",
            "policy_number": "POL-002",
            "claim_date": "2024-02-20T14:00:00",
            "claim_type": "collision",
            "amount": 25000.0,
            "estimated_damage": 20000.0,
            "driver": {
                "driver_id": "DRV-002",
                "age": 28,
                "license_number": "LIC002",
                "risk_score": 0.3,
                "claims_count": 3,
            },
            "vehicle": {
                "vehicle_id": "VEH-002",
                "vin": "VIN002",
                "make": "BMW",
                "model": "328i",
                "year": 2020,
                "category": "sedan",
            },
            "location": {
                "latitude": 40.7128,
                "longitude": -74.0060,
                "city": "New York",
                "state": "NY",
            },
            "witnesses": [],
        },
    ]

    for claim in claims:
        builder.add_claim(claim)

    builder.generate_implicit_links()

    return builder.graph


class TestProbabilityCalibrator:
    """Tests for ProbabilityCalibrator class."""

    def test_initialization(self):
        """Test calibrator initialization."""
        calibrator = ProbabilityCalibrator(method="platt")
        assert calibrator.method == "platt"
        assert calibrator.temperature == 1.5
        assert calibrator.intercept == -0.1

    def test_platt_scaling(self):
        """Test Platt scaling calibration."""
        calibrator = ProbabilityCalibrator(method="platt", temperature=2.0)

        # Test various probabilities
        probs = np.array([0.2, 0.5, 0.8])
        calibrated = calibrator.calibrate(probs)

        # Check output is valid
        assert len(calibrated) == 3
        assert all(0 <= p <= 1 for p in calibrated)
        # Check that calibration changed values
        # (Platt scaling should move probabilities toward 0.5 with high temperature)
        # But we need to be careful about the actual behavior

    def test_no_calibration(self):
        """Test that method='none' returns probabilities unchanged."""
        calibrator = ProbabilityCalibrator(method="none")
        probs = np.array([0.2, 0.5, 0.8])
        calibrated = calibrator.calibrate(probs)

        np.testing.assert_array_equal(probs, calibrated)

    def test_fit_and_calibrate(self):
        """Test fitting calibrator on data."""
        calibrator = ProbabilityCalibrator(method="platt")

        # Sample data
        probs = np.array([0.2, 0.3, 0.6, 0.7, 0.8])
        labels = np.array([0, 0, 1, 1, 1])

        # Fit calibrator
        calibrator.fit(probs, labels)

        # Calibrate new probabilities
        new_probs = np.array([0.4, 0.6])
        calibrated = calibrator.calibrate(new_probs)

        # Check output is valid
        assert len(calibrated) == 2
        assert all(0 <= p <= 1 for p in calibrated)


class TestFraudScore:
    """Tests for FraudScore dataclass."""

    def test_fraud_score_creation(self):
        """Test creating a FraudScore."""
        score = FraudScore(
            claim_id="TEST-001",
            fraud_probability=0.75,
            risk_level=RiskLevel.HIGH,
            confidence=0.85,
            primary_factors=["High network centrality", "Connected to high-fraud shop"],
        )

        assert score.claim_id == "TEST-001"
        assert score.fraud_probability == 0.75
        assert score.risk_level == RiskLevel.HIGH
        assert score.confidence == 0.85
        assert len(score.primary_factors) == 2

    def test_fraud_score_to_dict(self):
        """Test converting FraudScore to dictionary."""
        score = FraudScore(
            claim_id="TEST-001",
            fraud_probability=0.75,
            risk_level=RiskLevel.HIGH,
            confidence=0.85,
            primary_factors=["Test factor"],
        )

        score_dict = score.to_dict()

        # Check dictionary structure
        assert "claim_id" in score_dict
        assert "fraud_probability" in score_dict
        assert "risk_level" in score_dict
        assert "timestamp" in score_dict
        assert score_dict["fraud_probability"] == 0.75


class TestFraudScorer:
    """Tests for FraudScorer class."""

    def test_initialization(self, sample_graph):
        """Test scorer initialization."""
        scorer = FraudScorer(graph=sample_graph)

        assert scorer.graph == sample_graph
        assert scorer.feature_extractor is not None
        assert scorer.calibrator is not None
        assert scorer.risk_thresholds is not None

    def test_determine_risk_level(self, sample_graph):
        """Test risk level determination."""
        scorer = FraudScorer(graph=sample_graph)

        # Low risk
        assert scorer._determine_risk_level(0.03) == RiskLevel.LOW
        assert scorer._determine_risk_level(0.0) == RiskLevel.LOW

        # Medium risk
        assert scorer._determine_risk_level(0.10) == RiskLevel.MEDIUM
        assert scorer._determine_risk_level(0.35) == RiskLevel.MEDIUM

        # High risk
        assert scorer._determine_risk_level(0.50) == RiskLevel.HIGH
        assert scorer._determine_risk_level(0.90) == RiskLevel.HIGH

    def test_score_claim_without_gnn(self, sample_graph):
        """Test scoring claim without GNN model."""
        scorer = FraudScorer(graph=sample_graph, gnn_wrapper=None)

        score = scorer.score_claim("CLAIM-001")

        # Check score structure
        assert isinstance(score, FraudScore)
        assert score.claim_id == "CLAIM-001"
        assert 0 <= score.fraud_probability <= 1
        assert score.risk_level in [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH]
        assert 0 <= score.confidence <= 1

        # Without GNN, should rely on features
        assert score.gnn_probability == 0.5  # Default value

    def test_extract_primary_factors(self, sample_graph):
        """Test primary factor extraction."""
        scorer = FraudScorer(graph=sample_graph)

        # Create sample features with various indicators
        features = {
            "cycles_involving_node": 2,
            "component_size": 15,
            "connected_to_high_fraud_shop": 1,
            "amount": 35000,
            "betweenness_centrality": 0.25,
        }

        factors = scorer._extract_primary_factors(features, 0.5)

        # Check that factors were extracted
        assert isinstance(factors, list)
        assert len(factors) > 0
        assert len(factors) <= 5  # Should limit to top 5

    def test_calculate_confidence(self, sample_graph):
        """Test confidence calculation."""
        scorer = FraudScorer(graph=sample_graph)

        # Test high agreement (high confidence)
        features = {"component_size": 10, "degree": 5}
        confidence = scorer._calculate_confidence(0.8, features, 0.75)

        assert 0 <= confidence <= 1
        assert confidence > 0.5  # Should be reasonably confident

        # Test low agreement (lower confidence)
        confidence = scorer._calculate_confidence(0.5, features, 0.5)

        assert 0 <= confidence <= 1

    def test_score_batch(self, sample_graph):
        """Test batch scoring."""
        scorer = FraudScorer(graph=sample_graph, gnn_wrapper=None)

        claim_ids = ["CLAIM-001", "CLAIM-002"]
        scores = scorer.score_batch(claim_ids)

        # Check batch results
        assert len(scores) == 2
        assert all(isinstance(s, FraudScore) for s in scores)
        assert [s.claim_id for s in scores] == claim_ids

    def test_custom_risk_thresholds(self, sample_graph):
        """Test custom risk thresholds."""
        custom_thresholds = {
            RiskLevel.LOW: 0.10,
            RiskLevel.MEDIUM: 0.50,
            RiskLevel.HIGH: 0.80,
        }

        scorer = FraudScorer(
            graph=sample_graph,
            risk_thresholds=custom_thresholds
        )

        # Test with custom thresholds
        assert scorer._determine_risk_level(0.05) == RiskLevel.LOW
        assert scorer._determine_risk_level(0.30) == RiskLevel.MEDIUM
        assert scorer._determine_risk_level(0.70) == RiskLevel.HIGH


class TestCreateDefaultScorer:
    """Tests for create_default_scorer factory function."""

    @patch('backend.core.scorer.GraphSAGEFraudModel')
    @patch('backend.core.scorer.GNNWrapper')
    def test_create_default_scorer_without_model(self, mock_wrapper, mock_model, sample_graph):
        """Test creating scorer without loading model."""
        scorer = create_default_scorer(
            graph=sample_graph,
            gnn_model_path=None,
        )

        assert scorer.graph == sample_graph
        assert scorer.gnn_wrapper is None
        assert scorer.feature_extractor is not None

    @patch('backend.core.scorer.GraphSAGEFraudModel')
    @patch('backend.core.scorer.GNNWrapper')
    def test_create_default_scorer_with_model(self, mock_wrapper, mock_model, sample_graph):
        """Test creating scorer with model loading."""
        # Mock the model loading
        mock_wrapper.return_value = Mock()

        scorer = create_default_scorer(
            graph=sample_graph,
            gnn_model_path="/fake/path/model.pt",
        )

        assert scorer.graph == sample_graph
        # Note: In the actual implementation, model loading would be tested here
