"""
Unit tests for feature_extractor module

Tests GraphFeatureExtractor, FeatureAggregator, and GraphStatistics classes.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from backend.core.feature_extractor import (
    GraphFeatureExtractor,
    FeatureAggregator,
    GraphStatistics,
)
from backend.core.graph_builder import GraphBuilder, HeterogeneousGraph
from backend.data.schema import NodeType, EdgeType, ClaimType, ClaimStatus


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
            "repair_shop": {
                "shop_id": "SHOP-001",
                "name": "AutoFix",
                "address": "123 Main St",
                "city": "New York",
                "state": "NY",
                "tier": "B",
            },
            "witnesses": [],
        },
        {
            "claim_id": "CLAIM-002",
            "policy_number": "POL-002",
            "claim_date": "2024-02-20T14:00:00",
            "claim_type": "collision",
            "amount": 8000.0,
            "estimated_damage": 7500.0,
            "driver": {
                "driver_id": "DRV-001",  # Same driver
                "age": 35,
                "license_number": "LIC001",
                "risk_score": 0.1,
                "claims_count": 2,
            },
            "vehicle": {
                "vehicle_id": "VEH-002",
                "vin": "VIN002",
                "make": "Toyota",
                "model": "Camry",
                "year": 2019,
                "category": "sedan",
            },
            "location": {
                "latitude": 40.7130,
                "longitude": -74.0065,
                "city": "New York",
                "state": "NY",
            },
            "repair_shop": {
                "shop_id": "SHOP-001",  # Same shop
                "name": "AutoFix",
                "address": "123 Main St",
                "city": "New York",
                "state": "NY",
                "tier": "B",
            },
            "witnesses": [],
        },
        {
            "claim_id": "CLAIM-003",
            "policy_number": "POL-003",
            "claim_date": "2024-03-10T09:15:00",
            "claim_type": "comprehensive",
            "amount": 3000.0,
            "estimated_damage": 2800.0,
            "driver": {
                "driver_id": "DRV-002",
                "age": 42,
                "license_number": "LIC002",
                "risk_score": 0.05,
                "claims_count": 0,
            },
            "vehicle": {
                "vehicle_id": "VEH-003",
                "vin": "VIN003",
                "make": "Ford",
                "model": "F-150",
                "year": 2020,
                "category": "truck",
            },
            "location": {
                "latitude": 41.8781,
                "longitude": -87.6298,
                "city": "Chicago",
                "state": "IL",
            },
            "witnesses": [],
        },
    ]

    for claim in claims:
        builder.add_claim(claim)

    builder.generate_implicit_links()

    return builder.graph


class TestGraphFeatureExtractor:
    """Tests for GraphFeatureExtractor class."""

    def test_initialization(self, sample_graph):
        """Test extractor can be initialized."""
        extractor = GraphFeatureExtractor(sample_graph)
        assert extractor.graph == sample_graph
        assert extractor.feature_names is not None
        assert len(extractor.feature_names) > 30

    def test_extract_all_features(self, sample_graph):
        """Test feature extraction for a claim."""
        extractor = GraphFeatureExtractor(sample_graph)
        features = extractor.extract_all_features("CLAIM-001")

        # Check that all expected features are present
        assert "degree" in features
        assert "in_degree" in features
        assert "out_degree" in features
        assert "component_size" in features
        assert "clique_size" in features
        assert "neighbor_count" in features
        assert "amount" in features

        # Check feature values are reasonable
        assert features["degree"] >= 0
        assert 0 <= features["fraud_probability"] <= 1
        assert features["component_size"] >= 1

    def test_centrality_features(self, sample_graph):
        """Test centrality feature extraction."""
        extractor = GraphFeatureExtractor(
            sample_graph,
            compute_centrality=True
        )
        features = extractor.extract_all_features("CLAIM-001")

        # Check centrality features
        assert "degree_centrality" in features
        assert 0 <= features["degree_centrality"] <= 1
        assert "betweenness_centrality" in features
        assert 0 <= features["betweenness_centrality"] <= 1
        assert "pagerank" in features
        assert 0 <= features["pagerank"] <= 1

    def test_neighborhood_features(self, sample_graph):
        """Test neighborhood feature extraction."""
        extractor = GraphFeatureExtractor(sample_graph)
        features = extractor.extract_all_features("CLAIM-001")

        # Check neighborhood counts
        assert "neighbor_count" in features
        assert "neighbor_count_claim" in features
        assert "neighbor_count_driver" in features
        assert "neighbor_count_vehicle" in features
        assert features["neighbor_count"] >= 0

    def test_claim_specific_features(self, sample_graph):
        """Test claim-specific feature extraction."""
        extractor = GraphFeatureExtractor(sample_graph)
        features = extractor.extract_all_features("CLAIM-001")

        # Check claim-specific features
        assert "amount" in features
        assert "amount_normalized" in features
        assert features["amount"] == 5000.0

        # Check shared entities (CLAIM-001 shares driver and shop)
        assert "shared_driver_count" in features
        assert "shared_location_count" in features
        assert features["shared_driver_count"] >= 1

    def test_nonexistent_claim_raises_error(self, sample_graph):
        """Test that extracting features for non-existent claim raises error."""
        extractor = GraphFeatureExtractor(sample_graph)
        with pytest.raises(ValueError, match="not found"):
            extractor.extract_all_features("NONEXISTENT")

    def test_caching_behavior(self, sample_graph):
        """Test that expensive computations are cached."""
        extractor = GraphFeatureExtractor(
            sample_graph,
            compute_centrality=True
        )

        # First call should compute and cache
        features1 = extractor.extract_all_features("CLAIM-001")
        assert extractor._centrality_cache is not None

        # Second call should use cache
        features2 = extractor.extract_all_features("CLAIM-001")

        # Features should be identical
        for key in features1:
            assert features1[key] == features2[key]


class TestFeatureAggregator:
    """Tests for FeatureAggregator class."""

    def test_extract_batch_features(self, sample_graph):
        """Test batch feature extraction."""
        aggregator = FeatureAggregator(
            sample_graph,
            normalize_features=False,
            compute_centrality=False
        )

        claim_ids = ["CLAIM-001", "CLAIM-002", "CLAIM-003"]
        features_dict = aggregator.extract_batch_features(claim_ids)

        # Check all claims were processed
        assert len(features_dict) == 3
        assert "CLAIM-001" in features_dict
        assert "CLAIM-002" in features_dict
        assert "CLAIM-003" in features_dict

        # Check each has features
        for claim_id in claim_ids:
            assert "degree" in features_dict[claim_id]
            assert "amount" in features_dict[claim_id]

    def test_get_feature_matrix(self, sample_graph):
        """Test feature matrix generation."""
        aggregator = FeatureAggregator(
            sample_graph,
            normalize_features=False
        )

        claim_ids = ["CLAIM-001", "CLAIM-002"]
        matrix, feature_names = aggregator.get_feature_matrix(claim_ids)

        # Check matrix dimensions
        assert len(matrix) == 2
        assert len(feature_names) > 0
        assert all(len(row) == len(feature_names) for row in matrix)

    def test_normalization(self, sample_graph):
        """Test z-score normalization."""
        aggregator = FeatureAggregator(
            sample_graph,
            normalize_features=True
        )

        claim_ids = ["CLAIM-001", "CLAIM-002", "CLAIM-003"]
        features_dict = aggregator.extract_batch_features(claim_ids)

        # Check that features were normalized (approximately)
        # Amount normalization should make values more similar
        amounts = [features_dict[cid]["amount"] for cid in claim_ids]
        normalized_amounts = [features_dict[cid]["amount_normalized"] for cid in claim_ids]

        # Raw amounts vary significantly
        assert max(amounts) - min(amounts) > 1000

        # Normalized amounts should be constrained
        assert max(normalized_amounts) - min(normalized_amounts) < 10


class TestGraphStatistics:
    """Tests for GraphStatistics class."""

    def test_global_statistics(self, sample_graph):
        """Test global statistics computation."""
        stats = GraphStatistics(sample_graph)
        global_stats = stats.global_statistics()

        # Check required fields
        assert "total_nodes" in global_stats
        assert "total_edges" in global_stats
        assert "nodes_by_type" in global_stats
        assert "density" in global_stats

        # Check values are reasonable
        assert global_stats["total_nodes"] > 0
        assert global_stats["total_edges"] >= 0
        assert global_stats["density"] >= 0

    def test_component_statistics(self, sample_graph):
        """Test component statistics computation."""
        stats = GraphStatistics(sample_graph)
        components = stats.component_statistics()

        # Check at least one component exists
        assert len(components) > 0

        # Check component structure
        component = components[0]
        assert "component_id" in component
        assert "size" in component
        assert "nodes_by_type" in component
        assert component["size"] >= 1

    def test_degree_distribution(self, sample_graph):
        """Test degree distribution computation."""
        stats = GraphStatistics(sample_graph)
        degree_dist = stats.degree_distribution()

        # Check required fields
        assert "count" in degree_dist
        assert "mean" in degree_dist
        assert "min" in degree_dist
        assert "max" in degree_dist
        assert degree_dist["count"] > 0

    def test_detect_anomalies(self, sample_graph):
        """Test anomaly detection."""
        stats = GraphStatistics(sample_graph)
        anomalies = stats.detect_anomalies(threshold_std=2.0)

        # Check structure
        assert "high_degree" in anomalies
        assert "low_degree" in anomalies
        assert "high_betweenness" in anomalies
        assert "isolated" in anomalies

        # Check it's a list (possibly empty)
        assert isinstance(anomalies["high_degree"], list)
        assert isinstance(anomalies["low_degree"], list)
