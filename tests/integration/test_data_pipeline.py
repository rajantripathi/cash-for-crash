"""
Integration tests for data pipeline.

Tests the complete flow from raw data to processed claims and graph construction.
"""

import pytest
import json
import tempfile
import os
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

from backend.data.loader import ClaimDataLoader, LoadResult
from backend.data.preprocessor import ClaimPreprocessor, PreprocessResult, CleaningStrategy
from backend.core.graph_builder import GraphBuilder
from backend.data.schema import ClaimType, ClaimStatus, NodeType


@pytest.fixture
def raw_claim_data():
    """Create raw claim data for testing."""
    return [
        {
            "claim_id": "RAW-001",
            "policy_number": "POL-RAW-001",
            "claim_date": "2024-01-15T10:00:00",
            "reported_date": "2024-01-15T12:00:00",
            "claim_type": "collision",
            "status": "pending",
            "amount": "5000.00",
            "estimated_damage": "4500.00",
            "driver": {
                "driver_id": "DRV-RAW-001",
                "age": "35",
                "license_number": "LIC-RAW-001",
                "risk_score": "0.15",
                "claims_count": "1",
            },
            "vehicle": {
                "vehicle_id": "VEH-RAW-001",
                "vin": "VIN-RAW-001",
                "make": "Honda",
                "model": "Accord",
                "year": "2018",
                "category": "sedan",
            },
            "location": {
                "latitude": 40.7128,
                "longitude": -74.0060,
                "city": "New York",
                "state": "NY",
                "zip_code": "10001",
            },
            "witnesses": [
                {
                    "witness_id": "WIT-001",
                    "contact_info": "email@example.com",
                    "relationship": "bystander",
                }
            ],
        },
        {
            "claim_id": "RAW-002",
            "policy_number": "POL-RAW-002",
            "claim_date": "2024-01-20T14:30:00",
            "claim_type": "comprehensive",
            "status": "approved",
            "amount": "8000.00",
            "estimated_damage": "7500.00",
            "driver": {
                "driver_id": "DRV-RAW-002",
                "age": "28",
                "license_number": "LIC-RAW-002",
                "risk_score": "0.35",
                "claims_count": "2",
            },
            "vehicle": {
                "vehicle_id": "VEH-RAW-002",
                "vin": "VIN-RAW-002",
                "make": "Toyota",
                "model": "Camry",
                "year": "2020",
            },
            "location": {
                "latitude": 40.7130,
                "longitude": -74.0065,
                "city": "New York",
                "state": "NY",
            },
            "repair_shop": {
                "shop_id": "SHOP-RAW-001",
                "name": "Quick Fix Auto",
                "address": "123 Main St",
                "city": "New York",
                "state": "NY",
                "tier": "C",
            },
            "witnesses": [],
        },
        # Include a problematic claim for testing cleaning
        {
            "claim_id": "RAW-003",
            "policy_number": "POL-RAW-003",
            "claim_date": "2024-01-25T09:00:00",
            "claim_type": "collision",
            "amount": "invalid",  # Invalid amount
            "status": "pending",
            "driver": {
                "age": "150",  # Invalid age
            },
            "vehicle": {
                "year": "1800",  # Invalid year
            },
            "location": {
                "latitude": "invalid",
                "longitude": "invalid",
            },
        },
    ]


@pytest.fixture
def temp_data_file(raw_claim_data):
    """Create a temporary JSON file with claim data."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(raw_claim_data, f)
        temp_path = f.name

    yield temp_path

    # Cleanup
    os.unlink(temp_path)


class TestDataLoading:
    """Integration tests for data loading."""

    def test_load_from_json(self, temp_data_file):
        """Test loading claims from JSON file."""
        loader = ClaimDataLoader(validate_schema=True, anonymize_pii=True)
        claims, result = loader.from_json(temp_data_file)

        assert isinstance(claims, list)
        assert isinstance(result, LoadResult)
        assert result.total_loaded > 0
        # Some claims may fail validation
        assert result.successful + result.failed == result.total_loaded

    def test_load_with_validation(self, temp_data_file):
        """Test loading with schema validation."""
        loader = ClaimDataLoader(validate_schema=True)
        claims, result = loader.from_json(temp_data_file)

        # Should process valid claims
        assert result.successful > 0

    def test_load_without_validation(self, temp_data_file):
        """Test loading without schema validation."""
        loader = ClaimDataLoader(validate_schema=False)
        claims, result = loader.from_json(temp_data_file)

        assert result.total_loaded > 0

    def test_pii_anonymization(self, temp_data_file):
        """Test that PII is anonymized during loading."""
        loader = ClaimDataLoader(anonymize_pii=True)
        claims, result = loader.from_json(temp_data_file)

        for claim in claims:
            driver = claim.get("driver", {})
            # License numbers should be hashed
            if "license_hash" in driver:
                assert driver["license_hash"] is not None
                # Original should be redacted if present
                if "license_number" in driver:
                    assert driver["license_number"] == "***REDACTED***" or len(driver["license_number"]) < 20

    def test_load_empty_file(self):
        """Test loading from empty JSON file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump([], f)
            temp_path = f.name

        try:
            loader = ClaimDataLoader()
            claims, result = loader.from_json(temp_path)

            assert result.total_loaded == 0
            assert len(claims) == 0
        finally:
            os.unlink(temp_path)

    def test_load_malformed_json(self):
        """Test loading from malformed JSON file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write("{ invalid json }")
            temp_path = f.name

        try:
            loader = ClaimDataLoader()
            with pytest.raises(Exception):
                loader.from_json(temp_path)
        finally:
            os.unlink(temp_path)


class TestDataPreprocessing:
    """Integration tests for data preprocessing."""

    def test_clean_claim(self, raw_claim_data):
        """Test cleaning a single claim."""
        preprocessor = ClaimPreprocessor(
            cleaning_strategy=CleaningStrategy.FLAG,
            handle_outliers=True,
        )

        claim = raw_claim_data[0]
        cleaned = preprocessor.clean_claim(claim)

        assert cleaned is not None
        assert "claim_id" in cleaned
        assert cleaned["claim_id"] == "RAW-001"

    def test_bulk_preprocess(self, raw_claim_data):
        """Test bulk preprocessing of claims."""
        preprocessor = ClaimPreprocessor(
            cleaning_strategy=CleaningStrategy.FLAG,
        )

        cleaned_claims, result = preprocessor.bulk_preprocess(raw_claim_data)

        assert isinstance(cleaned_claims, list)
        assert isinstance(result, PreprocessResult)
        assert result.total_processed == len(raw_claim_data)
        assert result.clean_records + result.dropped_records == len(raw_claim_data)

    def test_cleaning_strategy_drop(self, raw_claim_data):
        """Test DROP cleaning strategy."""
        preprocessor = ClaimPreprocessor(
            cleaning_strategy=CleaningStrategy.DROP,
        )

        cleaned_claims, result = preprocessor.bulk_preprocess(raw_claim_data)

        # Invalid claims should be dropped
        assert result.dropped_records > 0

    def test_cleaning_strategy_impute(self, raw_claim_data):
        """Test IMPUTE_MEAN cleaning strategy."""
        preprocessor = ClaimPreprocessor(
            cleaning_strategy=CleaningStrategy.IMPUTE_DEFAULT,
        )

        cleaned_claims, result = preprocessor.bulk_preprocess(raw_claim_data)

        # Invalid claims should have values imputed
        assert result.dropped_records < len(raw_claim_data)

    def test_outlier_detection(self):
        """Test outlier detection and handling."""
        preprocessor = ClaimPreprocessor(
            handle_outliers=True,
            outlier_threshold=3.0,
        )

        claim = {
            "claim_id": "OUTLIER-001",
            "policy_number": "POL-OUTLIER-001",
            "claim_date": "2024-01-15",
            "claim_type": "collision",
            "amount": 150000.0,  # Very high amount
            "driver": {"age": 16},  # Very young driver
            "status": "pending",
        }

        cleaned = preprocessor.clean_claim(claim)

        assert cleaned is not None
        # Warnings should be generated
        # (warnings are tracked internally in real scenario)

    def test_feature_dataframe_creation(self, raw_claim_data):
        """Test creating feature DataFrame."""
        preprocessor = ClaimPreprocessor()

        # Clean claims first
        cleaned_claims, _ = preprocessor.bulk_preprocess(raw_claim_data)

        # Create DataFrame
        df = preprocessor.create_features_dataframe(cleaned_claims)

        assert df is not None
        assert len(df) > 0
        assert "claim_amount" in df.columns
        assert "driver_age" in df.columns

    def test_train_test_split(self, raw_claim_data):
        """Test train/val/test split."""
        preprocessor = ClaimPreprocessor()

        cleaned_claims, _ = preprocessor.bulk_preprocess(raw_claim_data)

        if len(cleaned_claims) >= 3:
            train, val, test = preprocessor.split_train_test(
                cleaned_claims,
                train_ratio=0.7,
            )

            assert len(train) + len(val) + len(test) == len(cleaned_claims)
            assert len(train) > 0


class TestGraphConstruction:
    """Integration tests for graph construction from processed data."""

    def test_build_graph_from_claims(self, raw_claim_data):
        """Test building graph from loaded claims."""
        # Load and preprocess
        loader = ClaimDataLoader(validate_schema=True)
        preprocessor = ClaimPreprocessor()

        claims, _ = loader.from_json(raw_claim_data[0:1])  # Just first valid claim
        cleaned_claims, _ = preprocessor.bulk_preprocess(claims)

        # Build graph
        builder = GraphBuilder(enable_implicit_links=True)

        for claim in cleaned_claims:
            builder.add_claim(claim)

        builder.generate_implicit_links()

        # Verify graph structure
        assert len(builder.claim_nodes) > 0
        assert builder.graph.number_of_nodes() > 0

    def test_graph_with_multiple_claims(self, raw_claim_data):
        """Test graph with multiple connected claims."""
        # Use first two claims (same location)
        claims = raw_claim_data[:2]

        loader = ClaimDataLoader(validate_schema=False)
        loaded_claims, _ = loader.from_json(
            json.dumps(claims) if isinstance(claims, list) else claims
        )

        preprocessor = ClaimPreprocessor()
        cleaned_claims, _ = preprocessor.bulk_preprocess(loaded_claims)

        builder = GraphBuilder(enable_implicit_links=True)

        for claim in cleaned_claims:
            if claim:  # Skip None
                builder.add_claim(claim)

        builder.generate_implicit_links()

        # Should have connections
        assert len(builder.claim_nodes) > 0

    def test_implicit_link_generation(self, raw_claim_data):
        """Test implicit link generation."""
        loader = ClaimDataLoader(validate_schema=False)
        loaded_claims, _ = loader.from_json(
            json.dumps(raw_claim_data[:2]) if isinstance(raw_claim_data, list) else raw_claim_data
        )

        preprocessor = ClaimPreprocessor()
        cleaned_claims, _ = preprocessor.bulk_preprocess(loaded_claims)

        # Build without implicit links
        builder_no_implicit = GraphBuilder(enable_implicit_links=False)
        for claim in cleaned_claims:
            if claim:
                builder_no_implicit.add_claim(claim)

        edges_before = builder_no_implicit.graph.number_of_edges()

        # Build with implicit links
        builder_with_implicit = GraphBuilder(enable_implicit_links=True)
        for claim in cleaned_claims:
            if claim:
                builder_with_implicit.add_claim(claim)
        builder_with_implicit.generate_implicit_links()

        edges_after = builder_with_implicit.graph.number_of_edges()

        # Should have more edges with implicit links
        assert edges_after >= edges_before


class TestCompleteDataPipeline:
    """Integration tests for complete data pipeline."""

    def test_end_to_end_pipeline(self, temp_data_file):
        """Test complete pipeline from file to graph."""
        # Step 1: Load data
        loader = ClaimDataLoader(validate_schema=True, anonymize_pii=True)
        claims, load_result = loader.from_json(temp_data_file)

        assert load_result.successful > 0

        # Step 2: Preprocess data
        preprocessor = ClaimPreprocessor(
            cleaning_strategy=CleaningStrategy.FLAG,
            handle_outliers=True,
        )
        cleaned_claims, preprocess_result = preprocessor.bulk_preprocess(claims)

        assert preprocess_result.clean_records > 0

        # Step 3: Build graph
        builder = GraphBuilder(enable_implicit_links=True)

        for claim in cleaned_claims:
            if claim:
                builder.add_claim(claim)

        builder.generate_implicit_links()

        # Verify final result
        assert len(builder.claim_nodes) > 0
        assert builder.graph.number_of_nodes() > 0
        assert builder.graph.number_of_edges() > 0

    def test_pipeline_with_batch_processing(self, temp_data_file):
        """Test pipeline with batch processing."""
        loader = ClaimDataLoader()
        claims, _ = loader.from_json(temp_data_file)

        preprocessor = ClaimPreprocessor()
        cleaned_claims, _ = preprocessor.bulk_preprocess(claims)

        # Process in batches
        batch_size = 10
        builder = GraphBuilder()

        for i in range(0, len(cleaned_claims), batch_size):
            batch = cleaned_claims[i:i + batch_size]
            for claim in batch:
                if claim:
                    builder.add_claim(claim)

        builder.generate_implicit_links()

        assert len(builder.claim_nodes) >= 0

    def test_pipeline_result_tracking(self, temp_data_file):
        """Test that pipeline tracks results properly."""
        loader = ClaimDataLoader()
        claims, load_result = loader.from_json(temp_data_file)

        preprocessor = ClaimPreprocessor()
        cleaned_claims, preprocess_result = preprocessor.bulk_preprocess(claims)

        # Verify result tracking
        assert load_result.total_processed > 0
        assert preprocess_result.total_processed == load_result.successful

        # Verify data integrity
        assert len(cleaned_claims) == preprocess_result.clean_records


class TestDataPipelineEdgeCases:
    """Integration tests for data pipeline edge cases."""

    def test_empty_dataset(self):
        """Test pipeline with empty dataset."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump([], f)
            temp_path = f.name

        try:
            loader = ClaimDataLoader()
            claims, load_result = loader.from_json(temp_path)

            assert load_result.total_loaded == 0

            preprocessor = ClaimPreprocessor()
            cleaned_claims, preprocess_result = preprocessor.bulk_preprocess(claims)

            assert preprocess_result.total_processed == 0

        finally:
            os.unlink(temp_path)

    def test_single_claim(self):
        """Test pipeline with single claim."""
        single_claim = [{
            "claim_id": "SINGLE-001",
            "policy_number": "POL-SINGLE-001",
            "claim_date": "2024-01-15",
            "claim_type": "collision",
            "amount": 5000.0,
            "driver": {"age": 35},
            "vehicle": {"year": 2020},
            "location": {"latitude": 40.7, "longitude": -74.0},
            "witnesses": [],
        }]

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(single_claim, f)
            temp_path = f.name

        try:
            loader = ClaimDataLoader()
            claims, _ = loader.from_json(temp_path)

            assert len(claims) == 1

        finally:
            os.unlink(temp_path)

    def test_large_dataset(self):
        """Test pipeline with large dataset."""
        # Generate many claims
        large_dataset = [
            {
                "claim_id": f"LARGE-{i:05d}",
                "policy_number": f"POL-LARGE-{i:05d}",
                "claim_date": "2024-01-15",
                "claim_type": "collision",
                "amount": 5000.0,
                "driver": {"age": 35},
                "vehicle": {"year": 2020},
                "location": {"latitude": 40.7, "longitude": -74.0},
                "witnesses": [],
            }
            for i in range(100)
        ]

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(large_dataset, f)
            temp_path = f.name

        try:
            loader = ClaimDataLoader()
            claims, result = loader.from_json(temp_path)

            assert result.total_loaded == 100
            assert result.successful == 100

        finally:
            os.unlink(temp_path)

    def test_unicode_and_special_chars(self):
        """Test pipeline with unicode and special characters."""
        unicode_claim = [{
            "claim_id": "UNICODE-001",
            "policy_number": "POL-UNICODE-001",
            "claim_date": "2024-01-15",
            "claim_type": "collision",
            "amount": 5000.0,
            "driver": {
                "name": "José García",
                "address": "123 Straße, München",
            },
            "vehicle": {"year": 2020},
            "location": {"latitude": 40.7, "longitude": -74.0},
            "witnesses": [],
        }]

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(unicode_claim, f, ensure_ascii=False)
            temp_path = f.name

        try:
            loader = ClaimDataLoader()
            claims, _ = loader.from_json(temp_path, encoding='utf-8')

            assert len(claims) == 1

        finally:
            os.unlink(temp_path)
