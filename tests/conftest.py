"""
Pytest configuration and shared fixtures for Ghost Network tests.
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import Mock, patch

# Add project root to path
project_root = Path("/Users/Freelance Project/cash for crash")
sys.path.insert(0, str(project_root))


@pytest.fixture
def sample_claim_data():
    """Sample claim data for testing."""
    return {
        "claim_id": "TEST-001",
        "policy_number": "POL-TEST-001",
        "claim_date": "2024-01-15T10:30:00",
        "claim_type": "collision",
        "amount": 5000.0,
        "estimated_damage": 4500.0,
        "driver": {
            "driver_id": "DRV-TEST-001",
            "age": 35,
            "license_number": "LIC-TEST-001",
            "risk_score": 0.1,
            "claims_count": 1,
        },
        "vehicle": {
            "vehicle_id": "VEH-TEST-001",
            "vin": "VIN-TEST-001",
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
    }


@pytest.fixture
def mock_gnn_model():
    """Mock GNN model for testing."""
    model = Mock()
    wrapper = Mock()
    wrapper.model = model
    wrapper.device = "cpu"
    wrapper.predict.return_value = [0.25, 0.75, 0.15]
    return wrapper


@pytest.fixture
def mock_vector_store():
    """Mock vector store for testing."""
    with patch('backend.rag.vector_store.chromadb'):
        from backend.rag.vector_store import VectorStore
        store = VectorStore(store_type="chromadb")
        store._initialized = True
        store._collection = Mock()
        store._collection.count.return_value = 10
        return store


@pytest.fixture
def mock_llm_client():
    """Mock LLM client for testing."""
    with patch('backend.rag.explainer.OpenAI'):
        from backend.rag.explainer import RAGExplainer
        explainer = RAGExplainer(llm_provider="mock")
        return explainer
