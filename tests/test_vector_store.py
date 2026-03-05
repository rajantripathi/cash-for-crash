"""
Unit tests for RAG vector_store module

Tests VectorStore, FraudCase, and related functions.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from backend.rag.vector_store import (
    VectorStore,
    VectorStoreType,
    FraudCase,
    create_vector_store,
)


@pytest.fixture
def sample_cases():
    """Create sample fraud cases for testing."""
    return [
        FraudCase(
            case_id="FC-001",
            pattern_type="staged_accident",
            description="Staged accident at intersection",
            outcome="denied",
            indicators=["multiple_claims_same_location", "same_parties_multiple_claims"],
            claim_features={"component_size": 15, "clique_size": 5},
            network_summary={"component_size": 15},
            date=datetime(2023, 3, 15, 10, 30),
            region="Northeast",
            amount=28500.0,
        ),
        FraudCase(
            case_id="FC-002",
            pattern_type="false_injury",
            description="False injury claim",
            outcome="denied",
            indicators=["delayed_medical_reporting", "no_police_report"],
            claim_features={"component_size": 3},
            network_summary={"component_size": 3},
            date=datetime(2023, 4, 22, 14, 15),
            region="Midwest",
            amount=45000.0,
        ),
        FraudCase(
            case_id="FC-003",
            pattern_type="repair_shop_fraud",
            description="Repair shop inflated costs",
            outcome="denied",
            indicators=["high_fraud_rate_shop", "excessive_parts_cost"],
            claim_features={"component_size": 12},
            network_summary={"component_size": 12},
            date=datetime(2023, 2, 10, 9, 0),
            region="West",
            amount=12000.0,
        ),
    ]


class TestFraudCase:
    """Tests for FraudCase dataclass."""

    def test_fraud_case_creation(self):
        """Test creating a FraudCase."""
        case = FraudCase(
            case_id="FC-001",
            pattern_type="staged_accident",
            description="Test case",
            outcome="denied",
            indicators=["test_indicator"],
        )

        assert case.case_id == "FC-001"
        assert case.pattern_type == "staged_accident"
        assert case.indicators == ["test_indicator"]

    def test_fraud_case_to_dict(self):
        """Test converting FraudCase to dictionary."""
        case = FraudCase(
            case_id="FC-001",
            pattern_type="staged_accident",
            description="Test case",
            outcome="denied",
            indicators=["test_indicator"],
            date=datetime(2023, 1, 1, 12, 0),
        )

        case_dict = case.to_dict()

        assert case_dict["case_id"] == "FC-001"
        assert case_dict["pattern_type"] == "staged_accident"
        assert case_dict["indicators"] == ["test_indicator"]
        assert case_dict["date"] == "2023-01-01T12:00:00"

    def test_fraud_case_from_dict(self):
        """Test creating FraudCase from dictionary."""
        case_dict = {
            "case_id": "FC-001",
            "pattern_type": "staged_accident",
            "description": "Test case",
            "outcome": "denied",
            "indicators": ["test_indicator"],
            "claim_features": {},
            "network_summary": {},
            "date": "2023-01-01T12:00:00",
        }

        case = FraudCase.from_dict(case_dict)

        assert case.case_id == "FC-001"
        assert case.pattern_type == "staged_accident"


class TestVectorStore:
    """Tests for VectorStore class."""

    @patch('backend.rag.vector_store.chromadb')
    def test_chromadb_initialization(self, mock_chromadb):
        """Test ChromaDB initialization."""
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_client.PersistentClient.return_value = mock_client
        mock_client.get_or_create_collection.return_value = mock_collection

        store = VectorStore(
            store_type=VectorStoreType.CHROMADB,
            collection_name="test_collection",
        )

        store.initialize()

        assert store._initialized is True
        mock_client.PersistentClient.assert_called_once()

    @patch('backend.rag.vector_store.chromadb')
    def test_add_case_chromadb(self, mock_chromadb):
        """Test adding a case to ChromaDB."""
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_client.PersistentClient.return_value = mock_client
        mock_client.get_or_create_collection.return_value = mock_collection

        store = VectorStore(
            store_type=VectorStoreType.CHROMADB,
            collection_name="test_collection",
        )
        store.initialize()

        # Add a case
        case = FraudCase(
            case_id="FC-001",
            pattern_type="staged_accident",
            description="Test case",
            outcome="denied",
            indicators=["test"],
        )
        embedding = [0.1] * 384

        case_id = store.add_case(case, embedding)

        assert case_id == "FC-001"
        mock_collection.add.assert_called_once()

    @patch('backend.rag.vector_store.chromadb')
    def test_similarity_search_chromadb(self, mock_chromadb):
        """Test similarity search in ChromaDB."""
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_client.PersistentClient.return_value = mock_client
        mock_client.get_or_create_collection.return_value = mock_collection

        # Mock query results
        mock_collection.query.return_value = {
            "ids": [["FC-001", "FC-002"]],
            "distances": [[0.3, 0.5]],
            "metadatas": [[
                {"pattern_type": "staged_accident", "outcome": "denied"},
                {"pattern_type": "false_injury", "outcome": "denied"},
            ]],
            "documents": [["Case 1", "Case 2"]],
        }

        store = VectorStore(
            store_type=VectorStoreType.CHROMADB,
            collection_name="test_collection",
        )
        store.initialize()

        results = store.similarity_search([0.1] * 384, k=2)

        assert len(results) == 2
        assert results[0][0] == "FC-001"
        assert results[0][1] > results[1][1]  # First should be more similar

    @patch('backend.rag.vector_store.chromadb')
    def test_bulk_import_chromadb(self, mock_chromadb):
        """Test bulk import to ChromaDB."""
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_client.PersistentClient.return_value = mock_client
        mock_client.get_or_create_collection.return_value = mock_collection

        store = VectorStore(
            store_type=VectorStoreType.CHROMADB,
            collection_name="test_collection",
        )
        store.initialize()

        # Create case-embedding pairs
        cases = []
        for i in range(5):
            case = FraudCase(
                case_id=f"FC-{i:03d}",
                pattern_type="test",
                description=f"Test case {i}",
                outcome="denied",
                indicators=[],
            )
            embedding = [0.1] * 384
            cases.append((case, embedding))

        imported = store.bulk_import(cases, batch_size=2)

        assert imported == 5
        # Should be called 3 times (2 + 2 + 1)
        assert mock_collection.add.call_count == 3

    @patch('backend.rag.vector_store.chromadb')
    def test_delete_case_chromadb(self, mock_chromadb):
        """Test deleting a case from ChromaDB."""
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_client.PersistentClient.return_value = mock_client
        mock_client.get_or_create_collection.return_value = mock_collection

        store = VectorStore(
            store_type=VectorStoreType.CHROMADB,
            collection_name="test_collection",
        )
        store.initialize()

        deleted = store.delete_case("FC-001")

        assert deleted is True
        mock_collection.delete.assert_called_once_with(ids=["FC-001"])

    @patch('backend.rag.vector_store.chromadb')
    def test_count_chromadb(self, mock_chromadb):
        """Test counting cases in ChromaDB."""
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_client.PersistentClient.return_value = mock_client
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_collection.count.return_value = 42

        store = VectorStore(
            store_type=VectorStoreType.CHROMADB,
            collection_name="test_collection",
        )
        store.initialize()

        count = store.count()

        assert count == 42
        mock_collection.count.assert_called_once()

    @patch('backend.rag.vector_store.chromadb')
    def test_clear_chromadb(self, mock_chromadb):
        """Test clearing all cases from ChromaDB."""
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_new_collection = MagicMock()
        mock_client.PersistentClient.return_value = mock_client
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_client.get_or_create_collection.return_value = mock_new_collection

        store = VectorStore(
            store_type=VectorStoreType.CHROMADB,
            collection_name="test_collection",
        )
        store.initialize()

        cleared = store.clear()

        assert cleared is True
        # Should delete and recreate collection
        mock_client.delete_collection.assert_called_once()
        mock_client.get_or_create_collection.assert_called()


class TestCreateVectorStore:
    """Tests for create_vector_store factory function."""

    def test_create_chromadb_store(self):
        """Test creating ChromaDB store."""
        with patch('backend.rag.vector_store.chromadb'):
            store = create_vector_store(store_type="chromadb")

            assert store.store_type == VectorStoreType.CHROMADB

    def test_create_weaviate_store(self):
        """Test creating Weaviate store."""
        with patch('backend.rag.vector_store.weaviate'):
            store = create_vector_store(store_type="weaviate")

            assert store.store_type == VectorStoreType.WEAVIATE

    def test_invalid_store_type_raises_error(self):
        """Test that invalid store type raises ValueError."""
        with pytest.raises(ValueError, match="Invalid store_type"):
            create_vector_store(store_type="invalid")

    def test_kwargs_passed_to_vector_store(self):
        """Test that kwargs are passed to VectorStore."""
        with patch('backend.rag.vector_store.chromadb'):
            store = create_vector_store(
                store_type="chromadb",
                collection_name="custom_collection",
                embedding_dim=512,
            )

            assert store.collection_name == "custom_collection"
            assert store.embedding_dim == 512
