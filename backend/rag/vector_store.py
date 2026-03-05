"""
Vector Store Module for RAG System

Manages storage and retrieval of fraud case embeddings using ChromaDB or Weaviate.
Supports both local development (ChromaDB) and production deployments (Weaviate).
"""

import os
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)


class VectorStoreType(str, Enum):
    """Supported vector store types."""
    CHROMADB = "chromadb"
    WEAVIATE = "weaviate"


@dataclass
class FraudCase:
    """
    Represents a historical fraud case for RAG retrieval.

    Attributes:
        case_id: Unique identifier for the case
        pattern_type: Type of fraud pattern (staged accident, false injury, etc.)
        description: Human-readable case description
        outcome: Case outcome (approved, denied, investigation_required)
        indicators: List of fraud indicators observed
        claim_features: Feature vector from the claim
        network_summary: Summary of network characteristics
        date: When the case occurred
        region: Geographic region
        amount: Claim amount
        metadata: Additional case metadata
    """
    case_id: str
    pattern_type: str
    description: str
    outcome: str
    indicators: List[str] = field(default_factory=list)
    claim_features: Dict[str, float] = field(default_factory=dict)
    network_summary: Dict[str, Any] = field(default_factory=dict)
    date: Optional[datetime] = None
    region: Optional[str] = None
    amount: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "case_id": self.case_id,
            "pattern_type": self.pattern_type,
            "description": self.description,
            "outcome": self.outcome,
            "indicators": self.indicators,
            "claim_features": self.claim_features,
            "network_summary": self.network_summary,
            "date": self.date.isoformat() if self.date else None,
            "region": self.region,
            "amount": self.amount,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FraudCase":
        """Create FraudCase from dictionary."""
        return cls(
            case_id=data["case_id"],
            pattern_type=data["pattern_type"],
            description=data["description"],
            outcome=data["outcome"],
            indicators=data.get("indicators", []),
            claim_features=data.get("claim_features", {}),
            network_summary=data.get("network_summary", {}),
            date=datetime.fromisoformat(data["date"]) if data.get("date") else None,
            region=data.get("region"),
            amount=data.get("amount"),
            metadata=data.get("metadata", {}),
        )


class VectorStore:
    """
    Vector store for fraud case embeddings.

    Abstracts ChromaDB and Weaviate for storing and retrieving
    similar fraud cases based on semantic similarity.

    Args:
        store_type: Type of vector store (chromadb or weaviate)
        collection_name: Name of the collection/collection
        persist_directory: Directory for persistent storage (ChromaDB only)
        weaviate_url: URL for Weaviate instance (Weaviate only)
        embedding_dim: Dimension of embedding vectors
    """

    def __init__(
        self,
        store_type: VectorStoreType = VectorStoreType.CHROMADB,
        collection_name: str = "fraud_cases",
        persist_directory: Optional[str] = None,
        weaviate_url: Optional[str] = None,
        embedding_dim: int = 384,
    ):
        self.store_type = store_type
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.persist_directory = persist_directory or "./data/chromadb"
        self.weaviate_url = weaviate_url or os.getenv("WEAVIATE_URL", "http://localhost:8080")

        self._client = None
        self._collection = None
        self._initialized = False

    def initialize(self):
        """Initialize the vector store connection."""
        if self._initialized:
            return

        try:
            if self.store_type == VectorStoreType.CHROMADB:
                self._init_chromadb()
            elif self.store_type == VectorStoreType.WEAVIATE:
                self._init_weaviate()
            else:
                raise ValueError(f"Unsupported store type: {self.store_type}")

            self._initialized = True
            logger.info(f"Initialized {self.store_type} vector store")

        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            raise

    def _init_chromadb(self):
        """Initialize ChromaDB client and collection."""
        try:
            import chromadb
            from chromadb.config import Settings

            # Create client with persistence
            self._client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False)
            )

            # Get or create collection
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Historical fraud cases for RAG"}
            )

            logger.info(f"ChromaDB collection '{self.collection_name}' ready")

        except ImportError:
            raise ImportError(
                "ChromaDB not installed. Install with: pip install chromadb"
            )

    def _init_weaviate(self):
        """Initialize Weaviate client and collection."""
        try:
            import weaviate

            # Create client
            self._client = weaviate.Client(self.weaviate_url)

            # Check if collection exists
            collection_exists = self._client.schema.exists(self.collection_name)

            if not collection_exists:
                # Create collection schema
                self._client.schema.create_class({
                    "class": self.collection_name,
                    "description": "Historical fraud cases for RAG",
                    "properties": [
                        {
                            "name": "case_id",
                            "dataType": ["string"],
                            "description": "Unique case identifier",
                        },
                        {
                            "name": "pattern_type",
                            "dataType": ["string"],
                            "description": "Type of fraud pattern",
                        },
                        {
                            "name": "description",
                            "dataType": ["text"],
                            "description": "Case description",
                        },
                        {
                            "name": "outcome",
                            "dataType": ["string"],
                            "description": "Case outcome",
                        },
                        {
                            "name": "indicators",
                            "dataType": ["string[]"],
                            "description": "Fraud indicators observed",
                        },
                        {
                            "name": "region",
                            "dataType": ["string"],
                            "description": "Geographic region",
                        },
                        {
                            "name": "amount",
                            "dataType": ["number"],
                            "description": "Claim amount",
                        },
                        {
                            "name": "date",
                            "dataType": ["date"],
                            "description": "Case date",
                        },
                    ],
                    "vectorizer": "none",  # We'll provide our own embeddings
                })

                logger.info(f"Created Weaviate class '{self.collection_name}'")
            else:
                logger.info(f"Weaviate class '{self.collection_name}' exists")

        except ImportError:
            raise ImportError(
                "Weaviate client not installed. Install with: pip install weaviate-client"
            )

    def add_case(
        self,
        case: FraudCase,
        embedding: List[float],
    ) -> str:
        """
        Add a fraud case to the vector store.

        Args:
            case: The fraud case to store
            embedding: The embedding vector for the case

        Returns:
            The ID of the added case

        Raises:
            RuntimeError: If vector store not initialized
        """
        if not self._initialized:
            self.initialize()

        try:
            if self.store_type == VectorStoreType.CHROMADB:
                return self._add_case_chromadb(case, embedding)
            else:
                return self._add_case_weaviate(case, embedding)

        except Exception as e:
            logger.error(f"Error adding case {case.case_id}: {e}")
            raise

    def _add_case_chromadb(
        self,
        case: FraudCase,
        embedding: List[float],
    ) -> str:
        """Add case to ChromaDB."""
        # Prepare metadata
        metadata = {
            "case_id": case.case_id,
            "pattern_type": case.pattern_type,
            "outcome": case.outcome,
            "region": case.region or "unknown",
            "amount": case.amount or 0.0,
            "date": case.date.isoformat() if case.date else "",
        }

        # Add to collection
        self._collection.add(
            ids=[case.case_id],
            embeddings=[embedding],
            documents=[case.description],
            metadatas=[metadata],
        )

        logger.debug(f"Added case {case.case_id} to ChromaDB")
        return case.case_id

    def _add_case_weaviate(
        self,
        case: FraudCase,
        embedding: List[float],
    ) -> str:
        """Add case to Weaviate."""
        from weaviate.util import generate_uuid5

        # Generate UUID from case_id
        uuid = generate_uuid5(case.case_id)

        # Prepare data object
        data_object = {
            "case_id": case.case_id,
            "pattern_type": case.pattern_type,
            "description": case.description,
            "outcome": case.outcome,
            "indicators": case.indicators,
            "region": case.region or "unknown",
            "amount": case.amount or 0.0,
        }

        if case.date:
            data_object["date"] = case.date.isoformat()

        # Add to Weaviate
        with self._client.batch as batch:
            batch.add_object(
                collection=self.collection_name,
                properties=data_object,
                uuid=uuid,
                vector=embedding,
            )

        logger.debug(f"Added case {case.case_id} to Weaviate")
        return case.case_id

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Search for similar cases by embedding similarity.

        Args:
            query_embedding: The query embedding vector
            k: Number of results to return
            filters: Optional filters for metadata (e.g., {"pattern_type": "staged_accident"})

        Returns:
            List of (case_id, similarity_score, metadata) tuples

        Raises:
            RuntimeError: If vector store not initialized
        """
        if not self._initialized:
            self.initialize()

        try:
            if self.store_type == VectorStoreType.CHROMADB:
                return self._similarity_search_chromadb(query_embedding, k, filters)
            else:
                return self._similarity_search_weaviate(query_embedding, k, filters)

        except Exception as e:
            logger.error(f"Error in similarity search: {e}")
            return []

    def _similarity_search_chromadb(
        self,
        query_embedding: List[float],
        k: int,
        filters: Optional[Dict[str, Any]],
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Search ChromaDB for similar cases."""
        # Build where clause for filters
        where = None
        if filters:
            where_clause = []
            for key, value in filters.items():
                where_clause.append({key: {"$eq": value}})
            if len(where_clause) == 1:
                where = where_clause[0]
            elif len(where_clause) > 1:
                where = {"$and": where_clause}

        # Query collection
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where,
        )

        # Format results
        formatted = []
        if results["ids"] and results["ids"][0]:
            for i, case_id in enumerate(results["ids"][0]):
                similarity = 1.0 - results["distances"][0][i]  # Convert to similarity
                metadata = results["metadatas"][0][i]
                document = results["documents"][0][i] if results.get("documents") else ""

                formatted.append((
                    case_id,
                    similarity,
                    {
                        "description": document,
                        **metadata,
                    }
                ))

        return formatted

    def _similarity_search_weaviate(
        self,
        query_embedding: List[float],
        k: int,
        filters: Optional[Dict[str, Any]],
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Search Weaviate for similar cases."""
        # Build where filter
        where_filter = None
        if filters:
            where_operands = []
            for key, value in filters.items():
                where_operands.append({
                    "path": [key],
                    "operator": "Equal",
                    "valueText": str(value),
                })
            if len(where_operands) > 0:
                where_filter = {"operator": "And", "operands": where_operands}

        # Query Weaviate
        results = self._client.query.get(
            class_name=self.collection_name,
            properties=[
                "case_id",
                "pattern_type",
                "description",
                "outcome",
                "indicators",
                "region",
                "amount",
                "date",
                "_additional {id certainty}",
            ],
            vector=query_embedding,
            limit=k,
            where=where_filter,
        )

        # Format results
        formatted = []
        for result in results:
            case_id = result["case_id"]
            certainty = result["_additional"]["certainty"]  # Already a similarity score
            metadata = {
                "description": result.get("description", ""),
                "pattern_type": result.get("pattern_type", ""),
                "outcome": result.get("outcome", ""),
                "indicators": result.get("indicators", []),
                "region": result.get("region", ""),
                "amount": result.get("amount", 0),
                "date": result.get("date", ""),
            }
            formatted.append((case_id, certainty, metadata))

        return formatted

    def bulk_import(
        self,
        cases: List[Tuple[FraudCase, List[float]]],
        batch_size: int = 100,
    ) -> int:
        """
        Import multiple cases in batch.

        Args:
            cases: List of (FraudCase, embedding) tuples
            batch_size: Number of cases to process per batch

        Returns:
            Number of successfully imported cases

        Raises:
            RuntimeError: If vector store not initialized
        """
        if not self._initialized:
            self.initialize()

        imported = 0

        try:
            if self.store_type == VectorStoreType.CHROMADB:
                imported = self._bulk_import_chromadb(cases, batch_size)
            else:
                imported = self._bulk_import_weaviate(cases, batch_size)

            logger.info(f"Bulk imported {imported}/{len(cases)} cases")
            return imported

        except Exception as e:
            logger.error(f"Error in bulk import: {e}")
            return imported

    def _bulk_import_chromadb(
        self,
        cases: List[Tuple[FraudCase, List[float]]],
        batch_size: int,
    ) -> int:
        """Bulk import to ChromaDB."""
        imported = 0
        total = len(cases)

        for i in range(0, total, batch_size):
            batch = cases[i:i + batch_size]

            ids = [case.case_id for case, _ in batch]
            embeddings = [emb for _, emb in batch]
            documents = [case.description for case, _ in batch]
            metadatas = []

            for case, _ in batch:
                metadata = {
                    "case_id": case.case_id,
                    "pattern_type": case.pattern_type,
                    "outcome": case.outcome,
                    "region": case.region or "unknown",
                    "amount": case.amount or 0.0,
                    "date": case.date.isoformat() if case.date else "",
                }
                metadatas.append(metadata)

            try:
                self._collection.add(
                    ids=ids,
                    embeddings=embeddings,
                    documents=documents,
                    metadatas=metadatas,
                )
                imported += len(batch)
            except Exception as e:
                logger.warning(f"Error importing batch {i}-{i+len(batch)}: {e}")

        return imported

    def _bulk_import_weaviate(
        self,
        cases: List[Tuple[FraudCase, List[float]]],
        batch_size: int,
    ) -> int:
        """Bulk import to Weaviate."""
        imported = 0

        with self._client.batch(batch_size=batch_size) as batch:
            for case, embedding in cases:
                try:
                    from weaviate.util import generate_uuid5
                    uuid = generate_uuid5(case.case_id)

                    data_object = {
                        "case_id": case.case_id,
                        "pattern_type": case.pattern_type,
                        "description": case.description,
                        "outcome": case.outcome,
                        "indicators": case.indicators,
                        "region": case.region or "unknown",
                        "amount": case.amount or 0.0,
                    }

                    if case.date:
                        data_object["date"] = case.date.isoformat()

                    batch.add_object(
                        collection=self.collection_name,
                        properties=data_object,
                        uuid=uuid,
                        vector=embedding,
                    )
                    imported += 1

                except Exception as e:
                    logger.warning(f"Error importing case {case.case_id}: {e}")

        return imported

    def delete_case(self, case_id: str) -> bool:
        """
        Delete a case from the vector store.

        Args:
            case_id: The ID of the case to delete

        Returns:
            True if deleted successfully, False otherwise
        """
        if not self._initialized:
            return False

        try:
            if self.store_type == VectorStoreType.CHROMADB:
                self._collection.delete(ids=[case_id])
            else:
                from weaviate.util import generate_uuid5
                uuid = generate_uuid5(case_id)
                self._client.data_object.delete(
                    uuid=uuid,
                    class_name=self.collection_name,
                )

            logger.debug(f"Deleted case {case_id}")
            return True

        except Exception as e:
            logger.error(f"Error deleting case {case_id}: {e}")
            return False

    def get_case(self, case_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a specific case by ID.

        Args:
            case_id: The ID of the case to retrieve

        Returns:
            Case data dictionary or None if not found
        """
        if not self._initialized:
            return None

        try:
            if self.store_type == VectorStoreType.CHROMADB:
                results = self._collection.get(ids=[case_id])
                if results["ids"]:
                    return {
                        "case_id": results["ids"][0],
                        "description": results["documents"][0] if results.get("documents") else "",
                        "metadata": results["metadatas"][0] if results.get("metadatas") else {},
                    }
            else:
                from weaviate.util import generate_uuid5
                uuid = generate_uuid5(case_id)
                results = self._client.query.get(
                    class_name=self.collection_name,
                    where={"path": ["case_id"], "operator": "Equal", "valueText": case_id},
                )
                if results:
                    return results[0]

            return None

        except Exception as e:
            logger.error(f"Error retrieving case {case_id}: {e}")
            return None

    def count(self) -> int:
        """
        Get the total number of cases in the store.

        Returns:
            Number of cases stored
        """
        if not self._initialized:
            return 0

        try:
            if self.store_type == VectorStoreType.CHROMADB:
                return self._collection.count()
            else:
                results = self._client.query.aggregate(
                    class_name=self.collection_name,
                )
                return results[0]["meta"]["count"] if results else 0

        except Exception as e:
            logger.error(f"Error counting cases: {e}")
            return 0

    def clear(self) -> bool:
        """
        Clear all cases from the store.

        Returns:
            True if successful, False otherwise
        """
        if not self._initialized:
            return False

        try:
            if self.store_type == VectorStoreType.CHROMADB:
                # Delete and recreate collection
                self._client.delete_collection(self.collection_name)
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"description": "Historical fraud cases for RAG"}
                )
            else:
                # Delete all objects
                self._client.batch.delete_objects(
                    class_name=self.collection_name,
                    where={"path": ["case_id"], "operator": "Like", "valueText": "*"},
                )

            logger.info(f"Cleared all cases from {self.store_type}")
            return True

        except Exception as e:
            logger.error(f"Error clearing vector store: {e}")
            return False


def create_vector_store(
    store_type: str = "chromadb",
    **kwargs
) -> VectorStore:
    """
    Factory function to create a VectorStore.

    Args:
        store_type: Type of vector store ('chromadb' or 'weaviate')
        **kwargs: Additional arguments passed to VectorStore

    Returns:
        Initialized VectorStore instance

    Raises:
        ValueError: If store_type is invalid
    """
    try:
        vector_store_type = VectorStoreType(store_type)
    except ValueError:
        raise ValueError(
            f"Invalid store_type: {store_type}. "
            f"Must be one of: {[t.value for t in VectorStoreType]}"
        )

    store = VectorStore(store_type=vector_store_type, **kwargs)
    store.initialize()
    return store
