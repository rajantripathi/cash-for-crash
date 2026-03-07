"""
Data Utilities Module

Provides data loading, preprocessing, and graph construction
for GNN training.
"""

import logging
import random
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
from torch_geometric.data import Data, HeteroData
from torch.utils.data import Dataset, DataLoader

from backend.data.loader import ClaimDataLoader, LoadResult
from backend.data.preprocessor import ClaimPreprocessor, PreprocessResult
from backend.core.graph_builder import GraphBuilder
from backend.data.schema import NodeType, EdgeType

logger = logging.getLogger(__name__)


@dataclass
class GraphDataSample:
    """
    A single graph data sample for training.

    Attributes:
        data: PyTorch Geometric Data object
        claim_ids: List of claim IDs in the graph
        labels: Binary labels for fraud (1) or legitimate (0)
        metadata: Additional metadata about the sample
    """
    data: Union[Data, HeteroData]
    claim_ids: List[str]
    labels: torch.Tensor
    metadata: Dict[str, Any]


class ClaimDataset(Dataset):
    """
    PyTorch Dataset for claim graphs.

    Yields individual claim nodes with their local subgraph context.
    """

    def __init__(
        self,
        graph_data: Data,
        claim_indices: List[int],
        labels: np.ndarray,
        claim_ids: List[str],
    ):
        """
        Initialize the dataset.

        Args:
            graph_data: Full graph data
            claim_indices: Indices of claim nodes in the graph
            labels: Fraud labels for each claim
            claim_ids: Claim ID for each index
        """
        self.graph_data = graph_data
        self.claim_indices = claim_indices
        self.labels = labels
        self.claim_ids = claim_ids

    def __len__(self) -> int:
        return len(self.claim_indices)

    def __getitem__(self, idx: int) -> Tuple[int, int, float, str]:
        """
        Get a single sample.

        Returns:
            Tuple of (graph_data, claim_index, label, claim_id)
        """
        claim_idx = self.claim_indices[idx]
        label = self.labels[idx]
        claim_id = self.claim_ids[idx]
        return idx, claim_idx, label, claim_id


class GraphDataModule:
    """
    Data module for managing graph data throughout training.

    Handles data loading, graph construction, and train/val/test splits.
    """

    def __init__(
        self,
        data_path: Optional[str] = None,
        claims: Optional[List[Dict[str, Any]]] = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        random_seed: int = 42,
        enable_implicit_links: bool = True,
        max_graph_size: int = 100000,
    ):
        """
        Initialize the data module.

        Args:
            data_path: Path to JSON file with claims
            claims: Direct list of claim dictionaries (alternative to data_path)
            train_ratio: Ratio of training data
            val_ratio: Ratio of validation data
            random_seed: Random seed for reproducibility
            enable_implicit_links: Whether to generate implicit links
            max_graph_size: Maximum number of nodes in graph
        """
        self.data_path = data_path
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.random_seed = random_seed
        self.enable_implicit_links = enable_implicit_links
        self.max_graph_size = max_graph_size

        # Set random seed
        random.seed(random_seed)
        np.random.seed(random_seed)

        # Load claims
        if claims is not None:
            self.raw_claims = claims
        elif data_path is not None:
            self.raw_claims = self._load_claims_from_file(data_path)
        else:
            raise ValueError("Must provide either data_path or claims")

        # Build graph
        self.graph_builder = GraphBuilder(
            enable_implicit_links=enable_implicit_links,
            max_graph_size=max_graph_size
        )
        self.claim_labels: Dict[str, int] = {}
        self._pytorch_data_cache: Dict[Tuple[int, bool], Data] = {}
        self._build_graph()

        # Prepare splits
        self._create_splits()

        logger.info(
            f"GraphDataModule initialized: {len(self.claim_ids)} claims, "
            f"{len(self.train_indices)} train, {len(self.val_indices)} val, "
            f"{len(self.test_indices)} test"
        )

    def _load_claims_from_file(self, path: str) -> List[Dict[str, Any]]:
        """Load claims from JSON file."""
        loader = ClaimDataLoader()
        claims = loader.from_json(path)
        logger.info(f"Loaded {len(claims)} claims from {path}")
        return claims

    def _build_graph(self):
        """Build the graph from claims."""
        logger.info("Building graph from claims...")

        for claim in self.raw_claims:
            try:
                self.graph_builder.add_claim(claim)
                claim_id = claim.get("claim_id") or claim.get("id")
                if claim_id:
                    self.claim_labels[claim_id] = int(
                        claim.get("fraud_label", claim.get("is_fraud", 0))
                    )
            except Exception as e:
                logger.warning(f"Failed to add claim {claim.get('claim_id')}: {e}")

        # Generate implicit links
        if self.enable_implicit_links:
            self.graph_builder.generate_implicit_links()

        # Get claim IDs
        self.claim_ids = list(self.graph_builder.graph.node_indices[NodeType.CLAIM].keys())

        logger.info(
            f"Graph built: {self.graph_builder.graph.graph.number_of_nodes()} nodes, "
            f"{self.graph_builder.graph.graph.number_of_edges()} edges"
        )

    def _create_splits(self):
        """Create train/validation/test splits."""
        num_claims = len(self.claim_ids)
        indices = list(range(num_claims))

        # Shuffle indices
        random.shuffle(indices)

        # Calculate split sizes
        n_train = int(num_claims * self.train_ratio)
        n_val = int(num_claims * self.val_ratio)

        # Split indices
        self.train_indices = indices[:n_train]
        self.val_indices = indices[n_train:n_train + n_val]
        self.test_indices = indices[n_train + n_val:]

        logger.info(
            f"Data splits: train={len(self.train_indices)}, "
            f"val={len(self.val_indices)}, test={len(self.test_indices)}"
        )

    def get_pytorch_data(
        self,
        feature_dim: int = 128,
        add_self_loops: bool = True,
    ) -> Data:
        """
        Convert NetworkX graph to PyTorch Geometric Data.

        Args:
            feature_dim: Dimension of node features
            add_self_loops: Whether to add self-loops to the graph

        Returns:
            PyTorch Geometric Data object
        """
        from torch_geometric.data import Data

        cache_key = (feature_dim, add_self_loops)
        if cache_key in self._pytorch_data_cache:
            return self._pytorch_data_cache[cache_key]

        nx_graph = self.graph_builder.graph.graph
        edges = list(nx_graph.edges())
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)

        data = Data(edge_index=edge_index, num_nodes=nx_graph.number_of_nodes())

        data.x = self._build_node_features(nx_graph, feature_dim)

        # Add self-loops
        if add_self_loops:
            from torch_geometric.utils import add_self_loops
            edge_index, edge_attr = add_self_loops(
                data.edge_index,
                edge_attr=data.edge_attr if hasattr(data, 'edge_attr') else None
            )
            data.edge_index = edge_index
            if edge_attr is not None:
                data.edge_attr = edge_attr

        self._pytorch_data_cache[cache_key] = data
        return data

    def _build_node_features(self, graph, feature_dim: int) -> torch.Tensor:
        """Create deterministic node features from graph attributes."""
        feature_rows = []
        node_types = list(NodeType)
        explicit_feature_count = len(node_types) + 9
        hashed_dim = max(feature_dim - explicit_feature_count, 0)

        for _, attributes in graph.nodes(data=True):
            row = torch.zeros(feature_dim, dtype=torch.float32)
            node_type = attributes.get("node_type", NodeType.CLAIM.value)

            for idx, enum_value in enumerate(node_types):
                row[idx] = 1.0 if node_type == enum_value.value else 0.0

            explicit_values = [
                self._scale_numeric(attributes.get("amount"), 100_000.0),
                self._scale_numeric(attributes.get("estimated_damage"), 50_000.0),
                self._scale_numeric(attributes.get("age"), 100.0),
                self._scale_numeric(attributes.get("risk_score"), 1.0),
                self._scale_numeric(attributes.get("claims_count"), 25.0),
                self._scale_numeric(attributes.get("year"), 2050.0),
                self._scale_numeric(attributes.get("latitude"), 90.0),
                self._scale_numeric(attributes.get("longitude"), 180.0),
                self._date_feature(attributes.get("claim_date") or attributes.get("reported_date")),
            ]

            offset = len(node_types)
            for idx, value in enumerate(explicit_values):
                target = offset + idx
                if target >= feature_dim:
                    break
                row[target] = value

            if hashed_dim > 0:
                stable_key = str(attributes.get("node_id") or attributes.get("original_id") or "")
                hashed_values = self._hashed_feature_vector(
                    stable_key=stable_key,
                    node_type=node_type,
                    feature_dim=hashed_dim,
                )
                row[explicit_feature_count : explicit_feature_count + hashed_dim] = hashed_values

            feature_rows.append(row)

        return torch.stack(feature_rows) if feature_rows else torch.empty((0, feature_dim))

    def _hashed_feature_vector(
        self,
        *,
        stable_key: str,
        node_type: str,
        feature_dim: int,
    ) -> torch.Tensor:
        """Generate a deterministic dense feature tail from stable identifiers."""
        values = []
        seed_material = f"{node_type}:{stable_key}".encode("utf-8")
        counter = 0

        while len(values) < feature_dim:
            digest = hashlib.sha256(seed_material + str(counter).encode("utf-8")).digest()
            for byte in digest:
                values.append((byte / 127.5) - 1.0)
                if len(values) == feature_dim:
                    break
            counter += 1

        return torch.tensor(values, dtype=torch.float32)

    @staticmethod
    def _scale_numeric(value: Any, scale: float) -> float:
        """Bound numeric features to a stable training range."""
        if value in (None, ""):
            return 0.0
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return 0.0
        if scale == 0:
            return numeric
        return max(min(numeric / scale, 1.0), -1.0)

    @staticmethod
    def _date_feature(value: Any) -> float:
        """Encode dates as a normalized ordinal feature."""
        if value in (None, ""):
            return 0.0
        if isinstance(value, datetime):
            parsed = value
        else:
            text = str(value).replace("Z", "+00:00")
            try:
                parsed = datetime.fromisoformat(text)
            except ValueError:
                return 0.0
        return max(min((parsed.toordinal() - 730120) / 3650.0, 1.0), -1.0)

    def get_claim_mask(self, split: str = "all") -> torch.Tensor:
        """
        Get boolean mask for claim nodes in specified split.

        Args:
            split: One of "train", "val", "test", or "all"

        Returns:
            Boolean tensor indicating claim nodes in the split
        """
        import torch

        indices = {
            "train": self.train_indices,
            "val": self.val_indices,
            "test": self.test_indices,
            "all": list(range(len(self.claim_ids))),
        }.get(split)

        if indices is None:
            raise ValueError(f"Unknown split: {split}")

        claim_node_indices = self.get_claim_node_indices(split)

        # Create mask
        num_nodes = self.graph_builder.graph.graph.number_of_nodes()
        mask = torch.zeros(num_nodes, dtype=torch.bool)
        mask[claim_node_indices] = True

        return mask

    def get_claim_node_indices(self, split: str = "all") -> List[int]:
        """
        Get global graph node indices for claim nodes in a split.

        Args:
            split: One of "train", "val", "test", or "all"

        Returns:
            List of graph node indices for claims in the split
        """
        indices = {
            "train": self.train_indices,
            "val": self.val_indices,
            "test": self.test_indices,
            "all": list(range(len(self.claim_ids))),
        }.get(split)

        if indices is None:
            raise ValueError(f"Unknown split: {split}")

        claim_node_indices = []
        for idx in indices:
            claim_id = self.claim_ids[idx]
            node_idx = self.graph_builder.graph.get_node_index(claim_id, NodeType.CLAIM)
            if node_idx is not None:
                claim_node_indices.append(node_idx)

        return claim_node_indices

    def get_labels(self, split: str = "all") -> torch.Tensor:
        """
        Get fraud labels for claims in specified split.

        Args:
            split: One of "train", "val", "test", or "all"

        Returns:
            Tensor of binary labels
        """
        import torch

        indices = {
            "train": self.train_indices,
            "val": self.val_indices,
            "test": self.test_indices,
            "all": list(range(len(self.claim_ids))),
        }.get(split)

        if indices is None:
            raise ValueError(f"Unknown split: {split}")

        labels = []
        for idx in indices:
            claim_id = self.claim_ids[idx]
            label = self.claim_labels.get(claim_id, 0)
            labels.append(label)

        return torch.tensor(labels, dtype=torch.long)

    def get_claim_ids(self, split: str = "all") -> List[str]:
        """
        Get claim IDs for specified split.

        Args:
            split: One of "train", "val", "test", or "all"

        Returns:
            List of claim IDs
        """
        indices = {
            "train": self.train_indices,
            "val": self.val_indices,
            "test": self.test_indices,
            "all": list(range(len(self.claim_ids))),
        }.get(split)

        if indices is None:
            raise ValueError(f"Unknown split: {split}")

        return [self.claim_ids[i] for i in indices]

    def get_dataset(self, split: str = "all") -> ClaimDataset:
        """
        Get a PyTorch Dataset for the specified split.

        Args:
            split: One of "train", "val", "test", or "all"

        Returns:
            ClaimDataset instance
        """
        data = self.get_pytorch_data()
        claim_mask = self.get_claim_mask(split)
        claim_indices = torch.where(claim_mask)[0].tolist()

        labels = self.get_labels(split)
        claim_ids = self.get_claim_ids(split)

        return ClaimDataset(data, claim_indices, labels.numpy(), claim_ids)


def prepare_training_data(
    data_path: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    random_seed: int = 42,
    enable_implicit_links: bool = True,
    max_graph_size: int = 100000,
) -> GraphDataModule:
    """
    Prepare training data from a file.

    This is a convenience function that creates a GraphDataModule
    from a data file.

    Args:
        data_path: Path to JSON file with claims
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        random_seed: Random seed for reproducibility
        enable_implicit_links: Whether to generate implicit links
        max_graph_size: Maximum number of nodes in graph

    Returns:
        GraphDataModule instance ready for training
    """
    return GraphDataModule(
        data_path=data_path,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        random_seed=random_seed,
        enable_implicit_links=enable_implicit_links,
        max_graph_size=max_graph_size,
    )


def create_synthetic_training_data(
    num_claims: int = 1000,
    fraud_ratio: float = 0.1,
    random_seed: int = 42,
    output_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Create synthetic claim data for testing/training.

    Generates synthetic insurance claims with realistic features and
    fraud patterns.

    Args:
        num_claims: Number of claims to generate
        fraud_ratio: Ratio of fraudulent claims
        random_seed: Random seed for reproducibility
        output_path: Optional path to save generated data

    Returns:
        List of claim dictionaries
    """
    random.seed(random_seed)
    np.random.seed(random_seed)

    claims = []
    num_fraud = int(num_claims * fraud_ratio)

    # Generate diverse drivers, vehicles, locations
    drivers = [
        {"driver_id": f"DRV-{i:05d}", "age": random.randint(25, 65)}
        for i in range(200)
    ]
    vehicles = [
        {"vehicle_id": f"VEH-{i:05d}", "make": random.choice(["Toyota", "Honda", "Ford"]), "year": random.randint(2010, 2023)}
        for i in range(300)
    ]
    locations = [
        {"location_id": f"LOC-{i:05d}", "city": random.choice(["New York", "LA", "Chicago"]), "latitude": 40.7 + random.uniform(-1, 1), "longitude": -74.0 + random.uniform(-1, 1)}
        for i in range(50)
    ]

    # Generate fraud claims
    for i in range(num_fraud):
        claim = {
            "claim_id": f"FRAUD-{i:05d}",
            "policy_number": f"POL-F-{i:05d}",
            "claim_date": "2024-01-01T10:00:00",
            "claim_type": random.choice(["collision", "comprehensive"]),
            "amount": random.uniform(5000, 25000),
            "estimated_damage": random.uniform(4000, 20000),
            "driver": random.choice(drivers),
            "vehicle": random.choice(vehicles),
            "location": random.choice(locations),
            "witnesses": [],
            "is_fraud": 1,
        }
        claims.append(claim)

    # Generate legitimate claims
    for i in range(num_claims - num_fraud):
        claim = {
            "claim_id": f"LEGIT-{i:05d}",
            "policy_number": f"POL-L-{i:05d}",
            "claim_date": "2024-01-01T10:00:00",
            "claim_type": random.choice(["collision", "comprehensive"]),
            "amount": random.uniform(1000, 8000),
            "estimated_damage": random.uniform(800, 7000),
            "driver": random.choice(drivers),
            "vehicle": random.choice(vehicles),
            "location": random.choice(locations),
            "witnesses": [],
            "is_fraud": 0,
        }
        claims.append(claim)

    # Shuffle
    random.shuffle(claims)

    # Save if path provided
    if output_path:
        import json
        with open(output_path, 'w') as f:
            json.dump(claims, f, indent=2)
        logger.info(f"Saved {len(claims)} synthetic claims to {output_path}")

    return claims
