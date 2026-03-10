"""
Graph Neural Network Model Module

Implements GNN architectures (GraphSAGE, GAT) for fraud detection
on heterogeneous insurance claim graphs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GraphSAGE, GATConv, HeteroConv, SAGEConv, global_mean_pool
from torch_geometric.data import Data, HeteroData, Batch
from torch_geometric.loader import NeighborLoader
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from backend.data.schema import NodeType


class GraphSAGEFraudModel(nn.Module):
    """
    GraphSAGE-based model for fraud detection on homogeneous graphs.

    Uses GraphSAGE to learn node embeddings that capture network structure,
    then classifies claim nodes as fraudulent or legitimate.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.3,
        aggr: str = "mean"
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        # GraphSAGE model - use the newer API with num_layers
        # Note: PyG 2.4+ changed the API to accept num_layers directly
        try:
            # Try newer API first (PyG >= 2.4)
            self.sage = GraphSAGE(
                in_channels=feature_dim,
                hidden_channels=hidden_dim,
                num_layers=num_layers,
                out_channels=hidden_dim,
                aggr=aggr,
                dropout=dropout,
            )
        except TypeError:
            # Fallback to older API (PyG < 2.4)
            from torch_geometric.nn import SAGEConv
            self.convs = nn.ModuleList()
            self.convs.append(SAGEConv(feature_dim, hidden_dim, aggr=aggr))
            for _ in range(num_layers - 1):
                self.convs.append(SAGEConv(hidden_dim, hidden_dim, aggr=aggr))

            # Batch normalization
            self.batch_norms = nn.ModuleList()
            for _ in range(num_layers):
                self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
            self.sage = None

        # Prediction head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        claim_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through the model.

        Args:
            x: Node features [num_nodes, feature_dim]
            edge_index: Graph connectivity [2, num_edges]
            claim_mask: Boolean mask for claim nodes [num_nodes]

        Returns:
            Fraud probabilities for claim nodes
        """
        # GraphSAGE layers
        if self.sage is not None:
            # New API (PyG >= 2.4)
            x = self.sage(x, edge_index)
        else:
            # Old API fallback
            for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
                x = conv(x, edge_index)
                x = bn(x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        # Extract claim node embeddings if mask provided
        if claim_mask is not None:
            x = x[claim_mask]

        # Classify
        return self.classifier(x).squeeze(-1)


class GATFraudModel(nn.Module):
    """
    Graph Attention Network for fraud detection.

    Uses multi-head attention to weigh neighbor importance differently,
    useful for identifying key suspicious connections.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout

        # GAT layers
        self.convs = nn.ModuleList()
        self.convs.append(
            GATConv(feature_dim, hidden_dim, heads=num_heads, dropout=dropout, concat=True)
        )

        for _ in range(num_layers - 1):
            self.convs.append(
                GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads, dropout=dropout, concat=True)
            )

        # Project back to hidden_dim for final classification
        self.final_proj = nn.Linear(hidden_dim * num_heads, hidden_dim)

        # Prediction head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        claim_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass through GAT model."""
        # GAT layers
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Project to hidden_dim
        x = self.final_proj(x)

        # Extract claim node embeddings
        if claim_mask is not None:
            x = x[claim_mask]

        return self.classifier(x).squeeze(-1)


class HeterogeneousFraudModel(nn.Module):
    """
    Heterogeneous GNN model that handles multiple node and edge types.

    Uses different message passing for different edge types to capture
    the various relationships in insurance fraud detection.
    """

    def __init__(
        self,
        metadata: Tuple[List[str], List[str]],  # (node_types, edge_types)
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.3
    ):
        super().__init__()
        self.node_types, self.edge_types = metadata
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        # Feature projections for each node type
        self.node_projections = nn.ModuleDict()

        # HeteroConv layers
        self.convs = nn.ModuleList()

        for _ in range(num_layers):
            conv_dict = nn.ModuleDict()
            for edge_type in self.edge_types:
                src_type, _, dst_type = edge_type

                # Add projections if not exists
                if src_type not in self.node_projections:
                    self.node_projections[src_type] = nn.Linear(
                        -1, hidden_dim  # Will be set dynamically
                    )
                if dst_type not in self.node_projections:
                    self.node_projections[dst_type] = nn.Linear(
                        -1, hidden_dim
                    )

                # SAGE convolution for this edge type
                conv_dict[edge_type] = SAGEConv(
                    hidden_dim, hidden_dim, aggr="mean"
                )

            self.convs.append(HeteroConv(conv_dict, aggr="mean"))

        # Final classifier (applies to claim nodes)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for heterogeneous graph.

        Args:
            x_dict: Node features keyed by node type
            edge_index_dict: Edge indices keyed by edge type (src, rel, dst)

        Returns:
            Dictionary of predictions per node type
        """
        # Project features to hidden dimension
        h_dict = {}
        for node_type, x in x_dict.items():
            if node_type in self.node_projections:
                proj = self.node_projections[node_type]
                if proj.in_features == -1:
                    proj.in_features = x.size(-1)
                h_dict[node_type] = proj(x)
            else:
                h_dict[node_type] = x

        # Message passing
        for conv in self.convs:
            h_dict = conv(h_dict, edge_index_dict)
            h_dict = {k: F.relu(v) for k, v in h_dict.items()}

        # Classify claim nodes
        predictions = {}
        claim_type = NodeType.CLAIM.value
        if claim_type in h_dict:
            predictions[claim_type] = self.classifier(h_dict[claim_type]).squeeze(-1)

        return predictions


class LinkPredictionModel(nn.Module):
    """
    Link prediction model for detecting hidden connections.

    Predicts potential implicit links between entities that may
    indicate fraud ring membership.
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        hidden_dim: int = 64,
        dropout: float = 0.3
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        # Embedding layers
        self.entity_embedding = nn.Embedding(100000, embedding_dim)  # Max 100K entities

        # Link prediction head
        self.link_predictor = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        entity_indices_1: torch.Tensor,
        entity_indices_2: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict link probability between two entities.

        Args:
            entity_indices_1: Indices of first entities
            entity_indices_2: Indices of second entities

        Returns:
            Link probabilities [batch_size]
        """
        emb1 = self.entity_embedding(entity_indices_1)
        emb2 = self.entity_embedding(entity_indices_2)

        # Concatenate embeddings
        combined = torch.cat([emb1, emb2], dim=-1)

        return self.link_predictor(combined).squeeze(-1)

    def predict_implicit_links(
        self,
        entity_id: int,
        candidate_ids: List[int],
        k: int = 10,
        threshold: float = 0.7
    ) -> List[Tuple[int, float]]:
        """
        Predict top-k implicit links for an entity.

        Args:
            entity_id: Entity to find links for
            candidate_ids: Candidate entities to link to
            k: Maximum number of links to return
            threshold: Minimum probability threshold

        Returns:
            List of (candidate_id, probability) tuples
        """
        self.eval()
        with torch.no_grad():
            entity_tensor = torch.tensor([entity_id] * len(candidate_ids))
            candidate_tensor = torch.tensor(candidate_ids)

            probs = self.forward(entity_tensor, candidate_tensor)

            # Filter by threshold and get top k
            results = [
                (cid, prob.item())
                for cid, prob in zip(candidate_ids, probs)
                if prob.item() >= threshold
            ]
            results.sort(key=lambda x: x[1], reverse=True)
            return results[:k]


class GNNWrapper:
    """
    Wrapper class for training and inference with GNN models.

    Handles conversion between NetworkX graphs and PyTorch Geometric data.
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        learning_rate: float = 0.001,
        weight_decay: float = 1e-5
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.criterion = nn.BCELoss()

    def train_epoch(
        self,
        data: Data,
        claim_idx: torch.Tensor,
        labels: torch.Tensor
    ) -> float:
        """Train for one epoch."""
        self.model.train()
        self.optimizer.zero_grad()

        # Forward pass
        predictions = self.model(
            data.x.to(self.device),
            data.edge_index.to(self.device),
            claim_mask=claim_idx.to(self.device)
        )

        # Compute loss
        loss = self.criterion(
            predictions,
            labels.float().to(self.device)
        )

        # Backward pass
        loss.backward()
        self.optimizer.step()

        return loss.item()

    @torch.no_grad()
    def evaluate(
        self,
        data: Data,
        claim_idx: torch.Tensor,
        labels: torch.Tensor
    ) -> Dict[str, float]:
        """Evaluate model performance."""
        self.model.eval()

        predictions = self.model(
            data.x.to(self.device),
            data.edge_index.to(self.device),
            claim_mask=claim_idx.to(self.device)
        )

        probs = predictions.cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        true_labels = labels.cpu().numpy()

        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

        return {
            "loss": self.criterion(predictions, labels.float().to(self.device)).item(),
            "accuracy": accuracy_score(true_labels, preds),
            "precision": precision_score(true_labels, preds, zero_division=0),
            "recall": recall_score(true_labels, preds, zero_division=0),
            "f1": f1_score(true_labels, preds, zero_division=0),
            "auc": roc_auc_score(true_labels, probs) if len(np.unique(true_labels)) > 1 else 0.5,
        }

    def predict(
        self,
        data: Data,
        claim_idx: Optional[torch.Tensor] = None
    ) -> np.ndarray:
        """Make predictions on claim nodes."""
        self.model.eval()

        with torch.no_grad():
            predictions = self.model(
                data.x.to(self.device),
                data.edge_index.to(self.device),
                claim_mask=claim_idx.to(self.device) if claim_idx is not None else None
            )

        return predictions.cpu().numpy()

    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
