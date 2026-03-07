"""
GNN Training Module

Provides end-to-end training pipeline for fraud detection models.
"""

import logging
import os
import time
import importlib.util
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from datetime import datetime
import json

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.nn.parallel import DistributedDataParallel
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

from backend.core.gnn_model import (
    GraphSAGEFraudModel,
    GATFraudModel,
    HeterogeneousFraudModel,
    GNNWrapper,
)
from backend.data.schema import NodeType

from .config import TrainingConfig, ModelConfig, OptimizerType, SchedulerType
from .data_utils import GraphDataModule

logger = logging.getLogger(__name__)


@dataclass
class TrainingMetrics:
    """
    Metrics collected during training.

    Attributes:
        epoch: Current epoch number
        train_loss: Training loss
        val_loss: Validation loss
        train_metrics: Dictionary of training metrics
        val_metrics: Dictionary of validation metrics
        learning_rate: Current learning rate
        epoch_time: Time taken for this epoch
    """
    epoch: int
    train_loss: float
    val_loss: float
    train_metrics: Dict[str, float] = field(default_factory=dict)
    val_metrics: Dict[str, float] = field(default_factory=dict)
    learning_rate: float = 0.0
    epoch_time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "train_metrics": self.train_metrics,
            "val_metrics": self.val_metrics,
            "learning_rate": self.learning_rate,
            "epoch_time": self.epoch_time,
        }


@dataclass
class TrainingResult:
    """
    Final training result.

    Attributes:
        model_config: Model configuration used
        training_config: Training configuration used
        best_epoch: Epoch with best validation score
        best_val_score: Best validation score achieved
        final_train_metrics: Final training metrics
        final_val_metrics: Final validation metrics
        test_metrics: Test set metrics (if evaluated)
        training_history: List of metrics per epoch
        checkpoint_path: Path to saved model checkpoint
        total_training_time: Total time spent training
    """
    model_config: ModelConfig
    training_config: TrainingConfig
    best_epoch: int
    best_val_score: float
    final_train_metrics: Dict[str, float]
    final_val_metrics: Dict[str, float]
    test_metrics: Optional[Dict[str, float]]
    training_history: List[TrainingMetrics]
    checkpoint_path: str
    total_training_time: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_config": self.model_config.to_dict(),
            "training_config": self.training_config.to_dict(),
            "best_epoch": self.best_epoch,
            "best_val_score": self.best_val_score,
            "final_train_metrics": self.final_train_metrics,
            "final_val_metrics": self.final_val_metrics,
            "test_metrics": self.test_metrics,
            "training_history": [m.to_dict() for m in self.training_history],
            "checkpoint_path": self.checkpoint_path,
            "total_training_time": self.total_training_time,
        }

    def save(self, path: str):
        """Save training result to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved training result to {path}")


class GNNTrainer:
    """
    Trainer class for GNN fraud detection models.

    Handles the complete training pipeline including:
    - Model initialization
    - Data loading and batching
    - Training loop with validation
    - Checkpointing and early stopping
    - Metrics logging
    - Model evaluation
    """

    def __init__(
        self,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        data_module: Optional[GraphDataModule] = None,
    ):
        """
        Initialize the trainer.

        Args:
            model_config: Model architecture configuration
            training_config: Training hyperparameters and settings
            data_module: Optional pre-initialized data module
        """
        self.model_config = model_config
        self.training_config = training_config
        self.data_module = data_module
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.is_distributed = self.world_size > 1
        self.is_main_process = self.rank == 0

        if self.is_distributed and not dist.is_initialized():
            backend = self.training_config.distributed_backend
            if backend == "nccl" and not torch.cuda.is_available():
                backend = "gloo"
            dist.init_process_group(backend=backend)

        # Set device
        if self.is_distributed:
            if torch.cuda.is_available():
                torch.cuda.set_device(self.local_rank)
                self.device = f"cuda:{self.local_rank}"
            else:
                self.device = "cpu"
        else:
            self.device = training_config.get_device()

        if not self.is_main_process:
            logging.getLogger().setLevel(logging.WARNING)
        logger.info(
            "Using device: %s (rank=%s, local_rank=%s, world_size=%s)",
            self.device,
            self.rank,
            self.local_rank,
            self.world_size,
        )

        # Set random seed
        process_seed = training_config.random_seed + self.rank
        torch.manual_seed(process_seed)
        np.random.seed(process_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(process_seed)

        # Create directories
        os.makedirs(training_config.checkpoint_dir, exist_ok=True)
        os.makedirs(training_config.log_dir, exist_ok=True)

        # Initialize components
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.wrapper = None

        # Training state
        self.current_epoch = 0
        self.best_val_score = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0
        self.training_history: List[TrainingMetrics] = []

        # TensorBoard writer
        self.writer = None
        if training_config.use_tensorboard and self.is_main_process:
            try:
                from torch.utils.tensorboard import SummaryWriter
                run_name = training_config.run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                log_path = os.path.join(training_config.log_dir, run_name)
                self.writer = SummaryWriter(log_path)
                logger.info(f"TensorBoard logging to {log_path}")
            except ImportError:
                logger.warning("tensorboard not installed, disabling TensorBoard logging")
                self.training_config.use_tensorboard = False

    def _create_model(self) -> nn.Module:
        """Create model based on configuration."""
        config = self.model_config

        if config.model_type.value == "graphsage":
            model = GraphSAGEFraudModel(
                feature_dim=config.feature_dim,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
                dropout=config.dropout,
                aggr=config.aggr,
            )
        elif config.model_type.value == "gat":
            model = GATFraudModel(
                feature_dim=config.feature_dim,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                dropout=config.dropout,
            )
        elif config.model_type.value == "heterogeneous":
            # Need metadata from data module
            if self.data_module is None:
                raise ValueError("data_module required for heterogeneous model")

            # Get metadata from graph
            metadata = self._get_hetero_metadata()
            model = HeterogeneousFraudModel(
                metadata=metadata,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
                dropout=config.dropout,
            )
        else:
            raise ValueError(f"Unknown model type: {config.model_type}")

        logger.info(f"Created {config.model_type.value} model")
        return model

    def _get_hetero_metadata(self) -> Tuple[List[str], List[Tuple[str, str, str]]]:
        """Get metadata for heterogeneous graph."""
        # Get node and edge types from the graph
        hetero_graph = self.data_module.graph_builder.graph
        graph = hetero_graph.graph

        # Collect node types
        node_types = set()
        edge_types = set()

        for node, node_data in graph.nodes(data=True):
            node_type = node_data.get('node_type', NodeType.CLAIM.value)
            node_types.add(node_type)

        for src, dst, edge_data in graph.edges(data=True):
            edge_type = edge_data.get('edge_type', 'connected_to')
            src_type = graph.nodes[src].get('node_type', NodeType.CLAIM.value)
            dst_type = graph.nodes[dst].get('node_type', NodeType.CLAIM.value)
            edge_types.add((src_type, edge_type, dst_type))

        return (list(node_types), list(edge_types))

    def _create_optimizer(self, model: nn.Module) -> Optimizer:
        """Create optimizer based on configuration."""
        config = self.training_config

        if config.optimizer == OptimizerType.ADAM:
            return torch.optim.Adam(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay
            )
        elif config.optimizer == OptimizerType.ADAMW:
            return torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay
            )
        elif config.optimizer == OptimizerType.SGD:
            return torch.optim.SGD(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer: {config.optimizer}")

    def _create_scheduler(
        self,
        optimizer: Optimizer,
        num_training_steps: int
    ) -> Optional[_LRScheduler]:
        """Create learning rate scheduler based on configuration."""
        config = self.training_config

        if config.scheduler == SchedulerType.NONE:
            return None
        elif config.scheduler == SchedulerType.STEP:
            return torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=config.num_epochs // 3,
                gamma=0.1
            )
        elif config.scheduler == SchedulerType.COSINE:
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=num_training_steps
            )
        elif config.scheduler == SchedulerType.PLATEAU:
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=0.5,
                patience=5,
                verbose=True
            )
        else:
            return None

    def _shard_node_indices(self, node_indices: List[int]) -> List[int]:
        """Shard claim node indices across ranks for distributed training."""
        if not self.is_distributed:
            return node_indices
        return node_indices[self.rank :: self.world_size]

    def _build_label_lookup(self, split: str) -> Dict[int, int]:
        """Map graph node indices to fraud labels for a split."""
        claim_node_indices = self.data_module.get_claim_node_indices(split)
        labels = self.data_module.get_labels(split).tolist()
        return {
            node_idx: int(label)
            for node_idx, label in zip(claim_node_indices, labels)
        }

    def _reduce_average(self, value: float, count: int) -> float:
        """Average a scalar across distributed ranks using counts."""
        if not self.is_distributed:
            return value / max(count, 1)

        tensor = torch.tensor(
            [value, float(count)],
            dtype=torch.float64,
            device=self.device if "cuda" in str(self.device) else "cpu",
        )
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        total_count = max(tensor[1].item(), 1.0)
        return tensor[0].item() / total_count

    def _gather_numpy_array(self, values: np.ndarray) -> np.ndarray:
        """Gather a numpy array from all ranks."""
        if not self.is_distributed:
            return values

        gathered: List[Optional[np.ndarray]] = [None] * self.world_size
        dist.all_gather_object(gathered, values)
        valid_arrays = [arr for arr in gathered if arr is not None and len(arr) > 0]
        if not valid_arrays:
            return np.array([])
        return np.concatenate(valid_arrays)

    def _main_process_log(self, message: str) -> None:
        """Log only from rank 0."""
        if self.is_main_process:
            logger.info(message)

    def _distributed_barrier(self) -> None:
        """Synchronize distributed workers when active."""
        if self.is_distributed:
            dist.barrier()

    def _checkpoint_path(self, filename: str) -> str:
        """Resolve checkpoint filename or path."""
        if os.path.isabs(filename) or os.path.dirname(filename):
            return filename
        return os.path.join(self.training_config.checkpoint_dir, filename)

    def prepare_data(self, data_path: Optional[str] = None):
        """
        Prepare data for training.

        Args:
            data_path: Optional path to training data (uses config path if None)
        """
        if self.data_module is None:
            data_path = data_path or self.training_config.train_data_path
            if data_path is None:
                raise ValueError("Must provide data_path or initialize with data_module")

            self.data_module = GraphDataModule(
                data_path=data_path,
                train_ratio=self.training_config.train_ratio,
                val_ratio=0.15,  # Fixed 15% for validation
                random_seed=self.training_config.random_seed,
                enable_implicit_links=self.training_config.enable_implicit_links,
                max_graph_size=self.training_config.max_graph_size,
            )

        logger.info(f"Data prepared: {len(self.data_module.claim_ids)} total claims")

    def setup(self):
        """Set up model, optimizer, and scheduler for training."""
        if self.data_module is None:
            raise RuntimeError("Must call prepare_data() before setup()")

        # Create model
        self.model = self._create_model().to(self.device)
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        # Create optimizer
        self.optimizer = self._create_optimizer(self.model)

        # Create scheduler
        local_train_claims = len(self._shard_node_indices(self.data_module.get_claim_node_indices("train")))
        num_steps = max(local_train_claims // self.training_config.batch_size, 1)
        self.scheduler = self._create_scheduler(self.optimizer, num_steps)

        # Create wrapper
        self.wrapper = GNNWrapper(
            model=self.model,
            device=self.device,
            learning_rate=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay
        )

        if self.is_distributed:
            device_ids = [self.local_rank] if "cuda" in str(self.device) else None
            self.model = DistributedDataParallel(
                self.model,
                device_ids=device_ids,
                output_device=self.local_rank if device_ids else None,
            )

        logger.info("Setup complete")

    def train_epoch(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Tuple of (loss, metrics dictionary)
        """
        self.model.train()

        # Get data
        data = self.data_module.get_pytorch_data(feature_dim=self.model_config.feature_dim)
        claim_node_indices = self._shard_node_indices(
            self.data_module.get_claim_node_indices("train")
        )
        if not claim_node_indices:
            raise RuntimeError("No training claim nodes assigned to this rank")
        label_lookup = self._build_label_lookup("train")
        if not self._has_neighbor_sampling_backend():
            return self._train_full_batch(data, claim_node_indices, label_lookup, epoch)

        # Create data loader
        loader = NeighborLoader(
            data,
            num_neighbors=self.training_config.num_neighbors,
            batch_size=self.training_config.batch_size,
            input_nodes=torch.tensor(claim_node_indices, dtype=torch.long),
            shuffle=True,
            num_workers=self.training_config.num_workers,
        )

        total_loss = 0.0
        all_predictions = []
        all_labels = []

        for batch_idx, batch in enumerate(loader):
            self.optimizer.zero_grad()
            local_claim_mask = torch.zeros(batch.num_nodes, dtype=torch.bool, device=self.device)
            local_claim_mask[: batch.batch_size] = True

            # Forward pass
            predictions = self.model(
                batch.x.to(self.device),
                batch.edge_index.to(self.device),
                claim_mask=local_claim_mask,
            )

            # Get labels for this batch
            seed_node_indices = batch.n_id[: batch.batch_size].cpu().tolist()
            batch_labels = torch.tensor(
                [label_lookup[node_idx] for node_idx in seed_node_indices],
                dtype=torch.float32,
                device=self.device,
            )

            # Compute loss
            loss = nn.BCELoss()(predictions, batch_labels)

            # Backward pass
            loss.backward()

            # Gradient clipping
            if self.training_config.gradient_clip_value > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.training_config.gradient_clip_value
                )

            self.optimizer.step()

            total_loss += loss.item()
            all_predictions.extend(predictions.detach().cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())

            # Log to TensorBoard
            if self.writer and batch_idx % self.training_config.log_frequency == 0:
                global_step = epoch * len(loader) + batch_idx
                self.writer.add_scalar('train/batch_loss', loss.item(), global_step)

        # Compute metrics
        avg_loss = self._reduce_average(total_loss, len(loader))
        metrics = self._compute_metrics(
            self._gather_numpy_array(np.array(all_predictions)),
            self._gather_numpy_array(np.array(all_labels)),
        )

        return avg_loss, metrics

    @torch.no_grad()
    def evaluate(self, split: str = "val") -> Tuple[float, Dict[str, float]]:
        """
        Evaluate model on a data split.

        Args:
            split: One of "val" or "test"

        Returns:
            Tuple of (loss, metrics dictionary)
        """
        self.model.eval()

        # Get data
        data = self.data_module.get_pytorch_data(feature_dim=self.model_config.feature_dim)
        claim_node_indices = self._shard_node_indices(
            self.data_module.get_claim_node_indices(split)
        )
        if not claim_node_indices:
            raise RuntimeError(f"No {split} claim nodes assigned to this rank")
        label_lookup = self._build_label_lookup(split)
        if not self._has_neighbor_sampling_backend():
            return self._evaluate_full_batch(data, claim_node_indices, label_lookup)

        # Create data loader
        loader = NeighborLoader(
            data,
            num_neighbors=self.training_config.num_neighbors,
            batch_size=self.training_config.batch_size,
            input_nodes=torch.tensor(claim_node_indices, dtype=torch.long),
            shuffle=False,
            num_workers=self.training_config.num_workers,
        )

        total_loss = 0.0
        all_predictions = []
        all_labels = []

        for batch in loader:
            local_claim_mask = torch.zeros(batch.num_nodes, dtype=torch.bool, device=self.device)
            local_claim_mask[: batch.batch_size] = True

            # Forward pass
            predictions = self.model(
                batch.x.to(self.device),
                batch.edge_index.to(self.device),
                claim_mask=local_claim_mask,
            )

            # Get labels for this batch
            seed_node_indices = batch.n_id[: batch.batch_size].cpu().tolist()
            batch_labels = torch.tensor(
                [label_lookup[node_idx] for node_idx in seed_node_indices],
                dtype=torch.float32,
                device=self.device,
            )

            # Compute loss
            loss = nn.BCELoss()(predictions, batch_labels)
            total_loss += loss.item()

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())

        # Compute metrics
        avg_loss = self._reduce_average(total_loss, len(loader))
        metrics = self._compute_metrics(
            self._gather_numpy_array(np.array(all_predictions)),
            self._gather_numpy_array(np.array(all_labels)),
        )

        return avg_loss, metrics

    def _train_full_batch(
        self,
        data: Data,
        claim_node_indices: List[int],
        label_lookup: Dict[int, float],
        epoch: int,
    ) -> Tuple[float, Dict[str, float]]:
        """Fallback training path when neighbor sampling extensions are unavailable."""
        self.optimizer.zero_grad()
        claim_mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=self.device)
        claim_mask[torch.tensor(claim_node_indices, dtype=torch.long, device=self.device)] = True

        predictions = self.model(
            data.x.to(self.device),
            data.edge_index.to(self.device),
            claim_mask=claim_mask,
        )
        labels = torch.tensor(
            [label_lookup[node_idx] for node_idx in claim_node_indices],
            dtype=torch.float32,
            device=self.device,
        )
        loss = nn.BCELoss()(predictions, labels)
        loss.backward()

        if self.training_config.gradient_clip_value > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.training_config.gradient_clip_value,
            )

        self.optimizer.step()

        if self.writer:
            self.writer.add_scalar("train/batch_loss", loss.item(), epoch)

        metrics = self._compute_metrics(
            self._gather_numpy_array(predictions.detach().cpu().numpy()),
            self._gather_numpy_array(labels.detach().cpu().numpy()),
        )
        return loss.item(), metrics

    @torch.no_grad()
    def _evaluate_full_batch(
        self,
        data: Data,
        claim_node_indices: List[int],
        label_lookup: Dict[int, float],
    ) -> Tuple[float, Dict[str, float]]:
        """Fallback evaluation path when neighbor sampling extensions are unavailable."""
        claim_mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=self.device)
        claim_mask[torch.tensor(claim_node_indices, dtype=torch.long, device=self.device)] = True

        predictions = self.model(
            data.x.to(self.device),
            data.edge_index.to(self.device),
            claim_mask=claim_mask,
        )
        labels = torch.tensor(
            [label_lookup[node_idx] for node_idx in claim_node_indices],
            dtype=torch.float32,
            device=self.device,
        )
        loss = nn.BCELoss()(predictions, labels)

        metrics = self._compute_metrics(
            self._gather_numpy_array(predictions.cpu().numpy()),
            self._gather_numpy_array(labels.cpu().numpy()),
        )
        return loss.item(), metrics

    @staticmethod
    def _has_neighbor_sampling_backend() -> bool:
        """NeighborLoader sampling requires either pyg-lib or torch-sparse."""
        return bool(importlib.util.find_spec("pyg_lib") or importlib.util.find_spec("torch_sparse"))

    def _compute_metrics(
        self,
        predictions: np.ndarray,
        labels: np.ndarray
    ) -> Dict[str, float]:
        """Compute evaluation metrics."""
        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
            roc_auc_score,
        )

        # Convert probabilities to binary predictions
        binary_preds = (predictions >= 0.5).astype(int)

        metrics = {
            "accuracy": accuracy_score(labels, binary_preds),
            "precision": precision_score(labels, binary_preds, zero_division=0),
            "recall": recall_score(labels, binary_preds, zero_division=0),
            "f1": f1_score(labels, binary_preds, zero_division=0),
        }

        # AUC only if we have both classes
        if len(np.unique(labels)) > 1:
            metrics["auc"] = roc_auc_score(labels, predictions)
        else:
            metrics["auc"] = 0.5

        return metrics

    def train(self) -> TrainingResult:
        """
        Run the complete training loop.

        Returns:
            TrainingResult with final metrics and history
        """
        if self.model is None or self.data_module is None:
            raise RuntimeError("Must call setup() before train()")

        self._main_process_log("Starting training...")
        start_time = time.time()

        for epoch in range(self.training_config.num_epochs):
            epoch_start = time.time()
            self.current_epoch = epoch

            # Training
            train_loss, train_metrics = self.train_epoch(epoch)

            # Validation
            if epoch % self.training_config.eval_frequency == 0:
                val_loss, val_metrics = self.evaluate("val")
            else:
                val_loss, val_metrics = train_loss, train_metrics.copy()

            # Update scheduler
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
                current_lr = self.scheduler.get_last_lr()[0] if hasattr(self.scheduler, 'get_last_lr') else current_lr

            # Log to TensorBoard
            if self.writer:
                self.writer.add_scalar('train/loss', train_loss, epoch)
                self.writer.add_scalar('val/loss', val_loss, epoch)
                self.writer.add_scalar('train/lr', current_lr, epoch)
                for metric_name, value in train_metrics.items():
                    self.writer.add_scalar(f'train/{metric_name}', value, epoch)
                for metric_name, value in val_metrics.items():
                    self.writer.add_scalar(f'val/{metric_name}', value, epoch)

            # Record metrics
            epoch_time = time.time() - epoch_start
            metrics = TrainingMetrics(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                learning_rate=current_lr,
                epoch_time=epoch_time,
            )
            self.training_history.append(metrics)

            # Log progress
            self._main_process_log(
                f"Epoch {epoch:3d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val F1: {val_metrics['f1']:.4f} | "
                f"LR: {current_lr:.6f} | "
                f"Time: {epoch_time:.1f}s"
            )

            # Checkpointing
            if val_loss < self.best_val_score:
                self.best_val_score = val_loss
                self.best_epoch = epoch
                self.patience_counter = 0

                if self.training_config.save_best_only:
                    self._save_checkpoint("best_model.pt")
            else:
                self.patience_counter += 1

            # Periodic checkpointing
            if epoch % self.training_config.checkpoint_frequency == 0:
                self._save_checkpoint(f"checkpoint_epoch_{epoch}.pt")

            # Early stopping
            if self.patience_counter >= self.training_config.early_stopping_patience:
                self._main_process_log(
                    f"Early stopping at epoch {epoch} "
                    f"(no improvement for {self.patience_counter} epochs)"
                )
                break

        self._save_checkpoint("final_model.pt")

        # Load best model
        self._load_checkpoint("best_model.pt")

        # Final evaluation
        final_train_loss, final_train_metrics = self.evaluate("train")
        final_val_loss, final_val_metrics = self.evaluate("val")

        # Test evaluation
        test_loss, test_metrics = self.evaluate("test")

        total_time = time.time() - start_time

        self._main_process_log(f"Training complete in {total_time:.1f}s")
        self._main_process_log(
            f"Best epoch: {self.best_epoch}, Best val loss: {self.best_val_score:.4f}"
        )
        self._main_process_log(
            f"Test F1: {test_metrics['f1']:.4f}, Test AUC: {test_metrics['auc']:.4f}"
        )

        # Create result
        checkpoint_path = os.path.join(self.training_config.checkpoint_dir, "best_model.pt")
        result = TrainingResult(
            model_config=self.model_config,
            training_config=self.training_config,
            best_epoch=self.best_epoch,
            best_val_score=self.best_val_score,
            final_train_metrics=final_train_metrics,
            final_val_metrics=final_val_metrics,
            test_metrics=test_metrics,
            training_history=self.training_history,
            checkpoint_path=checkpoint_path,
            total_training_time=total_time,
        )

        # Save result
        result_path = os.path.join(self.training_config.checkpoint_dir, "training_result.json")
        if self.is_main_process:
            result.save(result_path)

        # Close writer
        if self.writer:
            self.writer.close()

        return result

    def _save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        path = self._checkpoint_path(filename)
        if self.is_main_process:
            model = self.model.module if isinstance(self.model, DistributedDataParallel) else self.model
            torch.save({
                'epoch': self.current_epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'best_val_score': self.best_val_score,
                'model_config': self.model_config.to_dict(),
                'world_size': self.world_size,
            }, path)
            logger.debug(f"Saved checkpoint to {path}")
        self._distributed_barrier()

    def _load_checkpoint(self, filename: str):
        """Load model checkpoint."""
        path = self._checkpoint_path(filename)
        self._distributed_barrier()
        checkpoint = torch.load(path, map_location=self.device)
        model = self.model.module if isinstance(self.model, DistributedDataParallel) else self.model
        model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_score = checkpoint['best_val_score']
        logger.debug(f"Loaded checkpoint from {path}")

    def predict(self, claim_ids: List[str]) -> np.ndarray:
        """
        Make predictions on claims.

        Args:
            claim_ids: List of claim IDs to predict

        Returns:
            Array of fraud probabilities
        """
        self.model.eval()

        data = self.data_module.get_pytorch_data(feature_dim=self.model_config.feature_dim)

        # Get indices for claims
        claim_indices = []
        for claim_id in claim_ids:
            if claim_id in self.data_module.claim_ids:
                node_idx = self.data_module.graph_builder.graph.get_node_index(
                    claim_id,
                    NodeType.CLAIM,
                )
                if node_idx is not None:
                    claim_indices.append(node_idx)

        if not claim_indices:
            logger.warning("No valid claim IDs found")
            return np.array([])

        claim_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        claim_mask[claim_indices] = True

        with torch.no_grad():
            predictions = self.model(
                data.x.to(self.device),
                data.edge_index.to(self.device),
                claim_mask=claim_mask.to(self.device),
            )

        return predictions.cpu().numpy()


def create_trainer(
    model_config: Optional[ModelConfig] = None,
    training_config: Optional[TrainingConfig] = None,
    data_path: Optional[str] = None,
    **kwargs
) -> GNNTrainer:
    """
    Factory function to create a GNNTrainer.

    Args:
        model_config: Optional model configuration (uses defaults if None)
        training_config: Optional training configuration (uses defaults if None)
        data_path: Optional path to training data
        **kwargs: Additional arguments to override config values

    Returns:
        Initialized GNNTrainer instance
    """
    # Create configs
    if model_config is None:
        model_config = ModelConfig()

    if training_config is None:
        training_config = TrainingConfig()

    # Apply kwargs overrides
    for key, value in kwargs.items():
        if hasattr(model_config, key):
            setattr(model_config, key, value)
        elif hasattr(training_config, key):
            setattr(training_config, key, value)

    # Create trainer
    trainer = GNNTrainer(
        model_config=model_config,
        training_config=training_config,
    )

    # Prepare data if path provided
    if data_path is not None:
        trainer.prepare_data(data_path)
        trainer.setup()

    return trainer


def main():
    """
    Main training script entry point.

    Run with: python -m models.gnn.training --data_path path/to/data.json
    """
    import argparse

    parser = argparse.ArgumentParser(description="Train GNN fraud detection model")
    parser.add_argument("--data_path", type=str, required=True, help="Path to training data JSON")
    parser.add_argument("--model_type", type=str, default="graphsage", choices=["graphsage", "gat", "heterogeneous"])
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--preset", type=str, choices=["quick_test", "small", "medium", "large"], help="Use preset configuration")

    args = parser.parse_args()

    # Create configs
    if args.preset:
        from .config import create_config_from_preset, create_model_config_from_preset
        training_config = create_config_from_preset(args.preset)
        model_config = create_model_config_from_preset(args.preset)
    else:
        model_config = ModelConfig(
            model_type=args.model_type,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
        )
        training_config = TrainingConfig(
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            checkpoint_dir=args.checkpoint_dir,
        )

    # Override data path
    training_config.train_data_path = args.data_path

    # Create and run trainer
    trainer = create_trainer(
        model_config=model_config,
        training_config=training_config,
        data_path=args.data_path,
    )

    result = trainer.train()

    print(f"\nTraining complete!")
    print(f"Best epoch: {result.best_epoch}")
    print(f"Best validation loss: {result.best_val_score:.4f}")
    print(f"Test F1: {result.test_metrics['f1']:.4f}")
    print(f"Test AUC: {result.test_metrics['auc']:.4f}")


if __name__ == "__main__":
    main()
