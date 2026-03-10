"""
Training Configuration Module

Defines hyperparameters and configuration for GNN training.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from enum import Enum


class ModelType(str, Enum):
    """Supported GNN model types."""
    GRAPHSAGE = "graphsage"
    GAT = "gat"
    HETEROGENEOUS = "heterogeneous"


class OptimizerType(str, Enum):
    """Supported optimizer types."""
    ADAM = "adam"
    ADAMW = "adamw"
    SGD = "sgd"


class SchedulerType(str, Enum):
    """Supported learning rate scheduler types."""
    STEP = "step"
    COSINE = "cosine"
    PLATEAU = "plateau"
    NONE = "none"


@dataclass
class ModelConfig:
    """
    Model architecture configuration.

    Attributes:
        model_type: Type of GNN model to use
        feature_dim: Input feature dimension
        hidden_dim: Hidden layer dimension
        num_layers: Number of GNN layers
        dropout: Dropout probability
        num_heads: Number of attention heads (for GAT)
        aggr: Aggregation method for GraphSAGE
    """
    model_type: ModelType = ModelType.GRAPHSAGE
    feature_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.3
    num_heads: int = 4
    aggr: str = "mean"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_type": self.model_type.value,
            "feature_dim": self.feature_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "num_heads": self.num_heads,
            "aggr": self.aggr,
        }


@dataclass
class TrainingConfig:
    """
    Training configuration for GNN models.

    Attributes:
        # Data settings
        train_data_path: Path to training data JSON file
        val_data_path: Path to validation data JSON file
        test_data_path: Path to test data JSON file
        train_ratio: Ratio of data to use for training (if loading single file)
        batch_size: Batch size for training
        num_neighbors: Number of neighbors to sample for each node
        max_graph_size: Maximum number of nodes in graph

        # Training settings
        num_epochs: Maximum number of training epochs
        learning_rate: Initial learning rate
        weight_decay: L2 regularization coefficient
        optimizer: Optimizer to use
        scheduler: Learning rate scheduler type
        early_stopping_patience: Epochs to wait before early stopping
        gradient_clip_value: Maximum gradient norm (0 to disable)

        # Checkpointing
        checkpoint_dir: Directory to save checkpoints
        save_best_only: Only save best model checkpoints
        checkpoint_frequency: Save checkpoint every N epochs

        # Logging
        log_dir: Directory for TensorBoard logs
        log_frequency: Log metrics every N batches

        # Evaluation
        eval_frequency: Evaluate validation set every N epochs
        eval_metrics: List of metrics to compute

        # Hardware
        device: Device to train on (auto, cpu, cuda)
        num_workers: Number of data loading workers
        pin_memory: Pin memory for faster GPU transfer

        # Reproducibility
        random_seed: Random seed for reproducibility
    """
    # Data settings
    train_data_path: Optional[str] = None
    val_data_path: Optional[str] = None
    test_data_path: Optional[str] = None
    train_ratio: float = 0.7
    batch_size: int = 64
    num_neighbors: List[int] = field(default_factory=lambda: [25, 10])
    max_graph_size: int = 100000
    enable_implicit_links: bool = True

    # Training settings
    num_epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    optimizer: OptimizerType = OptimizerType.ADAM
    scheduler: SchedulerType = SchedulerType.COSINE
    early_stopping_patience: int = 10
    gradient_clip_value: float = 1.0

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_best_only: bool = True
    checkpoint_frequency: int = 5

    # Logging
    log_dir: str = "logs"
    log_frequency: int = 10
    use_tensorboard: bool = True

    # Evaluation
    eval_frequency: int = 1
    eval_metrics: List[str] = field(default_factory=lambda: [
        "loss", "accuracy", "precision", "recall", "f1", "auc"
    ])

    # Hardware
    device: str = "auto"
    num_workers: int = 4
    pin_memory: bool = True
    distributed_backend: str = "nccl"
    master_port: int = 29500
    run_name: Optional[str] = None

    # Reproducibility
    random_seed: int = 42

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.train_ratio <= 0 or self.train_ratio >= 1:
            raise ValueError("train_ratio must be between 0 and 1")

        if self.num_epochs <= 0:
            raise ValueError("num_epochs must be positive")

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

    def get_device(self) -> str:
        """Get the device to use for training."""
        if self.device == "auto":
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "train_data_path": self.train_data_path,
            "val_data_path": self.val_data_path,
            "test_data_path": self.test_data_path,
            "train_ratio": self.train_ratio,
            "batch_size": self.batch_size,
            "num_neighbors": self.num_neighbors,
            "max_graph_size": self.max_graph_size,
            "enable_implicit_links": self.enable_implicit_links,
            "num_epochs": self.num_epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "optimizer": self.optimizer.value,
            "scheduler": self.scheduler.value,
            "early_stopping_patience": self.early_stopping_patience,
            "gradient_clip_value": self.gradient_clip_value,
            "checkpoint_dir": self.checkpoint_dir,
            "save_best_only": self.save_best_only,
            "checkpoint_frequency": self.checkpoint_frequency,
            "log_dir": self.log_dir,
            "use_tensorboard": self.use_tensorboard,
            "eval_frequency": self.eval_frequency,
            "eval_metrics": self.eval_metrics,
            "device": self.device,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "distributed_backend": self.distributed_backend,
            "master_port": self.master_port,
            "run_name": self.run_name,
            "random_seed": self.random_seed,
        }


# Preset configurations for common scenarios
PRESETS: Dict[str, Dict[str, Any]] = {
    "quick_test": {
        "num_epochs": 5,
        "batch_size": 16,
        "early_stopping_patience": 2,
        "eval_frequency": 1,
        "checkpoint_frequency": 10,
    },
    "small": {
        "num_epochs": 50,
        "batch_size": 32,
        "hidden_dim": 64,
        "num_layers": 2,
        "early_stopping_patience": 10,
    },
    "medium": {
        "num_epochs": 100,
        "batch_size": 64,
        "hidden_dim": 128,
        "num_layers": 3,
        "early_stopping_patience": 15,
    },
    "large": {
        "num_epochs": 200,
        "batch_size": 128,
        "hidden_dim": 256,
        "num_layers": 4,
        "early_stopping_patience": 20,
    },
}


def create_config_from_preset(preset: str, **overrides) -> TrainingConfig:
    """
    Create a TrainingConfig from a preset with optional overrides.

    Args:
        preset: Name of the preset configuration
        **overrides: Configuration values to override

    Returns:
        TrainingConfig instance

    Raises:
        ValueError: If preset is not found
    """
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(PRESETS.keys())}")

    config_dict = PRESETS[preset].copy()
    config_dict.update(overrides)

    # Filter to only TrainingConfig fields (exclude ModelConfig fields)
    model_fields = {f.name for f in ModelConfig.__dataclass_fields__.values()}
    filtered_dict = {k: v for k, v in config_dict.items() if k not in model_fields}

    return TrainingConfig(**filtered_dict)


def create_model_config_from_preset(preset: str, **overrides) -> ModelConfig:
    """
    Create a ModelConfig from a preset with optional overrides.

    Args:
        preset: Name of the preset configuration
        **overrides: Configuration values to override

    Returns:
        ModelConfig instance

    Raises:
        ValueError: If preset is not found
    """
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(PRESETS.keys())}")

    config_dict = PRESETS[preset].copy()
    config_dict.update(overrides)

    # Filter to only ModelConfig fields
    model_fields = {f.name for f in ModelConfig.__dataclass_fields__.values()}
    filtered_dict = {k: v for k, v in config_dict.items() if k in model_fields}

    return ModelConfig(**filtered_dict)
