"""
Model Optimization Module

Provides hyperparameter tuning, model ensembling, and performance tracking
for GNN fraud detection models.
"""

import logging
import json
import hashlib
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from backend.core.gnn_model import (
    GraphSAGEFraudModel,
    GATFraudModel,
    GNNWrapper,
)

logger = logging.getLogger(__name__)


class OptimizerType(str, Enum):
    """Optimizer types for hyperparameter tuning."""
    ADAM = "adam"
    ADAMW = "adamw"
    SGD = "sgd"
    RMSPROP = "rmsprop"


class SchedulerType(str, Enum):
    """Learning rate scheduler types."""
    STEP = "step"
    COSINE = "cosine"
    PLATEAU = "plateau"
    EXPONENTIAL = "exponential"
    NONE = "none"


class EnsembleMethod(str, Enum):
    """Ensemble methods for model combination."""
    VOTING = "voting"
    WEIGHTED = "weighted"
    STACKING = "stacking"
    AVERAGING = "averaging"


@dataclass
class HyperparameterConfig:
    """
    Hyperparameter configuration for model training.

    Attributes:
        # Model architecture
        hidden_dim: Hidden layer dimension
        num_layers: Number of GNN layers
        dropout: Dropout probability
        num_heads: Number of attention heads (for GAT)
        aggr: Aggregation method (for GraphSAGE)

        # Training
        learning_rate: Initial learning rate
        weight_decay: L2 regularization coefficient
        optimizer: Optimizer type
        scheduler: Learning rate scheduler type
        batch_size: Batch size for training

        # Regularization
        label_smoothing: Label smoothing factor
        dropout_edge: Edge dropout probability
    """
    # Model architecture
    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.3
    num_heads: int = 4
    aggr: str = "mean"

    # Training
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    optimizer: OptimizerType = OptimizerType.ADAM
    scheduler: SchedulerType = SchedulerType.COSINE
    batch_size: int = 64

    # Regularization
    label_smoothing: float = 0.0
    dropout_edge: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HyperparameterConfig':
        """Create from dictionary."""
        return cls(**{
            k: v if k != 'optimizer' else OptimizerType(v) if isinstance(v, str) else v
            for k, v in data.items()
            if k in cls.__dataclass_fields__
        })

    def get_hash(self) -> str:
        """Get a unique hash for this configuration."""
        config_str = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:12]

    def __str__(self) -> str:
        """String representation."""
        return f"HP-{self.get_hash()}"


@dataclass
class ExperimentResult:
    """
    Result of a hyperparameter tuning experiment.

    Attributes:
        experiment_id: Unique experiment identifier
        config: Hyperparameter configuration used
        train_loss: Final training loss
        val_loss: Final validation loss
        metrics: Dictionary of evaluation metrics
        training_time: Time taken to train (seconds)
        timestamp: Experiment timestamp
        checkpoint_path: Path to saved model checkpoint
    """
    experiment_id: str
    config: HyperparameterConfig
    train_loss: float
    val_loss: float
    metrics: Dict[str, float]
    training_time: float
    timestamp: datetime
    checkpoint_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "experiment_id": self.experiment_id,
            "config": self.config.to_dict(),
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "metrics": self.metrics,
            "training_time": self.training_time,
            "timestamp": self.timestamp.isoformat(),
            "checkpoint_path": self.checkpoint_path,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ExperimentResult':
        """Create from dictionary."""
        config = HyperparameterConfig.from_dict(data["config"])
        return cls(
            experiment_id=data["experiment_id"],
            config=config,
            train_loss=data["train_loss"],
            val_loss=data["val_loss"],
            metrics=data["metrics"],
            training_time=data["training_time"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            checkpoint_path=data.get("checkpoint_path"),
        )


class HyperparameterTuner:
    """
    Hyperparameter tuning using grid search and random search.

    Supports:
    - Grid search over specified parameter ranges
    - Random search for efficient exploration
    - Early stopping based on validation performance
    - Parallel execution of experiments
    """

    def __init__(
        self,
        search_space: Dict[str, List[Any]],
        model_type: str = "graphsage",
        max_experiments: int = 50,
        early_stopping_patience: int = 5,
        output_dir: str = "experiments",
    ):
        """
        Initialize hyperparameter tuner.

        Args:
            search_space: Dictionary of parameter ranges to search
                Example: {"hidden_dim": [64, 128, 256], "learning_rate": [0.001, 0.0001]}
            model_type: Type of GNN model
            max_experiments: Maximum number of experiments to run
            early_stopping_patience: Patience for early stopping
            output_dir: Directory to save experiment results
        """
        self.search_space = search_space
        self.model_type = model_type
        self.max_experiments = max_experiments
        self.early_stopping_patience = early_stopping_patience
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.experiments: List[ExperimentResult] = []
        self.best_experiment: Optional[ExperimentResult] = None

    def generate_grid_configs(self) -> List[HyperparameterConfig]:
        """
        Generate all combinations for grid search.

        Returns:
            List of HyperparameterConfig objects
        """
        import itertools

        param_names = list(self.search_space.keys())
        param_values = [self.search_space[name] for name in param_names]

        configs = []
        for combination in itertools.product(*param_values):
            config_dict = dict(zip(param_names, combination))
            configs.append(HyperparameterConfig(**config_dict))

        logger.info(f"Generated {len(configs)} configurations for grid search")
        return configs

    def generate_random_configs(self, n_configs: int) -> List[HyperparameterConfig]:
        """
        Generate random configurations for random search.

        Args:
            n_configs: Number of configurations to generate

        Returns:
            List of HyperparameterConfig objects
        """
        configs = []
        for _ in range(n_configs):
            config_dict = {}
            for param_name, param_values in self.search_space.items():
                config_dict[param_name] = np.random.choice(param_values)

            configs.append(HyperparameterConfig(**config_dict))

        logger.info(f"Generated {len(configs)} random configurations")
        return configs

    def run_experiment(
        self,
        config: HyperparameterConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 50,
        feature_dim: int = 128,
        device: str = "cpu",
    ) -> ExperimentResult:
        """
        Run a single experiment with given configuration.

        Args:
            config: Hyperparameter configuration
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of training epochs
            feature_dim: Input feature dimension
            device: Device to train on

        Returns:
            ExperimentResult
        """
        experiment_id = f"exp-{config.get_hash()}-{int(time.time())}"
        start_time = time.time()

        logger.info(f"Running experiment {experiment_id} with config: {config}")

        # Create model based on type
        if self.model_type == "graphsage":
            model = GraphSAGEFraudModel(
                feature_dim=feature_dim,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
                dropout=config.dropout,
                aggr=config.aggr,
            )
        elif self.model_type == "gat":
            model = GATFraudModel(
                feature_dim=feature_dim,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                dropout=config.dropout,
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        model = model.to(device)

        # Create optimizer
        if config.optimizer == OptimizerType.ADAM:
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay
            )
        elif config.optimizer == OptimizerType.ADAMW:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay
            )
        elif config.optimizer == OptimizerType.SGD:
            optimizer = torch.optim.SGD(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
                momentum=0.9,
            )
        else:
            raise ValueError(f"Unknown optimizer: {config.optimizer}")

        # Create scheduler
        scheduler: Optional[_LRScheduler] = None
        if config.scheduler == SchedulerType.COSINE:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=num_epochs
            )
        elif config.scheduler == SchedulerType.STEP:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=num_epochs // 3, gamma=0.1
            )
        elif config.scheduler == SchedulerType.PLATEAU:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', patience=5
            )
        elif config.scheduler == SchedulerType.EXPONENTIAL:
            scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=0.95
            )

        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        train_losses = []
        val_losses = []

        criterion = nn.BCELoss()

        for epoch in range(num_epochs):
            # Training
            model.train()
            train_loss = 0.0
            for batch in train_loader:
                # Assuming batch has: x, edge_index, claim_idx, labels
                if len(batch) >= 4:
                    x, edge_index, claim_idx, labels = batch[:4]
                    x, edge_index, claim_idx, labels = (
                        x.to(device),
                        edge_index.to(device),
                        claim_idx.to(device),
                        labels.float().to(device),
                    )

                    optimizer.zero_grad()
                    outputs = model(x, edge_index, claim_mask=claim_idx)
                    loss = criterion(outputs.squeeze(), labels)

                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item()

            train_loss /= len(train_loader)
            train_losses.append(train_loss)

            # Validation
            model.eval()
            val_loss = 0.0
            all_preds = []
            all_labels = []

            with torch.no_grad():
                for batch in val_loader:
                    if len(batch) >= 4:
                        x, edge_index, claim_idx, labels = batch[:4]
                        x, edge_index, claim_idx, labels = (
                            x.to(device),
                            edge_index.to(device),
                            claim_idx.to(device),
                            labels.float().to(device),
                        )

                        outputs = model(x, edge_index, claim_mask=claim_idx)
                        loss = criterion(outputs.squeeze(), labels)
                        val_loss += loss.item()

                        all_preds.extend(outputs.squeeze().cpu().tolist())
                        all_labels.extend(labels.cpu().tolist())

            val_loss /= len(val_loader)
            val_losses.append(val_loss)

            # Update scheduler
            if scheduler:
                if config.scheduler == SchedulerType.PLATEAU:
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # Calculate metrics
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

        metrics = {
            "accuracy": accuracy_score(all_labels, (all_preds >= 0.5).astype(int)),
            "precision": precision_score(all_labels, (all_preds >= 0.5).astype(int), zero_division=0),
            "recall": recall_score(all_labels, (all_preds >= 0.5).astype(int), zero_division=0),
            "f1": f1_score(all_labels, (all_preds >= 0.5).astype(int), zero_division=0),
        }

        if len(np.unique(all_labels)) > 1:
            metrics["auc"] = roc_auc_score(all_labels, all_preds)
        else:
            metrics["auc"] = 0.5

        training_time = time.time() - start_time

        # Save checkpoint
        checkpoint_path = self.output_dir / f"{experiment_id}.pt"
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': config.to_dict(),
            'metrics': metrics,
            'train_losses': train_losses,
            'val_losses': val_losses,
        }, checkpoint_path)

        # Create result
        result = ExperimentResult(
            experiment_id=experiment_id,
            config=config,
            train_loss=train_losses[-1] if train_losses else 0.0,
            val_loss=val_losses[-1] if val_losses else 0.0,
            metrics=metrics,
            training_time=training_time,
            timestamp=datetime.utcnow(),
            checkpoint_path=str(checkpoint_path),
        )

        logger.info(f"Experiment {experiment_id} completed: F1={metrics['f1']:.4f}, AUC={metrics['auc']:.4f}")

        return result

    def run_grid_search(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 50,
        feature_dim: int = 128,
        device: str = "cpu",
    ) -> List[ExperimentResult]:
        """
        Run grid search over all parameter combinations.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of training epochs per experiment
            feature_dim: Input feature dimension
            device: Device to train on

        Returns:
            List of ExperimentResult objects, sorted by validation F1
        """
        configs = self.generate_grid_configs()

        # Limit to max_experiments
        if len(configs) > self.max_experiments:
            configs = configs[:self.max_experiments]

        results = []
        for i, config in enumerate(configs):
            logger.info(f"Running grid search experiment {i+1}/{len(configs)}")

            try:
                result = self.run_experiment(
                    config,
                    train_loader,
                    val_loader,
                    num_epochs=num_epochs,
                    feature_dim=feature_dim,
                    device=device,
                )
                results.append(result)

            except Exception as e:
                logger.error(f"Experiment failed: {e}")
                continue

        # Sort by F1 score
        results.sort(key=lambda r: r.metrics['f1'], reverse=True)

        self.experiments.extend(results)
        self.best_experiment = results[0] if results else None

        # Save results
        self._save_results(results)

        return results

    def run_random_search(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 50,
        feature_dim: int = 128,
        device: str = "cpu",
        n_configs: Optional[int] = None,
    ) -> List[ExperimentResult]:
        """
        Run random search over parameter space.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of training epochs per experiment
            feature_dim: Input feature dimension
            device: Device to train on
            n_configs: Number of random configurations to try

        Returns:
            List of ExperimentResult objects, sorted by validation F1
        """
        n_configs = n_configs or self.max_experiments

        configs = self.generate_random_configs(n_configs)

        results = []
        for i, config in enumerate(configs):
            logger.info(f"Running random search experiment {i+1}/{len(configs)}")

            try:
                result = self.run_experiment(
                    config,
                    train_loader,
                    val_loader,
                    num_epochs=num_epochs,
                    feature_dim=feature_dim,
                    device=device,
                )
                results.append(result)

            except Exception as e:
                logger.error(f"Experiment failed: {e}")
                continue

        # Sort by F1 score
        results.sort(key=lambda r: r.metrics['f1'], reverse=True)

        self.experiments.extend(results)
        self.best_experiment = results[0] if results else None

        # Save results
        self._save_results(results)

        return results

    def _save_results(self, results: List[ExperimentResult]):
        """Save experiment results to JSON."""
        results_file = self.output_dir / f"results_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"

        data = {
            "search_space": self.search_space,
            "model_type": self.model_type,
            "total_experiments": len(results),
            "best_experiment": self.best_experiment.to_dict() if self.best_experiment else None,
            "experiments": [r.to_dict() for r in results],
        }

        with open(results_file, 'w') as f:
            json.dump(data, f, indent=2, default=str)

        logger.info(f"Saved results to {results_file}")

    def get_best_config(self) -> Optional[HyperparameterConfig]:
        """Get the best configuration from all experiments."""
        if self.best_experiment:
            return self.best_experiment.config
        return None


class ModelEnsemble:
    """
    Ensemble of multiple GNN models for improved predictions.

    Supports:
    - Voting ensemble
    - Weighted averaging
    - Stacking with meta-learner
    """

    def __init__(
        self,
        models: List[nn.Module],
        weights: Optional[List[float]] = None,
        ensemble_type: str = "voting",
    ):
        """
        Initialize model ensemble.

        Args:
            models: List of trained models
            weights: Optional weights for weighted averaging
            ensemble_type: Type of ensemble ('voting', 'weighted', 'stacking')
        """
        self.models = models
        self.ensemble_type = ensemble_type

        if weights is not None:
            if len(weights) != len(models):
                raise ValueError("Weights must match number of models")
            self.weights = torch.tensor(weights)
        else:
            self.weights = torch.ones(len(models)) / len(models)

        self.device = next(models).device if models else "cpu"

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        claim_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Make ensemble prediction.

        Args:
            x: Node features
            edge_index: Graph connectivity
            claim_mask: Boolean mask for claim nodes

        Returns:
            Ensemble predictions
        """
        predictions = []

        for model in self.models:
            model.eval()
            pred = model(x, edge_index, claim_mask=claim_mask)
            predictions.append(pred)

        predictions = torch.stack(predictions)

        if self.ensemble_type == "voting":
            # Hard voting
            avg_preds = predictions.mean(dim=0)
        elif self.ensemble_type == "weighted":
            # Weighted averaging
            weighted_preds = predictions * self.weights.view(-1, 1)
            avg_preds = weighted_preds.sum(dim=0)
        else:
            # Default to simple averaging
            avg_preds = predictions.mean(dim=0)

        return avg_preds

    def save(self, path: str):
        """Save ensemble configuration."""
        ensemble_data = {
            "ensemble_type": self.ensemble_type,
            "weights": self.weights.tolist(),
            "num_models": len(self.models),
        }

        # Save each model
        for i, model in enumerate(self.models):
            model_path = f"{path}_model_{i}.pt"
            torch.save(model.state_dict(), model_path)

        # Save ensemble config
        with open(f"{path}_config.json", 'w') as f:
            json.dump(ensemble_data, f)

    @classmethod
    def load(cls, path: str, model_classes: List[type], device: str = "cpu") -> 'ModelEnsemble':
        """Load ensemble from disk."""
        with open(f"{path}_config.json", 'r') as f:
            ensemble_data = json.load(f)

        models = []
        for i in range(ensemble_data["num_models"]):
            model = model_classes[i]()
            model_path = f"{path}_model_{i}.pt"
            model.load_state_dict(torch.load(model_path, map_location=device))
            model = model.to(device)
            models.append(model)

        return cls(
            models=models,
            weights=ensemble_data["weights"],
            ensemble_type=ensemble_data["ensemble_type"],
        )


class ModelTracker:
    """
    Track model versions and performance metrics over time.

    Provides:
    - Model versioning
    - Performance history
    - Rollback capabilities
    """

    def __init__(self, tracking_dir: str = "model_tracking"):
        """
        Initialize model tracker.

        Args:
            tracking_dir: Directory to store tracking data
        """
        self.tracking_dir = Path(tracking_dir)
        self.tracking_dir.mkdir(parents=True, exist_ok=True)

        self.models_db: Dict[str, Dict[str, Any]] = {}

    def register_model(
        self,
        model_id: str,
        config: Dict[str, Any],
        metrics: Dict[str, float],
        checkpoint_path: str,
        tags: List[str] = None,
    ) -> str:
        """
        Register a model version.

        Args:
            model_id: Unique model identifier
            config: Model configuration
            metrics: Performance metrics
            checkpoint_path: Path to model checkpoint
            tags: Optional tags for filtering

        Returns:
            Version ID
        """
        version_id = f"{model_id}_{int(time.time())}"

        model_info = {
            "version_id": version_id,
            "model_id": model_id,
            "config": config,
            "metrics": metrics,
            "checkpoint_path": checkpoint_path,
            "tags": tags or [],
            "created_at": datetime.utcnow().isoformat(),
        }

        # Store in models database
        if model_id not in self.models_db:
            self.models_db[model_id] = []

        self.models_db[model_id].append(model_info)

        # Save to disk
        model_file = self.tracking_dir / f"{model_id}.json"
        with open(model_file, 'w') as f:
            json.dump(self.models_db[model_id], f, indent=2, default=str)

        logger.info(f"Registered model version: {version_id}")
        return version_id

    def get_best_model(
        self,
        model_id: str,
        metric: str = "f1",
        tag: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Get the best performing model version.

        Args:
            model_id: Model identifier
            metric: Metric to optimize
            tag: Optional tag filter

        Returns:
            Best model info, or None if no models found
        """
        if model_id not in self.models_db:
            return None

        versions = self.models_db[model_id]

        # Filter by tag if specified
        if tag:
            versions = [v for v in versions if tag in v.get("tags", [])]

        if not versions:
            return None

        # Sort by metric (higher is better for these metrics)
        ascending_metrics = ["train_loss", "val_loss"]
        descending_metrics = ["accuracy", "precision", "recall", "f1", "auc"]

        reverse = metric in descending_metrics

        sorted_versions = sorted(
            versions,
            key=lambda v: v["metrics"].get(metric, 0),
            reverse=reverse,
        )

        return sorted_versions[0]

    def get_model_history(
        self,
        model_id: str,
    ) -> List[Dict[str, Any]]:
        """Get full history for a model."""
        return self.models_db.get(model_id, [])

    def list_models(self) -> List[str]:
        """List all registered model IDs."""
        return list(self.models_db.keys())


def create_hyperparameter_tuner(
    search_space: Dict[str, List[Any]],
    model_type: str = "graphsage",
    **kwargs
) -> HyperparameterTuner:
    """Factory function to create HyperparameterTuner."""
    return HyperparameterTuner(
        search_space=search_space,
        model_type=model_type,
        **kwargs
    )


# Preset search spaces
SEARCH_SPACES = {
    "basic": {
        "hidden_dim": [64, 128, 256],
        "num_layers": [2, 3, 4],
        "dropout": [0.2, 0.3, 0.5],
        "learning_rate": [0.001, 0.0001],
    },
    "comprehensive": {
        "hidden_dim": [64, 128, 256, 512],
        "num_layers": [2, 3, 4, 5],
        "dropout": [0.1, 0.2, 0.3, 0.5],
        "learning_rate": [0.01, 0.001, 0.0001, 0.00001],
        "weight_decay": [0.0, 1e-5, 1e-4],
        "optimizer": ["adam", "adamw"],
        "scheduler": ["cosine", "step", "plateau"],
    },
    "gattuning": {
        "num_heads": [2, 4, 8],
        "hidden_dim": [128, 256],
        "num_layers": [3, 4],
        "dropout": [0.2, 0.3, 0.5],
        "learning_rate": [0.001, 0.0001],
    },
}
