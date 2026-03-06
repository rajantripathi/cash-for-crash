#!/usr/bin/env python3
"""
Training Script Entry Point

Convenient script for training GNN fraud detection models.
Can be run directly: python train_model.py --data_path path/to/data.json
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch.distributed as dist

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from models.gnn.training import create_trainer
from models.gnn.config import ModelConfig, TrainingConfig, ModelType, create_config_from_preset, create_model_config_from_preset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()],
)

logger = logging.getLogger(__name__)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train GNN fraud detection model for Ghost Network",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test with default settings
  python train_model.py --data_path data/raw/claims.json --preset quick_test

  # Full training with custom hyperparameters
  python train_model.py --data_path data/raw/claims.json --model_type graphsage --hidden_dim 256 --num_epochs 200

  # Resume from checkpoint
  python train_model.py --data_path data/raw/claims.json --resume_from checkpoints/checkpoint_epoch_50.pt

Available presets:
  - quick_test: 5 epochs, small batch size (for testing)
  - small: 50 epochs, 64 hidden dim
  - medium: 100 epochs, 128 hidden dim (default)
  - large: 200 epochs, 256 hidden dim
        """
    )

    # Data arguments
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to training data JSON file"
    )
    parser.add_argument(
        "--val_data_path",
        type=str,
        default=None,
        help="Path to validation data (if separate from training)"
    )
    parser.add_argument(
        "--test_data_path",
        type=str,
        default=None,
        help="Path to test data (if separate from training)"
    )

    # Model architecture
    parser.add_argument(
        "--model_type",
        type=str,
        default="graphsage",
        choices=["graphsage", "gat", "heterogeneous"],
        help="Type of GNN model to use"
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=None,
        help="Hidden layer dimension (overrides preset)"
    )
    parser.add_argument(
        "--num_layers",
        type=int,
        default=None,
        help="Number of GNN layers (overrides preset)"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Dropout probability (overrides preset)"
    )
    parser.add_argument(
        "--num_heads",
        type=int,
        default=None,
        help="Number of attention heads for GAT (overrides preset)"
    )

    # Training hyperparameters
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=None,
        help="Maximum number of training epochs (overrides preset)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size for training (overrides preset)"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Learning rate (overrides preset)"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=None,
        help="Weight decay for regularization (overrides preset)"
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=None,
        help="Patience for early stopping (overrides preset)"
    )

    # System settings
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to train on"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Number of data loading workers (overrides preset)"
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )

    # Checkpointing
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--save_best_only",
        action="store_true",
        default=True,
        help="Only save best model checkpoints"
    )

    # Presets
    parser.add_argument(
        "--preset",
        type=str,
        choices=["quick_test", "small", "medium", "large"],
        default=None,
        help="Use preset configuration"
    )

    # Features
    parser.add_argument(
        "--enable_implicit_links",
        action="store_true",
        default=True,
        help="Enable implicit link generation"
    )
    parser.add_argument(
        "--max_graph_size",
        type=int,
        default=100000,
        help="Maximum number of nodes in graph"
    )

    # Logging
    parser.add_argument(
        "--log_dir",
        type=str,
        default="logs",
        help="Directory for logs"
    )
    parser.add_argument(
        "--use_tensorboard",
        action="store_true",
        default=True,
        help="Enable TensorBoard logging"
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Optional run name used for artifact and TensorBoard subdirectories"
    )
    parser.add_argument(
        "--distributed_backend",
        type=str,
        default="nccl",
        help="Distributed backend to use under torchrun"
    )
    parser.add_argument(
        "--master_port",
        type=int,
        default=29500,
        help="Distributed master port for single-node multi-GPU launches"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )

    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_arguments()
    rank = int(os.environ.get("RANK", "0"))

    if rank == 0:
        os.makedirs(args.log_dir, exist_ok=True)
        log_filename = f"{args.run_name or 'training'}-rank{rank}.log"
        file_handler = logging.FileHandler(Path(args.log_dir) / log_filename)
        file_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        )
        logging.getLogger().addHandler(file_handler)

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("=" * 60)
    logger.info("Ghost Network GNN Training")
    logger.info("=" * 60)

    # Create configuration
    if args.preset:
        logger.info(f"Using preset configuration: {args.preset}")
        training_config = create_config_from_preset(args.preset)
        model_config = create_model_config_from_preset(args.preset)
    else:
        training_config = TrainingConfig()
        model_config = ModelConfig()

    # Apply command line overrides to model config
    if args.model_type:
        model_config.model_type = ModelType(args.model_type)
    if args.hidden_dim is not None:
        model_config.hidden_dim = args.hidden_dim
    if args.num_layers is not None:
        model_config.num_layers = args.num_layers
    if args.dropout is not None:
        model_config.dropout = args.dropout
    if args.num_heads is not None:
        model_config.num_heads = args.num_heads

    # Apply command line overrides to training config
    if args.num_epochs is not None:
        training_config.num_epochs = args.num_epochs
    if args.batch_size is not None:
        training_config.batch_size = args.batch_size
    if args.learning_rate is not None:
        training_config.learning_rate = args.learning_rate
    if args.weight_decay is not None:
        training_config.weight_decay = args.weight_decay
    if args.early_stopping_patience is not None:
        training_config.early_stopping_patience = args.early_stopping_patience
    if args.device != "auto":
        training_config.device = args.device
    if args.num_workers is not None:
        training_config.num_workers = args.num_workers
    if args.checkpoint_dir:
        training_config.checkpoint_dir = args.checkpoint_dir
    if args.log_dir:
        training_config.log_dir = args.log_dir
    if args.run_name:
        training_config.run_name = args.run_name
    if args.distributed_backend:
        training_config.distributed_backend = args.distributed_backend
    if args.master_port:
        training_config.master_port = args.master_port
    if args.random_seed:
        training_config.random_seed = args.random_seed
    training_config.enable_implicit_links = args.enable_implicit_links

    # Apply paths
    training_config.train_data_path = args.data_path
    if args.val_data_path:
        training_config.val_data_path = args.val_data_path
    if args.test_data_path:
        training_config.test_data_path = args.test_data_path

    # Print configuration
    logger.info("Model Configuration:")
    for key, value in model_config.to_dict().items():
        logger.info(f"  {key}: {value}")

    logger.info("Training Configuration:")
    for key, value in training_config.to_dict().items():
        if key not in ["train_data_path", "val_data_path", "test_data_path"]:
            logger.info(f"  {key}: {value}")

    # Create trainer
    logger.info("Creating trainer...")
    trainer = create_trainer(
        model_config=model_config,
        training_config=training_config,
    )

    # Prepare data
    logger.info(f"Loading data from {args.data_path}")
    trainer.prepare_data(args.data_path)

    # Setup model
    logger.info("Setting up model and optimizer...")
    trainer.setup()

    # Resume from checkpoint if specified
    if args.resume_from:
        logger.info(f"Resuming from checkpoint: {args.resume_from}")
        try:
            trainer._load_checkpoint(args.resume_from)
            logger.info("Successfully loaded checkpoint")
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            return 1

    # Train
    logger.info("Starting training...")
    try:
        result = trainer.train()

        # Print results
        if trainer.is_main_process:
            logger.info("")
            logger.info("=" * 60)
            logger.info("Training Complete!")
            logger.info("=" * 60)
            logger.info(f"Best epoch: {result.best_epoch}")
            logger.info(f"Best validation loss: {result.best_val_score:.4f}")
            logger.info(f"Total training time: {result.total_training_time:.1f}s")
            logger.info("")
            logger.info("Final Metrics:")
            logger.info(f"  Train F1: {result.final_train_metrics['f1']:.4f}")
            logger.info(f"  Train AUC: {result.final_train_metrics['auc']:.4f}")
            logger.info(f"  Val F1: {result.final_val_metrics['f1']:.4f}")
            logger.info(f"  Val AUC: {result.final_val_metrics['auc']:.4f}")
            logger.info(f"  Test F1: {result.test_metrics['f1']:.4f}")
            logger.info(f"  Test AUC: {result.test_metrics['auc']:.4f}")
            logger.info("")
            logger.info(f"Model saved to: {result.checkpoint_path}")
            logger.info(f"Training result saved to: {result.checkpoint_path.replace('.pt', '_result.json')}")

        return 0

    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        return 1
    except Exception as e:
        logger.exception(f"Training failed: {e}")
        return 1
    finally:
        if 'trainer' in locals() and trainer.is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
