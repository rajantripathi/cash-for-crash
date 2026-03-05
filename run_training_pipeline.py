#!/usr/bin/env python3
"""
Complete Training Pipeline Script

Generates training data and trains the GNN fraud detection model.
Run with: python run_training_pipeline.py
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_command(cmd: list, description: str) -> bool:
    """Run a command and return success status."""
    logger.info(f"\n{'=' * 60}")
    logger.info(f"STEP: {description}")
    logger.info(f"{'=' * 60}")
    logger.info(f"Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=False,
            text=True,
        )
        logger.info(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ {description} failed with exit code {e.returncode}")
        return False
    except Exception as e:
        logger.error(f"✗ {description} failed: {e}")
        return False


def main():
    """Run complete training pipeline."""
    parser = argparse.ArgumentParser(
        description="Run complete training pipeline for Ghost Network",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--n_claims",
        type=int,
        default=1000,
        help="Number of training claims to generate",
    )
    parser.add_argument(
        "--fraud_rate",
        type=float,
        default=0.2,
        help="Proportion of fraudulent claims",
    )
    parser.add_argument(
        "--data_output",
        type=str,
        default="data/processed/training_claims.json",
        help="Path for generated training data",
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=["quick_test", "small", "medium", "large"],
        default="small",
        help="Training preset to use",
    )
    parser.add_argument(
        "--skip_generation",
        action="store_true",
        help="Skip data generation if data already exists",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["graphsage", "gat", "heterogeneous"],
        default="graphsage",
        help="GNN model type",
    )
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Ghost Network Complete Training Pipeline")
    logger.info("=" * 60)
    logger.info(f"Configuration:")
    logger.info(f"  Claims: {args.n_claims}")
    logger.info(f"  Fraud rate: {args.fraud_rate}")
    logger.info(f"  Preset: {args.preset}")
    logger.info(f"  Model: {args.model_type}")

    # Step 1: Generate training data
    if not args.skip_generation:
        success = run_command(
            [sys.executable, "generate_training_data.py",
                "--n_claims", str(args.n_claims),
                "--fraud_rate", str(args.fraud_rate),
                "--output", args.data_output],
            "Generate Training Data"
        )
        if not success:
            logger.error("Failed to generate training data")
            return 1
    else:
        logger.info("\nSkipping data generation (--skip_generation)")

    # Step 2: Train model
    success = run_command(
        [sys.executable, "train_model.py",
            "--data_path", args.data_output,
            "--model_type", args.model_type,
            "--preset", args.preset,
            "--enable_implicit_links"],
        "Train GNN Model"
    )
    if not success:
        logger.error("Failed to train model")
        return 1

    logger.info("\n" + "=" * 60)
    logger.info("Training Pipeline Completed Successfully!")
    logger.info("=" * 60)
    logger.info("\nNext steps:")
    logger.info("1. Find trained model in checkpoints/ directory")
    logger.info("2. Test the model: python test_model.py --checkpoint checkpoints/best_model.pt")
    logger.info("3. Start API server: uvicorn backend.api.main:app --reload")
    logger.info("")

    return 0


if __name__ == "__main__":
    sys.exit(main())
