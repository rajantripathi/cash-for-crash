#!/usr/bin/env python3
"""
Build a training corpus from insurer joined exports.

Usage:
  python scripts/build_training_corpus.py \
    --input data/raw/insurer_joined_claims.json \
    --mapping-config context/insurer_mapping_config.example.json \
    --output data/processed/training_claims.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.data.insurer_mapping import (  # noqa: E402
    InsurerTrainingMapper,
    export_training_claims,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Map insurer joined export rows into training_claims.json",
    )
    parser.add_argument("--input", required=True, help="Path to joined insurer export (.json, .jsonl, .csv)")
    parser.add_argument("--mapping-config", required=True, help="Path to JSON mapping config")
    parser.add_argument("--output", required=True, help="Path to output training_claims.json")
    parser.add_argument(
        "--include-unlabeled",
        action="store_true",
        help="Keep unlabeled claims instead of excluding ambiguous examples",
    )
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Optional path to write mapping summary JSON",
    )
    return parser.parse_args()


def main() -> int:
    """Run the corpus builder."""
    args = parse_args()

    mapper = InsurerTrainingMapper.from_file(args.mapping_config)
    claims, summary = mapper.load_and_map(
        args.input,
        exclude_unlabeled=not args.include_unlabeled,
    )

    export_training_claims(claims, args.output)

    logger.info("Mapping summary: %s", json.dumps(summary.to_dict(), indent=2))
    if args.summary_output:
        summary_path = Path(args.summary_output)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary.to_dict(), handle, indent=2)
        logger.info("Wrote summary to %s", summary_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
