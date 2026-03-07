"""
Data Loader Module

Provides utilities for loading claim data from various sources including
JSON files, CSV files, and databases.
"""

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from datetime import datetime
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class LoadResult:
    """
    Result of loading claims from a data source.

    Attributes:
        claims: List of loaded claim dictionaries
        source: Source identifier (file path, table name, etc.)
        count: Number of claims loaded
        errors: List of error messages encountered during loading
    """
    claims: List[Dict[str, Any]]
    source: str
    count: int
    errors: List[str]

    def __post_init__(self):
        """Validate the load result."""
        if self.count != len(self.claims):
            self.count = len(self.claims)


class ClaimDataLoader:
    """
    Load claim data from various sources.

    Supports loading from:
    - JSON files (single or array of claims)
    - CSV files
    - Database connections (PostgreSQL)

    Example:
        >>> loader = ClaimDataLoader()
        >>> claims = loader.from_json("data/raw/claims.json")
        >>> claims = loader.from_csv("data/raw/claims.csv")
        >>> claims = loader.from_database("postgresql://...")
    """

    def __init__(self):
        """Initialize data loader."""
        self.logger = logging.getLogger(__name__)

    def from_json(
        self,
        file_path: Union[str, Path],
    ) -> List[Dict[str, Any]]:
        """
        Load claims from a JSON file.

        Args:
            file_path: Path to JSON file

        Returns:
            List of claim dictionaries

        Raises:
            FileNotFoundError: If file doesn't exist
            json.JSONDecodeError: If file is not valid JSON
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        self.logger.info(f"Loading claims from JSON: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Handle both single claim and array of claims
        if isinstance(data, dict):
            claims = [data]
        elif isinstance(data, list):
            claims = data
        else:
            raise ValueError(
                f"JSON file must contain object or array, got {type(data)}"
            )

        self.logger.info(f"Loaded {len(claims)} claim(s) from JSON")
        return claims

    def from_jsonl(
        self,
        file_path: Union[str, Path],
    ) -> List[Dict[str, Any]]:
        """
        Load claims from a JSONL file (one JSON object per line).

        Args:
            file_path: Path to JSONL file

        Returns:
            List of claim dictionaries

        Raises:
            FileNotFoundError: If file doesn't exist
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        self.logger.info(f"Loading claims from JSONL: {file_path}")

        claims = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    claim = json.loads(line)
                    claims.append(claim)
                except json.JSONDecodeError as e:
                    self.logger.warning(
                        f"Failed to parse line {line_num}: {e}"
                    )

        self.logger.info(f"Loaded {len(claims)} claim(s) from JSONL")
        return claims

    def from_csv(
        self,
        file_path: Union[str, Path],
        encoding: str = "utf-8",
        delimiter: str = ",",
        quotechar: str = '"',
    ) -> List[Dict[str, Any]]:
        """
        Load claims from a CSV file.

        Args:
            file_path: Path to CSV file
            encoding: File encoding (default: utf-8)
            delimiter: Column delimiter (default: comma)
            quotechar: Quote character (default: double quote)

        Returns:
            List of claim dictionaries

        Raises:
            FileNotFoundError: If file doesn't exist
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        self.logger.info(f"Loading claims from CSV: {file_path}")

        claims = []
        with open(file_path, "r", encoding=encoding) as f:
            reader = csv.DictReader(f, delimiter=delimiter, quotechar=quotechar)

            for row_num, row in enumerate(reader, 1):
                # Convert empty strings to None
                claim = {
                    k: v if v != "" else None
                    for k, v in row.items()
                }
                claims.append(claim)

        self.logger.info(f"Loaded {len(claims)} claim(s) from CSV")
        return claims

    def from_database(
        self,
        connection_string: str,
        query: Optional[str] = None,
        table: Optional[str] = "claims",
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Load claims from a database.

        Args:
            connection_string: Database connection string
            query: Optional custom SQL query
            table: Table name if not using custom query
            limit: Optional limit on number of claims

        Returns:
            List of claim dictionaries

        Raises:
            ImportError: If database driver not installed
            Exception: If database connection fails
        """
        try:
            import psycopg2
            import psycopg2.extras
        except ImportError:
            raise ImportError(
                "Database loader requires psycopg2. "
                "Install with: pip install psycopg2-binary"
            )

        self.logger.info(f"Loading claims from database: {table}")

        claims = []

        try:
            conn = psycopg2.connect(connection_string)
            cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

            if query:
                sql = query
            else:
                sql = f"SELECT * FROM {table}"
                if limit:
                    sql += f" LIMIT {limit}"

            cursor.execute(sql)

            for row in cursor:
                # Convert psycopg2 RealDictRow to regular dict
                claim = dict(row)
                claims.append(claim)

            cursor.close()
            conn.close()

        except Exception as e:
            self.logger.error(f"Database error: {e}")
            raise

        self.logger.info(f"Loaded {len(claims)} claim(s) from database")
        return claims

    def from_directory(
        self,
        directory: Union[str, Path],
        pattern: str = "*.json",
        recursive: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Load claims from multiple files in a directory.

        Args:
            directory: Directory path
            pattern: File pattern to match (default: *.json)
            recursive: Whether to search subdirectories

        Returns:
            List of claim dictionaries
        """
        directory = Path(directory)

        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        self.logger.info(f"Loading claims from directory: {directory}")

        claims = []
        files = (
            directory.rglob(pattern) if recursive else directory.glob(pattern)
        )

        for file_path in files:
            try:
                if file_path.suffix == ".json":
                    file_claims = self.from_json(file_path)
                elif file_path.suffix == ".jsonl":
                    file_claims = self.from_jsonl(file_path)
                elif file_path.suffix == ".csv":
                    file_claims = self.from_csv(file_path)
                else:
                    self.logger.warning(f"Unsupported file type: {file_path}")
                    continue

                claims.extend(file_claims)

            except Exception as e:
                self.logger.error(f"Error loading {file_path}: {e}")

        self.logger.info(
            f"Loaded {len(claims)} total claim(s) from {directory}"
        )
        return claims

    def validate_batch(
        self,
        claims: List[Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], List[str]]:
        """
        Validate a batch of claims.

        Args:
            claims: List of claim dictionaries

        Returns:
            Tuple of (valid_claims, error_messages)
        """
        valid_claims = []
        errors = []

        for i, claim in enumerate(claims):
            try:
                self._validate_claim(claim)
                valid_claims.append(claim)
            except ValueError as e:
                errors.append(f"Claim {i}: {str(e)}")

        if errors:
            self.logger.warning(
                f"Validation failed for {len(errors)} claim(s)"
            )

        return valid_claims, errors

    def _validate_claim(self, claim: Dict[str, Any]) -> None:
        """
        Validate a single claim.

        Args:
            claim: Claim dictionary

        Raises:
            ValueError: If validation fails
        """
        required_fields = ["claim_id", "policy_number", "claim_date", "amount"]

        missing = [f for f in required_fields if f not in claim]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        # Validate claim_id format
        if not isinstance(claim["claim_id"], str) or not claim["claim_id"].strip():
            raise ValueError("claim_id must be a non-empty string")

        # Validate amount
        try:
            amount = float(claim["amount"])
            if amount < 0:
                raise ValueError("amount must be non-negative")
        except (TypeError, ValueError) as e:
            raise ValueError(f"Invalid amount: {e}")

        # Validate date format
        if isinstance(claim["claim_date"], str):
            try:
                datetime.fromisoformat(claim["claim_date"].replace("Z", "+00:00"))
            except ValueError:
                raise ValueError(
                    f"Invalid claim_date format: {claim['claim_date']}"
                )


def load_training_data(
    file_path: Union[str, Path],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    shuffle: bool = True,
    random_seed: int = 42,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Load and split data into train, validation, and test sets.

    Args:
        file_path: Path to data file
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        shuffle: Whether to shuffle data before splitting
        random_seed: Random seed for shuffling

    Returns:
        Tuple of (train_claims, val_claims, test_claims)

    Raises:
        ValueError: If ratios don't sum to 1.0
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.001:
        raise ValueError("Ratios must sum to 1.0")

    loader = ClaimDataLoader()

    # Load data
    file_path = Path(file_path)
    if file_path.suffix == ".json":
        claims = loader.from_json(file_path)
    elif file_path.suffix == ".jsonl":
        claims = loader.from_jsonl(file_path)
    elif file_path.suffix == ".csv":
        claims = loader.from_csv(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path.suffix}")

    # Shuffle if requested
    if shuffle:
        import random
        random.seed(random_seed)
        claims = claims.copy()
        random.shuffle(claims)

    # Calculate split indices
    total = len(claims)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    # Split data
    train_claims = claims[:train_end]
    val_claims = claims[train_end:val_end]
    test_claims = claims[val_end:]

    logging.info(
        f"Split {total} claims into "
        f"{len(train_claims)} train, "
        f"{len(val_claims)} val, "
        f"{len(test_claims)} test"
    )

    return train_claims, val_claims, test_claims
