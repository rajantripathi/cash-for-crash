"""
Data Preprocessor Module

Cleans, normalizes, and prepares claim data for fraud detection.
Handles data validation, missing values, and feature engineering.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import numpy as np
import pandas as pd

from backend.data.loader import ClaimDataLoader
from backend.data.schema import (
    ClaimType, ClaimStatus, NodeType, EdgeType,
    hash_sensitive_value, geohash_encode,
)

logger = logging.getLogger(__name__)


class CleaningStrategy(str, Enum):
    """Strategies for handling missing/invalid data."""
    DROP = "drop"  # Drop records with missing fields
    IMPUTE_MEAN = "impute_mean"  # Fill with mean/mode
    IMPUTE_ZERO = "impute_zero"  # Fill with zeros
    IMPUTE_DEFAULT = "impute_default"  # Fill with default values
    FLAG = "flag"  # Keep but add flag indicating imputed


@dataclass
class PreprocessResult:
    """
    Result of a data preprocessing operation.

    Attributes:
        total_processed: Total number of records processed
        clean_records: Number of clean records
        dropped_records: Number of records dropped
        modified_records: Number of records with imputed values
        cleaning_summary: Summary of cleaning actions
        warnings: List of warning messages
    """
    total_processed: int = 0
    clean_records: int = 0
    dropped_records: int = 0
    modified_records: int = 0
    cleaning_summary: str = ""
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_processed": self.total_processed,
            "clean_records": self.clean_records,
            "dropped_records": self.dropped_records,
            "modified_records": self.modified_records,
            "cleaning_summary": self.cleaning_summary,
            "warnings": self.warnings,
        }


class ClaimPreprocessor:
    """
    Preprocesses claim data for fraud detection.

    Handles:
    - Data validation and quality checks
    - Missing value handling
    - Outlier detection and treatment
    - Feature engineering
    - Data normalization

    Args:
        cleaning_strategy: Strategy for handling missing data
        handle_outliers: Whether to detect and handle outliers
        outlier_threshold: Z-score threshold for outlier detection
        impute_values: Dictionary of default values for imputation
    """

    # Default imputation values
    DEFAULT_IMPUTES = {
        "age": 35,  # Median driver age
        "amount": 5000.0,  # Median claim amount
        "estimated_damage": 4500.0,
        "risk_score": 0.1,  # Low risk
        "claims_count": 0,
        "incident_count": 0,
        "tier": "B",  # Medium tier
    }

    def __init__(
        self,
        cleaning_strategy: CleaningStrategy = CleaningStrategy.FLAG,
        handle_outliers: bool = True,
        outlier_threshold: float = 3.0,
        impute_values: Optional[Dict[str, Any]] = None,
    ):
        self.cleaning_strategy = cleaning_strategy
        self.handle_outliers = handle_outliers
        self.outlier_threshold = outlier_threshold
        self.impute_values = {**self.DEFAULT_IMPUTES}
        if impute_values:
            self.impute_values.update(impute_values)

    def clean_claim(
        self,
        claim: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Clean and validate a single claim.

        Args:
            claim: Raw claim dictionary

        Returns:
            Cleaned claim dictionary, or None if should be dropped
        """
        try:
            # Validate required fields
            if not self._validate_required_fields(claim):
                return None

            # Clean and validate nested objects
            claim["driver"] = self._clean_driver(claim.get("driver", {}))
            claim["vehicle"] = self._clean_vehicle(claim.get("vehicle", {}))
            claim["location"] = self._clean_location(claim.get("location", {}))

            # Handle repair shop (optional)
            if claim.get("repair_shop"):
                claim["repair_shop"] = self._clean_repair_shop(claim["repair_shop"])

            # Clean witnesses list
            claim["witnesses"] = self._clean_witnesses(claim.get("witnesses", []))

            # Validate and clean claim-level fields
            claim = self._clean_claim_fields(claim)

            # Detect outliers
            if self.handle_outliers:
                claim = self._handle_outliers(claim)

            return claim

        except Exception as e:
            logger.warning(f"Error cleaning claim {claim.get('claim_id', 'Unknown')}: {e}")
            return None

    def bulk_preprocess(
        self,
        claims: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], PreprocessResult]:
        """
        Preprocess multiple claims in batch.

        Args:
            claims: List of claim dictionaries

        Returns:
            Tuple of (cleaned claims list, PreprocessResult)
        """
        result = PreprocessResult(total_processed=len(claims))

        cleaned_claims = []

        for claim in claims:
            cleaned = self.clean_claim(claim)

            if cleaned is None:
                result.dropped_records += 1
            else:
                cleaned_claims.append(cleaned)
                result.modified_records += 1

        result.clean_records = len(cleaned_claims)

        # Generate summary
        result.cleaning_summary = self._generate_summary(result)

        return cleaned_claims, result

    def _validate_required_fields(self, claim: Dict[str, Any]) -> bool:
        """Validate that required fields are present and valid."""
        required_fields = ["claim_id", "policy_number", "claim_date", "claim_type", "amount"]

        for field in required_fields:
            if field not in claim:
                logger.debug(f"Missing required field: {field}")
                return False

        # Validate value types
        try:
            float(claim["amount"])
        except (ValueError, TypeError):
            logger.debug(f"Invalid amount type: {claim.get('amount')}")
            return False

        return True

    def _clean_driver(self, driver: Dict[str, Any]) -> Dict[str, Any]:
        """Clean and validate driver data."""
        cleaned = {}

        # Ensure PII is hashed
        if "license_number" in driver and driver["license_number"]:
            cleaned["license_hash"] = hash_sensitive_value(driver["license_number"])
            # Keep original for debugging (remove in production)
            cleaned["license_number"] = "***REDACTED***"

        # Age validation and cleaning
        if "age" in driver:
            age = driver["age"]
            if isinstance(age, str):
                try:
                    age = int(age)
                except ValueError:
                    age = None
            if age is not None:
                if age < 16:
                    cleaned["age"] = 16
                    result.warnings.append("Driver age under 16, set to 16")
                elif age > 120:
                    cleaned["age"] = 120
                    result.warnings.append("Driver age over 120, set to 120")
                else:
                    cleaned["age"] = age
            elif self.cleaning_strategy != CleaningStrategy.DROP:
                # Impute missing age
                cleaned["age"] = self.impute_values.get("age", 35)

        # Risk score
        if "risk_score" in driver:
            try:
                cleaned["risk_score"] = float(driver["risk_score"])
                cleaned["risk_score"] = max(0.0, min(1.0, cleaned["risk_score"]))
            except (ValueError, TypeError):
                cleaned["risk_score"] = 0.0

        return cleaned

    def _clean_vehicle(self, vehicle: Dict[str, Any]) -> Dict[str, Any]:
        """Clean and validate vehicle data."""
        cleaned = {}

        # VIN hashing
        if "vin" in vehicle and vehicle["vin"]:
            cleaned["vin_hash"] = hash_sensitive_value(vehicle["vin"])
            cleaned["vin"] = "***REDACTED***"

        # Year validation
        if "year" in vehicle:
            year = vehicle["year"]
            if isinstance(year, str):
                try:
                    year = int(year)
                except ValueError:
                    year = None
            if year is not None:
                current_year = datetime.utcnow().year
                if year < 1900:
                    cleaned["year"] = 1900
                    result.warnings.append(f"Vehicle year {year} too old, set to 1900")
                elif year > current_year + 1:
                    cleaned["year"] = current_year
                    result.warnings.append(f"Vehicle year {year} in future, set to {current_year}")
                else:
                    cleaned["year"] = year

        return cleaned

    def _clean_location(self, location: Dict[str, Any]) -> Dict[str, Any]:
        """Clean and validate location data."""
        cleaned = {}

        # Ensure geohash is present
        if "latitude" in location and "longitude" in location:
            try:
                lat = float(location["latitude"])
                lon = float(location["longitude"])
                cleaned["geohash"] = geohash_encode(lat, lon, precision=6)
            except (ValueError, TypeError):
                # Invalid coordinates
                cleaned["geohash"] = None

        if not cleaned.get("geohash"):
            # Try to get from original data
            cleaned["geohash"] = location.get("geohash")

        # Copy other fields
        for field in ["city", "state", "zip_code", "location_id"]:
            if field in location:
                cleaned[field] = location[field]

        return cleaned

    def _clean_repair_shop(self, shop: Dict[str, Any]) -> Dict[str, Any]:
        """Clean repair shop data."""
        cleaned = {}

        # Hash shop name
        if "name" in shop and shop["name"]:
            cleaned["name_hash"] = hash_sensitive_value(shop["name"], salt="shop")
            cleaned["name"] = "***REDACTED***"

        # Tier validation
        if "tier" in shop:
            tier = shop["tier"].upper() if isinstance(shop["tier"], str) else shop["tier"]
            if tier not in ["A", "B", "C", "UNKNOWN"]:
                tier = "UNKNOWN"
                result.warnings.append(f"Invalid shop tier {shop.get('tier')}, set to UNKNOWN")
            cleaned["tier"] = tier

        return cleaned

    def _clean_witnesses(self, witnesses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Clean list of witnesses."""
        cleaned = []

        for witness in witnesses:
            if not isinstance(witness, dict):
                continue

            cleaned_witness = {}

            # Hash contact info
            if "contact_info" in witness and witness["contact_info"]:
                cleaned_witness["contact_hash"] = hash_sensitive_value(witness["contact_info"])

            # Keep other fields
            for field in ["witness_id", "relationship"]:
                if field in witness:
                    cleaned_witness[field] = witness[field]

            cleaned.append(cleaned_witness)

        return cleaned

    def _clean_claim_fields(self, claim: Dict[str, Any]) -> Dict[str, Any]:
        """Clean claim-level fields."""
        # Ensure claim_id exists
        if "claim_id" not in claim:
            claim["claim_id"] = f"AUTO-{hash(claim.get('policy_number', ''))[:8]}"

        # Clean claim type
        if "claim_type" in claim:
            try:
                claim["claim_type"] = ClaimType(claim["claim_type"])
            except ValueError:
                claim["claim_type"] = ClaimType.OTHER
                result.warnings.append(f"Invalid claim type, set to OTHER")

        # Clean status
        if "status" in claim:
            try:
                claim["status"] = ClaimStatus(claim["status"])
            except ValueError:
                claim["status"] = ClaimStatus.PENDING
                result.warnings.append(f"Invalid status, set to PENDING")

        return claim

    def _handle_outliers(self, claim: Dict[str, Any]) -> Dict[str, Any]:
        """Detect and handle outlier values."""
        # Amount outlier detection
        amount = claim.get("amount", 0)
        if amount > 100000:
            result.warnings.append(f"Very high claim amount: ${amount:,.0f}")

        # Driver age outliers
        age = claim.get("driver", {}).get("age")
        if age and (age < 18 or age > 80):
            result.warnings.append(f"Unusual driver age: {age}")

        return claim

    def _generate_summary(self, result: PreprocessResult) -> str:
        """Generate a summary of preprocessing results."""
        parts = []

        if result.dropped_records > 0:
            parts.append(f"Dropped {result.dropped_records} invalid records")

        if result.modified_records > 0:
            parts.append(f"Cleaned {result.modified_records} records")

        if result.warnings:
            parts.append(f"Generated {len(result.warnings)} warnings")

        if not parts:
            return "All records were clean"

        return ". ".join(parts) + "."

    def create_features_dataframe(
        self,
        claims: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Create a feature DataFrame for ML training.

        Extracts numeric features suitable for model training.

        Args:
            claims: List of cleaned claim dictionaries

        Returns:
            DataFrame with feature columns
        """
        features = []

        for claim in claims:
            feature_row = {}

            # Basic claim features
            feature_row["claim_amount"] = claim.get("amount", 0)
            feature_row["claim_year"] = claim.get("claim_date", datetime.utcnow()).year
            feature_row["claim_month"] = claim.get("claim_date", datetime.utcnow()).month

            # Driver features
            driver = claim.get("driver", {})
            feature_row["driver_age"] = driver.get("age", self.impute_values["age"])
            feature_row["driver_risk_score"] = driver.get("risk_score", self.impute_values["risk_score"])
            feature_row["driver_claims_count"] = driver.get("claims_count", 0)

            # Vehicle features
            vehicle = claim.get("vehicle", {})
            feature_row["vehicle_year"] = vehicle.get("year", 2020)
            feature_row["vehicle_age"] = datetime.utcnow().year - vehicle.get("year", 2020)

            # Location features
            location = claim.get("location", {})
            feature_row["location_geohash"] = hash(location.get("geohash", ""))[:8]  # Shorten for feature

            # Network features (if available)
            feature_row["has_witnesses"] = len(claim.get("witnesses", [])) > 0
            feature_row["has_repair_shop"] = claim.get("repair_shop") is not None

            features.append(feature_row)

        return pd.DataFrame(features)

    def split_train_test(
        self,
        claims: List[Dict[str, Any]],
        train_ratio: float = 0.7,
        stratify_by: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Split claims into train/validation/test sets.

        Args:
            claims: List of claim dictionaries
            train_ratio: Ratio of training data (0.0-1.0)
            stratify_by: Field to stratify by (e.g., "claim_type")

        Returns:
            Tuple of (train_claims, val_claims, test_claims)
        """
        import random

        # Shuffle claims
        shuffled = claims.copy()
        random.shuffle(shuffled)

        # Calculate split points
        n_total = len(shuffled)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * (1 - train_ratio) / 2)

        train_claims = shuffled[:n_train]
        val_claims = shuffled[n_train:n_train + n_val]
        test_claims = shuffled[n_train + n_val:]

        return train_claims, val_claims, test_claims


def create_claim_preprocessor(**kwargs) -> ClaimPreprocessor:
    """Factory function to create a ClaimPreprocessor."""
    return ClaimPreprocessor(**kwargs)
