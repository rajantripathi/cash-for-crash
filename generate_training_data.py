#!/usr/bin/env python3
"""
Generate Synthetic Training Data

Creates realistic synthetic claim data for training the GNN fraud detection model.
Generates both legitimate and fraudulent claims with embedded fraud patterns.
"""

import argparse
import json
import logging
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np

# Add project root to path
project_root = Path(__file__).parent
import sys
sys.path.insert(0, str(project_root))

from backend.data.schema import ClaimType, ClaimStatus

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Constants for data generation
FRAUD_PATTERNS = [
    "staged_accident",
    "false_injury",
    "repair_shop_fraud",
    "witness_fraud",
    "premium_fraud",
]

VEHICLE_MAKES = [
    "Toyota", "Honda", "Ford", "Chevrolet", "Nissan",
    "Hyundai", "Kia", "Volkswagen", "BMW", "Mercedes",
    "Lexus", "Audi", "Mazda", "Subaru", "Jeep",
]

REPAIR_SHOPS = [
    {"name": "AutoFix Express", "tier": "B", "fraud_rate": 0.05},
    {"name": "Quick Repair", "tier": "C", "fraud_rate": 0.15},
    {"name": "Quality Body Shop", "tier": "A", "fraud_rate": 0.02},
    {"name": "Precision Auto", "tier": "B", "fraud_rate": 0.08},
    {"name": "Speedy Car Repair", "tier": "C", "fraud_rate": 0.20},
]

HOSPITALS = [
    "City Medical Center",
    "Regional Hospital",
    "Community Health",
    "Metro Medical",
    "University Hospital",
]

LOCATIONS = [
    {"city": "New York", "state": "NY", "lat": 40.7128, "lon": -74.0060},
    {"city": "Los Angeles", "state": "CA", "lat": 34.0522, "lon": -118.2437},
    {"city": "Chicago", "state": "IL", "lat": 41.8781, "lon": -87.6298},
    {"city": "Houston", "state": "TX", "lat": 29.7604, "lon": -95.3698},
    {"city": "Phoenix", "state": "AZ", "lat": 33.4484, "lon": -112.0740},
    {"city": "Philadelphia", "state": "PA", "lat": 39.9526, "lon": -75.1652},
    {"city": "San Antonio", "state": "TX", "lat": 29.4241, "lon": -98.4936},
    {"city": "San Diego", "state": "CA", "lat": 32.7157, "lon": -117.1611},
]


class TrainingDataGenerator:
    """Generate synthetic training data for fraud detection."""

    def __init__(
        self,
        n_claims: int = 1000,
        fraud_rate: float = 0.2,
        random_seed: int = 42,
    ):
        """
        Initialize data generator.

        Args:
            n_claims: Number of claims to generate
            fraud_rate: Proportion of fraudulent claims
            random_seed: Random seed for reproducibility
        """
        self.n_claims = n_claims
        self.fraud_rate = fraud_rate
        self.n_fraud = int(n_claims * fraud_rate)
        self.n_legit = n_claims - self.n_fraud

        random.seed(random_seed)
        np.random.seed(random_seed)

        # Track used entities for creating connections
        self.used_drivers = set()
        self.used_vehicles = set()
        self.used_shops = set()

        # Fraud rings (for networked fraud)
        self.fraud_rings = self._generate_fraud_rings(n_rings=5)

    def _generate_fraud_rings(self, n_rings: int) -> List[Dict[str, Any]]:
        """Generate fraud ring configurations."""
        rings = []
        for i in range(n_rings):
            ring = {
                "ring_id": f"RING-{i:03d}",
                "drivers": [f"DRV-F{i:03d}-{j:03d}" for j in range(random.randint(3, 8))],
                "vehicles": [f"VEH-F{i:03d}-{j:03d}" for j in range(random.randint(3, 6))],
                "shops": [f"SHOP-F{i:03d}" for j in range(random.randint(1, 3))],
                "location": LOCATIONS[i % len(LOCATIONS)],
                "pattern": random.choice(FRAUD_PATTERNS),
            }
            rings.append(ring)
        return rings

    def _generate_claim_id(self, idx: int) -> str:
        """Generate a claim ID."""
        return f"CLM{idx:06d}"

    def _generate_policy_number(self) -> str:
        """Generate a policy number."""
        return f"POL{random.randint(100000, 999999)}"

    def _generate_timestamp(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> str:
        """Generate a random timestamp within range."""
        time_between = end_date - start_date
        days_between = time_between.days
        random_days = random.randrange(days_between)
        random_seconds = random.randrange(86400)
        return (start_date + timedelta(
            days=random_days,
            seconds=random_seconds
        )).isoformat()

    def _generate_driver(
        self,
        claim_id: str,
        is_fraud: bool,
        fraud_ring: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate driver information."""
        if fraud_ring and random.random() < 0.7:
            # Use fraud ring driver
            driver_id = random.choice(fraud_ring["drivers"])
        else:
            driver_id = f"DRV-{random.randint(100000, 999999)}"

        age = int(random.gauss(40, 15))
        age = max(18, min(85, age))

        risk_score = random.uniform(0.0, 0.3) if not is_fraud else random.uniform(0.1, 0.6)

        driver = {
            "driver_id": driver_id,
            "age": age,
            "license_number": f"LIC-{random.randint(100000000, 999999999)}",
            "risk_score": round(risk_score, 3),
            "claims_count": random.randint(0, 3) if not is_fraud else random.randint(1, 6),
        }

        return driver

    def _generate_vehicle(
        self,
        claim_id: str,
        is_fraud: bool,
        fraud_ring: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate vehicle information."""
        if fraud_ring and random.random() < 0.5:
            vehicle_id = random.choice(fraud_ring["vehicles"])
        else:
            vehicle_id = f"VEH-{random.randint(100000, 999999)}"

        make = random.choice(VEHICLE_MAKES)
        year = random.randint(2010, 2024)

        vehicle = {
            "vehicle_id": vehicle_id,
            "vin": f"VIN-{random.randint(10000000000000000, 99999999999999999)}",
            "make": make,
            "model": random.choice(["Sedan", "SUV", "Truck", "Compact", "Luxury"]),
            "year": year,
        }

        return vehicle

    def _generate_location(
        self,
        fraud_ring: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate accident location."""
        if fraud_ring:
            loc = fraud_ring["location"]
        else:
            loc = random.choice(LOCATIONS)

        return {
            "latitude": loc["lat"] + random.uniform(-0.01, 0.01),
            "longitude": loc["lon"] + random.uniform(-0.01, 0.01),
            "city": loc["city"],
            "state": loc["state"],
        }

    def _generate_repair_shop(
        self,
        claim_id: str,
        is_fraud: bool,
        fraud_ring: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Generate repair shop information."""
        # Only some claims go to repair shops
        if random.random() > 0.6:
            return None

        if fraud_ring and random.random() < 0.8:
            shop = {
                "shop_id": random.choice(fraud_ring["shops"]),
                "name": f"Fraud Shop {fraud_ring['ring_id']}",
                "address": f"{random.randint(100, 999)} Main St",
                "city": fraud_ring["location"]["city"],
                "state": fraud_ring["location"]["state"],
                "tier": random.choice(["B", "C"]),
            }
        else:
            shop_info = random.choice(REPAIR_SHOPS)
            shop = {
                "shop_id": f"SHOP-{random.randint(1000, 9999)}",
                "name": shop_info["name"],
                "address": f"{random.randint(100, 999)} Main St",
                "city": random.choice(LOCATIONS)["city"],
                "state": random.choice(["NY", "CA", "TX", "IL", "AZ"]),
                "tier": shop_info["tier"],
            }

        return shop

    def _generate_witnesses(
        self,
        is_fraud: bool,
    ) -> List[Dict[str, Any]]:
        """Generate witness information."""
        n_witnesses = random.choices([0, 1, 2], weights=[0.6, 0.3, 0.1])[0]

        witnesses = []
        for i in range(n_witnesses):
            witness = {
                "witness_id": f"WIT-{random.randint(100000, 999999)}",
                "relationship": random.choice(["independent", "bystander", "passenger"]),
            }
            witnesses.append(witness)

        return witnesses

    def _generate_legitimate_claim(self, idx: int) -> Dict[str, Any]:
        """Generate a legitimate claim."""
        claim_date = self._generate_timestamp(
            datetime(2023, 1, 1),
            datetime(2024, 6, 30),
        )

        amount = random.lognormvariate(8, 0.8)
        amount = max(500, min(50000, amount))

        claim = {
            "claim_id": self._generate_claim_id(idx),
            "policy_number": self._generate_policy_number(),
            "claim_date": claim_date,
            "incident_date": claim_date,
            "claim_type": random.choice(["collision", "comprehensive", "liability"]),
            "status": random.choice(["approved", "pending", "under_review"]),
            "amount": round(amount, 2),
            "estimated_damage": round(amount * random.uniform(0.7, 0.95), 2),
            "description": random.choice([
                "Rear-end collision at intersection",
                "Vehicle damage from hail storm",
                "Side swipe collision on highway",
                "Parking lot accident",
                "Vehicle theft",
            ]),
            "driver": self._generate_driver(None, False),
            "vehicle": self._generate_vehicle(None, False),
            "location": self._generate_location(None),
            "repair_shop": self._generate_repair_shop(None, False),
            "witnesses": self._generate_witnesses(False),
            "police_report_filed": random.random() < 0.3,
            "injury_reported": random.random() < 0.1,
            "towed": random.random() < 0.2,
            "fraud_label": 0,
        }

        return claim

    def _generate_fraudulent_claim(
        self,
        idx: int,
        pattern: str,
        fraud_ring: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate a fraudulent claim with specific pattern."""
        claim_date = self._generate_timestamp(
            datetime(2023, 1, 1),
            datetime(2024, 6, 30),
        )

        claim = {
            "claim_id": self._generate_claim_id(idx),
            "policy_number": self._generate_policy_number(),
            "claim_date": claim_date,
            "incident_date": claim_date,
            "claim_type": random.choice(["collision", "comprehensive"]),
            "status": random.choice(["under_review", "investigating", "denied"]),
            "fraud_label": 1,
            "fraud_pattern": pattern,
        }

        # Pattern-specific characteristics
        if pattern == "staged_accident":
            claim.update({
                "amount": round(random.uniform(10000, 30000), 2),
                "description": "Multiple vehicle collision at intersection",
                "driver": self._generate_driver(claim["claim_id"], True, fraud_ring),
                "vehicle": self._generate_vehicle(claim["claim_id"], True, fraud_ring),
                "location": self._generate_location(fraud_ring),
                "repair_shop": self._generate_repair_shop(claim["claim_id"], True, fraud_ring),
                "witnesses": self._generate_witnesses(True),
                "police_report_filed": True,
                "injury_reported": random.random() < 0.5,
                "towed": True,
                "passenger_count": random.randint(1, 4),
            })

        elif pattern == "false_injury":
            claim.update({
                "amount": round(random.uniform(15000, 50000), 2),
                "description": "Soft tissue injury claim with extensive treatment",
                "driver": self._generate_driver(claim["claim_id"], True),
                "vehicle": self._generate_vehicle(claim["claim_id"], False),
                "location": self._generate_location(None),
                "witnesses": [],
                "police_report_filed": False,
                "injury_reported": True,
                "hospital_name": random.choice(HOSPITALS) if random.random() > 0.3 else None,
                "towed": False,
            })

        elif pattern == "repair_shop_fraud":
            claim.update({
                "amount": round(random.uniform(8000, 20000), 2),
                "description": "Vehicle damage repair with inflated costs",
                "driver": self._generate_driver(claim["claim_id"], False),
                "vehicle": self._generate_vehicle(claim["claim_id"], True, fraud_ring),
                "location": self._generate_location(fraud_ring),
                "repair_shop": self._generate_repair_shop(claim["claim_id"], True, fraud_ring),
                "witnesses": [],
                "police_report_filed": random.random() < 0.5,
                "injury_reported": False,
                "towed": True,
            })

        elif pattern == "witness_fraud":
            claim.update({
                "amount": round(random.uniform(12000, 25000), 2),
                "description": "Complex accident with multiple witness statements",
                "driver": self._generate_driver(claim["claim_id"], True),
                "vehicle": self._generate_vehicle(claim["claim_id"], False),
                "location": self._generate_location(None),
                "repair_shop": None,
                "witnesses": self._generate_witnesses(True),
                "police_report_filed": True,
                "injury_reported": random.random() < 0.3,
                "towed": False,
            })

        elif pattern == "premium_fraud":
            claim.update({
                "amount": round(random.uniform(2000, 8000), 2),
                "description": "Minor accident with policy issues",
                "driver": self._generate_driver(claim["claim_id"], True),
                "vehicle": self._generate_vehicle(claim["claim_id"], False),
                "location": self._generate_location(None),
                "repair_shop": None,
                "witnesses": [],
                "police_report_filed": random.random() < 0.3,
                "injury_reported": False,
                "towed": False,
            })

        return claim

    def generate(self) -> List[Dict[str, Any]]:
        """Generate all training data."""
        claims = []

        logger.info(f"Generating {self.n_legit} legitimate claims...")
        for i in range(self.n_legit):
            claim = self._generate_legitimate_claim(i)
            claims.append(claim)

        logger.info(f"Generating {self.n_fraud} fraudulent claims...")
        for i in range(self.n_fraud):
            pattern = random.choice(FRAUD_PATTERNS)
            fraud_ring = random.choice(self.fraud_rings) if random.random() > 0.3 else None

            claim = self._generate_fraudulent_claim(
                self.n_legit + i,
                pattern,
                fraud_ring,
            )
            claims.append(claim)

        # Shuffle to mix fraud and legitimate
        random.shuffle(claims)

        logger.info(f"Generated {len(claims)} total claims")
        logger.info(f"  Fraudulent: {sum(1 for c in claims if c['fraud_label'] == 1)}")
        logger.info(f"  Legitimate: {sum(1 for c in claims if c['fraud_label'] == 0)}")

        return claims

    def save(
        self,
        claims: List[Dict[str, Any]],
        output_path: str,
        format: str = "json",
    ) -> None:
        """Save generated claims to file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "json":
            with open(output_path, "w") as f:
                json.dump(claims, f, indent=2, default=str)

        elif format == "jsonl":
            with open(output_path, "w") as f:
                for claim in claims:
                    f.write(json.dumps(claim, default=str) + "\n")

        logger.info(f"Saved {len(claims)} claims to {output_path}")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic training data for fraud detection"
    )
    parser.add_argument(
        "--n_claims",
        type=int,
        default=1000,
        help="Number of claims to generate",
    )
    parser.add_argument(
        "--fraud_rate",
        type=float,
        default=0.2,
        help="Proportion of fraudulent claims (0.0-1.0)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/processed/training_claims.json",
        help="Output file path",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["json", "jsonl"],
        default="json",
        help="Output format",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    return parser.parse_args()


def main():
    """Main generation function."""
    args = parse_arguments()

    logger.info("=" * 60)
    logger.info("Ghost Network Training Data Generator")
    logger.info("=" * 60)

    # Generate data
    generator = TrainingDataGenerator(
        n_claims=args.n_claims,
        fraud_rate=args.fraud_rate,
        random_seed=args.seed,
    )

    claims = generator.generate()

    # Save to file
    generator.save(claims, args.output, args.format)

    logger.info("Done!")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
