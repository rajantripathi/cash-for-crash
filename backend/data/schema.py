"""
Graph schema definitions for Ghost Network fraud detection.

Defines node types, edge types, and entity relationships for the
heterogeneous graph used in fraud detection.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from datetime import datetime
import hashlib


class NodeType(str, Enum):
    """Types of nodes in the fraud detection graph."""
    CLAIM = "claim"
    DRIVER = "driver"
    VEHICLE = "vehicle"
    LOCATION = "location"
    REPAIR_SHOP = "repair_shop"
    WITNESS = "witness"


class EdgeType(str, Enum):
    """Types of edges in the fraud detection graph."""
    FILED_BY = "filed_by"           # Claim -> Driver
    INVOLVED = "involved"           # Claim -> Vehicle
    OCCURRED_AT = "occurred_at"     # Claim -> Location
    ASSIGNED_TO = "assigned_to"     # Claim -> RepairShop
    REPORTED_BY = "reported_by"     # Claim -> Witness
    OWNS = "owns"                   # Driver -> Vehicle
    SAME_LOCATION = "same_location" # Location -> Location (implicit)
    SIMILAR_SHOP = "similar_shop"   # RepairShop -> RepairShop (implicit)


class ClaimType(str, Enum):
    """Types of insurance claims."""
    COLLISION = "collision"
    COMPREHENSIVE = "comprehensive"
    LIABILITY = "liability"
    UNINSURED_MOTORIST = "uninsured_motorist"
    PIP = "personal_injury_protection"
    OTHER = "other"


class ClaimStatus(str, Enum):
    """Status of a claim in the system."""
    PENDING = "pending"
    UNDER_REVIEW = "under_review"
    UNDER_INVESTIGATION = "under_investigation"
    INVESTIGATING = "investigating"
    APPROVED = "approved"
    DENIED = "denied"
    PAID = "paid"
    FLAGGED = "flagged"


class RiskLevel(str, Enum):
    """Risk classification for claims."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass
class DriverNode:
    """Represents a driver in the graph."""
    node_type: NodeType = field(default=NodeType.DRIVER)
    driver_id: str = field(default="")
    age: Optional[int] = None
    license_hash: Optional[str] = None  # Anonymized for privacy
    risk_score: float = 0.0
    claims_count: int = 0
    incident_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_type": self.node_type,
            "driver_id": self.driver_id,
            "age": self.age,
            "license_hash": self.license_hash,
            "risk_score": self.risk_score,
            "claims_count": self.claims_count,
            "incident_count": self.incident_count,
        }


@dataclass
class VehicleNode:
    """Represents a vehicle in the graph."""
    node_type: NodeType = field(default=NodeType.VEHICLE)
    vehicle_id: str = field(default="")
    vin_hash: Optional[str] = None  # Anonymized
    make: Optional[str] = None
    model: Optional[str] = None
    year: Optional[int] = None
    category: Optional[str] = None  # sedan, SUV, truck, etc.

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_type": self.node_type,
            "vehicle_id": self.vehicle_id,
            "vin_hash": self.vin_hash,
            "make": self.make,
            "model": self.model,
            "year": self.year,
            "category": self.category,
        }


@dataclass
class LocationNode:
    """Represents a location in the graph."""
    node_type: NodeType = field(default=NodeType.LOCATION)
    location_id: str = field(default="")
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    geohash: Optional[str] = None  # Precision-6 for privacy (~0.6km)
    city: Optional[str] = None
    state: Optional[str] = None
    zip_code: Optional[str] = None
    incident_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_type": self.node_type,
            "location_id": self.location_id,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "geohash": self.geohash,
            "city": self.city,
            "state": self.state,
            "zip_code": self.zip_code,
            "incident_count": self.incident_count,
        }


@dataclass
class RepairShopNode:
    """Represents a repair shop in the graph."""
    node_type: NodeType = field(default=NodeType.REPAIR_SHOP)
    shop_id: str = field(default="")
    name_hash: Optional[str] = None  # Anonymized
    address: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    tier: str = "unknown"  # A, B, C tier based on volume/quality
    claims_count: int = 0
    avg_claim_amount: float = 0.0
    fraud_rate: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_type": self.node_type,
            "shop_id": self.shop_id,
            "name_hash": self.name_hash,
            "address": self.address,
            "city": self.city,
            "state": self.state,
            "tier": self.tier,
            "claims_count": self.claims_count,
            "avg_claim_amount": self.avg_claim_amount,
            "fraud_rate": self.fraud_rate,
        }


@dataclass
class WitnessNode:
    """Represents a witness in the graph."""
    node_type: NodeType = field(default=NodeType.WITNESS)
    witness_id: str = field(default="")
    contact_hash: Optional[str] = None  # Anonymized
    relationship: Optional[str] = None  # passenger, bystander, etc.
    claims_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_type": self.node_type,
            "witness_id": self.witness_id,
            "contact_hash": self.contact_hash,
            "relationship": self.relationship,
            "claims_count": self.claims_count,
        }


@dataclass
class ClaimNode:
    """Represents an insurance claim in the graph."""
    node_type: NodeType = field(default=NodeType.CLAIM)
    claim_id: str = field(default="")
    policy_number: str = field(default="")
    claim_date: Optional[datetime] = None
    reported_date: Optional[datetime] = None
    claim_type: ClaimType = ClaimType.OTHER
    status: ClaimStatus = ClaimStatus.PENDING
    amount: float = 0.0
    estimated_damage: float = 0.0
    final_payout: float = 0.0

    # Network features (computed)
    fraud_probability: float = 0.0
    risk_level: RiskLevel = RiskLevel.LOW

    # Related entities
    driver_id: Optional[str] = None
    vehicle_id: Optional[str] = None
    location_id: Optional[str] = None
    repair_shop_id: Optional[str] = None
    witness_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_type": self.node_type,
            "claim_id": self.claim_id,
            "policy_number": self.policy_number,
            "claim_date": self.claim_date.isoformat() if self.claim_date else None,
            "reported_date": self.reported_date.isoformat() if self.reported_date else None,
            "claim_type": self.claim_type.value,
            "status": self.status.value,
            "amount": self.amount,
            "estimated_damage": self.estimated_damage,
            "final_payout": self.final_payout,
            "fraud_probability": self.fraud_probability,
            "risk_level": self.risk_level.value,
            "driver_id": self.driver_id,
            "vehicle_id": self.vehicle_id,
            "location_id": self.location_id,
            "repair_shop_id": self.repair_shop_id,
            "witness_ids": self.witness_ids,
        }


@dataclass
class GraphEdge:
    """Represents an edge in the graph."""
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0
    properties: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type.value,
            "weight": self.weight,
            "properties": self.properties,
        }


def hash_sensitive_value(value: str, salt: str = "") -> str:
    """
    Hash sensitive values for privacy compliance.

    Uses SHA-256 for one-way hashing of PII.
    """
    if not value:
        return ""
    salted = f"{value}{salt}"
    return hashlib.sha256(salted.encode()).hexdigest()[:32]


def geohash_encode(lat: float, lon: float, precision: int = 6) -> str:
    """
    Encode coordinates to geohash for privacy-preserving location grouping.

    Precision 6 gives ~0.6km resolution (good for fraud detection patterns
    while preserving privacy).
    """
    try:
        import geohash2
        return geohash2.encode(lat, lon, precision=precision)
    except ImportError:
        # Fallback: simple grid-based encoding
        lat_grid = int((lat + 90) * (10 ** precision)) // 111
        lon_grid = int((lon + 180) * (10 ** precision * 2)) // 111
        return f"{lat_grid:x}{lon_grid:x}"[:precision]
