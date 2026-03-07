"""
Claim API Schemas

Pydantic models for request/response validation for claim-related endpoints.
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
from datetime import datetime, date
from enum import Enum

from backend.data.schema import ClaimType, ClaimStatus, RiskLevel


class DriverSchema(BaseModel):
    """Schema for driver information in claim submission."""
    driver_id: Optional[str] = None
    age: Optional[int] = Field(None, ge=16, le=120, description="Driver age")
    license_number: Optional[str] = Field(None, description="Driver license number (will be hashed)")
    risk_score: float = Field(0.0, ge=0.0, le=1.0, description="Driver risk score")
    claims_count: int = Field(0, ge=0, description="Number of previous claims")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat(),
        }


class VehicleSchema(BaseModel):
    """Schema for vehicle information in claim submission."""
    vehicle_id: Optional[str] = None
    vin: Optional[str] = Field(None, description="Vehicle identification number (will be hashed)")
    make: Optional[str] = None
    model: Optional[str] = None
    year: Optional[int] = Field(None, ge=1900, le=2100)
    category: Optional[str] = Field(None, description="Vehicle category (sedan, SUV, truck, etc.)")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat(),
        }


class LocationSchema(BaseModel):
    """Schema for location information in claim submission."""
    location_id: Optional[str] = None
    latitude: Optional[float] = Field(None, ge=-90, le=90)
    longitude: Optional[float] = Field(None, ge=-180, le=180)
    city: Optional[str] = None
    state: Optional[str] = None
    zip_code: Optional[str] = None

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat(),
        }


class RepairShopSchema(BaseModel):
    """Schema for repair shop information in claim submission."""
    shop_id: Optional[str] = None
    name: Optional[str] = Field(None, description="Shop name (will be hashed)")
    address: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    tier: str = Field("unknown", description="Shop tier (A, B, C)")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat(),
        }


class WitnessSchema(BaseModel):
    """Schema for witness information in claim submission."""
    witness_id: Optional[str] = None
    contact_info: Optional[str] = Field(None, description="Contact information (will be hashed)")
    relationship: Optional[str] = Field(None, description="Relationship to incident (passenger, bystander, etc.)")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat(),
        }


class ClaimSubmit(BaseModel):
    """
    Request schema for claim submission.

    All fields are optional except claim_id which can be auto-generated.
    PII fields (license_number, vin, contact_info) will be hashed for privacy.
    """
    claim_id: str = Field(..., description="Unique claim identifier")
    policy_number: str = Field(..., description="Insurance policy number")
    claim_date: datetime = Field(..., description="Date of incident")
    reported_date: Optional[datetime] = Field(None, description="Date claim was reported")
    claim_type: ClaimType = Field(ClaimType.OTHER, description="Type of claim")
    amount: float = Field(..., gt=0, description="Claim amount requested")
    estimated_damage: Optional[float] = Field(None, ge=0, description="Estimated damage cost")
    driver: DriverSchema
    vehicle: VehicleSchema
    location: LocationSchema
    repair_shop: Optional[RepairShopSchema] = None
    witnesses: List[WitnessSchema] = Field(default_factory=list, description="List of witnesses")

    @validator("claim_date")
    def claim_date_not_future(cls, v):
        """Validate that claim date is not in the future."""
        now = datetime.now(v.tzinfo) if v.tzinfo is not None else datetime.now()
        if v > now:
            raise ValueError("Claim date cannot be in the future")
        return v

    @validator("reported_date")
    def reported_date_after_claim(cls, v, values):
        """Validate that reported date is after or same as claim date."""
        claim_date = values.get("claim_date")
        if v is not None and claim_date is not None:
            if claim_date.tzinfo is not None and v.tzinfo is None:
                v = v.replace(tzinfo=claim_date.tzinfo)
            if claim_date.tzinfo is None and v.tzinfo is not None:
                claim_date = claim_date.replace(tzinfo=v.tzinfo)
            if v < claim_date:
                raise ValueError("Reported date cannot be before claim date")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "claim_id": "CLAIM-2024-001",
                "policy_number": "POL-123456",
                "claim_date": "2024-01-15T10:30:00",
                "claim_type": "collision",
                "amount": 8500.00,
                "estimated_damage": 8000.00,
                "driver": {
                    "age": 35,
                    "license_number": "DL123456789",
                    "risk_score": 0.1,
                    "claims_count": 0,
                },
                "vehicle": {
                    "vin": "1HGCM82633A123456",
                    "make": "Honda",
                    "model": "Accord",
                    "year": 2010,
                    "category": "sedan",
                },
                "location": {
                    "latitude": 40.7128,
                    "longitude": -74.0060,
                    "city": "New York",
                    "state": "NY",
                    "zip_code": "10001",
                },
                "repair_shop": {
                    "name": "AutoFix Inc.",
                    "address": "123 Main St",
                    "city": "New York",
                    "state": "NY",
                    "tier": "B",
                },
                "witnesses": [],
            }
        }


class NetworkSummary(BaseModel):
    """Schema for network statistics summary."""
    total_nodes: int = Field(..., description="Total number of nodes in connected component")
    component_size: int = Field(..., description="Size of connected component containing claim")
    neighbor_count: int = Field(..., description="Number of direct neighbors")
    nodes_by_type: Dict[str, int] = Field(..., description="Count of nodes by type")
    has_cycles: bool = Field(..., description="Whether claim is part of cycles")
    is_in_clique: bool = Field(..., description="Whether claim is part of a clique")
    shared_entities: Dict[str, int] = Field(default_factory=dict, description="Count of shared entities by type")


class ClaimScore(BaseModel):
    """
    Response schema for claim scoring.

    Contains the fraud probability, risk level, explanation, and network summary.
    """
    claim_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0, description="Calibrated fraud probability")
    risk_level: RiskLevel = Field(..., description="Classified risk level")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in prediction")
    primary_factors: List[str] = Field(..., description="Top contributing factors")
    gnn_probability: float = Field(..., ge=0.0, le=1.0, description="Raw GNN model output")
    feature_contributions: Dict[str, float] = Field(..., description="Feature contribution scores")
    network_summary: NetworkSummary
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        json_schema_extra = {
            "example": {
                "claim_id": "CLAIM-2024-001",
                "fraud_probability": 0.23,
                "risk_level": "medium",
                "confidence": 0.75,
                "primary_factors": [
                    "Moderate network risk",
                    "Medium network (12 entities)",
                ],
                "gnn_probability": 0.21,
                "feature_contributions": {
                    "component_size": 0.15,
                    "betweenness_centrality": 0.08,
                },
                "network_summary": {
                    "total_nodes": 45,
                    "component_size": 12,
                    "neighbor_count": 5,
                    "nodes_by_type": {
                        "claim": 12,
                        "driver": 8,
                        "vehicle": 10,
                        "location": 7,
                        "repair_shop": 5,
                        "witness": 3,
                    },
                    "has_cycles": False,
                    "is_in_clique": False,
                    "shared_entities": {
                        "driver": 1,
                        "vehicle": 0,
                        "location": 2,
                    },
                },
                "processing_time_ms": 125.5,
            }
        }


class ClaimDetail(BaseModel):
    """Schema for detailed claim information."""
    claim_id: str
    policy_number: str
    claim_date: datetime
    reported_date: Optional[datetime]
    claim_type: ClaimType
    status: ClaimStatus
    amount: float
    estimated_damage: Optional[float]
    final_payout: Optional[float]
    fraud_probability: float
    risk_level: RiskLevel
    driver: Optional[DriverSchema]
    vehicle: Optional[VehicleSchema]
    location: Optional[LocationSchema]
    repair_shop: Optional[RepairShopSchema]
    witnesses: List[WitnessSchema]
    created_at: datetime
    updated_at: Optional[datetime]

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat(),
        }


class BatchScoreRequest(BaseModel):
    """Schema for batch claim scoring request."""
    claim_ids: List[str] = Field(..., min_length=1, max_length=100, description="List of claim IDs to score")


class BatchScoreResponse(BaseModel):
    """Schema for batch claim scoring response."""
    scores: List[ClaimScore] = Field(..., description="List of claim scores")
    total_processed: int = Field(..., description="Total number of claims processed")
    successful: int = Field(..., description="Number of successful scores")
    failed: int = Field(..., description="Number of failed scores")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")


class ClaimListResponse(BaseModel):
    """Schema for claim list response."""
    claims: List[ClaimDetail]
    total: int
    page: int
    page_size: int
    has_more: bool


class ErrorResponse(BaseModel):
    """Schema for error responses."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class HealthResponse(BaseModel):
    """Schema for health check response."""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    uptime_seconds: float = Field(..., description="Service uptime in seconds")
    dependencies: Dict[str, str] = Field(..., description="Status of dependencies")


class InvestigationRequest(BaseModel):
    """Schema for requesting an investigation."""
    claim_id: str = Field(..., description="Claim to investigate")
    priority: bool = Field(False, description="Whether to prioritize investigation")
    assigned_to: Optional[str] = Field(None, description="Investigator ID")


class InvestigationStatus(BaseModel):
    """Schema for investigation status response."""
    investigation_id: str
    claim_id: str
    status: str = Field(..., description="Investigation status")
    assigned_to: Optional[str]
    created_at: datetime
    updated_at: Optional[datetime]
    findings: Optional[Dict[str, Any]] = None
    evidence_count: int = 0
