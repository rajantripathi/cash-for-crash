"""
Data package for Ghost Network.

Provides data models, loading, preprocessing, and persistence.
"""

from backend.data.schema import (
    # Enums
    NodeType,
    EdgeType,
    ClaimType,
    ClaimStatus,
    RiskLevel,
    # Dataclasses
    ClaimNode,
    DriverNode,
    VehicleNode,
    LocationNode,
    RepairShopNode,
    WitnessNode,
    GraphEdge,
    # Functions
    hash_sensitive_value,
    geohash_encode,
)
from backend.data.loader import ClaimDataLoader
from backend.data.insurer_mapping import (
    InsurerTrainingMapper,
    MappingConfig,
    MappingSummary,
    export_training_claims,
)

try:
    from backend.data.preprocessor import (
        ClaimPreprocessor,
        PreprocessResult,
        CleaningStrategy,
        create_claim_preprocessor,
    )
except ModuleNotFoundError:
    ClaimPreprocessor = None
    PreprocessResult = None
    CleaningStrategy = None
    create_claim_preprocessor = None

try:
    from backend.data.neo4j_persistence import (
        Neo4jPersistence,
        create_neo4j_persistence,
    )
except ModuleNotFoundError:
    Neo4jPersistence = None
    create_neo4j_persistence = None

__all__ = [
    # Enums
    "NodeType",
    "EdgeType",
    "ClaimType",
    "ClaimStatus",
    "RiskLevel",
    # Dataclasses
    "ClaimNode",
    "DriverNode",
    "VehicleNode",
    "LocationNode",
    "RepairShopNode",
    "WitnessNode",
    "GraphEdge",
    # Functions
    "hash_sensitive_value",
    "geohash_encode",
    # Loader
    "ClaimDataLoader",
    "InsurerTrainingMapper",
    "MappingConfig",
    "MappingSummary",
    "export_training_claims",
    # Preprocessor
    "ClaimPreprocessor",
    "PreprocessResult",
    "CleaningStrategy",
    "create_claim_preprocessor",
    # Neo4j
    "Neo4jPersistence",
    "create_neo4j_persistence",
]
