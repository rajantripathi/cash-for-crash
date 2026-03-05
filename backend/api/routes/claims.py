"""
Claims API Routes

Endpoints for claim submission, scoring, and retrieval.
"""

import time
from typing import Dict, List, Optional, Any
from datetime import datetime
import logging

from fastapi import APIRouter, HTTPException, status, Query, Path
from fastapi.responses import JSONResponse

from backend.api.schemas.claim import (
    ClaimSubmit,
    ClaimScore,
    ClaimDetail,
    BatchScoreRequest,
    BatchScoreResponse,
    ClaimListResponse,
    ErrorResponse,
    NetworkSummary,
)
from backend.data.schema import NodeType, ClaimType, ClaimStatus, RiskLevel
from backend.core.graph_builder import GraphBuilder
from backend.core.scorer import FraudScorer, create_default_scorer

logger = logging.getLogger(__name__)

# Create router
router = APIRouter()

# Global graph and scorer (in production, these would be managed differently)
_graph_builder: Optional[GraphBuilder] = None
_scorer: Optional[FraudScorer] = None


def get_graph_builder() -> GraphBuilder:
    """Get or create the global graph builder."""
    global _graph_builder
    if _graph_builder is None:
        _graph_builder = GraphBuilder(
            enable_implicit_links=True,
            implicit_threshold=0.7
        )
        logger.info("Initialized new GraphBuilder")
    return _graph_builder


def get_scorer() -> FraudScorer:
    """Get or create the global fraud scorer."""
    global _scorer
    if _scorer is None:
        graph = get_graph_builder().graph
        _scorer = create_default_scorer(graph)
        logger.info("Initialized new FraudScorer")
    return _scorer


@router.post(
    "/score",
    response_model=ClaimScore,
    status_code=status.HTTP_200_OK,
    summary="Score a claim for fraud",
    description="Submit a claim and receive a fraud probability score with risk level and explanation.",
)
async def score_claim(claim: ClaimSubmit) -> ClaimScore:
    """
    Score a claim for fraud probability.

    This endpoint:
    1. Adds the claim to the fraud detection graph
    2. Generates implicit links to related entities
    3. Extracts graph-based features
    4. Runs GNN model inference
    5. Combines predictions for final score
    6. Returns fraud probability, risk level, and explanation

    The claim will be stored in the graph for future analysis.
    All PII (license numbers, VINs, contact info) is automatically hashed.

    Risk Levels:
    - LOW (<5%): Fast-track eligible for auto-payment
    - MEDIUM (5-40%): Review pending
    - HIGH (>40%): Investigation required
    """
    start_time = time.time()

    try:
        # Get graph builder and scorer
        graph_builder = get_graph_builder()
        scorer = get_scorer()

        # Convert claim to dictionary format expected by GraphBuilder
        claim_dict = _convert_claim_to_dict(claim)

        # Add claim to graph
        try:
            graph_builder.add_claim(claim_dict)
            graph_builder.generate_implicit_links()
        except Exception as e:
            logger.error(f"Error adding claim to graph: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to process claim: {str(e)}"
            )

        # Score the claim
        try:
            fraud_score = scorer.score_claim(claim.claim_id)
        except ValueError as e:
            # Claim not found in graph
            logger.error(f"Claim not found after adding: {e}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Claim {claim.claim_id} could not be processed"
            )
        except Exception as e:
            logger.error(f"Error scoring claim: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to score claim: {str(e)}"
            )

        # Build network summary
        network_summary = _build_network_summary(claim.claim_id, graph_builder)

        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000  # Convert to ms

        # Build response
        return ClaimScore(
            claim_id=fraud_score.claim_id,
            fraud_probability=fraud_score.fraud_probability,
            risk_level=fraud_score.risk_level,
            confidence=fraud_score.confidence,
            primary_factors=fraud_score.primary_factors,
            gnn_probability=fraud_score.gnn_probability,
            feature_contributions=fraud_score.feature_contributions,
            network_summary=network_summary,
            processing_time_ms=processing_time,
            timestamp=fraud_score.timestamp,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in score_claim: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the claim"
        )


@router.post(
    "/score/batch",
    response_model=BatchScoreResponse,
    status_code=status.HTTP_200_OK,
    summary="Score multiple claims",
    description="Submit multiple claims and receive fraud probability scores for all.",
)
async def score_claims_batch(request: BatchScoreRequest) -> BatchScoreResponse:
    """
    Score multiple claims in batch.

    More efficient than individual scoring for multiple claims.
    Returns scores for all successfully processed claims.
    """
    start_time = time.time()
    successful = 0
    failed = 0
    scores: List[ClaimScore] = []

    try:
        scorer = get_scorer()
        graph_builder = get_graph_builder()

        # Score claims in batch
        fraud_scores = scorer.score_batch(request.claim_ids)

        for fraud_score in fraud_scores:
            try:
                # Build network summary
                network_summary = _build_network_summary(fraud_score.claim_id, graph_builder)

                scores.append(ClaimScore(
                    claim_id=fraud_score.claim_id,
                    fraud_probability=fraud_score.fraud_probability,
                    risk_level=fraud_score.risk_level,
                    confidence=fraud_score.confidence,
                    primary_factors=fraud_score.primary_factors,
                    gnn_probability=fraud_score.gnn_probability,
                    feature_contributions=fraud_score.feature_contributions,
                    network_summary=network_summary,
                    processing_time_ms=0.0,  # Batch timing is aggregate
                    timestamp=fraud_score.timestamp,
                ))
                successful += 1
            except Exception as e:
                logger.warning(f"Error building response for claim {fraud_score.claim_id}: {e}")
                failed += 1

        processing_time = (time.time() - start_time) * 1000

        return BatchScoreResponse(
            scores=scores,
            total_processed=len(request.claim_ids),
            successful=successful,
            failed=failed,
            processing_time_ms=processing_time,
        )

    except Exception as e:
        logger.exception(f"Unexpected error in score_claims_batch: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch scoring failed: {str(e)}"
        )


@router.get(
    "/{claim_id}",
    response_model=ClaimDetail,
    status_code=status.HTTP_200_OK,
    summary="Get claim details",
    description="Retrieve detailed information about a specific claim.",
)
async def get_claim(
    claim_id: str = Path(..., description="Claim ID to retrieve")
) -> ClaimDetail:
    """
    Get detailed information about a claim.

    Returns all stored information about the claim including
    driver, vehicle, location, repair shop, and witness details.
    """
    try:
        graph_builder = get_graph_builder()
        node_idx = graph_builder.graph.get_node_index(claim_id, NodeType.CLAIM)

        if node_idx is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Claim {claim_id} not found"
            )

        # Get claim node data
        node_data = graph_builder.graph.graph.nodes[node_idx]

        # Build response from graph data
        return _build_claim_detail(claim_id, node_data, graph_builder)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in get_claim: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve claim: {str(e)}"
        )


@router.get(
    "/{claim_id}/network",
    summary="Get claim network",
    description="Get the network graph data for a claim and its connections.",
)
async def get_claim_network(
    claim_id: str = Path(..., description="Claim ID to get network for"),
    hops: int = Query(2, ge=1, le=3, description="Number of hops to include"),
) -> Dict[str, Any]:
    """
    Get network visualization data for a claim.

    Returns nodes and edges for the claim's network neighborhood,
    suitable for visualization in frontend components.
    """
    try:
        graph_builder = get_graph_builder()
        node_idx = graph_builder.graph.get_node_index(claim_id, NodeType.CLAIM)

        if node_idx is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Claim {claim_id} not found"
            )

        # Get subgraph
        subgraph = graph_builder.graph.get_subgraph(claim_id, NodeType.CLAIM, hops=hops)

        # Build node list
        nodes = []
        for node_id in subgraph.nodes():
            node_data = graph_builder.graph.graph.nodes[node_id]
            nodes.append({
                "id": str(node_id),
                "original_id": node_data.get("original_id", ""),
                "node_type": node_data.get("node_type", "unknown"),
                "data": {k: v for k, v in node_data.items()
                        if k not in ["node_id", "node_type", "original_id"]},
            })

        # Build edge list
        edges = []
        for src, dst, key in subgraph.edges(keys=True):
            edge_data = subgraph.edges[src, dst, key]
            edges.append({
                "source": str(src),
                "target": str(dst),
                "edge_type": edge_data.get("edge_type", "unknown"),
                "weight": edge_data.get("weight", 1.0),
            })

        return {
            "claim_id": claim_id,
            "hops": hops,
            "nodes": nodes,
            "edges": edges,
            "node_count": len(nodes),
            "edge_count": len(edges),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in get_claim_network: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve network: {str(e)}"
        )


@router.get(
    "",
    response_model=ClaimListResponse,
    status_code=status.HTTP_200_OK,
    summary="List claims",
    description="List all claims in the system with pagination.",
)
async def list_claims(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    risk_level: Optional[RiskLevel] = Query(None, description="Filter by risk level"),
) -> ClaimListResponse:
    """
    List all claims with optional filtering and pagination.

    Returns a paginated list of claims with their details.
    """
    try:
        graph_builder = get_graph_builder()

        # Get all claim nodes
        claim_indices = list(graph_builder.graph.node_indices[NodeType.CLAIM].values())

        # Apply risk level filter if specified
        if risk_level is not None:
            filtered_indices = []
            for idx in claim_indices:
                node_data = graph_builder.graph.graph.nodes[idx]
                if node_data.get("risk_level") == risk_level.value:
                    filtered_indices.append(idx)
            claim_indices = filtered_indices

        # Calculate pagination
        total = len(claim_indices)
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        paginated_indices = claim_indices[start_idx:end_idx]

        # Build claim details
        claims = []
        for idx in paginated_indices:
            node_data = graph_builder.graph.graph.nodes[idx]
            claim_id = node_data.get("original_id", "")
            if claim_id:
                claims.append(_build_claim_detail(claim_id, node_data, graph_builder))

        return ClaimListResponse(
            claims=claims,
            total=total,
            page=page,
            page_size=page_size,
            has_more=end_idx < total,
        )

    except Exception as e:
        logger.exception(f"Unexpected error in list_claims: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to list claims: {str(e)}"
        )


@router.delete(
    "/{claim_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a claim",
    description="Remove a claim from the graph (use with caution).",
)
async def delete_claim(
    claim_id: str = Path(..., description="Claim ID to delete")
) -> None:
    """
    Delete a claim from the graph.

    This removes the claim node but preserves related entities
    (drivers, vehicles, etc.) that may be connected to other claims.
    """
    try:
        graph_builder = get_graph_builder()
        node_idx = graph_builder.graph.get_node_index(claim_id, NodeType.CLAIM)

        if node_idx is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Claim {claim_id} not found"
            )

        # Remove claim node (but not connected entities)
        graph_builder.graph.graph.remove_node(node_idx)
        del graph_builder.graph.node_indices[NodeType.CLAIM][claim_id]

        logger.info(f"Deleted claim {claim_id}")

        return None

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in delete_claim: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete claim: {str(e)}"
        )


def _convert_claim_to_dict(claim: ClaimSubmit) -> Dict[str, Any]:
    """Convert ClaimSubmit schema to dictionary format for GraphBuilder."""
    return {
        "claim_id": claim.claim_id,
        "policy_number": claim.policy_number,
        "claim_date": claim.claim_date.isoformat(),
        "reported_date": claim.reported_date.isoformat() if claim.reported_date else None,
        "claim_type": claim.claim_type.value,
        "status": "pending",
        "amount": float(claim.amount),
        "estimated_damage": float(claim.estimated_damage) if claim.estimated_damage else 0.0,
        "driver": {
            "driver_id": claim.driver.driver_id,
            "age": claim.driver.age,
            "license_number": claim.driver.license_number,
            "risk_score": claim.driver.risk_score,
            "claims_count": claim.driver.claims_count,
        },
        "vehicle": {
            "vehicle_id": claim.vehicle.vehicle_id,
            "vin": claim.vehicle.vin,
            "make": claim.vehicle.make,
            "model": claim.vehicle.model,
            "year": claim.vehicle.year,
            "category": claim.vehicle.category,
        },
        "location": {
            "location_id": claim.location.location_id,
            "latitude": claim.location.latitude,
            "longitude": claim.location.longitude,
            "city": claim.location.city,
            "state": claim.location.state,
            "zip_code": claim.location.zip_code,
        },
        "repair_shop": {
            "shop_id": claim.repair_shop.shop_id if claim.repair_shop else None,
            "name": claim.repair_shop.name if claim.repair_shop else None,
            "address": claim.repair_shop.address if claim.repair_shop else None,
            "city": claim.repair_shop.city if claim.repair_shop else None,
            "state": claim.repair_shop.state if claim.repair_shop else None,
            "tier": claim.repair_shop.tier if claim.repair_shop else "unknown",
        } if claim.repair_shop else None,
        "witnesses": [
            {
                "witness_id": w.witness_id,
                "contact_info": w.contact_info,
                "relationship": w.relationship,
            }
            for w in claim.witnesses
        ],
    }


def _build_network_summary(claim_id: str, graph_builder: GraphBuilder) -> NetworkSummary:
    """Build network summary for a claim."""
    node_idx = graph_builder.graph.get_node_index(claim_id, NodeType.CLAIM)
    if node_idx is None:
        return NetworkSummary(
            total_nodes=0,
            component_size=0,
            neighbor_count=0,
            nodes_by_type={},
            has_cycles=False,
            is_in_clique=False,
            shared_entities={},
        )

    # Get connected component
    from networkx import node_connected_component
    homogeneous_graph = graph_builder.graph.to_homogeneous()
    component = node_connected_component(homogeneous_graph, node_idx)

    # Count nodes by type
    nodes_by_type: Dict[str, int] = {}
    for node_id in component:
        node_data = graph_builder.graph.graph.nodes[node_id]
        node_type = node_data.get("node_type", "unknown")
        nodes_by_type[node_type] = nodes_by_type.get(node_type, 0) + 1

    # Get neighbors
    neighbors = graph_builder.graph.get_neighbors(claim_id, NodeType.CLAIM)

    # Check for cycles
    has_cycles = not nx.is_directed_acyclic_graph(
        graph_builder.graph.graph.subgraph(component).to_directed()
    )

    # Check for cliques (simplified)
    is_in_clique = len(neighbors) >= 3

    # Count shared entities
    shared_entities = _count_shared_entities(claim_id, graph_builder)

    return NetworkSummary(
        total_nodes=len(component),
        component_size=len(component),
        neighbor_count=len(neighbors),
        nodes_by_type=nodes_by_type,
        has_cycles=has_cycles,
        is_in_clique=is_in_clique,
        shared_entities=shared_entities,
    )


def _count_shared_entities(claim_id: str, graph_builder: GraphBuilder) -> Dict[str, int]:
    """Count shared entities between this claim and others."""
    node_idx = graph_builder.graph.get_node_index(claim_id, NodeType.CLAIM)
    if node_idx is None:
        return {}

    shared = {"driver": 0, "vehicle": 0, "location": 0, "repair_shop": 0}

    # Get connected entity types
    entity_types = {
        "driver": NodeType.DRIVER,
        "vehicle": NodeType.VEHICLE,
        "location": NodeType.LOCATION,
        "repair_shop": NodeType.REPAIR_SHOP,
    }

    for entity_name, entity_type in entity_types.items():
        for _, target, _ in graph_builder.graph.graph.out_edges(node_idx):
            target_data = graph_builder.graph.graph.nodes[target]
            if target_data.get("node_type") == entity_type.value:
                # Count other claims connected to this entity
                for source, _ in graph_builder.graph.graph.in_edges(target):
                    if source != node_idx:
                        source_data = graph_builder.graph.graph.nodes[source]
                        if source_data.get("node_type") == NodeType.CLAIM.value:
                            shared[entity_name] += 1

    return shared


def _build_claim_detail(
    claim_id: str,
    node_data: Dict[str, Any],
    graph_builder: GraphBuilder
) -> ClaimDetail:
    """Build ClaimDetail from graph node data."""
    return ClaimDetail(
        claim_id=claim_id,
        policy_number=node_data.get("policy_number", ""),
        claim_date=datetime.fromisoformat(node_data.get("claim_date", "")),
        reported_date=datetime.fromisoformat(node_data["reported_date"]) if node_data.get("reported_date") else None,
        claim_type=ClaimType(node_data.get("claim_type", "other")),
        status=ClaimStatus(node_data.get("status", "pending")),
        amount=float(node_data.get("amount", 0)),
        estimated_damage=float(node_data.get("estimated_damage", 0)),
        final_payout=float(node_data.get("final_payout", 0)),
        fraud_probability=float(node_data.get("fraud_probability", 0)),
        risk_level=RiskLevel(node_data.get("risk_level", "low")),
        driver=None,  # Would need to fetch from connected nodes
        vehicle=None,
        location=None,
        repair_shop=None,
        witnesses=[],
        created_at=datetime.utcnow(),  # Not tracked in graph currently
        updated_at=None,
    )


# Import networkx for cycle detection
import networkx as nx
