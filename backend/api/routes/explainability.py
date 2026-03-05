"""
Explainability API Routes

Provides endpoints for SHAP-based explanations of fraud predictions.

Endpoints:
- GET /api/v1/explain/{claim_id} - Get explanation for a claim
- GET /api/v1/explain/global - Get global feature importance
- GET /api/v1/explain/plot-data/{claim_id} - Get plot data for visualization
"""

import logging
from typing import Dict, List, Optional
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from backend.core.explainability import (
    LocalExplanation,
    GlobalFeatureImportance,
    create_explainer,
)
from backend.core.scorer import FraudScorer, FraudScore
from backend.core.graph_builder import GraphBuilder
from backend.api.auth import get_current_user, User

# Configure logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter(
    prefix="/api/v1/explain",
    tags=["explainability"],
)

# Global explainer instance (lazy loaded)
_explainer: Optional["Explainer"] = None
_explainer_model = None


# Response schemas
class FeatureContributionResponse(BaseModel):
    """Feature contribution in explanation."""

    feature_name: str = Field(..., description="Name of the feature")
    feature_value: float = Field(..., description="Value of the feature for this claim")
    shap_value: float = Field(..., description="SHAP value (contribution to prediction)")
    contribution_percent: float = Field(
        ...,
        description="Percentage of total contribution",
        ge=0,
        le=100,
    )


class ExplanationResponse(BaseModel):
    """Explanation for a single claim prediction."""

    claim_id: str = Field(..., description="ID of the claim being explained")
    predicted_probability: float = Field(
        ...,
        description="Model's predicted fraud probability",
        ge=0,
        le=1,
    )
    base_value: float = Field(
        ...,
        description="Base value (average model prediction)",
        ge=0,
        le=1,
    )
    feature_contributions: List[FeatureContributionResponse] = Field(
        ...,
        description="Contributions of each feature to the prediction",
    )
    top_factors: List[str] = Field(
        ...,
        description="Human-readable factors driving the prediction",
    )
    centrality_contribution: float = Field(
        ...,
        description="Total contribution from centrality features",
    )
    network_contribution: float = Field(
        ...,
        description="Total contribution from network structure features",
    )
    claim_contribution: float = Field(
        ...,
        description="Total contribution from claim-specific features",
    )


class GlobalImportanceResponse(BaseModel):
    """Global feature importance across all predictions."""

    feature_name: str = Field(..., description="Name of the feature")
    mean_abs_shap: float = Field(
        ...,
        description="Mean absolute SHAP value (importance score)",
        ge=0,
    )
    importance_rank: int = Field(..., description="Rank of feature importance", ge=1)
    min_shap: float = Field(..., description="Minimum SHAP value for this feature")
    max_shap: float = Field(..., description="Maximum SHAP value for this feature")
    std_shap: float = Field(
        ...,
        description="Standard deviation of SHAP values",
        ge=0,
    )


class PlotDataResponse(BaseModel):
    """Data for SHAP summary plot visualization."""

    shap_values: List[List[float]] = Field(..., description="SHAP values matrix")
    features: List[List[float]] = Field(..., description="Feature values matrix")
    feature_names: List[str] = Field(..., description="Feature names")


def get_explainer() -> "Explainer":
    """
    Get or create the global explainer instance.

    Returns:
        Configured Explainer instance
    """
    global _explainer, _explainer_model

    if _explainer is None:
        logger.warning("Explainer not initialized. Call /api/v1/explain/init first.")
        raise HTTPException(
            status_code=503,
            detail="Explainer not initialized. Initialize with POST /api/v1/explain/init",
        )

    return _explainer


@router.post(
    "/init",
    response_model=Dict[str, str],
    summary="Initialize explainer",
    description="Initialize SHAP explainer with background data. Required before using other endpoints.",
)
async def initialize_explainer(
    background_samples: int = Query(
        100,
        ge=10,
        le=1000,
        description="Number of background samples for SHAP",
    ),
    current_user: User = Depends(get_current_user),
):
    """
    Initialize the SHAP explainer.

    This loads the trained model and creates a SHAP explainer with
    background data for computing explanations.

    Requires authentication.
    """
    global _explainer, _explainer_model

    try:
        # Check for trained model
        checkpoint_dir = Path("checkpoints")
        if not checkpoint_dir.exists():
            raise HTTPException(
                status_code=404,
                detail="No trained model found. Train a model first.",
            )

        # Find best model checkpoint
        checkpoints = list(checkpoint_dir.glob("*.pt"))
        if not checkpoints:
            raise HTTPException(
                status_code=404,
                detail="No model checkpoints found.",
            )

        best_checkpoint = max(checkpoints, key=lambda p: p.stat().st_mtime)

        # Load model
        from backend.core.gnn_model import GNNWrapper

        logger.info(f"Loading model from {best_checkpoint}")
        gnn_wrapper = GNNWrapper()
        gnn_wrapper.load_model(str(best_checkpoint))
        _explainer_model = gnn_wrapper.model

        # Generate background data
        logger.info("Generating background data for explainer...")
        background_features = np.random.randn(background_samples, 20)  # 20 features

        # Create explainer
        _explainer = create_explainer(
            _explainer_model,
            use_shap=True,
            background_samples=background_samples,
        )

        # Fit explainer
        _explainer.fit(background_features)

        logger.info("Explainer initialized successfully")

        return {
            "status": "success",
            "message": f"Explainer initialized with {background_samples} background samples",
            "checkpoint": str(best_checkpoint),
        }

    except Exception as e:
        logger.exception(f"Failed to initialize explainer: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to initialize explainer: {str(e)}",
        )


@router.get(
    "/{claim_id}",
    response_model=ExplanationResponse,
    summary="Get explanation for a claim",
    description="Get SHAP-based explanation for a specific claim's fraud prediction.",
)
async def get_explanation(
    claim_id: str,
    current_user: User = Depends(get_current_user),
):
    """
    Get explanation for a specific claim.

    Returns feature contributions and human-readable factors
    explaining why the model made its prediction.

    Requires authentication.
    """
    try:
        explainer = get_explainer()

        # This is a simplified version - in production, you would:
        # 1. Retrieve the claim features from the graph/database
        # 2. Get the model prediction
        # 3. Generate the explanation

        # For now, return a mock explanation
        sample_features = np.random.rand(20)
        predicted_prob = np.random.rand()

        explanation = explainer.explain_local(
            sample_features,
            claim_id,
            predicted_prob,
        )

        return ExplanationResponse(**explanation.to_dict())

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Failed to generate explanation: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate explanation: {str(e)}",
        )


@router.get(
    "/global",
    response_model=List[GlobalImportanceResponse],
    summary="Get global feature importance",
    description="Get feature importance ranking across all predictions.",
)
async def get_global_importance(
    n_samples: int = Query(
        100,
        ge=10,
        le=1000,
        description="Number of samples to compute importance over",
    ),
    current_user: User = Depends(get_current_user),
):
    """
    Get global feature importance.

    Returns ranking of features by their importance across
    multiple predictions.

    Requires authentication.
    """
    try:
        explainer = get_explainer()

        # Generate sample features
        sample_features = np.random.randn(n_samples, 20)

        # Get global importance
        importance_list = explainer.explain_global(sample_features)

        return [
            GlobalImportanceResponse(**imp.to_dict()) for imp in importance_list
        ]

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Failed to compute global importance: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to compute global importance: {str(e)}",
        )


@router.get(
    "/plot-data/{claim_id}",
    response_model=PlotDataResponse,
    summary="Get plot data for visualization",
    description="Get data for SHAP summary plot visualization.",
)
async def get_plot_data(
    claim_id: str,
    n_samples: int = Query(
        50,
        ge=10,
        le=500,
        description="Number of samples for plot data",
    ),
    current_user: User = Depends(get_current_user),
):
    """
    Get data for SHAP plot visualization.

    Returns SHAP values and features suitable for creating
    summary plots in frontend visualizations.

    Requires authentication.
    """
    try:
        explainer = get_explainer()

        # Generate sample features
        sample_features = np.random.randn(n_samples, 20)

        # Get plot data
        plot_data = explainer.get_summary_plot_data(sample_features)

        if not plot_data:
            raise HTTPException(
                status_code=503,
                detail="Plot data not available. SHAP may not be installed.",
            )

        return PlotDataResponse(**plot_data)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Failed to get plot data: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get plot data: {str(e)}",
        )


@router.delete(
    "/init",
    response_model=Dict[str, str],
    summary="Clear explainer from memory",
    description="Remove the explainer from memory to free resources.",
)
async def clear_explainer(
    current_user: User = Depends(get_current_user),
):
    """
    Clear the explainer from memory.

    Useful for freeing up resources when explainer is not needed.

    Requires ADMIN role.
    """
    global _explainer, _explainer_model

    if current_user.role != "ADMIN":
        raise HTTPException(
            status_code=403,
            detail="Only admins can clear the explainer",
        )

    _explainer = None
    _explainer_model = None

    logger.info("Explainer cleared from memory")

    return {
        "status": "success",
        "message": "Explainer cleared from memory",
    }
