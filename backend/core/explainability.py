"""
Explainability Module

Provides SHAP-based explanations for fraud detection predictions.
Enhances model interpretability by showing feature contributions.

Key Features:
- SHAP value computation for individual predictions
- Feature importance ranking
- Visualization-ready explanation data
- Support for both local and global explanations
- Integration with existing FraudScorer
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

import torch
import torch.nn as nn

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# Configure logging
logger = logging.getLogger(__name__)


@dataclass
class FeatureContribution:
    """Individual feature contribution to prediction."""

    feature_name: str
    feature_value: float
    shap_value: float
    contribution_percent: float  # Percentage of total contribution

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "feature_name": self.feature_name,
            "feature_value": self.feature_value,
            "shap_value": self.shap_value,
            "contribution_percent": self.contribution_percent,
        }


@dataclass
class LocalExplanation:
    """Explanation for a single prediction."""

    claim_id: str
    predicted_probability: float
    base_value: float  # Model's average prediction
    feature_contributions: List[FeatureContribution] = field(default_factory=list)

    # Top contributing factors (human-readable)
    top_factors: List[str] = field(default_factory=list)

    # Total contribution from different feature groups
    centrality_contribution: float = 0.0
    network_contribution: float = 0.0
    claim_contribution: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "claim_id": self.claim_id,
            "predicted_probability": self.predicted_probability,
            "base_value": self.base_value,
            "feature_contributions": [
                fc.to_dict() for fc in self.feature_contributions
            ],
            "top_factors": self.top_factors,
            "centrality_contribution": self.centrality_contribution,
            "network_contribution": self.network_contribution,
            "claim_contribution": self.claim_contribution,
        }


@dataclass
class GlobalFeatureImportance:
    """Global feature importance across all predictions."""

    feature_name: str
    mean_abs_shap: float  # Mean absolute SHAP value
    importance_rank: int

    # Distribution statistics
    min_shap: float
    max_shap: float
    std_shap: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "feature_name": self.feature_name,
            "mean_abs_shap": self.mean_abs_shap,
            "importance_rank": self.importance_rank,
            "min_shap": self.min_shap,
            "max_shap": self.max_shap,
            "std_shap": self.std_shap,
        }


class Explainer:
    """
    SHAP-based explainer for fraud detection predictions.

    Provides local explanations (per-prediction) and global
    feature importance across the dataset.
    """

    # Feature names for explanation
    FEATURE_NAMES = [
        # Centrality features
        "degree_centrality",
        "betweenness_centrality",
        "pagerank",
        "eigenvector_centrality",
        # Community features
        "component_size",
        "clique_size",
        "louvain_community",
        "clustering_coefficient",
        # Neighborhood features
        "neighbor_count_claim",
        "neighbor_count_driver",
        "neighbor_count_vehicle",
        "second_order_neighbors",
        # Path features
        "avg_shortest_path_length",
        "cycles_involving_node",
        "is_articulation_point",
        # Claim features
        "claim_amount",
        "high_fraud_shop_connections",
        "shared_entities",
    ]

    def __init__(
        self,
        model: nn.Module,
        feature_names: Optional[List[str]] = None,
        use_kernel_shap: bool = True,
        background_samples: int = 100,
    ):
        """
        Initialize explainer.

        Args:
            model: Trained PyTorch model to explain
            feature_names: Names of features for explanation
            use_kernel_shap: If True, use KernelExplainer (slower but model-agnostic)
                           If False, use DeepExplainer (faster but requires specific architecture)
            background_samples: Number of background samples for SHAP
        """
        if not SHAP_AVAILABLE:
            logger.warning(
                "SHAP not installed. Install with: pip install shap"
            )
            self.shap_available = False
        else:
            self.shap_available = True

        self.model = model
        self.feature_names = feature_names or self.FEATURE_NAMES
        self.use_kernel_shap = use_kernel_shap
        self.background_samples = background_samples

        self.explainer = None
        self.background_data = None

    def _model_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Wrapper for model prediction compatible with SHAP.

        Args:
            X: Input features (n_samples, n_features)

        Returns:
            Predictions (n_samples,)
        """
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X)
            predictions = self.model(X_tensor)
            return predictions.cpu().numpy()

    def fit(
        self,
        background_features: np.ndarray,
    ) -> None:
        """
        Initialize SHAP explainer with background data.

        Args:
            background_features: Background dataset for SHAP (n_samples, n_features)
        """
        if not self.shap_available:
            logger.warning("SHAP not available, skipping explainer initialization")
            return

        try:
            # Sample background data
            n_background = min(self.background_samples, len(background_features))
            indices = np.random.choice(
                len(background_features),
                n_background,
                replace=False,
            )
            self.background_data = background_features[indices]

            # Initialize appropriate explainer
            if self.use_kernel_shap:
                self.explainer = shap.KernelExplainer(
                    self._model_predict,
                    self.background_data,
                )
            else:
                # For deep learning models
                self.explainer = shap.DeepExplainer(
                    self.model,
                    torch.FloatTensor(self.background_data),
                )

            logger.info(f"SHAP explainer initialized with {n_background} background samples")

        except Exception as e:
            logger.error(f"Failed to initialize SHAP explainer: {e}")
            self.shap_available = False

    def explain_local(
        self,
        features: np.ndarray,
        claim_id: str,
        predicted_prob: float,
    ) -> LocalExplanation:
        """
        Generate local explanation for a single prediction.

        Args:
            features: Feature vector for the claim (n_features,)
            claim_id: ID of the claim being explained
            predicted_prob: Model's predicted fraud probability

        Returns:
            LocalExplanation with feature contributions
        """
        if not self.shap_available or self.explainer is None:
            # Return placeholder explanation
            return LocalExplanation(
                claim_id=claim_id,
                predicted_probability=predicted_prob,
                base_value=0.5,
                feature_contributions=[],
            )

        try:
            # Compute SHAP values
            shap_values = self.explainer.shap_values(features.reshape(1, -1))

            if isinstance(shap_values, list):
                shap_values = shap_values[0]  # Take first class for binary

            shap_values = shap_values[0]  # Remove batch dimension
            base_value = self.explainer.expected_value
            if isinstance(base_value, list):
                base_value = base_value[0]

            # Create feature contributions
            contributions = []
            for i, (name, value, shap_val) in enumerate(
                zip(self.feature_names, features, shap_values)
            ):
                contrib = FeatureContribution(
                    feature_name=name,
                    feature_value=float(value),
                    shap_value=float(shap_val),
                    contribution_percent=0.0,  # Will compute
                )
                contributions.append(contrib)

            # Calculate contribution percentages
            total_abs = sum(abs(c.shap_value) for c in contributions)
            if total_abs > 0:
                for c in contributions:
                    c.contribution_percent = (abs(c.shap_value) / total_abs) * 100

            # Sort by absolute SHAP value
            contributions.sort(key=lambda x: abs(x.shap_value), reverse=True)

            # Generate top factors (human-readable)
            top_factors = self._generate_top_factors(contributions[:5])

            # Group contributions by feature type
            centrality_contrib = sum(
                c.shap_value for c in contributions
                if "centrality" in c.feature_name or "pagerank" in c.feature_name
            )
            network_contrib = sum(
                c.shap_value for c in contributions
                if any(x in c.feature_name for x in ["component", "clique", "community", "clustering"])
            )
            claim_contrib = sum(
                c.shap_value for c in contributions
                if "claim" in c.feature_name or "amount" in c.feature_name
            )

            return LocalExplanation(
                claim_id=claim_id,
                predicted_probability=float(predicted_prob),
                base_value=float(base_value),
                feature_contributions=contributions,
                top_factors=top_factors,
                centrality_contribution=float(centrality_contrib),
                network_contribution=float(network_contrib),
                claim_contribution=float(claim_contrib),
            )

        except Exception as e:
            logger.error(f"Failed to generate local explanation: {e}")
            return LocalExplanation(
                claim_id=claim_id,
                predicted_probability=predicted_prob,
                base_value=0.5,
                feature_contributions=[],
            )

    def explain_global(
        self,
        features: np.ndarray,
        predictions: Optional[np.ndarray] = None,
    ) -> List[GlobalFeatureImportance]:
        """
        Generate global feature importance across multiple predictions.

        Args:
            features: Feature matrix (n_samples, n_features)
            predictions: Optional predictions for correlation analysis

        Returns:
            List of GlobalFeatureImportance sorted by importance
        """
        if not self.shap_available or self.explainer is None:
            return []

        try:
            # Compute SHAP values for all samples
            shap_values = self.explainer.shap_values(features)

            if isinstance(shap_values, list):
                shap_values = shap_values[0]

            # Calculate statistics per feature
            importance_list = []
            for i, name in enumerate(self.feature_names):
                feature_shap = shap_values[:, i]

                importance = GlobalFeatureImportance(
                    feature_name=name,
                    mean_abs_shap=float(np.mean(np.abs(feature_shap))),
                    importance_rank=0,  # Will assign after sorting
                    min_shap=float(np.min(feature_shap)),
                    max_shap=float(np.max(feature_shap)),
                    std_shap=float(np.std(feature_shap)),
                )
                importance_list.append(importance)

            # Sort by mean absolute SHAP value
            importance_list.sort(key=lambda x: x.mean_abs_shap, reverse=True)

            # Assign ranks
            for rank, imp in enumerate(importance_list, 1):
                imp.importance_rank = rank

            return importance_list

        except Exception as e:
            logger.error(f"Failed to generate global explanation: {e}")
            return []

    def _generate_top_factors(
        self,
        top_contributions: List[FeatureContribution],
    ) -> List[str]:
        """
        Generate human-readable explanations from top contributions.

        Args:
            top_contributions: Top contributing features

        Returns:
            List of human-readable factor descriptions
        """
        factors = []

        for contrib in top_contributions:
            name = contrib.feature_name.replace("_", " ").title()
            direction = "increases" if contrib.shap_value > 0 else "decreases"
            magnitude = abs(contrib.shap_value)

            if magnitude > 0.1:
                factors.append(f"High {name.lower()} {direction} fraud risk")
            elif magnitude > 0.05:
                factors.append(f"{name} {direction} fraud likelihood")

        return factors

    def get_summary_plot_data(
        self,
        features: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Get data for SHAP summary plot visualization.

        Args:
            features: Feature matrix (n_samples, n_features)

        Returns:
            Dictionary with plot-ready data
        """
        if not self.shap_available or self.explainer is None:
            return {}

        try:
            shap_values = self.explainer.shap_values(features)

            if isinstance(shap_values, list):
                shap_values = shap_values[0]

            return {
                "shap_values": shap_values.tolist(),
                "features": features.tolist(),
                "feature_names": self.feature_names,
            }

        except Exception as e:
            logger.error(f"Failed to generate plot data: {e}")
            return {}


class MockExplainer(Explainer):
    """
    Mock explainer for when SHAP is not installed.

    Provides basic rule-based explanations without SHAP values.
    """

    def explain_local(
        self,
        features: np.ndarray,
        claim_id: str,
        predicted_prob: float,
    ) -> LocalExplanation:
        """Generate mock local explanation."""
        # Create simple feature contributions based on feature values
        contributions = []
        for i, (name, value) in enumerate(zip(self.feature_names, features)):
            # Simple rule: higher values = positive contribution
            shap_val = (value - 0.5) * 0.1
            contrib = FeatureContribution(
                feature_name=name,
                feature_value=float(value),
                shap_value=float(shap_val),
                contribution_percent=0.0,
            )
            contributions.append(contrib)

        # Calculate percentages
        total_abs = sum(abs(c.shap_value) for c in contributions)
        if total_abs > 0:
            for c in contributions:
                c.contribution_percent = (abs(c.shap_value) / total_abs) * 100

        contributions.sort(key=lambda x: abs(x.shap_value), reverse=True)

        return LocalExplanation(
            claim_id=claim_id,
            predicted_probability=float(predicted_prob),
            base_value=0.5,
            feature_contributions=contributions,  # Return all features
            top_factors=self._generate_top_factors(contributions[:5]),
        )

    def explain_global(
        self,
        features: np.ndarray,
        predictions: Optional[np.ndarray] = None,
    ) -> List[GlobalFeatureImportance]:
        """Generate mock global feature importance."""
        importance_list = []
        for i, name in enumerate(self.feature_names):
            # Mock importance based on feature index (earlier features = more important)
            importance = GlobalFeatureImportance(
                feature_name=name,
                mean_abs_shap=float(0.1 * (len(self.feature_names) - i)),
                importance_rank=0,  # Will assign after sorting
                min_shap=-0.1,
                max_shap=0.1,
                std_shap=0.05,
            )
            importance_list.append(importance)

        # Sort by mean absolute SHAP value
        importance_list.sort(key=lambda x: x.mean_abs_shap, reverse=True)

        # Assign ranks
        for rank, imp in enumerate(importance_list, 1):
            imp.importance_rank = rank

        return importance_list


def create_explainer(
    model: nn.Module,
    use_shap: bool = True,
    **kwargs,
) -> Explainer:
    """
    Factory function to create explainer.

    Args:
        model: Trained model to explain
        use_shap: If True, use SHAP; otherwise use mock explainer
        **kwargs: Additional arguments for Explainer

    Returns:
        Configured Explainer instance
    """
    if use_shap and SHAP_AVAILABLE:
        return Explainer(model, **kwargs)
    else:
        logger.info("Using mock explainer (SHAP not available)")
        return MockExplainer(model, **kwargs)
