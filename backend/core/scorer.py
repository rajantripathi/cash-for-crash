"""
Fraud Scorer Module

Combines GNN model predictions with graph-based features to produce
calibrated fraud probability scores with risk level classification.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import logging

from backend.data.schema import NodeType, EdgeType, RiskLevel, ClaimStatus
from backend.core.graph_builder import HeterogeneousGraph
from backend.core.feature_extractor import GraphFeatureExtractor, FeatureAggregator
from backend.core.gnn_model import GNNWrapper

logger = logging.getLogger(__name__)


@dataclass
class FraudScore:
    """
    Represents a fraud score for a claim.

    Attributes:
        claim_id: Unique identifier for the claim
        fraud_probability: Calibrated fraud probability [0.0, 1.0]
        risk_level: Classified risk level (LOW, MEDIUM, HIGH)
        confidence: Confidence score for the prediction [0.0, 1.0]
        primary_factors: List of top contributing factors
        gnn_probability: Raw GNN model output
        feature_contributions: Dictionary of feature contributions
        timestamp: When the score was generated
        model_version: Version of the scoring model used
    """
    claim_id: str
    fraud_probability: float
    risk_level: RiskLevel
    confidence: float
    primary_factors: List[str] = field(default_factory=list)
    gnn_probability: float = 0.0
    feature_contributions: Dict[str, float] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    model_version: str = "0.1.0"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API responses."""
        return {
            "claim_id": self.claim_id,
            "fraud_probability": round(self.fraud_probability, 4),
            "risk_level": self.risk_level.value,
            "confidence": round(self.confidence, 4),
            "primary_factors": self.primary_factors,
            "gnn_probability": round(self.gnn_probability, 4),
            "feature_contributions": {
                k: round(v, 4) for k, v in self.feature_contributions.items()
            },
            "timestamp": self.timestamp.isoformat(),
            "model_version": self.model_version,
        }


class ProbabilityCalibrator:
    """
    Calibrates raw model probabilities to true probabilities.

    Uses Platt scaling or isotonic regression to calibrate model outputs,
    ensuring that predicted probabilities reflect true likelihoods.
    """

    def __init__(
        self,
        method: str = "platt",
        temperature: float = 1.0,
        intercept: float = 0.0
    ):
        """
        Initialize the calibrator.

        Args:
            method: Calibration method ('platt', 'isotonic', or 'none')
            temperature: Temperature parameter for Platt scaling
            intercept: Intercept parameter for Platt scaling
        """
        self.method = method
        self.temperature = temperature
        self.intercept = intercept
        self._isotonic_regressor = None

    def calibrate(self, probabilities: np.ndarray) -> np.ndarray:
        """
        Calibrate raw probabilities.

        Args:
            probabilities: Raw model probabilities [0, 1]

        Returns:
            Calibrated probabilities
        """
        if self.method == "none":
            return probabilities

        probs = np.array(probabilities)

        if self.method == "platt":
            # Platt scaling: sigmoid(A * raw_prob + B)
            # Using simplified form with temperature scaling
            logits = np.log(np.clip(probs, 1e-7, 1 - 1e-7))
            calibrated_logits = (logits / self.temperature) + self.intercept
            calibrated = 1 / (1 + np.exp(-calibrated_logits))
            return np.clip(calibrated, 0.0, 1.0)

        elif self.method == "isotonic":
            if self._isotonic_regressor is None:
                # Fallback to Platt if isotonic not fitted
                logger.warning("Isotonic regressor not fitted, falling back to Platt scaling")
                return self._platt_scale(probs)
            return self._isotonic_regressor.predict(probs)

        return probs

    def _platt_scale(self, probs: np.ndarray) -> np.ndarray:
        """Apply Platt scaling."""
        logits = np.log(np.clip(probs, 1e-7, 1 - 1e-7))
        calibrated_logits = (logits / self.temperature) + self.intercept
        calibrated = 1 / (1 + np.exp(-calibrated_logits))
        return np.clip(calibrated, 0.0, 1.0)

    def fit(
        self,
        probabilities: np.ndarray,
        true_labels: np.ndarray
    ) -> "ProbabilityCalibrator":
        """
        Fit the calibrator on labeled data.

        Args:
            probabilities: Raw model probabilities
            true_labels: True binary labels (0 or 1)

        Returns:
            Self for method chaining
        """
        if self.method == "platt":
            # Fit Platt scaling parameters
            from sklearn.linear_model import LogisticRegression

            # Reshape for sklearn
            probs_reshaped = probabilities.reshape(-1, 1)

            # Fit logistic regression with no regularization
            lr = LogisticRegression(
                penalty="none",
                solver="lbfgs",
                max_iter=1000
            )
            lr.fit(probs_reshaped, true_labels)

            # Extract parameters
            self.intercept = lr.intercept_[0]
            self.temperature = 1.0 / (lr.coef_[0, 0] + 1e-7)

        elif self.method == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            self._isotonic_regressor = IsotonicRegression(out_of_bounds="clip")
            self._isotonic_regressor.fit(probabilities, true_labels)

        return self


class FraudScorer:
    """
    Combines GNN predictions with graph features for fraud scoring.

    The scorer integrates:
    - GNN model predictions (network patterns)
    - Graph-based features (structural, centrality, community)
    - Probability calibration for accurate risk assessment
    - Risk level classification

    Args:
        gnn_wrapper: Trained GNN model wrapper
        graph: HeterogeneousGraph for feature extraction
        calibrator: Optional probability calibrator
        feature_weights: Optional weights for combining features
        risk_thresholds: Thresholds for risk level classification
    """

    # Default risk level thresholds
    DEFAULT_THRESHOLDS = {
        RiskLevel.LOW: 0.05,      # <5%: Fast-track
        RiskLevel.MEDIUM: 0.40,   # 5-40%: Review pending
        RiskLevel.HIGH: 0.70,     # 40-70%: Investigate
        # >70%: High priority
    }

    def __init__(
        self,
        gnn_wrapper: Optional[GNNWrapper] = None,
        graph: Optional[HeterogeneousGraph] = None,
        calibrator: Optional[ProbabilityCalibrator] = None,
        feature_weights: Optional[Dict[str, float]] = None,
        risk_thresholds: Optional[Dict[RiskLevel, float]] = None
    ):
        self.gnn_wrapper = gnn_wrapper
        self.graph = graph
        self.calibrator = calibrator or ProbabilityCalibrator(method="none")
        self.feature_weights = feature_weights

        # Use default thresholds if none provided
        self.risk_thresholds = risk_thresholds or self.DEFAULT_THRESHOLDS.copy()

        # Initialize feature extractor if graph provided
        self.feature_extractor: Optional[GraphFeatureExtractor] = None
        if graph is not None:
            self.feature_extractor = GraphFeatureExtractor(
                graph,
                compute_centrality=True
            )

        # Feature combination weights (default: equal weight to GNN and features)
        self._combination_weights = {
            "gnn": 0.5,
            "features": 0.5,
        }

    def score_claim(
        self,
        claim_id: str,
        graph: Optional[HeterogeneousGraph] = None
    ) -> FraudScore:
        """
        Score a single claim for fraud probability.

        Args:
            claim_id: The claim to score
            graph: Optional graph override (useful for dynamic graphs)

        Returns:
            FraudScore with probability, risk level, and contributing factors

        Raises:
            ValueError: If claim_id not found or required components missing
        """
        # Use provided graph or instance graph
        target_graph = graph or self.graph
        if target_graph is None:
            raise ValueError("No graph available for scoring")

        # Verify claim exists
        node_idx = target_graph.get_node_index(claim_id, NodeType.CLAIM)
        if node_idx is None:
            raise ValueError(f"Claim {claim_id} not found in graph")

        # Extract graph features
        if self.feature_extractor is None or graph is not None:
            self.feature_extractor = GraphFeatureExtractor(target_graph)

        features = self.feature_extractor.extract_all_features(claim_id)

        # Get GNN prediction if model available
        gnn_prob = 0.5  # Default to uncertain if no GNN
        if self.gnn_wrapper is not None:
            try:
                gnn_prob = self._get_gnn_prediction(claim_id, target_graph)
            except Exception as e:
                logger.warning(f"GNN prediction failed for {claim_id}: {e}")

        # Combine GNN and features
        combined_prob = self._combine_predictions(gnn_prob, features)

        # Calibrate probability
        calibrated_prob = self.calibrator.calibrate(
            np.array([combined_prob])
        )[0]

        # Determine risk level
        risk_level = self._determine_risk_level(calibrated_prob)

        # Extract primary contributing factors
        primary_factors = self._extract_primary_factors(features, gnn_prob)

        # Calculate confidence (based on agreement between GNN and features)
        confidence = self._calculate_confidence(gnn_prob, features, calibrated_prob)

        # Create feature contributions
        feature_contributions = self._get_feature_contributions(features)

        return FraudScore(
            claim_id=claim_id,
            fraud_probability=calibrated_prob,
            risk_level=risk_level,
            confidence=confidence,
            primary_factors=primary_factors,
            gnn_probability=gnn_prob,
            feature_contributions=feature_contributions,
        )

    def score_batch(
        self,
        claim_ids: List[str],
        graph: Optional[HeterogeneousGraph] = None
    ) -> List[FraudScore]:
        """
        Score multiple claims in batch.

        Args:
            claim_ids: List of claim IDs to score
            graph: Optional graph override

        Returns:
            List of FraudScore objects (same order as claim_ids)
        """
        target_graph = graph or self.graph
        if target_graph is None:
            raise ValueError("No graph available for scoring")

        # Use batch feature extraction for efficiency
        aggregator = FeatureAggregator(
            target_graph,
            normalize_features=False,
            compute_centrality=True
        )

        # Extract features for all claims
        all_features = aggregator.extract_batch_features(claim_ids)

        # Score each claim
        scores = []
        for claim_id in claim_ids:
            try:
                features = all_features.get(claim_id, {})

                # Get GNN prediction
                gnn_prob = 0.5
                if self.gnn_wrapper is not None:
                    try:
                        gnn_prob = self._get_gnn_prediction(claim_id, target_graph)
                    except Exception as e:
                        logger.warning(f"GNN prediction failed for {claim_id}: {e}")

                # Combine and calibrate
                combined_prob = self._combine_predictions(gnn_prob, features)
                calibrated_prob = self.calibrator.calibrate(
                    np.array([combined_prob])
                )[0]

                # Risk level and factors
                risk_level = self._determine_risk_level(calibrated_prob)
                primary_factors = self._extract_primary_factors(features, gnn_prob)
                confidence = self._calculate_confidence(gnn_prob, features, calibrated_prob)
                feature_contributions = self._get_feature_contributions(features)

                scores.append(FraudScore(
                    claim_id=claim_id,
                    fraud_probability=calibrated_prob,
                    risk_level=risk_level,
                    confidence=confidence,
                    primary_factors=primary_factors,
                    gnn_probability=gnn_prob,
                    feature_contributions=feature_contributions,
                ))
            except Exception as e:
                logger.error(f"Error scoring claim {claim_id}: {e}")
                # Add default score for failed claims
                scores.append(FraudScore(
                    claim_id=claim_id,
                    fraud_probability=0.5,
                    risk_level=RiskLevel.MEDIUM,
                    confidence=0.0,
                    primary_factors=["Scoring error"],
                ))

        return scores

    def _get_gnn_prediction(
        self,
        claim_id: str,
        graph: HeterogeneousGraph
    ) -> float:
        """Get GNN model prediction for a claim."""
        if self.gnn_wrapper is None:
            return 0.5

        # Convert graph to PyTorch Geometric format
        data = self._graph_to_pyg_data(graph, claim_id)

        # Get claim node index
        claim_idx = graph.get_node_index(claim_id, NodeType.CLAIM)
        if claim_idx is None:
            return 0.5

        # Create claim mask
        claim_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        claim_mask[claim_idx] = True

        # Get prediction
        predictions = self.gnn_wrapper.predict(data, claim_mask)

        return float(predictions[0]) if len(predictions) > 0 else 0.5

    def _graph_to_pyg_data(
        self,
        graph: HeterogeneousGraph,
        claim_id: str
    ):
        """Convert HeterogeneousGraph to PyTorch Geometric Data."""
        import torch
        from torch_geometric.data import Data

        # Get subgraph around claim (2-hop)
        subgraph = graph.get_subgraph(claim_id, NodeType.CLAIM, hops=2)

        # Map node indices to contiguous range
        node_mapping = {
            old_idx: new_idx
            for new_idx, old_idx in enumerate(subgraph.nodes())
        }

        # Build edge index
        edges = []
        for src, dst in subgraph.edges():
            edges.append([node_mapping[src], node_mapping[dst]])

        if not edges:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

        # Build node features (simple one-hot by type for now)
        # In production, this should use actual node features
        num_nodes = len(node_mapping)
        feature_dim = 10  # Base feature dimension
        x = torch.zeros(num_nodes, feature_dim)

        for old_idx, new_idx in node_mapping.items():
            node_data = graph.graph.nodes[old_idx]
            node_type = node_data.get("node_type", "unknown")

            # Simple encoding based on node type
            type_idx = hash(node_type) % feature_dim
            x[new_idx, type_idx] = 1.0

        return Data(x=x, edge_index=edge_index)

    def _combine_predictions(
        self,
        gnn_prob: float,
        features: Dict[str, float]
    ) -> float:
        """
        Combine GNN prediction with graph features.

        Uses a weighted combination where the contribution of each
        feature can be controlled via feature_weights.
        """
        # If no feature weights, use simple averaging
        if self.feature_weights is None:
            return (
                self._combination_weights["gnn"] * gnn_prob +
                self._combination_weights["features"] * self._feature_score(features)
            )

        # Weighted feature combination
        weighted_score = 0.0
        total_weight = 0.0

        for feature_name, weight in self.feature_weights.items():
            if feature_name in features:
                normalized_value = self._normalize_feature(
                    feature_name,
                    features[feature_name]
                )
                weighted_score += weight * normalized_value
                total_weight += abs(weight)

        # Normalize by total weight
        if total_weight > 0:
            feature_score = weighted_score / total_weight
        else:
            feature_score = self._feature_score(features)

        # Combine with GNN
        combined = (
            self._combination_weights["gnn"] * gnn_prob +
            self._combination_weights["features"] * feature_score
        )

        return np.clip(combined, 0.0, 1.0)

    def _feature_score(self, features: Dict[str, float]) -> float:
        """
        Compute a fraud score from graph features alone.

        Combines various graph features into a single fraud indicator.
        """
        score = 0.5  # Base score (uncertain)

        # High fraud indicators (increase score)
        if features.get("cycles_involving_node", 0) > 0:
            score += 0.1 * min(features["cycles_involving_node"], 5)

        if features.get("connected_to_high_fraud_shop", 0) > 0:
            score += 0.15

        if features.get("component_size", 1) > 10:
            score += 0.1 * min(features["component_size"] / 20, 0.3)

        if features.get("clique_size", 1) > 3:
            score += 0.1 * min(features["clique_size"] / 10, 0.2)

        if features.get("betweenness_centrality", 0) > 0.1:
            score += 0.1

        if features.get("shared_driver_count", 0) > 2:
            score += 0.05 * min(features["shared_driver_count"], 10)

        if features.get("shared_vehicle_count", 0) > 2:
            score += 0.05 * min(features["shared_vehicle_count"], 10)

        # Low fraud indicators (decrease score)
        if features.get("degree", 0) == 0:
            score -= 0.2  # Isolated claim

        if features.get("component_size", 1) == 1:
            score -= 0.1  # No connections

        return np.clip(score, 0.0, 1.0)

    def _normalize_feature(self, feature_name: str, value: float) -> float:
        """Normalize a feature value to [0, 1] range."""
        # Feature-specific normalization
        if feature_name in ["amount", "amount_normalized"]:
            return min(value / 50000.0, 1.0)  # Normalize to $50K max
        elif feature_name.endswith("_count"):
            return min(value / 20.0, 1.0)  # Normalize to 20 max
        elif feature_name.endswith("_centrality") or feature_name == "pagerank":
            return np.clip(value, 0.0, 1.0)
        elif feature_name in ["component_size", "clique_size"]:
            return min(value / 50.0, 1.0)
        else:
            return np.clip(value, 0.0, 1.0)

    def _determine_risk_level(self, probability: float) -> RiskLevel:
        """
        Determine risk level from probability.

        Uses the configured thresholds:
        - < LOW_THRESHOLD: LOW (fast-track)
        - LOW to MEDIUM: MEDIUM (review pending)
        - MEDIUM to HIGH: HIGH (investigate)
        - > HIGH: HIGH (high priority)
        """
        low_threshold = self.risk_thresholds.get(RiskLevel.LOW, 0.05)
        medium_threshold = self.risk_thresholds.get(RiskLevel.MEDIUM, 0.40)
        high_threshold = self.risk_thresholds.get(RiskLevel.HIGH, 0.70)

        if probability < low_threshold:
            return RiskLevel.LOW
        elif probability < medium_threshold:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.HIGH

    def _extract_primary_factors(
        self,
        features: Dict[str, float],
        gnn_prob: float
    ) -> List[str]:
        """
        Identify the top contributing factors to the fraud score.

        Returns a human-readable list of the most important factors.
        """
        factors = []

        # GNN-based factor
        if gnn_prob > 0.7:
            factors.append("Strong network fraud indicators")
        elif gnn_prob < 0.3:
            factors.append("Clean network profile")
        else:
            factors.append("Moderate network risk")

        # Cycle-based factor
        cycles = features.get("cycles_involving_node", 0)
        if cycles > 2:
            factors.append(f"Part of {cycles} suspicious cycles")
        elif cycles > 0:
            factors.append("Circular money flow detected")

        # Component size factor
        component_size = features.get("component_size", 1)
        if component_size > 20:
            factors.append(f"Large connected network ({component_size} entities)")
        elif component_size > 5:
            factors.append(f"Medium network ({component_size} entities)")

        # Clique factor
        clique_size = features.get("clique_size", 1)
        if clique_size > 5:
            factors.append(f"Tightly connected group ({clique_size} members)")

        # High-fraud shop factor
        if features.get("connected_to_high_fraud_shop", 0) > 0:
            factors.append("Connected to high-risk repair shop")

        # Shared entities factor
        shared_drivers = features.get("shared_driver_count", 0)
        shared_vehicles = features.get("shared_vehicle_count", 0)
        shared_locations = features.get("shared_location_count", 0)

        total_shared = shared_drivers + shared_vehicles + shared_locations
        if total_shared > 5:
            factors.append(f"Shares {total_shared} entities with other claims")

        # Amount factor
        amount = features.get("amount", 0)
        if amount > 30000:
            factors.append(f"High claim amount (${amount:,.0f})")

        # Centrality factor
        betweenness = features.get("betweenness_centrality", 0)
        if betweenness > 0.2:
            factors.append("Key connector in network")

        # Limit to top 5 factors
        return factors[:5]

    def _calculate_confidence(
        self,
        gnn_prob: float,
        features: Dict[str, float],
        final_prob: float
    ) -> float:
        """
        Calculate confidence in the prediction.

        Confidence is higher when:
        - GNN and features agree
        - Prediction is extreme (very low or very high)
        - Claim has sufficient data
        """
        # Feature-based score
        feature_score = self._feature_score(features)

        # Agreement between GNN and features
        agreement = 1.0 - abs(gnn_prob - feature_score)

        # Confidence based on prediction extremity
        extremity = 2.0 * abs(final_prob - 0.5)

        # Data sufficiency (more connections = more confidence)
        degree = features.get("degree", 0)
        data_confidence = min(degree / 10.0, 1.0)

        # Combine factors
        confidence = (
            0.4 * agreement +
            0.3 * extremity +
            0.3 * data_confidence
        )

        return np.clip(confidence, 0.0, 1.0)

    def _get_feature_contributions(
        self,
        features: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Get contribution scores for each feature.

        Returns a dictionary mapping feature names to their
        contribution to the final fraud score.
        """
        contributions = {}

        # Key features and their typical importance
        key_features = {
            "cycles_involving_node": 0.15,
            "component_size": 0.10,
            "clique_size": 0.10,
            "betweenness_centrality": 0.10,
            "connected_to_high_fraud_shop": 0.15,
            "shared_driver_count": 0.08,
            "shared_vehicle_count": 0.08,
            "shared_location_count": 0.08,
            "degree": 0.05,
            "pagerank": 0.05,
            "clustering_coefficient": 0.06,
        }

        for feature_name, importance in key_features.items():
            if feature_name in features:
                value = features[feature_name]
                # Normalize and weight by importance
                normalized = self._normalize_feature(feature_name, value)
                contributions[feature_name] = normalized * importance

        return contributions


def create_default_scorer(
    graph: HeterogeneousGraph,
    gnn_model_path: Optional[str] = None,
    device: str = "cpu"
) -> FraudScorer:
    """
    Create a default FraudScorer with standard configuration.

    Args:
        graph: The heterogeneous graph
        gnn_model_path: Optional path to pretrained GNN model
        device: Device for model inference ('cpu' or 'cuda')

    Returns:
        Configured FraudScorer instance
    """
    # Load GNN model if path provided
    gnn_wrapper = None
    if gnn_model_path is not None:
        try:
            from backend.core.gnn_model import GraphSAGEFraudModel

            # Create model (feature dimension will be set dynamically)
            model = GraphSAGEFraudModel(
                feature_dim=10,  # Will be adjusted based on actual features
                hidden_dim=128,
                num_layers=3
            )
            gnn_wrapper = GNNWrapper(model, device=device)
            gnn_wrapper.load(gnn_model_path)
            logger.info(f"Loaded GNN model from {gnn_model_path}")
        except Exception as e:
            logger.warning(f"Failed to load GNN model: {e}")

    # Create calibrator
    calibrator = ProbabilityCalibrator(
        method="platt",
        temperature=1.5,  # Conservative calibration
        intercept=-0.1    # Slight bias toward legitimate
    )

    # Create scorer
    scorer = FraudScorer(
        gnn_wrapper=gnn_wrapper,
        graph=graph,
        calibrator=calibrator
    )

    return scorer
