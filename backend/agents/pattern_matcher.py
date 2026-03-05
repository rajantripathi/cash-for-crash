"""
Pattern Matcher Agent

Compares claims against known fraud patterns from historical cases.
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
import time

logger = logging.getLogger(__name__)


# Known fraud patterns
FRAUD_PATTERNS = {
    "staged_accident": {
        "name": "Staged Accident",
        "description": "Deliberately caused accident for fraudulent claim",
        "indicators": [
            "multiple_claims_same_location",
            "witness_inconsistencies",
            "low_damage_high_claim",
            "same_parties_multiple_claims",
        ],
        "weight": 1.0,
    },
    "false_injury": {
        "name": "False/Exaggerated Injury",
        "description": "Fake or exaggerated injury claims",
        "indicators": [
            "delayed_medical_reporting",
            "vague_injury_description",
            "high_medical_expenses",
            "no_police_report",
        ],
        "weight": 0.8,
    },
    "repair_shop_fraud": {
        "name": "Repair Shop Fraud",
        "description": "Inflated repair costs or unnecessary repairs",
        "indicators": [
            "high_fraud_rate_shop",
            "multiple_claims_same_shop",
            "unusual_repair_pattern",
            "excessive_parts_cost",
        ],
        "weight": 0.9,
    },
    "witness_fraud": {
        "name": "Witness Fraud",
        "description": "Paid or fake witnesses supporting false claims",
        "indicators": [
            "witness_same_as_driver",
            "witness_multiple_claims",
            "witness_contact_mismatch",
            "inconsistent_testimony",
        ],
        "weight": 0.7,
    },
    "premium_fraud": {
        "name": "Premium Fraud",
        "description": "Lying on insurance application to lower premiums",
        "indicators": [
            "inaccurate_driver_info",
            "undisclosed_incidents",
            "address_mismatch",
            "vehicle_mismatch",
        ],
        "weight": 0.6,
    },
}


@dataclass
class PatternMatch:
    """
    Result of pattern matching.

    Attributes:
        pattern_id: ID of the matched pattern
        pattern_name: Human-readable name
        similarity_score: How well the claim matches [0, 1]
        matched_indicators: Which indicators were found
        confidence: Confidence in the match
        recommendation: Suggested action
    """
    pattern_id: str
    pattern_name: str
    similarity_score: float
    matched_indicators: List[str]
    confidence: float
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "pattern_id": self.pattern_id,
            "pattern_name": self.pattern_name,
            "similarity_score": round(self.similarity_score, 4),
            "matched_indicators": self.matched_indicators,
            "confidence": round(self.confidence, 4),
            "recommendation": self.recommendation,
        }


class PatternMatcherAgent:
    """
    Compares claims against known fraud patterns.

    Maintains a library of historical fraud patterns and
    identifies which patterns match new claims.

    Args:
        similarity_threshold: Minimum similarity for pattern match
        max_matches: Maximum number of patterns to return
    """

    def __init__(
        self,
        similarity_threshold: float = 0.5,
        max_matches: int = 5,
    ):
        self.similarity_threshold = similarity_threshold
        self.max_matches = max_matches
        self.patterns = FRAUD_PATTERNS.copy()

    async def match(
        self,
        claim_id: str,
        graph,
        features: Optional[Dict[str, float]] = None,
        fraud_probability: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Match claim against known fraud patterns.

        Args:
            claim_id: The claim to analyze
            graph: The heterogeneous graph
            features: Extracted graph features
            fraud_probability: Predicted fraud probability

        Returns:
            Pattern matching results
        """
        try:
            start_time = time.time()

            # Extract pattern indicators from claim
            indicators = self._extract_indicators(claim_id, graph, features)

            # Compare against each pattern
            matches = []
            for pattern_id, pattern_def in self.patterns.items():
                match = self._match_pattern(pattern_id, pattern_def, indicators)
                if match.similarity_score >= self.similarity_threshold:
                    matches.append(match)

            # Sort by similarity score
            matches.sort(key=lambda m: m.similarity_score, reverse=True)

            # Limit results
            matches = matches[:self.max_matches]

            duration_ms = (time.time() - start_time) * 1000

            return {
                "matches": [m.to_dict() for m in matches],
                "indicators_found": indicators,
                "match_count": len(matches),
                "best_match": matches[0].to_dict() if matches else None,
                "duration_ms": duration_ms,
                "timestamp": datetime.utcnow().isoformat(),
            }

        except Exception as e:
            logger.error(f"Error in pattern matching for {claim_id}: {e}")
            return {
                "error": str(e),
                "matches": [],
            }

    def _extract_indicators(
        self,
        claim_id: str,
        graph,
        features: Optional[Dict[str, float]],
    ) -> Dict[str, bool]:
        """Extract fraud pattern indicators from claim data."""
        indicators = {}

        if features:
            # Extract from graph features
            indicators["multiple_claims_same_location"] = features.get("shared_location_count", 0) >= 2
            indicators["same_parties_multiple_claims"] = (
                features.get("shared_driver_count", 0) >= 2 or
                features.get("shared_vehicle_count", 0) >= 2
            )
            indicators["high_fraud_rate_shop"] = features.get("connected_to_high_fraud_shop", 0) > 0
            indicators["multiple_claims_same_shop"] = features.get("shared_driver_count", 0) >= 3
            indicators["large_component"] = features.get("component_size", 0) > 10
            indicators["is_in_clique"] = features.get("clique_size", 0) > 3
            indicators["has_cycles"] = features.get("cycles_involving_node", 0) > 0
            indicators["bridge_node"] = features.get("betweenness_centrality", 0) > 0.15
            indicators["high_centrality"] = features.get("degree_centrality", 0) > 0.2

            # Amount-based indicators
            amount = features.get("amount", 0)
            indicators["low_damage_high_claim"] = amount > 15000
            indicators["high_claim_amount"] = amount > 30000

        return indicators

    def _match_pattern(
        self,
        pattern_id: str,
        pattern_def: Dict[str, Any],
        indicators: Dict[str, bool],
    ) -> PatternMatch:
        """Match a single pattern against indicators."""
        pattern_indicators = pattern_def.get("indicators", [])
        matched = []
        total_weight = 0

        for indicator in pattern_indicators:
            if indicator in indicators and indicators[indicator]:
                matched.append(indicator)
                total_weight += 1

        # Calculate similarity score
        if pattern_indicators:
            similarity = total_weight / len(pattern_indicators)
        else:
            similarity = 0

        # Apply pattern weight
        pattern_weight = pattern_def.get("weight", 1.0)
        weighted_score = similarity * pattern_weight

        # Determine confidence based on match strength
        if similarity >= 0.8:
            confidence = 0.9
        elif similarity >= 0.6:
            confidence = 0.7
        elif similarity >= 0.4:
            confidence = 0.5
        else:
            confidence = 0.3

        # Generate recommendation
        if weighted_score >= 0.7:
            recommendation = "Strong match - Prioritize investigation"
        elif weighted_score >= 0.5:
            recommendation = "Moderate match - Include in review"
        else:
            recommendation = "Weak match - Monitor"

        return PatternMatch(
            pattern_id=pattern_id,
            pattern_name=pattern_def.get("name", pattern_id),
            similarity_score=min(weighted_score, 1.0),
            matched_indicators=matched,
            confidence=confidence,
            recommendation=recommendation,
        )

    def add_pattern(
        self,
        pattern_id: str,
        name: str,
        description: str,
        indicators: List[str],
        weight: float = 1.0,
    ):
        """Add a new fraud pattern to the library."""
        self.patterns[pattern_id] = {
            "name": name,
            "description": description,
            "indicators": indicators,
            "weight": weight,
        }
        logger.info(f"Added new fraud pattern: {pattern_id}")

    def remove_pattern(self, pattern_id: str):
        """Remove a fraud pattern from the library."""
        if pattern_id in self.patterns:
            del self.patterns[pattern_id]
            logger.info(f"Removed fraud pattern: {pattern_id}")

    def get_patterns(self) -> Dict[str, Dict[str, Any]]:
        """Get all registered fraud patterns."""
        return self.patterns.copy()


def create_pattern_matcher(**kwargs) -> PatternMatcherAgent:
    """Factory function to create a PatternMatcherAgent."""
    return PatternMatcherAgent(**kwargs)
