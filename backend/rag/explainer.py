"""
RAG Explainer Module

Generates human-readable explanations for fraud predictions using
LLMs and retrieved similar historical cases.
"""

import logging
import os
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from backend.rag.retriever import RetrievedCase, RetrievalConfig

logger = logging.getLogger(__name__)


class LLMProvider(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    LOCAL = "local"  # Ollama or similar
    MOCK = "mock"  # For testing


@dataclass
class ExplanationResult:
    """
    Result of explanation generation.

    Attributes:
        explanation: Human-readable explanation text
        confidence: Confidence in the explanation [0, 1]
        similar_cases: List of similar cases referenced
        factors: Key factors mentioned in explanation
        timestamp: When explanation was generated
        model_used: Which LLM was used
    """
    explanation: str
    confidence: float
    similar_cases: List[str] = field(default_factory=list)
    factors: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    model_used: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "explanation": self.explanation,
            "confidence": round(self.confidence, 4),
            "similar_cases": self.similar_cases,
            "factors": self.factors,
            "timestamp": self.timestamp.isoformat(),
            "model_used": self.model_used,
        }


class RAGExplainer:
    """
    Generates explanations using LLM and retrieved context.

    Combines:
    - Retrieved similar historical cases
    - Graph-based features
    - LLM generation for human-readable explanations

    Args:
        llm_provider: Provider to use (openai, local, or mock)
        api_key: OpenAI API key (for openai provider)
        local_base_url: URL for local LLM (Ollama)
        model: Model name to use
    """

    def __init__(
        self,
        llm_provider: LLMProvider = LLMProvider.OPENAI,
        api_key: Optional[str] = None,
        local_base_url: str = "http://localhost:11434",
        model: Optional[str] = None,
    ):
        self.llm_provider = llm_provider
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.local_base_url = local_base_url

        # Set default model based on provider
        if model is None:
            if llm_provider == LLMProvider.OPENAI:
                self.model = "gpt-4-turbo-preview"
            elif llm_provider == LLMProvider.LOCAL:
                self.model = "llama3"
            else:
                self.model = "mock"
        else:
            self.model = model

        # Initialize LLM client
        self._client = None
        self._init_client()

    def _init_client(self):
        """Initialize the LLM client."""
        if self.llm_provider == LLMProvider.OPENAI:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
                logger.info(f"Initialized OpenAI client with model: {self.model}")
            except ImportError:
                logger.warning("OpenAI package not installed")
                self.llm_provider = LLMProvider.MOCK
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI client: {e}")
                self.llm_provider = LLMProvider.MOCK

        elif self.llm_provider == LLMProvider.LOCAL:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    base_url=self.local_base_url,
                    api_key="ollama",  # Required but not used
                )
                logger.info(f"Initialized local LLM client: {self.local_base_url}")
            except ImportError:
                logger.warning("OpenAI package not installed for local LLM")
                self.llm_provider = LLMProvider.MOCK
            except Exception as e:
                logger.error(f"Failed to initialize local LLM client: {e}")
                self.llm_provider = LLMProvider.MOCK

        if self.llm_provider == LLMProvider.MOCK:
            logger.info("Using mock LLM for testing")

    def generate_explanation(
        self,
        claim_id: str,
        fraud_probability: float,
        similar_cases: List[RetrievedCase],
        features: Optional[Dict[str, float]] = None,
    ) -> ExplanationResult:
        """
        Generate a human-readable explanation for the fraud prediction.

        Args:
            claim_id: The claim being explained
            fraud_probability: Predicted fraud probability
            similar_cases: Retrieved similar historical cases
            features: Optional feature dictionary for context

        Returns:
            ExplanationResult with generated text and metadata
        """
        try:
            # Build prompt
            prompt = self._build_explanation_prompt(
                claim_id,
                fraud_probability,
                similar_cases,
                features,
            )

            # Generate explanation
            if self.llm_provider == LLMProvider.MOCK:
                explanation = self._mock_explanation(
                    claim_id,
                    fraud_probability,
                    similar_cases,
                    features,
                )
            else:
                explanation = self._call_llm(prompt)

            # Extract factors and similar case IDs
            factors = self._extract_factors(explanation)
            case_ids = [c.case.case_id for c in similar_cases[:3]]

            # Calculate confidence based on agreement and case count
            confidence = self._calculate_confidence(
                fraud_probability,
                similar_cases,
                explanation,
            )

            return ExplanationResult(
                explanation=explanation,
                confidence=confidence,
                similar_cases=case_ids,
                factors=factors,
                model_used=self.model,
            )

        except Exception as e:
            logger.error(f"Error generating explanation: {e}")
            # Return fallback explanation
            return self._fallback_explanation(
                claim_id,
                fraud_probability,
                similar_cases,
            )

    def generate_investigation_brief(
        self,
        claim_id: str,
        fraud_probability: float,
        similar_cases: List[RetrievedCase],
        features: Dict[str, float],
        network_summary: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Generate a detailed investigation brief for SIU reviewers.

        Args:
            claim_id: The claim being investigated
            fraud_probability: Predicted fraud probability
            similar_cases: Retrieved similar historical cases
            features: Feature dictionary
            network_summary: Network analysis summary

        Returns:
            Detailed investigation brief text
        """
        try:
            prompt = self._build_investigation_prompt(
                claim_id,
                fraud_probability,
                similar_cases,
                features,
                network_summary,
            )

            if self.llm_provider == LLMProvider.MOCK:
                return self._mock_investigation_brief(
                    claim_id,
                    fraud_probability,
                    similar_cases,
                    features,
                )

            return self._call_llm(prompt)

        except Exception as e:
            logger.error(f"Error generating investigation brief: {e}")
            return self._fallback_investigation_brief(claim_id, fraud_probability)

    def _build_explanation_prompt(
        self,
        claim_id: str,
        fraud_probability: float,
        similar_cases: List[RetrievedCase],
        features: Optional[Dict[str, float]],
    ) -> str:
        """Build the prompt for explanation generation."""
        risk_level = self._probability_to_risk(fraud_probability)

        # Context about similar cases
        case_context = ""
        if similar_cases:
            case_context = "\n\nSimilar Historical Cases:\n"
            for i, case in enumerate(similar_cases[:3], 1):
                case_context += f"\n{i}. {case.case.case_id} ({case.case.pattern_type})\n"
                case_context += f"   {case.case.description}\n"
                case_context += f"   Outcome: {case.case.outcome}\n"
                if case.case.indicators:
                    case_context += f"   Indicators: {', '.join(case.case.indicators[:3])}\n"

        # Feature context
        feature_context = ""
        if features:
            key_features = self._get_key_features(features)
            if key_features:
                feature_context = "\n\nKey Risk Indicators:\n"
                for feature in key_features:
                    feature_context += f"- {feature}\n"

        prompt = f"""You are an AI assistant for an insurance fraud detection system.
Generate a clear, concise explanation for a fraud prediction.

Claim: {claim_id}
Fraud Probability: {fraud_probability:.1%}
Risk Level: {risk_level}{case_context}{feature_context}

Instructions:
- Explain WHY this claim was flagged
- Reference similar historical cases if relevant
- Be specific about the risk factors
- Keep the explanation under 150 words
- Use professional but accessible language

Explanation:"""

        return prompt

    def _build_investigation_prompt(
        self,
        claim_id: str,
        fraud_probability: float,
        similar_cases: List[RetrievedCase],
        features: Dict[str, float],
        network_summary: Optional[Dict[str, Any]],
    ) -> str:
        """Build the prompt for investigation brief."""
        risk_level = self._probability_to_risk(fraud_probability)

        # Network analysis
        network_context = ""
        if network_summary:
            network_context = f"""
Network Analysis:
- Connected component size: {network_summary.get('component_size', 'N/A')}
- Direct connections: {network_summary.get('neighbor_count', 'N/A')}
- Cycles detected: {network_summary.get('has_cycles', False)}
- Shared entities: {network_summary.get('shared_entities', {})}
"""

        # Similar cases with more detail
        case_details = ""
        for case in similar_cases[:5]:
            case_details += f"""
Case: {case.case.case_id}
Pattern: {case.case.pattern_type}
Description: {case.case.description}
Outcome: {case.case.outcome}
Similarity: {case.similarity_score:.1%}
"""

        prompt = f"""INVESTIGATION BRIEF
==================

Claim ID: {claim_id}
Fraud Probability: {fraud_probability:.1%}
Risk Level: {risk_level}
Generated: {datetime.utcnow().isoformat()}

NETWORK ANALYSIS
{network_context}

SIMILAR HISTORICAL CASES
{case_details}

RECOMMENDED ACTIONS
Based on the analysis above, provide:
1. Key investigation priorities
2. Evidence to collect
3. Questions to ask
4. Potential lines of inquiry

Investigation Brief:"""

        return prompt

    def _call_llm(self, prompt: str) -> str:
        """Call the LLM API."""
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert insurance fraud analyst. Provide clear, accurate explanations based on the available evidence."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=500,
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            logger.error(f"LLM API call failed: {e}")
            raise

    def _mock_explanation(
        self,
        claim_id: str,
        fraud_probability: float,
        similar_cases: List[RetrievedCase],
        features: Optional[Dict[str, float]],
    ) -> str:
        """Generate mock explanation for testing."""
        risk_level = self._probability_to_risk(fraud_probability)

        parts = [f"Claim {claim_id} has been classified as {risk_level} risk "]
        parts.append(f"with a fraud probability of {fraud_probability:.1%}.")

        if features:
            key_features = self._get_key_features(features)
            if key_features:
                parts.append("\n\nKey risk indicators:")
                for feature in key_features[:3]:
                    parts.append(f"- {feature}")

        if similar_cases:
            parts.append(f"\n\nThis claim shares characteristics with ")
            parts.append(f"{len(similar_cases)} historical cases.")

            if similar_cases[0].case.pattern_type:
                parts.append(f" The most similar case involved ")
                parts.append(f"{similar_cases[0].case.pattern_type}.")

        return "".join(parts)

    def _mock_investigation_brief(
        self,
        claim_id: str,
        fraud_probability: float,
        similar_cases: List[RetrievedCase],
        features: Dict[str, float],
    ) -> str:
        """Generate mock investigation brief for testing."""
        brief = f"""
INVESTIGATION BRIEF FOR CLAIM: {claim_id}
========================================

FRAUD ASSESSMENT
----------------
Probability: {fraud_probability:.1%}
Risk Level: {self._probability_to_risk(fraud_probability)}

NETWORK ANALYSIS
----------------
Component Size: {features.get('component_size', 'N/A')}
Cycles Detected: {features.get('cycles_involving_node', 0) > 0}
Bridge Node: {features.get('betweenness_centrality', 0) > 0.1}

SIMILAR CASES
------------
"""

        for case in similar_cases[:5]:
            brief += f"- {case.case.case_id}: {case.case.pattern_type} ({case.case.outcome})\n"

        brief += """
RECOMMENDED ACTIONS
------------------
1. Review claim documentation thoroughly
2. Verify all involved parties and relationships
3. Cross-reference with similar historical cases
4. Consider SIU referral for high-risk cases
"""

        return brief

    def _probability_to_risk(self, probability: float) -> str:
        """Convert probability to risk level string."""
        if probability < 0.05:
            return "LOW"
        elif probability < 0.40:
            return "MEDIUM"
        else:
            return "HIGH"

    def _get_key_features(self, features: Dict[str, float]) -> List[str]:
        """Extract key risk features from feature dictionary."""
        key_features = []

        if features.get("cycles_involving_node", 0) > 0:
            key_features.append(f"Part of {features['cycles_involving_node']:.0f} suspicious cycle(s)")

        if features.get("connected_to_high_fraud_shop", 0) > 0:
            key_features.append("Connected to high-risk repair shop")

        if features.get("component_size", 0) > 10:
            key_features.append(f"Large network ({features['component_size']:.0f} connected entities)")

        if features.get("clique_size", 0) > 3:
            key_features.append(f"Member of tight clique ({features['clique_size']:.0f} members)")

        if features.get("betweenness_centrality", 0) > 0.2:
            key_features.append("Key connector position in network")

        if features.get("shared_driver_count", 0) > 2:
            key_features.append(f"Driver involved in {features['shared_driver_count']:.0f} other claims")

        if features.get("amount", 0) > 30000:
            key_features.append(f"High claim amount (${features['amount']:,.0f})")

        return key_features

    def _extract_factors(self, explanation: str) -> List[str]:
        """Extract key factors from explanation text."""
        factors = []

        # Look for common patterns
        if "cycle" in explanation.lower():
            factors.append("Network cycles")
        if "repair shop" in explanation.lower():
            factors.append("Repair shop connections")
        if "driver" in explanation.lower():
            factors.append("Driver history")
        if "amount" in explanation.lower() or "$" in explanation:
            factors.append("Claim amount")
        if "location" in explanation.lower():
            factors.append("Location patterns")

        return list(set(factors))  # Remove duplicates

    def _calculate_confidence(
        self,
        fraud_probability: float,
        similar_cases: List[RetrievedCase],
        explanation: str,
    ) -> float:
        """Calculate confidence in the explanation."""
        # Base confidence from probability extremity
        base_confidence = 2.0 * abs(fraud_probability - 0.5)

        # Boost if we have similar cases
        if similar_cases:
            avg_similarity = sum(c.similarity_score for c in similar_cases) / len(similar_cases)
            case_boost = avg_similarity * 0.3
        else:
            case_boost = 0

        # Check if explanation is substantive
        if len(explanation) > 100:
            length_boost = 0.2
        else:
            length_boost = 0

        return min(base_confidence + case_boost + length_boost, 1.0)

    def _fallback_explanation(
        self,
        claim_id: str,
        fraud_probability: float,
        similar_cases: List[RetrievedCase],
    ) -> ExplanationResult:
        """Generate fallback explanation when LLM fails."""
        risk = self._probability_to_risk(fraud_probability)

        explanation = (
            f"Claim {claim_id} has a fraud probability of {fraud_probability:.1%} "
            f"({risk} risk). "
        )

        if similar_cases:
            explanation += (
                f"This analysis is based on similarity to {len(similar_cases)} "
                f"historical cases in our database."
            )
        else:
            explanation += "This assessment is based on graph analysis."

        return ExplanationResult(
            explanation=explanation,
            confidence=0.5,
            model_used="fallback",
        )

    def _fallback_investigation_brief(
        self,
        claim_id: str,
        fraud_probability: float,
    ) -> str:
        """Generate fallback investigation brief."""
        return f"""
INVESTIGATION BRIEF: {claim_id}
================================

Fraud Probability: {fraud_probability:.1%}
Risk Level: {self._probability_to_risk(fraud_probability)}

Full investigation brief generation is currently unavailable.
Please review the claim manually and check similar historical cases.
"""


def create_rag_explainer(
    provider: str = "openai",
    **kwargs
) -> RAGExplainer:
    """
    Factory function to create an RAGExplainer.

    Args:
        provider: LLM provider ('openai', 'local', or 'mock')
        **kwargs: Additional arguments for RAGExplainer

    Returns:
        Initialized RAGExplainer instance
    """
    try:
        llm_provider = LLMProvider(provider)
    except ValueError:
        llm_provider = LLMProvider.MOCK

    explainer = RAGExplainer(llm_provider=llm_provider, **kwargs)
    return explainer
