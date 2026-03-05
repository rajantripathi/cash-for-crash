"""
Report Generator Agent

Creates investigation dossiers from agent outputs.
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
import time

logger = logging.getLogger(__name__)


@dataclass
class InvestigationReport:
    """
    Final investigation report.

    Attributes:
        claim_id: The claim investigated
        fraud_probability: Predicted fraud probability
        risk_level: Risk classification
        executive_summary: High-level summary
        network_findings: Network analysis results
        pattern_matches: Pattern matching results
        evidence_summary: Summary of collected evidence
        recommendations: Recommended actions
        priority: Investigation priority
        generated_at: When report was generated
    """
    claim_id: str
    fraud_probability: float
    risk_level: str
    executive_summary: str
    network_findings: Dict[str, Any]
    pattern_matches: List[Dict[str, Any]]
    evidence_summary: str
    recommendations: List[str]
    priority: str
    generated_at: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "claim_id": self.claim_id,
            "fraud_probability": round(self.fraud_probability, 4),
            "risk_level": self.risk_level,
            "executive_summary": self.executive_summary,
            "network_findings": self.network_findings,
            "pattern_matches": self.pattern_matches,
            "evidence_summary": self.evidence_summary,
            "recommendations": self.recommendations,
            "priority": self.priority,
            "generated_at": self.generated_at,
        }


class ReportGeneratorAgent:
    """
    Generates investigation reports from agent outputs.

    Compiles results from all agents into a comprehensive
    investigation dossier for SIU reviewers.

    Args:
        include_detailed_analysis: Whether to include detailed analysis
        format: Output format ('json', 'markdown', or 'both')
    """

    def __init__(
        self,
        include_detailed_analysis: bool = True,
        format: str = "json",
    ):
        self.include_detailed_analysis = include_detailed_analysis
        self.format = format

    async def generate(
        self,
        claim_id: str,
        fraud_probability: float,
        risk_level,
        agent_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Generate investigation report from agent results.

        Args:
            claim_id: The claim investigated
            fraud_probability: Predicted fraud probability
            risk_level: Risk classification
            agent_results: Results from all agents

        Returns:
            Investigation report
        """
        try:
            start_time = time.time()

            # Compile network analysis
            network_findings = self._compile_network_analysis(agent_results)

            # Compile pattern matches
            pattern_matches = self._compile_pattern_matches(agent_results)

            # Compile evidence
            evidence_summary = self._compile_evidence(agent_results)

            # Generate executive summary
            executive_summary = self._generate_executive_summary(
                claim_id,
                fraud_probability,
                risk_level,
                network_findings,
                pattern_matches,
                evidence_summary,
            )

            # Generate recommendations
            recommendations = self._generate_recommendations(
                fraud_probability,
                risk_level,
                pattern_matches,
                network_findings,
            )

            # Determine priority
            priority = self._determine_priority(
                fraud_probability,
                risk_level,
                pattern_matches,
            )

            duration_ms = (time.time() - start_time) * 1000

            report = InvestigationReport(
                claim_id=claim_id,
                fraud_probability=fraud_probability,
                risk_level=risk_level.value if hasattr(risk_level, "value") else risk_level,
                executive_summary=executive_summary,
                network_findings=network_findings,
                pattern_matches=pattern_matches,
                evidence_summary=evidence_summary,
                recommendations=recommendations,
                priority=priority,
                generated_at=datetime.utcnow().isoformat(),
            )

            result = report.to_dict()
            result["generation_duration_ms"] = duration_ms

            return result

        except Exception as e:
            logger.error(f"Error generating report for {claim_id}: {e}")
            return {
                "error": str(e),
                "claim_id": claim_id,
            }

    def _compile_network_analysis(
        self,
        agent_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Compile network analysis results."""
        network_agent = agent_results.get("network_analyst")

        if not network_agent or network_agent.status != "completed":
            return {"available": False, "message": "Network analysis not completed"}

        analysis = network_agent.data.get("analysis", {})

        return {
            "available": True,
            "summary": analysis.get("summary", ""),
            "cliques_detected": len(analysis.get("cliques", [])),
            "component_size": analysis.get("connected_component", {}).get("size", 0),
            "bridge_nodes": len(analysis.get("bridge_nodes", [])),
            "centrality_anomalies": len(analysis.get("centrality_anomalies", [])),
            "communities": len(analysis.get("communities", [])),
        }

    def _compile_pattern_matches(
        self,
        agent_results: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Compile pattern matching results."""
        pattern_agent = agent_results.get("pattern_matcher")

        if not pattern_agent or pattern_agent.status != "completed":
            return []

        return pattern_agent.data.get("matches", [])

    def _compile_evidence(
        self,
        agent_results: Dict[str, Any],
    ) -> str:
        """Compile evidence summary."""
        evidence_agent = agent_results.get("evidence_gatherer")

        if not evidence_agent or evidence_agent.status != "completed":
            return "Evidence gathering not completed"

        return evidence_agent.data.get("collection_summary", "No evidence collected")

    def _generate_executive_summary(
        self,
        claim_id: str,
        fraud_probability: float,
        risk_level,
        network_findings: Dict[str, Any],
        pattern_matches: List[Dict[str, Any]],
        evidence_summary: str,
    ) -> str:
        """Generate executive summary."""
        parts = []

        # Risk assessment
        risk_value = risk_level.value if hasattr(risk_level, "value") else risk_level
        parts.append(
            f"Claim {claim_id} has been assessed with a {risk_value} risk level "
            f"(fraud probability: {fraud_probability:.1%})."
        )

        # Network findings
        if network_findings.get("available"):
            if network_findings.get("cliques_detected", 0) > 0:
                parts.append(
                    f"Network analysis detected {network_findings['cliques_detected']} "
                    f"potential fraud ring(s) involving this claim."
                )

            if network_findings.get("component_size", 0) > 10:
                parts.append(
                    f"The claim is part of a large network ({network_findings['component_size']} "
                    f"connected entities), suggesting organized activity."
                )

            if network_findings.get("bridge_nodes", 0) > 0:
                parts.append("The claim position suggests it may be a connector in the network.")

        # Pattern matches
        if pattern_matches:
            best_match = pattern_matches[0]
            parts.append(
                f"The claim exhibits characteristics of {best_match['pattern_name']} "
                f"with {len(best_match['matched_indicators'])} matching indicators."
            )

        # Evidence
        if evidence_summary and "not completed" not in evidence_summary:
            parts.append(f"{evidence_summary}")

        return " ".join(parts)

    def _generate_recommendations(
        self,
        fraud_probability: float,
        risk_level,
        pattern_matches: List[Dict[str, Any]],
        network_findings: Dict[str, Any],
    ) -> List[str]:
        """Generate investigation recommendations."""
        recommendations = []

        # Determine appropriate actions based on risk
        risk_value = risk_level.value if hasattr(risk_level, "value") else risk_level

        if risk_value == "high" or fraud_probability > 0.7:
            recommendations.append("URGENT: Assign to senior SIU investigator immediately")
            recommendations.append("Place all payments on hold")
            recommendations.append("Contact policyholder for additional verification")

            if pattern_matches:
                recommendations.append("Investigate potential fraud ring connections")

            if network_findings.get("cliques_detected", 0) > 0:
                recommendations.append("Expand investigation to all connected claims in detected cliques")

        elif risk_value == "medium" or fraud_probability > 0.4:
            recommendations.append("Assign to SIU for standard investigation")
            recommendations.append("Verify all claim documentation")
            recommendations.append("Cross-reference with historical claims")

            if pattern_matches:
                best_match = pattern_matches[0]
                recommendations.append(f"Focus investigation on {best_match['pattern_name']} indicators")

        else:
            recommendations.append("Standard claim review process")
            recommendations.append("Monitor for any updates or connected claims")

        # Evidence-specific recommendations
        if network_findings.get("available"):
            if network_findings.get("centrality_anomalies", 0) > 0:
                recommendations.append("Review entities with anomalous network positions")

            if network_findings.get("bridge_nodes", 0) > 0:
                recommendations.append("Investigate bridge node relationships for collusion")

        return recommendations

    def _determine_priority(
        self,
        fraud_probability: float,
        risk_level,
        pattern_matches: List[Dict[str, Any]],
    ) -> str:
        """Determine investigation priority."""
        # High priority conditions
        if fraud_probability > 0.8:
            return "URGENT"

        if pattern_matches:
            best_match = pattern_matches[0]
            if best_match.get("similarity_score", 0) > 0.8:
                return "URGENT"

        # High priority
        if fraud_probability > 0.6:
            return "HIGH"

        risk_value = risk_level.value if hasattr(risk_level, "value") else risk_level
        if risk_value == "high":
            return "HIGH"

        # Medium priority
        if fraud_probability > 0.3:
            return "MEDIUM"

        # Low priority
        return "LOW"


def create_report_generator(**kwargs) -> ReportGeneratorAgent:
    """Factory function to create a ReportGeneratorAgent."""
    return ReportGeneratorAgent(**kwargs)
