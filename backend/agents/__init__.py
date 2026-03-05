"""
Multi-Agent System Module

Provides coordinated AI agents for automated fraud investigation.
"""

from backend.agents.orchestrator import (
    AgentOrchestrator,
    AgentState,
    AgentStatus,
    InvestigationPriority,
    AgentResult,
    create_agent_orchestrator,
)

from backend.agents.network_analyst import (
    NetworkAnalystAgent,
    NetworkAnalysis,
    create_network_analyst,
)

from backend.agents.pattern_matcher import (
    PatternMatcherAgent,
    PatternMatch,
    FRAUD_PATTERNS,
    create_pattern_matcher,
)

from backend.agents.evidence_gatherer import (
    EvidenceGathererAgent,
    EvidencePackage,
    create_evidence_gatherer,
)

from backend.agents.report_generator import (
    ReportGeneratorAgent,
    InvestigationReport,
    create_report_generator,
)

__all__ = [
    # Orchestrator
    "AgentOrchestrator",
    "AgentState",
    "AgentStatus",
    "InvestigationPriority",
    "AgentResult",
    "create_agent_orchestrator",
    # Network Analyst
    "NetworkAnalystAgent",
    "NetworkAnalysis",
    "create_network_analyst",
    # Pattern Matcher
    "PatternMatcherAgent",
    "PatternMatch",
    "FRAUD_PATTERNS",
    "create_pattern_matcher",
    # Evidence Gatherer
    "EvidenceGathererAgent",
    "EvidencePackage",
    "create_evidence_gatherer",
    # Report Generator
    "ReportGeneratorAgent",
    "InvestigationReport",
    "create_report_generator",
]
