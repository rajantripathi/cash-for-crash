"""
Multi-Agent Orchestrator Module

Coordinates multiple AI agents for automated fraud investigation
using LangGraph for workflow management.
"""

import logging
from typing import Dict, List, Optional, Any, TypedDict, Annotated
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import operator

from backend.data.schema import RiskLevel
from backend.core.graph_builder import HeterogeneousGraph

logger = logging.getLogger(__name__)


class AgentStatus(str, Enum):
    """Status of agent execution."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class InvestigationPriority(str, Enum):
    """Priority level for investigation."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


@dataclass
class AgentResult:
    """
    Result from an agent execution.

    Attributes:
        agent_name: Name of the agent
        status: Execution status
        data: Result data from the agent
        errors: Any errors that occurred
        duration_ms: Execution time in milliseconds
        timestamp: When the agent completed
    """
    agent_name: str
    status: AgentStatus
    data: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    duration_ms: float = 0.0
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "agent_name": self.agent_name,
            "status": self.status.value,
            "data": self.data,
            "errors": self.errors,
            "duration_ms": round(self.duration_ms, 2),
            "timestamp": self.timestamp.isoformat(),
        }


class AgentState(TypedDict):
    """
    Shared state between agents in the workflow.

    Attributes:
        claim_id: The claim being investigated
        fraud_probability: Predicted fraud probability
        risk_level: Risk classification
        graph: The heterogeneous graph
        claim_features: Extracted graph features
        network_analysis: Results from network analysis
        pattern_matches: Results from pattern matching
        evidence: Collected evidence
        investigation_report: Final report
        agent_results: Map of agent name to its result
        messages: List of messages between agents
    """
    claim_id: str
    fraud_probability: float
    risk_level: RiskLevel
    graph: Optional[HeterogeneousGraph]
    claim_features: Optional[Dict[str, float]]
    network_analysis: Optional[Dict[str, Any]]
    pattern_matches: Optional[List[Dict[str, Any]]]
    evidence: Optional[Dict[str, Any]]
    investigation_report: Optional[Dict[str, Any]]
    agent_results: Dict[str, AgentResult]
    messages: List[str]


class AgentOrchestrator:
    """
    Orchestrates multi-agent investigation workflow.

    Uses LangGraph to coordinate agent execution based on:
    - Fraud probability (high probability = full investigation)
    - Risk level (determines which agents to run)
    - Agent dependencies (some agents depend on others)

    Args:
        network_analyst: Agent for graph analysis
        pattern_matcher: Agent for historical pattern matching
        evidence_gatherer: Agent for evidence collection
        report_generator: Agent for report creation
        enable_langgraph: Whether to use LangGraph (requires langgraph package)
    """

    def __init__(
        self,
        network_analyst: Optional["NetworkAnalystAgent"] = None,
        pattern_matcher: Optional["PatternMatcherAgent"] = None,
        evidence_gatherer: Optional["EvidenceGathererAgent"] = None,
        report_generator: Optional["ReportGeneratorAgent"] = None,
        enable_langgraph: bool = True,
    ):
        self.network_analyst = network_analyst
        self.pattern_matcher = pattern_matcher
        self.evidence_gatherer = evidence_gatherer
        self.report_generator = report_generator
        self.enable_langgraph = enable_langgraph

        # Build workflow if LangGraph is enabled
        self._workflow = None
        if enable_langgraph:
            self._build_langgraph_workflow()

        # Agent configuration (which agents to run based on risk level)
        self._agent_config = {
            RiskLevel.LOW: [],  # No agents for low risk
            RiskLevel.MEDIUM: ["network_analyst"],  # Basic analysis
            RiskLevel.HIGH: [  # Full investigation
                "network_analyst",
                "pattern_matcher",
                "evidence_gatherer",
                "report_generator",
            ],
        }

    def _build_langgraph_workflow(self):
        """Build the LangGraph state machine for agent coordination."""
        try:
            from langgraph.graph import StateGraph, END

            # Define the workflow graph
            workflow = StateGraph(AgentState)

            # Add nodes for each agent
            if self.network_analyst:
                workflow.add_node("network_analyst", self._run_network_analyst)

            if self.pattern_matcher:
                workflow.add_node("pattern_matcher", self._run_pattern_matcher)

            if self.evidence_gatherer:
                workflow.add_node("evidence_gatherer", self._run_evidence_gatherer)

            if self.report_generator:
                workflow.add_node("report_generator", self._run_report_generator)

            # Add conditional edges based on risk level
            workflow.add_conditional_edges(
                "START",
                self._route_by_risk,
                {
                    "skip": END,
                    "network_only": "network_analyst",
                    "full_investigation": "network_analyst",
                }
            )

            # Connect agents in sequence for full investigation
            workflow.add_edge("network_analyst", "pattern_matcher")
            workflow.add_edge("pattern_matcher", "evidence_gatherer")
            workflow.add_edge("evidence_gatherer", "report_generator")
            workflow.add_edge("report_generator", END)

            # Set entry point
            workflow.set_entry_point("START")

            # Compile the workflow
            self._workflow = workflow.compile()
            logger.info("LangGraph workflow built successfully")

        except ImportError:
            logger.warning("LangGraph not available, using simple orchestration")
            self.enable_langgraph = False
        except Exception as e:
            logger.error(f"Error building LangGraph workflow: {e}")
            self.enable_langgraph = False

    async def investigate_claim(
        self,
        claim_id: str,
        fraud_probability: float,
        risk_level: RiskLevel,
        graph: Optional[HeterogeneousGraph] = None,
        claim_features: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Run the full investigation workflow for a claim.

        Args:
            claim_id: The claim to investigate
            fraud_probability: Predicted fraud probability
            risk_level: Risk classification
            graph: The heterogeneous graph
            claim_features: Extracted graph features

        Returns:
            Investigation results including agent outputs and final report
        """
        start_time = datetime.utcnow()

        # Initialize state
        state = AgentState(
            claim_id=claim_id,
            fraud_probability=fraud_probability,
            risk_level=risk_level,
            graph=graph,
            claim_features=claim_features,
            network_analysis=None,
            pattern_matches=None,
            evidence=None,
            investigation_report=None,
            agent_results={},
            messages=[],
        )

        try:
            # Run workflow
            if self.enable_langgraph and self._workflow:
                final_state = await self._run_langgraph_workflow(state)
            else:
                final_state = await self._run_simple_workflow(state)

            # Add metadata
            duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000

            return {
                "claim_id": claim_id,
                "fraud_probability": fraud_probability,
                "risk_level": risk_level.value,
                "investigation_complete": True,
                "duration_ms": duration_ms,
                "agent_results": {
                    name: result.to_dict()
                    for name, result in final_state["agent_results"].items()
                },
                "investigation_report": final_state.get("investigation_report"),
                "messages": final_state.get("messages", []),
            }

        except Exception as e:
            logger.exception(f"Error in investigate_claim for {claim_id}: {e}")
            return {
                "claim_id": claim_id,
                "investigation_complete": False,
                "error": str(e),
                "agent_results": {},
            }

    async def _run_langgraph_workflow(self, state: AgentState) -> AgentState:
        """Run the workflow using LangGraph."""
        # Invoke the workflow
        final_state = await self._workflow.ainvoke(state)
        return final_state

    async def _run_simple_workflow(self, state: AgentState) -> AgentState:
        """Run the workflow without LangGraph (simple sequential execution)."""
        # Determine which agents to run
        agents_to_run = self._agent_config.get(state["risk_level"], [])

        # Run each agent in sequence
        for agent_name in agents_to_run:
            try:
                if agent_name == "network_analyst" and self.network_analyst:
                    state = await self._run_network_analyst(state)
                elif agent_name == "pattern_matcher" and self.pattern_matcher:
                    state = await self._run_pattern_matcher(state)
                elif agent_name == "evidence_gatherer" and self.evidence_gatherer:
                    state = await self._run_evidence_gatherer(state)
                elif agent_name == "report_generator" and self.report_generator:
                    state = await self._run_report_generator(state)

            except Exception as e:
                logger.error(f"Error running {agent_name}: {e}")
                state["agent_results"][agent_name] = AgentResult(
                    agent_name=agent_name,
                    status=AgentStatus.FAILED,
                    errors=[str(e)],
                )

        return state

    def _route_by_risk(self, state: AgentState) -> str:
        """Determine workflow path based on risk level."""
        risk_level = state["risk_level"]

        if risk_level == RiskLevel.LOW:
            return "skip"
        elif risk_level == RiskLevel.MEDIUM:
            return "network_only"
        else:
            return "full_investigation"

    async def _run_network_analyst(self, state: AgentState) -> AgentState:
        """Run the network analyst agent."""
        import time
        start = time.time()

        try:
            if not self.network_analyst:
                raise RuntimeError("Network analyst agent not configured")

            result = await self.network_analyst.analyze(
                state["claim_id"],
                state["graph"],
                state["claim_features"],
            )

            state["network_analysis"] = result
            state["agent_results"]["network_analyst"] = AgentResult(
                agent_name="network_analyst",
                status=AgentStatus.COMPLETED,
                data=result,
                duration_ms=(time.time() - start) * 1000,
            )
            state["messages"].append("Network analysis completed")

        except Exception as e:
            logger.error(f"Network analyst failed: {e}")
            state["agent_results"]["network_analyst"] = AgentResult(
                agent_name="network_analyst",
                status=AgentStatus.FAILED,
                errors=[str(e)],
                duration_ms=(time.time() - start) * 1000,
            )

        return state

    async def _run_pattern_matcher(self, state: AgentState) -> AgentState:
        """Run the pattern matcher agent."""
        import time
        start = time.time()

        try:
            if not self.pattern_matcher:
                raise RuntimeError("Pattern matcher agent not configured")

            result = await self.pattern_matcher.match(
                state["claim_id"],
                state["graph"],
                state["claim_features"],
                state["fraud_probability"],
            )

            state["pattern_matches"] = result.get("matches", [])
            state["agent_results"]["pattern_matcher"] = AgentResult(
                agent_name="pattern_matcher",
                status=AgentStatus.COMPLETED,
                data=result,
                duration_ms=(time.time() - start) * 1000,
            )
            state["messages"].append(f"Pattern matching completed: {len(state['pattern_matches'])} matches")

        except Exception as e:
            logger.error(f"Pattern matcher failed: {e}")
            state["agent_results"]["pattern_matcher"] = AgentResult(
                agent_name="pattern_matcher",
                status=AgentStatus.FAILED,
                errors=[str(e)],
                duration_ms=(time.time() - start) * 1000,
            )

        return state

    async def _run_evidence_gatherer(self, state: AgentState) -> AgentState:
        """Run the evidence gatherer agent."""
        import time
        start = time.time()

        try:
            if not self.evidence_gatherer:
                raise RuntimeError("Evidence gatherer agent not configured")

            result = await self.evidence_gatherer.gather(
                state["claim_id"],
                state["graph"],
            )

            state["evidence"] = result
            state["agent_results"]["evidence_gatherer"] = AgentResult(
                agent_name="evidence_gatherer",
                status=AgentStatus.COMPLETED,
                data=result,
                duration_ms=(time.time() - start) * 1000,
            )
            state["messages"].append(f"Evidence gathering completed: {result.get('document_count', 0)} documents")

        except Exception as e:
            logger.error(f"Evidence gatherer failed: {e}")
            state["agent_results"]["evidence_gatherer"] = AgentResult(
                agent_name="evidence_gatherer",
                status=AgentStatus.FAILED,
                errors=[str(e)],
                duration_ms=(time.time() - start) * 1000,
            )

        return state

    async def _run_report_generator(self, state: AgentState) -> AgentState:
        """Run the report generator agent."""
        import time
        start = time.time()

        try:
            if not self.report_generator:
                raise RuntimeError("Report generator agent not configured")

            result = await self.report_generator.generate(
                state["claim_id"],
                state["fraud_probability"],
                state["risk_level"],
                state["agent_results"],
            )

            state["investigation_report"] = result
            state["agent_results"]["report_generator"] = AgentResult(
                agent_name="report_generator",
                status=AgentStatus.COMPLETED,
                data=result,
                duration_ms=(time.time() - start) * 1000,
            )
            state["messages"].append("Investigation report generated")

        except Exception as e:
            logger.error(f"Report generator failed: {e}")
            state["agent_results"]["report_generator"] = AgentResult(
                agent_name="report_generator",
                status=AgentStatus.FAILED,
                errors=[str(e)],
                duration_ms=(time.time() - start) * 1000,
            )

        return state

    def get_agent_status(self, claim_id: str) -> Dict[str, Any]:
        """
        Get the current status of agents for a claim.

        Args:
            claim_id: The claim to check

        Returns:
            Dictionary with agent status information
        """
        # This would be implemented with persistent state tracking
        # For now, return placeholder
        return {
            "claim_id": claim_id,
            "status": "not_started",
            "agents": {},
        }


def create_agent_orchestrator(
    enable_langgraph: bool = True,
    **kwargs
) -> AgentOrchestrator:
    """
    Factory function to create an AgentOrchestrator.

    Args:
        enable_langgraph: Whether to use LangGraph for workflow management
        **kwargs: Additional arguments for agents

    Returns:
        Initialized AgentOrchestrator instance
    """
    # Agents will be created by their respective factory functions
    orchestrator = AgentOrchestrator(
        enable_langgraph=enable_langgraph,
    )
    return orchestrator
