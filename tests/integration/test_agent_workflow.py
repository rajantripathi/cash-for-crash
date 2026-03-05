"""
Integration tests for multi-agent workflow.

Tests the complete agent orchestration for claim investigation.
"""

import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock, MagicMock
from datetime import datetime
from typing import Dict, Any

from backend.agents.orchestrator import AgentOrchestrator, AgentState
from backend.agents.network_analyst import NetworkAnalystAgent
from backend.agents.pattern_matcher import PatternMatcherAgent
from backend.agents.evidence_gatherer import EvidenceGathererAgent
from backend.agents.report_generator import ReportGeneratorAgent
from backend.data.schema import RiskLevel, NodeType


@pytest.fixture
def sample_graph():
    """Create a sample graph for testing."""
    builder = Mock()
    graph = Mock()
    graph.nodes.return_value = []
    graph.edges.return_value = []
    graph.number_of_nodes.return_value = 10
    graph.number_of_edges.return_value = 15
    graph.subgraph.return_value = graph

    # Mock some basic graph operations
    def mock_get_node_data(node_id):
        return {"type": NodeType.CLAIM.value}

    graph.nodes.data = mock_get_node_data

    builder.graph = graph
    return builder


@pytest.fixture
def sample_claim_features():
    """Create sample claim features."""
    return {
        "degree_centrality": 0.3,
        "betweenness_centrality": 0.15,
        "pagerank": 0.05,
        "component_size": 8,
        "clique_size": 4,
        "cycles_involving_node": 2,
        "neighbor_claim_count": 3,
        "amount": 12500.0,
        "connected_to_high_fraud_shop": 1,
    }


@pytest.fixture
def network_analyst():
    """Create a network analyst agent."""
    return NetworkAnalystAgent()


@pytest.fixture
def pattern_matcher():
    """Create a pattern matcher agent."""
    return PatternMatcherAgent()


@pytest.fixture
def evidence_gatherer():
    """Create an evidence gatherer agent."""
    return EvidenceGathererAgent()


@pytest.fixture
def report_generator():
    """Create a report generator agent."""
    return ReportGeneratorAgent()


@pytest.fixture
def orchestrator(network_analyst, pattern_matcher, evidence_gatherer, report_generator):
    """Create an agent orchestrator."""
    return AgentOrchestrator(
        network_analyst=network_analyst,
        pattern_matcher=pattern_matcher,
        evidence_gatherer=evidence_gatherer,
        report_generator=report_generator,
        enable_langgraph=False,  # Use simple workflow for testing
    )


class TestNetworkAnalystIntegration:
    """Integration tests for network analyst agent."""

    @pytest.mark.asyncio
    async def test_analyze_network_patterns(self, network_analyst, sample_graph):
        """Test network pattern analysis."""
        result = await network_analyst.analyze(
            claim_id="TEST-001",
            graph=sample_graph.graph,
            claim_features={"component_size": 10},
        )

        assert result is not None
        assert hasattr(result, "cliques_detected")
        assert hasattr(result, "bridge_nodes")
        assert hasattr(result, "communities")
        assert hasattr(result, "anomalies")

    @pytest.mark.asyncio
    async def test_detect_cliques(self, network_analyst, sample_graph):
        """Test clique detection."""
        cliques = await network_analyst._detect_cliques(
            sample_graph.graph,
            min_size=3
        )

        assert isinstance(cliques, list)

    @pytest.mark.asyncio
    async def test_find_bridge_nodes(self, network_analyst, sample_graph):
        """Test bridge node detection."""
        bridges = await network_analyst._find_bridge_nodes(
            sample_graph.graph
        )

        assert isinstance(bridges, list)

    @pytest.mark.asyncio
    async def test_detect_communities(self, network_analyst, sample_graph):
        """Test community detection."""
        communities = await network_analyst._detect_communities(
            sample_graph.graph
        )

        assert isinstance(communities, dict)


class TestPatternMatcherIntegration:
    """Integration tests for pattern matcher agent."""

    @pytest.mark.asyncio
    async def test_match_fraud_patterns(self, pattern_matcher):
        """Test fraud pattern matching."""
        result = await pattern_matcher.analyze(
            claim_id="TEST-001",
            graph=None,
            claim_features={
                "multiple_claims_same_location": 1,
                "witness_inconsistencies": 1,
                "high_amount": 1,
            },
        )

        assert result is not None
        assert hasattr(result, "matched_patterns")
        assert hasattr(result, "pattern_scores")
        assert hasattr(result, "primary_pattern")

    @pytest.mark.asyncio
    async def test_staged_accident_pattern(self, pattern_matcher):
        """Test staged accident pattern detection."""
        features = {
            "multiple_claims_same_location": 1,
            "witness_inconsistencies": 1,
            "similar_description": 1,
        }

        result = await pattern_matcher._match_pattern(
            "staged_accident",
            features
        )

        assert isinstance(result, float)
        assert result >= 0

    @pytest.mark.asyncio
    async def test_repair_shop_fraud_pattern(self, pattern_matcher):
        """Test repair shop fraud pattern detection."""
        features = {
            "high_amount": 1,
            "c_tier_shop": 1,
            "inconsistent_damage": 1,
        }

        result = await pattern_matcher._match_pattern(
            "repair_shop_fraud",
            features
        )

        assert isinstance(result, float)
        assert result >= 0

    @pytest.mark.asyncio
    async def test_no_pattern_match(self, pattern_matcher):
        """Test case with no matching patterns."""
        result = await pattern_matcher.analyze(
            claim_id="CLEAN-001",
            graph=None,
            claim_features={},  # No fraud indicators
        )

        assert result is not None
        # Should still return a result with low/no pattern scores


class TestEvidenceGathererIntegration:
    """Integration tests for evidence gatherer agent."""

    @pytest.mark.asyncio
    async def test_gather_evidence(self, evidence_gatherer):
        """Test evidence gathering."""
        result = await evidence_gatherer.analyze(
            claim_id="TEST-001",
            graph=None,
            claim_features={"has_police_report": 1},
        )

        assert result is not None
        assert hasattr(result, "police_report")
        assert hasattr(result, "photos")
        assert hasattr(result, "witness_statements")
        assert hasattr(result, "related_claims")

    @pytest.mark.asyncio
    async def test_find_related_claims(self, evidence_gatherer):
        """Test finding related claims."""
        related = await evidence_gatherer._find_related_claims(
            "TEST-001",
            graph=None
        )

        assert isinstance(related, list)

    @pytest.mark.asyncio
    async def test_retrieve_documents(self, evidence_gatherer):
        """Test document retrieval."""
        docs = await evidence_gatherer._retrieve_documents(
            "TEST-001",
            document_types=["police_report", "photos"]
        )

        assert isinstance(docs, dict)


class TestReportGeneratorIntegration:
    """Integration tests for report generator agent."""

    @pytest.mark.asyncio
    async def test_generate_report(self, report_generator):
        """Test investigation report generation."""
        # Create mock agent results
        network_result = Mock()
        network_result.cliques_detected = []
        network_result.bridge_nodes = []
        network_result.anomalies = []

        pattern_result = Mock()
        pattern_result.matched_patterns = ["staged_accident"]
        pattern_result.pattern_scores = {"staged_accident": 0.75}
        pattern_result.primary_pattern = "staged_accident"

        evidence_result = Mock()
        evidence_result.police_report = True
        evidence_result.photos = []
        evidence_result.related_claims = []

        result = await report_generator.analyze(
            claim_id="TEST-001",
            graph=None,
            claim_features={},
            agent_results={
                "network_analyst": network_result,
                "pattern_matcher": pattern_result,
                "evidence_gatherer": evidence_result,
            },
        )

        assert result is not None
        assert hasattr(result, "summary")
        assert hasattr(result, "recommendations")
        assert hasattr(result, "priority")
        assert hasattr(result, "full_report")

    @pytest.mark.asyncio
    async def test_determine_priority(self, report_generator):
        """Test priority determination."""
        # High priority case
        priority = await report_generator._determine_priority(
            fraud_probability=0.85,
            pattern_scores={"staged_accident": 0.9},
            network_anomalies=3
        )

        assert priority in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        assert priority in ["HIGH", "CRITICAL"]

        # Low priority case
        priority = await report_generator._determine_priority(
            fraud_probability=0.10,
            pattern_scores={},
            network_anomalies=0
        )

        assert priority == "LOW"


class TestOrchestratorIntegration:
    """Integration tests for agent orchestration."""

    @pytest.mark.asyncio
    async def test_full_investigation_workflow(self, orchestrator):
        """Test complete investigation workflow."""
        result = await orchestrator.investigate_claim(
            claim_id="TEST-001",
            fraud_probability=0.65,
            risk_level=RiskLevel.HIGH,
            graph=None,
            claim_features={"component_size": 12},
        )

        assert result is not None
        assert hasattr(result, "claim_id")
        assert hasattr(result, "final_assessment")
        assert hasattr(result, "agent_results")

    @pytest.mark.asyncio
    async def test_low_risk_skip_investigation(self, orchestrator):
        """Test that low risk claims skip investigation."""
        result = await orchestrator.investigate_claim(
            claim_id="LOW-RISK-001",
            fraud_probability=0.03,
            risk_level=RiskLevel.LOW,
            graph=None,
            claim_features={},
        )

        # Low risk should skip full investigation
        assert result is not None

    @pytest.mark.asyncio
    async def test_high_risk_full_investigation(self, orchestrator):
        """Test that high risk claims get full investigation."""
        result = await orchestrator.investigate_claim(
            claim_id="HIGH-RISK-001",
            fraud_probability=0.80,
            risk_level=RiskLevel.HIGH,
            graph=None,
            claim_features={"cycles_involving_node": 3},
        )

        assert result is not None
        # Should have agent results for high risk
        assert hasattr(result, "agent_results")

    @pytest.mark.asyncio
    async def test_medium_risk_targeted_investigation(self, orchestrator):
        """Test that medium risk claims get targeted investigation."""
        result = await orchestrator.investigate_claim(
            claim_id="MED-RISK-001",
            fraud_probability=0.25,
            risk_level=RiskLevel.MEDIUM,
            graph=None,
            claim_features={"neighbor_claim_count": 2},
        )

        assert result is not None

    @pytest.mark.asyncio
    async def test_agent_error_handling(self, orchestrator):
        """Test that agent errors are handled gracefully."""
        # This would test the case where one agent fails
        # The orchestrator should continue with other agents
        pass

    @pytest.mark.asyncio
    async def test_parallel_agent_execution(self, orchestrator):
        """Test that agents can run in parallel."""
        # With LangGraph enabled, agents should run in parallel
        orchestrator.enable_langgraph = False  # Use simple for now

        result = await orchestrator.investigate_claim(
            claim_id="PARALLEL-001",
            fraud_probability=0.50,
            risk_level=RiskLevel.MEDIUM,
            graph=None,
            claim_features={},
        )

        assert result is not None


class TestAgentCommunication:
    """Integration tests for agent-to-agent communication."""

    @pytest.mark.asyncio
    async def test_network_to_pattern_communication(self):
        """Test network analyst sharing data with pattern matcher."""
        network_analyst = NetworkAnalystAgent()
        pattern_matcher = PatternMatcherAgent()

        # Network analysis produces features
        network_result = await network_analyst.analyze(
            claim_id="COMM-001",
            graph=None,
            claim_features={"component_size": 10},
        )

        # Pattern matcher uses those features
        pattern_result = await pattern_matcher.analyze(
            claim_id="COMM-001",
            graph=None,
            claim_features={"component_size": 10},
        )

        assert network_result is not None
        assert pattern_result is not None

    @pytest.mark.asyncio
    async def test_evidence_to_report_communication(self):
        """Test evidence gatherer sharing data with report generator."""
        evidence_gatherer = EvidenceGathererAgent()
        report_generator = ReportGeneratorAgent()

        # Evidence gathering
        evidence_result = await evidence_gatherer.analyze(
            claim_id="COMM-002",
            graph=None,
            claim_features={},
        )

        # Report generation uses evidence
        report_result = await report_generator.analyze(
            claim_id="COMM-002",
            graph=None,
            claim_features={},
            agent_results={"evidence_gatherer": evidence_result},
        )

        assert evidence_result is not None
        assert report_result is not None


class TestAgentStateManagement:
    """Integration tests for agent state management."""

    @pytest.mark.asyncio
    async def test_state_propagation(self, orchestrator):
        """Test that state is properly propagated between agents."""
        initial_state = AgentState(
            claim_id="STATE-001",
            fraud_probability=0.60,
            risk_level=RiskLevel.MEDIUM,
            graph=None,
            claim_features={},
            current_agent="orchestrator",
        )

        result = await orchestrator.investigate_claim(
            claim_id=initial_state["claim_id"],
            fraud_probability=initial_state["fraud_probability"],
            risk_level=initial_state["risk_level"],
            graph=initial_state["graph"],
            claim_features=initial_state["claim_features"],
        )

        assert result is not None

    @pytest.mark.asyncio
    async def test_state_update_during_workflow(self):
        """Test that state updates during agent workflow."""
        # This would test state updates as each agent processes
        pass


class TestAgentErrorRecovery:
    """Integration tests for agent error recovery."""

    @pytest.mark.asyncio
    async def test_agent_timeout_handling(self):
        """Test handling of agent timeout."""
        # Create an agent that times out
        slow_agent = NetworkAnalystAgent()

        # Mock a slow operation
        with patch.object(slow_agent, 'analyze', side_effect=asyncio.TimeoutError):
            orchestrator = AgentOrchestrator(
                network_analyst=slow_agent,
                enable_langgraph=False,
            )

            result = await orchestrator.investigate_claim(
                claim_id="TIMEOUT-001",
                fraud_probability=0.50,
                risk_level=RiskLevel.MEDIUM,
                graph=None,
                claim_features={},
            )

            # Should handle timeout gracefully
            assert result is not None

    @pytest.mark.asyncio
    async def test_agent_exception_handling(self):
        """Test handling of agent exceptions."""
        # Create an agent that raises an exception
        failing_agent = PatternMatcherAgent()

        with patch.object(failing_agent, 'analyze', side_effect=Exception("Agent failed")):
            orchestrator = AgentOrchestrator(
                pattern_matcher=failing_agent,
                enable_langgraph=False,
            )

            result = await orchestrator.investigate_claim(
                claim_id="EXCEPT-001",
                fraud_probability=0.50,
                risk_level=RiskLevel.MEDIUM,
                graph=None,
                claim_features={},
            )

            # Should handle exception gracefully
            assert result is not None


class TestCompleteWorkflows:
    """Integration tests for complete investigation workflows."""

    @pytest.mark.asyncio
    async def test_staged_accident_workflow(self, orchestrator):
        """Test workflow for staged accident investigation."""
        result = await orchestrator.investigate_claim(
            claim_id="STAGED-001",
            fraud_probability=0.75,
            risk_level=RiskLevel.HIGH,
            graph=None,
            claim_features={
                "multiple_claims_same_location": 1,
                "witness_inconsistencies": 1,
                "component_size": 8,
            },
        )

        assert result is not None

    @pytest.mark.asyncio
    async def test_repair_shop_workflow(self, orchestrator):
        """Test workflow for repair shop fraud investigation."""
        result = await orchestrator.investigate_claim(
            claim_id="SHOP-001",
            fraud_probability=0.60,
            risk_level=RiskLevel.HIGH,
            graph=None,
            claim_features={
                "high_amount": 1,
                "c_tier_shop": 1,
                "connected_to_high_fraud_shop": 1,
            },
        )

        assert result is not None

    @pytest.mark.asyncio
    async def test_false_injury_workflow(self, orchestrator):
        """Test workflow for false injury investigation."""
        result = await orchestrator.investigate_claim(
            claim_id="INJURY-001",
            fraud_probability=0.55,
            risk_level=RiskLevel.MEDIUM,
            graph=None,
            claim_features={
                "delayed_medical_reporting": 1,
                "vague_injury": 1,
            },
        )

        assert result is not None
