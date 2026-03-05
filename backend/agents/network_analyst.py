"""
Network Analyst Agent

Analyzes graph structure for fraud patterns including cliques,
bridge nodes, and community detection.
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
import time

from backend.data.schema import NodeType
from backend.core.graph_builder import HeterogeneousGraph
from backend.core.feature_extractor import GraphFeatureExtractor

logger = logging.getLogger(__name__)


@dataclass
class NetworkAnalysis:
    """
    Results from network analysis.

    Attributes:
        cliques: List of detected cliques
        connected_component: Component containing the claim
        bridge_nodes: Nodes that connect components
        centrality_anomalies: Nodes with unusual centrality
        communities: Detected communities
        summary: High-level summary of findings
    """
    cliques: List[Dict[str, Any]]
    connected_component: Dict[str, Any]
    bridge_nodes: List[Dict[str, Any]]
    centrality_anomalies: List[Dict[str, Any]]
    communities: List[Dict[str, Any]]
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "cliques": self.cliques,
            "connected_component": self.connected_component,
            "bridge_nodes": self.bridge_nodes,
            "centrality_anomalies": self.centrality_anomalies,
            "communities": self.communities,
            "summary": self.summary,
        }


class NetworkAnalystAgent:
    """
    Analyzes graph structure for fraud patterns.

    Detects:
    - Cliques (potential fraud rings)
    - Bridge nodes (connectors between groups)
    - Centrality anomalies (unusual network positions)
    - Community structure

    Args:
        use_community_detection: Whether to use Louvain community detection
        min_clique_size: Minimum size for clique detection
    """

    def __init__(
        self,
        use_community_detection: bool = True,
        min_clique_size: int = 3,
    ):
        self.use_community_detection = use_community_detection
        self.min_clique_size = min_clique_size

    async def analyze(
        self,
        claim_id: str,
        graph: HeterogeneousGraph,
        features: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Analyze the network around a claim.

        Args:
            claim_id: The claim to analyze
            graph: The heterogeneous graph
            features: Optional pre-extracted features

        Returns:
            Network analysis results
        """
        try:
            start_time = time.time()

            # Get claim node index
            claim_idx = graph.get_node_index(claim_id, NodeType.CLAIM)
            if claim_idx is None:
                return {"error": f"Claim {claim_id} not found in graph"}

            # Get subgraph around claim
            subgraph = graph.get_subgraph(claim_id, NodeType.CLAIM, hops=2)

            # Detect cliques
            cliques = self._detect_cliques(claim_idx, subgraph, graph)

            # Find connected component
            component = self._find_connected_component(claim_idx, subgraph, graph)

            # Identify bridge nodes
            bridge_nodes = self._identify_bridge_nodes(subgraph, graph)

            # Calculate centrality anomalies
            centrality_anomalies = self._calculate_centrality_anomalies(subgraph, graph)

            # Detect communities
            communities = []
            if self.use_community_detection:
                communities = self._detect_communities(subgraph, graph)

            # Generate summary
            summary = self._generate_summary(
                cliques,
                component,
                bridge_nodes,
                centrality_anomalies,
                communities,
            )

            duration_ms = (time.time() - start_time) * 1000

            return {
                "analysis": NetworkAnalysis(
                    cliques=cliques,
                    connected_component=component,
                    bridge_nodes=bridge_nodes,
                    centrality_anomalies=centrality_anomalies,
                    communities=communities,
                    summary=summary,
                ).to_dict(),
                "duration_ms": duration_ms,
                "timestamp": datetime.utcnow().isoformat(),
            }

        except Exception as e:
            logger.error(f"Error in network analysis for {claim_id}: {e}")
            return {
                "error": str(e),
                "analysis": None,
            }

    def _detect_cliques(
        self,
        claim_idx: int,
        subgraph,
        graph: HeterogeneousGraph,
    ) -> List[Dict[str, Any]]:
        """Detect cliques involving the claim."""
        import networkx as nx

        cliques = []

        try:
            # Convert to undirected for clique detection
            undirected = subgraph.to_undirected()

            # Find all cliques
            all_cliques = list(nx.find_cliques(undirected))

            # Filter for cliques containing the claim and meeting size threshold
            for clique in all_cliques:
                if claim_idx in clique and len(clique) >= self.min_clique_size:
                    # Get node types in clique
                    node_types = []
                    for node_idx in clique:
                        node_data = graph.graph.nodes[node_idx]
                        node_types.append(node_data.get("node_type", "unknown"))

                    # Get original IDs
                    original_ids = []
                    for node_idx in clique:
                        node_data = graph.graph.nodes[node_idx]
                        original_ids.append(node_data.get("original_id", str(node_idx)))

                    cliques.append({
                        "size": len(clique),
                        "node_types": node_types,
                        "node_ids": original_ids,
                        "density": nx.density(undirected.subgraph(clique)),
                    })

            # Sort by size (largest first)
            cliques.sort(key=lambda x: x["size"], reverse=True)

        except Exception as e:
            logger.warning(f"Error detecting cliques: {e}")

        return cliques[:5]  # Return top 5 cliques

    def _find_connected_component(
        self,
        claim_idx: int,
        subgraph,
        graph: HeterogeneousGraph,
    ) -> Dict[str, Any]:
        """Find statistics about the connected component."""
        import networkx as nx

        try:
            undirected = subgraph.to_undirected()
            component = nx.node_connected_component(undirected, claim_idx)

            # Count nodes by type
            node_counts = {}
            for node_idx in component:
                node_data = graph.graph.nodes[node_idx]
                node_type = node_data.get("node_type", "unknown")
                node_counts[node_type] = node_counts.get(node_type, 0) + 1

            return {
                "size": len(component),
                "node_counts": node_counts,
                "density": nx.density(undirected.subgraph(component)),
                "is_fully_connected": nx.is_connected(undirected.subgraph(component)),
            }

        except Exception as e:
            logger.warning(f"Error finding component: {e}")
            return {}

    def _identify_bridge_nodes(
        self,
        subgraph,
        graph: HeterogeneousGraph,
    ) -> List[Dict[str, Any]]:
        """Identify bridge nodes in the network."""
        import networkx as nx

        bridges = []

        try:
            undirected = subgraph.to_undirected()

            # Find articulation points (nodes whose removal disconnects the graph)
            articulation_points = set(nx.articulation_points(undirected))

            for node_idx in articulation_points:
                node_data = graph.graph.nodes[node_idx]
                bridges.append({
                    "node_id": node_data.get("original_id", str(node_idx)),
                    "node_type": node_data.get("node_type", "unknown"),
                    "degree": undirected.degree(node_idx),
                    "reason": "articulation_point",
                })

            # Find nodes with high betweenness
            betweenness = nx.betweenness_centrality(undirected)
            max_betweenness = max(betweenness.values()) if betweenness else 0

            for node_idx, value in betweenness.items():
                if value > max_betweenness * 0.7 and node_idx not in articulation_points:
                    node_data = graph.graph.nodes[node_idx]
                    bridges.append({
                        "node_id": node_data.get("original_id", str(node_idx)),
                        "node_type": node_data.get("node_type", "unknown"),
                        "degree": undirected.degree(node_idx),
                        "betweenness": value,
                        "reason": "high_betweenness",
                    })

        except Exception as e:
            logger.warning(f"Error identifying bridge nodes: {e}")

        return bridges[:10]

    def _calculate_centrality_anomalies(
        self,
        subgraph,
        graph: HeterogeneousGraph,
    ) -> List[Dict[str, Any]]:
        """Find nodes with anomalous centrality measures."""
        import networkx as nx
        import statistics

        anomalies = []

        try:
            undirected = subgraph.to_undirected()

            # Calculate centrality measures
            degrees = dict(undirected.degree())
            betweenness = nx.betweenness_centrality(undirected)
            pagerank = nx.pagerank(undirected)

            # Find statistical outliers (using z-score)
            if len(degrees) > 3:
                mean_degree = statistics.mean(degrees.values())
                std_degree = statistics.stdev(degrees.values())

                mean_betweenness = statistics.mean(betweenness.values())
                std_betweenness = statistics.stdev(betweenness.values())

                for node_idx in undirected.nodes():
                    node_data = graph.graph.nodes[node_idx]
                    node_id = node_data.get("original_id", str(node_idx))
                    node_type = node_data.get("node_type", "unknown")

                    # Check for degree anomaly
                    degree = degrees[node_idx]
                    degree_z = (degree - mean_degree) / std_degree if std_degree > 0 else 0

                    # Check for betweenness anomaly
                    between_val = betweenness[node_idx]
                    betweenness_z = (between_val - mean_betweenness) / std_betweenness if std_betweenness > 0 else 0

                    if abs(degree_z) > 2 or abs(betweenness_z) > 2:
                        anomalies.append({
                            "node_id": node_id,
                            "node_type": node_type,
                            "degree": degree,
                            "degree_z_score": degree_z,
                            "betweenness": between_val,
                            "betweenness_z_score": betweenness_z,
                            "pagerank": pagerank[node_idx],
                        })

        except Exception as e:
            logger.warning(f"Error calculating centrality anomalies: {e}")

        return anomalies[:10]

    def _detect_communities(
        self,
        subgraph,
        graph: HeterogeneousGraph,
    ) -> List[Dict[str, Any]]:
        """Detect communities using Louvain algorithm."""
        communities = []

        try:
            import community as community_louvain

            undirected = subgraph.to_undirected()

            # Detect communities
            partition = community_louvain.best_partition(undirected)

            # Group nodes by community
            community_groups = {}
            for node_idx, community_id in partition.items():
                community_groups.setdefault(community_id, []).append(node_idx)

            # Build community info
            for comm_id, nodes in community_groups.items():
                if len(nodes) >= 2:  # Only significant communities
                    node_types = {}
                    for node_idx in nodes:
                        node_data = graph.graph.nodes[node_idx]
                        node_type = node_data.get("node_type", "unknown")
                        node_types[node_type] = node_types.get(node_type, 0) + 1

                    communities.append({
                        "community_id": comm_id,
                        "size": len(nodes),
                        "node_types": node_types,
                    })

            # Sort by size
            communities.sort(key=lambda x: x["size"], reverse=True)

        except ImportError:
            logger.debug("python-louvain not installed, skipping community detection")
        except Exception as e:
            logger.warning(f"Error detecting communities: {e}")

        return communities[:5]

    def _generate_summary(
        self,
        cliques: List[Dict[str, Any]],
        component: Dict[str, Any],
        bridge_nodes: List[Dict[str, Any]],
        centrality_anomalies: List[Dict[str, Any]],
        communities: List[Dict[str, Any]],
    ) -> str:
        """Generate a human-readable summary of the analysis."""
        parts = []

        # Component size
        size = component.get("size", 0)
        if size > 20:
            parts.append(f"Claim is part of a large connected network ({size} entities).")
        elif size > 5:
            parts.append(f"Claim is connected to {size} entities.")
        else:
            parts.append(f"Claim has limited connections ({size} entities).")

        # Cliques
        if cliques:
            max_clique = cliques[0]
            parts.append(
                f"Detected {len(cliques)} clique(s), "
                f"largest containing {max_clique['size']} members."
            )

        # Bridge nodes
        if bridge_nodes:
            parts.append(f"Found {len(bridge_nodes)} potential bridge node(s).")

        # Centrality anomalies
        if centrality_anomalies:
            parts.append(f"Identified {len(centrality_anomalies)} node(s) with anomalous centrality.")

        # Communities
        if communities:
            parts.append(f"Detected {len(communities)} distinct community/communities.")

        return " ".join(parts)


def create_network_analyst(**kwargs) -> NetworkAnalystAgent:
    """Factory function to create a NetworkAnalystAgent."""
    return NetworkAnalystAgent(**kwargs)
