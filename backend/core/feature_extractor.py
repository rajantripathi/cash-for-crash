"""
Graph Feature Extraction Module

Extracts graph-based features for fraud detection from heterogeneous graphs.
Features include centrality measures, community structure, structural patterns,
and neighborhood characteristics.
"""

import networkx as nx
from typing import Dict, List, Optional, Any, Tuple, Set
from collections import Counter
import logging

from backend.data.schema import NodeType, EdgeType
from backend.core.graph_builder import HeterogeneousGraph

logger = logging.getLogger(__name__)


class GraphFeatureExtractor:
    """
    Extracts graph-based features for fraud detection.

    Computes various network features for a given claim node including:
    - Centrality measures (degree, betweenness, PageRank)
    - Community features (component size, cliques, Louvain communities)
    - Structural features (clustering, cycles, core number)
    - Neighborhood features (neighbor counts by type)
    - Path features (shortest paths, cycle detection)

    Args:
        graph: The HeterogeneousGraph to extract features from
        compute_centrality: Whether to compute expensive centrality measures
        use_community_louvain: Whether to use Louvain community detection
    """

    def __init__(
        self,
        graph: HeterogeneousGraph,
        compute_centrality: bool = True,
        use_community_louvain: bool = False
    ):
        self.graph = graph
        self.compute_centrality = compute_centrality
        self.use_community_louvain = use_community_louvain

        # Cache for expensive computations
        self._centrality_cache: Optional[Dict[str, Dict[int, float]]] = None
        self._community_cache: Optional[Dict[int, int]] = None
        self._homogeneous_graph: Optional[nx.Graph] = None

        # Feature names for consistent output
        self.feature_names = self._get_feature_names()

    def _get_feature_names(self) -> List[str]:
        """Get list of all feature names that will be extracted."""
        return [
            # Centrality features
            "degree",
            "in_degree",
            "out_degree",
            "degree_centrality",
            "betweenness_centrality",
            "pagerank",
            "eigenvector_centrality",
            # Community features
            "component_size",
            "clique_size",
            "community_id",
            "community_size",
            # Structural features
            "clustering_coefficient",
            "core_number",
            "eccentricity",
            # Neighborhood features
            "neighbor_count",
            "neighbor_count_claim",
            "neighbor_count_driver",
            "neighbor_count_vehicle",
            "neighbor_count_location",
            "neighbor_count_repair_shop",
            "neighbor_count_witness",
            "second_order_neighbors",
            # Path features
            "avg_shortest_path_length",
            "cycles_involving_node",
            "is_articulation_point",
            # Claim-specific features
            "amount",
            "amount_normalized",
            "connected_to_high_fraud_shop",
            "shared_driver_count",
            "shared_vehicle_count",
            "shared_location_count",
        ]

    def extract_all_features(self, claim_id: str) -> Dict[str, float]:
        """
        Extract all features for a claim node.

        Args:
            claim_id: The claim ID to extract features for

        Returns:
            Dictionary mapping feature names to their computed values.
            Features that cannot be computed will have value 0.0.

        Raises:
            ValueError: If claim_id is not found in the graph
        """
        node_idx = self.graph.get_node_index(claim_id, NodeType.CLAIM)
        if node_idx is None:
            raise ValueError(f"Claim {claim_id} not found in graph")

        features: Dict[str, float] = {}

        # Extract all feature categories
        features.update(self._centrality_features(node_idx))
        features.update(self._community_features(node_idx))
        features.update(self._structural_features(node_idx))
        features.update(self._neighborhood_features(node_idx))
        features.update(self._path_features(node_idx))
        features.update(self._claim_specific_features(node_idx))

        # Ensure all feature names are present
        for name in self.feature_names:
            if name not in features:
                features[name] = 0.0

        return features

    def _centrality_features(self, node_idx: int) -> Dict[str, float]:
        """
        Extract centrality-based features for a node.

        Computes various centrality measures that indicate the importance
        of a node in the network.

        Args:
            node_idx: The global node index

        Returns:
            Dictionary of centrality feature names to values
        """
        features: Dict[str, float] = {}

        try:
            # Basic degree measures
            features["degree"] = float(self.graph.graph.degree(node_idx))
            features["in_degree"] = float(self.graph.graph.in_degree(node_idx))
            features["out_degree"] = float(self.graph.graph.out_degree(node_idx))

            # Degree centrality (normalized degree)
            n_nodes = self.graph.graph.number_of_nodes()
            if n_nodes > 1:
                features["degree_centrality"] = features["degree"] / (n_nodes - 1)
            else:
                features["degree_centrality"] = 0.0

            if self.compute_centrality:
                # Use cached values if available
                if self._centrality_cache is None:
                    self._compute_centrality_measures()

                if self._centrality_cache:
                    features["betweenness_centrality"] = self._centrality_cache.get(
                        "betweenness", {}
                    ).get(node_idx, 0.0)
                    features["pagerank"] = self._centrality_cache.get(
                        "pagerank", {}
                    ).get(node_idx, 0.0)
                    features["eigenvector_centrality"] = self._centrality_cache.get(
                        "eigenvector", {}
                    ).get(node_idx, 0.0)
                else:
                    features["betweenness_centrality"] = 0.0
                    features["pagerank"] = 0.0
                    features["eigenvector_centrality"] = 0.0
            else:
                features["betweenness_centrality"] = 0.0
                features["pagerank"] = 0.0
                features["eigenvector_centrality"] = 0.0

        except Exception as e:
            logger.warning(f"Error computing centrality features for node {node_idx}: {e}")
            # Set default values on error
            features.update({
                "degree": 0.0,
                "in_degree": 0.0,
                "out_degree": 0.0,
                "degree_centrality": 0.0,
                "betweenness_centrality": 0.0,
                "pagerank": 0.0,
                "eigenvector_centrality": 0.0,
            })

        return features

    def _compute_centrality_measures(self):
        """
        Compute and cache expensive centrality measures for all nodes.

        This is done once per extractor instance to avoid redundant
        computation when extracting features for multiple nodes.
        """
        try:
            # Convert to homogeneous graph for centrality computation
            if self._homogeneous_graph is None:
                self._homogeneous_graph = self.graph.to_homogeneous()

            G = self._homogeneous_graph

            # Betweenness centrality (normalized)
            betweenness = nx.betweenness_centrality(G, normalized=True)

            # PageRank
            pagerank = nx.pagerank(G, alpha=0.85)

            # Eigenvector centrality (may not converge for all graphs)
            try:
                eigenvector = nx.eigenvector_centrality(G, max_iter=1000)
            except nx.PowerIterationFailedConvergence:
                logger.warning("Eigenvector centrality failed to converge")
                eigenvector = {}

            self._centrality_cache = {
                "betweenness": betweenness,
                "pagerank": pagerank,
                "eigenvector": eigenvector,
            }

        except Exception as e:
            logger.error(f"Error computing centrality measures: {e}")
            self._centrality_cache = None

    def _community_features(self, node_idx: int) -> Dict[str, float]:
        """
        Extract community-based features for a node.

        Analyzes the connected components, cliques, and community structure
        around the node.

        Args:
            node_idx: The global node index

        Returns:
            Dictionary of community feature names to values
        """
        features: Dict[str, float] = {}

        try:
            if self._homogeneous_graph is None:
                self._homogeneous_graph = self.graph.to_homogeneous()

            G = self._homogeneous_graph

            # Get the connected component containing this node
            if node_idx in G:
                component = nx.node_connected_component(G, node_idx)
                features["component_size"] = float(len(component))

                # Find maximal clique containing this node
                cliques = list(nx.find_cliques(G.subgraph(component)))
                cliques_with_node = [c for c in cliques if node_idx in c]
                if cliques_with_node:
                    features["clique_size"] = float(max(len(c) for c in cliques_with_node))
                else:
                    features["clique_size"] = 1.0
            else:
                features["component_size"] = 1.0
                features["clique_size"] = 1.0

            # Louvain community detection (optional, expensive)
            if self.use_community_louvain:
                if self._community_cache is None:
                    self._compute_communities()

                if self._community_cache and node_idx in self._community_cache:
                    comm_id = self._community_cache[node_idx]
                    features["community_id"] = float(comm_id)
                    features["community_size"] = float(
                        list(self._community_cache.values()).count(comm_id)
                    )
                else:
                    features["community_id"] = -1.0
                    features["community_size"] = 1.0
            else:
                features["community_id"] = -1.0
                features["community_size"] = 1.0

        except Exception as e:
            logger.warning(f"Error computing community features for node {node_idx}: {e}")
            features.update({
                "component_size": 1.0,
                "clique_size": 1.0,
                "community_id": -1.0,
                "community_size": 1.0,
            })

        return features

    def _compute_communities(self):
        """Compute and cache Louvain communities for all nodes."""
        try:
            import community as community_louvain

            if self._homogeneous_graph is None:
                self._homogeneous_graph = self.graph.to_homogeneous()

            self._community_cache = community_louvain.best_partition(
                self._homogeneous_graph
            )

        except ImportError:
            logger.warning("python-community-louvain not installed, skipping community detection")
            self._community_cache = None
        except Exception as e:
            logger.error(f"Error computing communities: {e}")
            self._community_cache = None

    def _structural_features(self, node_idx: int) -> Dict[str, float]:
        """
        Extract structural features for a node.

        Computes graph-theoretic properties related to the local structure
        around the node.

        Args:
            node_idx: The global node index

        Returns:
            Dictionary of structural feature names to values
        """
        features: Dict[str, float] = {}

        try:
            if self._homogeneous_graph is None:
                self._homogeneous_graph = self.graph.to_homogeneous()

            G = self._homogeneous_graph

            if node_idx in G:
                # Clustering coefficient (transitivity)
                features["clustering_coefficient"] = nx.clustering(G, node_idx)

                # Core number (k-core decomposition)
                core_numbers = nx.core_number(G)
                features["core_number"] = float(core_numbers.get(node_idx, 0))

                # Eccentricity (max shortest path to any other node)
                if G.number_of_nodes() > 1:
                    try:
                        features["eccentricity"] = nx.eccentricity(G, node_idx)
                    except nx.NetworkXError:
                        # Node not in largest component
                        features["eccentricity"] = -1.0
                else:
                    features["eccentricity"] = 0.0
            else:
                features["clustering_coefficient"] = 0.0
                features["core_number"] = 0.0
                features["eccentricity"] = -1.0

        except Exception as e:
            logger.warning(f"Error computing structural features for node {node_idx}: {e}")
            features.update({
                "clustering_coefficient": 0.0,
                "core_number": 0.0,
                "eccentricity": -1.0,
            })

        return features

    def _neighborhood_features(self, node_idx: int) -> Dict[str, float]:
        """
        Extract neighborhood-based features for a node.

        Analyzes the immediate and extended neighborhood of the node,
        categorized by node types.

        Args:
            node_idx: The global node index

        Returns:
            Dictionary of neighborhood feature names to values
        """
        features: Dict[str, float] = {}

        try:
            # Get immediate neighbors by edge type
            neighbors_by_type: Dict[str, Set[int]] = {
                NodeType.CLAIM.value: set(),
                NodeType.DRIVER.value: set(),
                NodeType.VEHICLE.value: set(),
                NodeType.LOCATION.value: set(),
                NodeType.REPAIR_SHOP.value: set(),
                NodeType.WITNESS.value: set(),
            }

            # Outgoing neighbors
            for _, target, key in self.graph.graph.out_edges(node_idx, keys=True):
                edge_data = self.graph.graph.edges[node_idx, target, key]
                target_data = self.graph.graph.nodes[target]
                node_type = target_data.get("node_type")
                if node_type in neighbors_by_type:
                    neighbors_by_type[node_type].add(target)

            # Incoming neighbors
            for source, _, key in self.graph.graph.in_edges(node_idx, keys=True):
                source_data = self.graph.graph.nodes[source]
                node_type = source_data.get("node_type")
                if node_type in neighbors_by_type:
                    neighbors_by_type[node_type].add(source)

            # Total neighbor count
            total_neighbors = sum(len(s) for s in neighbors_by_type.values())
            features["neighbor_count"] = float(total_neighbors)

            # Neighbor counts by type
            features["neighbor_count_claim"] = float(
                len(neighbors_by_type[NodeType.CLAIM.value])
            )
            features["neighbor_count_driver"] = float(
                len(neighbors_by_type[NodeType.DRIVER.value])
            )
            features["neighbor_count_vehicle"] = float(
                len(neighbors_by_type[NodeType.VEHICLE.value])
            )
            features["neighbor_count_location"] = float(
                len(neighbors_by_type[NodeType.LOCATION.value])
            )
            features["neighbor_count_repair_shop"] = float(
                len(neighbors_by_type[NodeType.REPAIR_SHOP.value])
            )
            features["neighbor_count_witness"] = float(
                len(neighbors_by_type[NodeType.WITNESS.value])
            )

            # Second-order neighbors (neighbors of neighbors)
            second_order = set()
            for neighbor in list(neighbors_by_type.values()):
                for n in neighbor:
                    for _, nn, _ in self.graph.graph.out_edges(n):
                        if nn != node_idx:
                            second_order.add(nn)
                    for nn, _, _ in self.graph.graph.in_edges(n):
                        if nn != node_idx:
                            second_order.add(nn)
            features["second_order_neighbors"] = float(len(second_order))

        except Exception as e:
            logger.warning(f"Error computing neighborhood features for node {node_idx}: {e}")
            features.update({
                "neighbor_count": 0.0,
                "neighbor_count_claim": 0.0,
                "neighbor_count_driver": 0.0,
                "neighbor_count_vehicle": 0.0,
                "neighbor_count_location": 0.0,
                "neighbor_count_repair_shop": 0.0,
                "neighbor_count_witness": 0.0,
                "second_order_neighbors": 0.0,
            })

        return features

    def _path_features(self, node_idx: int) -> Dict[str, float]:
        """
        Extract path-based features for a node.

        Analyzes shortest paths and cycles involving the node.

        Args:
            node_idx: The global node index

        Returns:
            Dictionary of path feature names to values
        """
        features: Dict[str, float] = {}

        try:
            if self._homogeneous_graph is None:
                self._homogeneous_graph = self.graph.to_homogeneous()

            G = self._homogeneous_graph

            if node_idx in G and G.number_of_nodes() > 1:
                # Average shortest path length to all other nodes
                try:
                    path_lengths = nx.single_source_shortest_path_length(G, node_idx)
                    if path_lengths:
                        features["avg_shortest_path_length"] = float(
                            sum(path_lengths.values()) / len(path_lengths)
                        )
                    else:
                        features["avg_shortest_path_length"] = 0.0
                except nx.NetworkXError:
                    features["avg_shortest_path_length"] = -1.0

                # Check if node is an articulation point (removal disconnects graph)
                if nx.is_connected(G):
                    features["is_articulation_point"] = float(
                        node_idx in set(nx.articulation_points(G))
                    )
                else:
                    features["is_articulation_point"] = 0.0

                # Count cycles involving this node (simple cycles of length 3-6)
                cycles = list(nx.simple_cycles(G.to_directed()))
                cycles_with_node = sum(1 for c in cycles if node_idx in c and 3 <= len(c) <= 6)
                features["cycles_involving_node"] = float(cycles_with_node)
            else:
                features["avg_shortest_path_length"] = 0.0
                features["is_articulation_point"] = 0.0
                features["cycles_involving_node"] = 0.0

        except Exception as e:
            logger.warning(f"Error computing path features for node {node_idx}: {e}")
            features.update({
                "avg_shortest_path_length": 0.0,
                "is_articulation_point": 0.0,
                "cycles_involving_node": 0.0,
            })

        return features

    def _claim_specific_features(self, node_idx: int) -> Dict[str, float]:
        """
        Extract claim-specific features.

        Computes features specific to claim nodes including amount normalization
        and connection patterns to high-risk entities.

        Args:
            node_idx: The global node index

        Returns:
            Dictionary of claim-specific feature names to values
        """
        features: Dict[str, float] = {}

        try:
            node_data = self.graph.graph.nodes[node_idx]

            # Claim amount features
            amount = float(node_data.get("amount", 0))
            features["amount"] = amount

            # Normalize amount (z-score normalization would be done at batch level)
            # For now, use log transform
            if amount > 0:
                features["amount_normalized"] = float(np.log1p(amount))
            else:
                features["amount_normalized"] = 0.0

            # Check connection to high-fraud repair shops
            high_fraud_shops = 0
            for _, target, key in self.graph.graph.out_edges(node_idx, keys=True):
                edge_data = self.graph.graph.edges[node_idx, target, key]
                if edge_data.get("edge_type") == EdgeType.ASSIGNED_TO.value:
                    target_data = self.graph.graph.nodes[target]
                    fraud_rate = float(target_data.get("fraud_rate", 0))
                    if fraud_rate > 0.3:  # Threshold for high fraud rate
                        high_fraud_shops += 1

            features["connected_to_high_fraud_shop"] = float(min(high_fraud_shops, 1))

            # Count shared entities (indicating potential fraud rings)
            shared_counts = self._count_shared_entities(node_idx)
            features["shared_driver_count"] = float(shared_counts["driver"])
            features["shared_vehicle_count"] = float(shared_counts["vehicle"])
            features["shared_location_count"] = float(shared_counts["location"])

        except Exception as e:
            logger.warning(f"Error computing claim features for node {node_idx}: {e}")
            features.update({
                "amount": 0.0,
                "amount_normalized": 0.0,
                "connected_to_high_fraud_shop": 0.0,
                "shared_driver_count": 0.0,
                "shared_vehicle_count": 0.0,
                "shared_location_count": 0.0,
            })

        return features

    def _count_shared_entities(self, node_idx: int) -> Dict[str, int]:
        """
        Count how many other claims share related entities.

        High counts of shared entities may indicate fraud rings.

        Args:
            node_idx: The global node index

        Returns:
            Dictionary with counts of shared drivers, vehicles, and locations
        """
        shared = {"driver": 0, "vehicle": 0, "location": 0}

        try:
            # Get connected entities
            drivers = set()
            vehicles = set()
            locations = set()

            for _, target, key in self.graph.graph.out_edges(node_idx, keys=True):
                edge_data = self.graph.graph.edges[node_idx, target, key]
                target_data = self.graph.graph.nodes[target]
                node_type = target_data.get("node_type")

                if node_type == NodeType.DRIVER.value:
                    drivers.add(target)
                elif node_type == NodeType.VEHICLE.value:
                    vehicles.add(target)
                elif node_type == NodeType.LOCATION.value:
                    locations.add(target)

            # For each entity, count how many other claims are connected
            for driver_idx in drivers:
                for source, _, key in self.graph.graph.in_edges(driver_idx, keys=True):
                    if source != node_idx:
                        source_data = self.graph.graph.nodes[source]
                        if source_data.get("node_type") == NodeType.CLAIM.value:
                            shared["driver"] += 1

            for vehicle_idx in vehicles:
                for source, _, key in self.graph.graph.in_edges(vehicle_idx, keys=True):
                    if source != node_idx:
                        source_data = self.graph.graph.nodes[source]
                        if source_data.get("node_type") == NodeType.CLAIM.value:
                            shared["vehicle"] += 1

            for location_idx in locations:
                for source, _, key in self.graph.graph.in_edges(location_idx, keys=True):
                    if source != node_idx:
                        source_data = self.graph.graph.nodes[source]
                        if source_data.get("node_type") == NodeType.CLAIM.value:
                            shared["location"] += 1

        except Exception as e:
            logger.warning(f"Error counting shared entities for node {node_idx}: {e}")

        return shared


class FeatureAggregator:
    """
    Aggregates features for multiple claims in batch.

    Provides efficient batch processing for feature extraction with
    optional normalization and matrix formatting for ML models.

    Args:
        graph: The HeterogeneousGraph to extract features from
        normalize_features: Whether to normalize features (z-score)
        compute_centrality: Whether to compute expensive centrality measures
    """

    def __init__(
        self,
        graph: HeterogeneousGraph,
        normalize_features: bool = True,
        compute_centrality: bool = True
    ):
        self.graph = graph
        self.normalize_features = normalize_features
        self.compute_centrality = compute_centrality

        # Feature statistics for normalization
        self.feature_stats: Dict[str, Dict[str, float]] = {}

    def extract_batch_features(
        self,
        claim_ids: List[str]
    ) -> Dict[str, Dict[str, float]]:
        """
        Extract features for multiple claims.

        Args:
            claim_ids: List of claim IDs to extract features for

        Returns:
            Dictionary mapping claim_id to feature dictionaries

        Raises:
            ValueError: If no valid claim IDs are provided
        """
        if not claim_ids:
            raise ValueError("claim_ids cannot be empty")

        # Create a single extractor (shared cache for efficiency)
        extractor = GraphFeatureExtractor(
            self.graph,
            compute_centrality=self.compute_centrality
        )

        # Extract features for all claims
        features_dict: Dict[str, Dict[str, float]] = {}
        for claim_id in claim_ids:
            try:
                features = extractor.extract_all_features(claim_id)
                features_dict[claim_id] = features
            except ValueError as e:
                logger.warning(f"Could not extract features for {claim_id}: {e}")
                features_dict[claim_id] = {
                    name: 0.0 for name in extractor.feature_names
                }

        # Compute normalization statistics if needed
        if self.normalize_features and features_dict:
            self._compute_feature_stats(features_dict)
            # Apply normalization
            for claim_id in features_dict:
                features_dict[claim_id] = self._normalize_features(
                    features_dict[claim_id]
                )

        return features_dict

    def get_feature_matrix(
        self,
        claim_ids: List[str],
        feature_names: Optional[List[str]] = None
    ) -> Tuple[List[List[float]], List[str]]:
        """
        Get feature matrix in ML-ready format.

        Args:
            claim_ids: List of claim IDs to extract features for
            feature_names: Specific feature names to include (None for all)

        Returns:
            Tuple of (feature_matrix, feature_names)
            - feature_matrix: List of feature vectors (one per claim)
            - feature_names: List of feature names in column order
        """
        features_dict = self.extract_batch_features(claim_ids)

        if not features_dict:
            return [], []

        # Determine feature names
        if feature_names is None:
            # Use all feature names from first claim
            feature_names = list(next(iter(features_dict.values())).keys())

        # Build feature matrix
        feature_matrix = []
        for claim_id in claim_ids:
            if claim_id in features_dict:
                vector = [features_dict[claim_id].get(name, 0.0) for name in feature_names]
                feature_matrix.append(vector)
            else:
                # Handle missing claim with zero vector
                feature_matrix.append([0.0] * len(feature_names))

        return feature_matrix, feature_names

    def _compute_feature_stats(self, features_dict: Dict[str, Dict[str, float]]):
        """Compute mean and std for normalization."""
        # Collect all values for each feature
        feature_values: Dict[str, List[float]] = {}
        for features in features_dict.values():
            for name, value in features.items():
                feature_values.setdefault(name, []).append(value)

        # Compute statistics
        self.feature_stats = {}
        for name, values in feature_values.items():
            import statistics
            self.feature_stats[name] = {
                "mean": statistics.mean(values) if values else 0.0,
                "std": statistics.stdev(values) if len(values) > 1 else 1.0,
            }
            # Avoid division by zero
            if self.feature_stats[name]["std"] == 0:
                self.feature_stats[name]["std"] = 1.0

    def _normalize_features(self, features: Dict[str, float]) -> Dict[str, float]:
        """Apply z-score normalization to features."""
        normalized = {}
        for name, value in features.items():
            if name in self.feature_stats:
                stats = self.feature_stats[name]
                normalized[name] = (value - stats["mean"]) / stats["std"]
            else:
                normalized[name] = value
        return normalized


class GraphStatistics:
    """
    Computes global and local graph statistics for anomaly detection.

    Provides summary statistics about the graph structure and can
    identify nodes that deviate significantly from normal patterns.

    Args:
        graph: The HeterogeneousGraph to analyze
    """

    def __init__(self, graph: HeterogeneousGraph):
        self.graph = graph
        self._cached_stats: Optional[Dict[str, Any]] = None

    def global_statistics(self) -> Dict[str, Any]:
        """
        Compute graph-level statistics.

        Returns:
            Dictionary containing various graph-level metrics including:
            - node counts by type
            - edge counts by type
            - density, connected components
            - average clustering, diameter
        """
        try:
            G_homogeneous = self.graph.to_homogeneous()

            stats = {
                # Node counts
                "total_nodes": self.graph.graph.number_of_nodes(),
                "nodes_by_type": {
                    nt.value: len(indices)
                    for nt, indices in self.graph.node_indices.items()
                },
                # Edge counts
                "total_edges": self.graph.graph.number_of_edges(),
                # Graph density
                "density": nx.density(G_homogeneous),
                # Connected components
                "connected_components": nx.number_connected_components(G_homogeneous),
                # Average clustering
                "avg_clustering": nx.average_clustering(G_homogeneous),
            }

            # Diameter (only if graph is connected)
            if nx.is_connected(G_homogeneous):
                stats["diameter"] = nx.diameter(G_homogeneous)
                stats["avg_shortest_path"] = nx.average_shortest_path_length(G_homogeneous)
            else:
                stats["diameter"] = None
                stats["avg_shortest_path"] = None

            # Degree distribution
            degrees = [d for _, d in G_homogeneous.degree()]
            if degrees:
                import statistics
                stats["degree_stats"] = {
                    "min": min(degrees),
                    "max": max(degrees),
                    "mean": statistics.mean(degrees),
                    "median": statistics.median(degrees),
                }
            else:
                stats["degree_stats"] = None

            return stats

        except Exception as e:
            logger.error(f"Error computing global statistics: {e}")
            return {}

    def component_statistics(self) -> List[Dict[str, Any]]:
        """
        Compute statistics for each connected component.

        Returns:
            List of dictionaries, one per connected component, containing:
            - size, node types distribution
            - diameter, density
            - whether it's a potential fraud ring
        """
        try:
            G_homogeneous = self.graph.to_homogeneous()
            components = list(nx.connected_components(G_homogeneous))

            component_stats = []
            for i, component in enumerate(components):
                subgraph = G_homogeneous.subgraph(component)

                # Count node types
                node_types = Counter()
                for node_idx in component:
                    node_data = self.graph.graph.nodes[node_idx]
                    node_type = node_data.get("node_type", "unknown")
                    node_types[node_type] += 1

                stats = {
                    "component_id": i,
                    "size": len(component),
                    "node_types": dict(node_types),
                    "density": nx.density(subgraph),
                }

                # Additional stats for larger components
                if len(component) > 2:
                    stats["diameter"] = nx.diameter(subgraph)
                    stats["avg_clustering"] = nx.average_clustering(subgraph)

                    # Flag potential fraud rings (small, dense components)
                    if len(component) <= 20 and nx.density(subgraph) > 0.5:
                        stats["potential_fraud_ring"] = True
                    else:
                        stats["potential_fraud_ring"] = False

                component_stats.append(stats)

            # Sort by size descending
            component_stats.sort(key=lambda x: x["size"], reverse=True)

            return component_stats

        except Exception as e:
            logger.error(f"Error computing component statistics: {e}")
            return []

    def degree_distribution(self) -> Dict[str, Any]:
        """
        Compute degree distribution statistics.

        Returns:
            Dictionary with degree distribution metrics including:
            - histogram data
            - percentiles
            - outliers
        """
        try:
            G_homogeneous = self.graph.to_homogeneous()
            degrees = [d for _, d in G_homogeneous.degree()]

            if not degrees:
                return {}

            import statistics
            import numpy as np

            return {
                "count": len(degrees),
                "min": float(min(degrees)),
                "max": float(max(degrees)),
                "mean": float(statistics.mean(degrees)),
                "median": float(statistics.median(degrees)),
                "std": float(statistics.stdev(degrees)) if len(degrees) > 1 else 0.0,
                "percentiles": {
                    "25": float(np.percentile(degrees, 25)),
                    "50": float(np.percentile(degrees, 50)),
                    "75": float(np.percentile(degrees, 75)),
                    "90": float(np.percentile(degrees, 90)),
                    "95": float(np.percentile(degrees, 95)),
                    "99": float(np.percentile(degrees, 99)),
                },
            }

        except Exception as e:
            logger.error(f"Error computing degree distribution: {e}")
            return {}

    def detect_anomalies(
        self,
        threshold_std: float = 2.0
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Detect anomalous nodes based on feature deviations.

        A node is considered anomalous if its degree or other features
        deviate significantly from the graph average.

        Args:
            threshold_std: Number of standard deviations for anomaly threshold

        Returns:
            Dictionary with anomaly types mapping to lists of anomalous nodes
        """
        try:
            anomalies: Dict[str, List[Dict[str, Any]]] = {
                "high_degree": [],
                "low_degree": [],
                "high_betweenness": [],
                "isolated": [],
            }

            G_homogeneous = self.graph.to_homogeneous()

            if G_homogeneous.number_of_nodes() == 0:
                return anomalies

            # Compute degree statistics
            degrees = dict(G_homogeneous.degree())
            import statistics
            mean_degree = statistics.mean(degrees.values())
            std_degree = statistics.stdev(degrees.values()) if len(degrees) > 1 else 1.0

            # Compute betweenness for all nodes
            betweenness = nx.betweenness_centrality(G_homogeneous)
            mean_betweenness = statistics.mean(betweenness.values())
            std_betweenness = statistics.stdev(betweenness.values()) if len(betweenness) > 1 else 1.0

            for node_idx in G_homogeneous.nodes():
                node_data = self.graph.graph.nodes[node_idx]
                node_id = node_data.get("original_id", str(node_idx))
                node_type = node_data.get("node_type", "unknown")

                degree = degrees.get(node_idx, 0)
                between = betweenness.get(node_idx, 0)

                # High degree anomaly
                if degree > mean_degree + threshold_std * std_degree:
                    anomalies["high_degree"].append({
                        "node_id": node_id,
                        "node_type": node_type,
                        "degree": degree,
                        "z_score": (degree - mean_degree) / std_degree if std_degree > 0 else 0,
                    })

                # Low degree anomaly
                elif degree < max(1, mean_degree - threshold_std * std_degree):
                    anomalies["low_degree"].append({
                        "node_id": node_id,
                        "node_type": node_type,
                        "degree": degree,
                        "z_score": (degree - mean_degree) / std_degree if std_degree > 0 else 0,
                    })

                # High betweenness anomaly (bridge nodes)
                if between > mean_betweenness + threshold_std * std_betweenness:
                    anomalies["high_betweenness"].append({
                        "node_id": node_id,
                        "node_type": node_type,
                        "betweenness": between,
                        "z_score": (between - mean_betweenness) / std_betweenness if std_betweenness > 0 else 0,
                    })

                # Isolated nodes (degree 0 or 1)
                if degree <= 1:
                    anomalies["isolated"].append({
                        "node_id": node_id,
                        "node_type": node_type,
                        "degree": degree,
                    })

            return anomalies

        except Exception as e:
            logger.error(f"Error detecting anomalies: {e}")
            return {
                "high_degree": [],
                "low_degree": [],
                "high_betweenness": [],
                "isolated": [],
            }


# Import numpy for log transform in claim features
import numpy as np
