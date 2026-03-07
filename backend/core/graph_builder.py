"""
Graph Builder Module

Constructs heterogeneous graphs from claim data for fraud detection.
Handles implicit link generation and graph persistence.
"""

import networkx as nx
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import numpy as np

from backend.data.schema import (
    ClaimNode, DriverNode, VehicleNode, LocationNode,
    RepairShopNode, WitnessNode, GraphEdge, NodeType, EdgeType,
    ClaimType, ClaimStatus, hash_sensitive_value, geohash_encode
)


class HeterogeneousGraph:
    """
    Heterogeneous graph for insurance fraud detection.

    Stores multiple node types and edge types with support for
    implicit link generation based on attribute similarity.
    """

    def __init__(self):
        # Use MultiDiGraph for heterogeneous graph (multiple edge types, directed)
        self.graph = nx.MultiDiGraph()
        self.node_indices: Dict[NodeType, Dict[str, int]] = {
            nt: {} for nt in NodeType
        }
        self.global_node_counter = 0

    def add_node(
        self,
        node_id: str,
        node_type: NodeType,
        **attributes
    ) -> int:
        """Add a node to the graph and return its global index."""
        if node_id in self.node_indices[node_type]:
            return self.node_indices[node_type][node_id]

        # Schema dataclasses already carry node_type; normalize it here so the
        # graph insertion path has a single source of truth.
        attributes.pop("node_type", None)

        # Create composite key for heterogeneous graph
        composite_id = f"{node_type.value}:{node_id}"
        global_idx = self.global_node_counter
        self.global_node_counter += 1

        self.graph.add_node(
            global_idx,
            node_id=composite_id,
            original_id=node_id,
            node_type=node_type.value,
            **attributes
        )
        self.node_indices[node_type][node_id] = global_idx
        return global_idx

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        source_type: NodeType,
        target_type: NodeType,
        edge_type: EdgeType,
        weight: float = 1.0,
        **attributes
    ):
        """Add a directed edge between two nodes."""
        if source_id not in self.node_indices[source_type]:
            return
        if target_id not in self.node_indices[target_type]:
            return

        source_idx = self.node_indices[source_type][source_id]
        target_idx = self.node_indices[target_type][target_id]

        self.graph.add_edge(
            source_idx,
            target_idx,
            edge_type=edge_type.value,
            weight=weight,
            **attributes
        )

    def get_node_index(self, node_id: str, node_type: NodeType) -> Optional[int]:
        """Get the global index for a node."""
        return self.node_indices[node_type].get(node_id)

    def get_neighbors(
        self,
        node_id: str,
        node_type: NodeType,
        edge_type: Optional[EdgeType] = None
    ) -> List[int]:
        """Get neighbors of a node, optionally filtered by edge type."""
        idx = self.get_node_index(node_id, node_type)
        if idx is None:
            return []

        neighbors = []
        for _, target, key in self.graph.out_edges(idx, keys=True):
            if edge_type is None:
                neighbors.append(target)
            else:
                edge_data = self.graph.edges[idx, target, key]
                if edge_data.get("edge_type") == edge_type.value:
                    neighbors.append(target)
        return neighbors

    def get_subgraph(
        self,
        center_id: str,
        center_type: NodeType,
        hops: int = 2
    ) -> nx.MultiDiGraph:
        """Extract a k-hop subgraph around a center node."""
        center_idx = self.get_node_index(center_id, center_type)
        if center_idx is None:
            return nx.MultiDiGraph()

        # BFS to collect nodes within k hops
        visited = {center_idx}
        frontier = {center_idx}

        for _ in range(hops):
            next_frontier = set()
            for node in frontier:
                for _, neighbor in self.graph.out_edges(node):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.add(neighbor)
                for neighbor, _ in self.graph.in_edges(node):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.add(neighbor)
            frontier = next_frontier

        return self.graph.subgraph(visited).copy()

    def to_homogeneous(self) -> nx.Graph:
        """Convert to homogeneous graph for certain algorithms."""
        return self.graph.to_undirected()


class GraphBuilder:
    """
    Builds fraud detection graphs from claim data.

    Handles:
    - Node and edge creation from structured data
    - Implicit link generation based on similarity
    - Privacy-preserving entity hashing
    """

    def __init__(
        self,
        enable_implicit_links: bool = True,
        implicit_threshold: float = 0.7,
        max_graph_size: int = 1_000_000
    ):
        self.graph = HeterogeneousGraph()
        self.enable_implicit_links = enable_implicit_links
        self.implicit_threshold = implicit_threshold
        self.max_graph_size = max_graph_size

        # Cache for similarity computation
        self._shop_similarity_cache: Dict[Tuple[str, str], float] = {}

    def add_claim(self, claim_data: Dict[str, Any]) -> str:
        """
        Add a claim and all its related entities to the graph.

        Args:
            claim_data: Dictionary containing claim information

        Returns:
            The claim_id
        """
        claim_id = claim_data.get("claim_id") or claim_data.get("id")
        if not claim_id:
            raise ValueError("Claim must have a claim_id")

        # Check if claim already exists
        if claim_id in self.graph.node_indices[NodeType.CLAIM]:
            return claim_id

        # Create claim node
        claim_node = ClaimNode(
            claim_id=claim_id,
            policy_number=claim_data.get("policy_number", ""),
            claim_date=self._parse_date(claim_data.get("claim_date")),
            reported_date=self._parse_date(claim_data.get("reported_date")),
            claim_type=ClaimType(claim_data.get("claim_type", "other")),
            status=ClaimStatus(claim_data.get("status", "pending")),
            amount=float(claim_data.get("amount", 0)),
            estimated_damage=float(claim_data.get("estimated_damage", 0)),
        )

        # Add claim to graph
        self.graph.add_node(
            claim_id,
            NodeType.CLAIM,
            **self._node_attributes(claim_node.to_dict()),
        )

        # Add and connect driver
        if claim_data.get("driver"):
            self._add_driver(claim_id, claim_data["driver"])

        # Add and connect vehicle
        if claim_data.get("vehicle"):
            self._add_vehicle(claim_id, claim_data["vehicle"])

        # Add and connect location
        if claim_data.get("location"):
            self._add_location(claim_id, claim_data["location"])

        # Add and connect repair shop
        if claim_data.get("repair_shop"):
            self._add_repair_shop(claim_id, claim_data["repair_shop"])

        # Add witnesses
        for witness in claim_data.get("witnesses", []):
            self._add_witness(claim_id, witness)

        return claim_id

    def _add_driver(self, claim_id: str, driver_data: Dict[str, Any]):
        """Add a driver and connect to claim."""
        driver_id = driver_data.get("driver_id") or driver_data.get("id")
        if not driver_id:
            driver_id = hash_sensitive_value(
                str(driver_data.get("license_number", "")),
                salt="driver"
            )

        driver_node = DriverNode(
            driver_id=driver_id,
            age=driver_data.get("age"),
            license_hash=hash_sensitive_value(
                str(driver_data.get("license_number", ""))
            ),
            risk_score=float(driver_data.get("risk_score", 0)),
            claims_count=int(driver_data.get("claims_count", 0)),
        )

        self.graph.add_node(
            driver_id,
            NodeType.DRIVER,
            **self._node_attributes(driver_node.to_dict()),
        )
        self.graph.add_edge(claim_id, driver_id, NodeType.CLAIM, NodeType.DRIVER, EdgeType.FILED_BY)

    def _add_vehicle(self, claim_id: str, vehicle_data: Dict[str, Any]):
        """Add a vehicle and connect to claim."""
        vehicle_id = vehicle_data.get("vehicle_id") or hash_sensitive_value(
            str(vehicle_data.get("vin", "")),
            salt="vehicle"
        )

        vehicle_node = VehicleNode(
            vehicle_id=vehicle_id,
            vin_hash=hash_sensitive_value(str(vehicle_data.get("vin", ""))),
            make=vehicle_data.get("make"),
            model=vehicle_data.get("model"),
            year=vehicle_data.get("year"),
            category=vehicle_data.get("category"),
        )

        self.graph.add_node(
            vehicle_id,
            NodeType.VEHICLE,
            **self._node_attributes(vehicle_node.to_dict()),
        )
        self.graph.add_edge(claim_id, vehicle_id, NodeType.CLAIM, NodeType.VEHICLE, EdgeType.INVOLVED)

        # Connect driver to vehicle if driver exists
        driver_idx = self.graph.get_node_index(claim_id, NodeType.CLAIM)
        if driver_idx is not None:
            for _, neighbor, edge_data in self.graph.graph.out_edges(driver_idx, data=True):
                if edge_data.get("edge_type") == EdgeType.FILED_BY.value:
                    neighbor_node = self.graph.graph.nodes[neighbor]
                    if neighbor_node["node_type"] == NodeType.DRIVER.value:
                        driver_id = neighbor_node["original_id"]
                        self.graph.add_edge(
                            driver_id, vehicle_id,
                            NodeType.DRIVER, NodeType.VEHICLE, EdgeType.OWNS
                        )
                        break

    def _add_location(self, claim_id: str, location_data: Dict[str, Any]):
        """Add a location and connect to claim."""
        lat = location_data.get("latitude")
        lon = location_data.get("longitude")

        # Use geohash for privacy-preserving location grouping
        geohash = None
        if lat is not None and lon is not None:
            geohash = geohash_encode(float(lat), float(lon), precision=6)

        location_id = geohash or location_data.get("location_id") or "unknown"

        location_node = LocationNode(
            location_id=location_id,
            latitude=float(lat) if lat else None,
            longitude=float(lon) if lon else None,
            geohash=geohash,
            city=location_data.get("city"),
            state=location_data.get("state"),
            zip_code=location_data.get("zip_code"),
        )

        self.graph.add_node(
            location_id,
            NodeType.LOCATION,
            **self._node_attributes(location_node.to_dict()),
        )
        self.graph.add_edge(claim_id, location_id, NodeType.CLAIM, NodeType.LOCATION, EdgeType.OCCURRED_AT)

    def _add_repair_shop(self, claim_id: str, shop_data: Dict[str, Any]):
        """Add a repair shop and connect to claim."""
        shop_id = shop_data.get("shop_id") or hash_sensitive_value(
            shop_data.get("name", "") + shop_data.get("address", ""),
            salt="shop"
        )

        shop_node = RepairShopNode(
            shop_id=shop_id,
            name_hash=hash_sensitive_value(shop_data.get("name", "")),
            address=shop_data.get("address"),
            city=shop_data.get("city"),
            state=shop_data.get("state"),
            tier=shop_data.get("tier", "unknown"),
        )

        self.graph.add_node(
            shop_id,
            NodeType.REPAIR_SHOP,
            **self._node_attributes(shop_node.to_dict()),
        )
        self.graph.add_edge(claim_id, shop_id, NodeType.CLAIM, NodeType.REPAIR_SHOP, EdgeType.ASSIGNED_TO)

    def _add_witness(self, claim_id: str, witness_data: Dict[str, Any]):
        """Add a witness and connect to claim."""
        witness_id = witness_data.get("witness_id") or hash_sensitive_value(
            str(witness_data.get("contact_info", "")),
            salt="witness"
        )

        witness_node = WitnessNode(
            witness_id=witness_id,
            contact_hash=hash_sensitive_value(str(witness_data.get("contact_info", ""))),
            relationship=witness_data.get("relationship"),
        )

        self.graph.add_node(
            witness_id,
            NodeType.WITNESS,
            **self._node_attributes(witness_node.to_dict()),
        )
        self.graph.add_edge(claim_id, witness_id, NodeType.CLAIM, NodeType.WITNESS, EdgeType.REPORTED_BY)

    @staticmethod
    def _node_attributes(attributes: Dict[str, Any]) -> Dict[str, Any]:
        """Strip graph-managed keys from schema dictionaries before insertion."""
        normalized = dict(attributes)
        normalized.pop("node_type", None)
        return normalized

    def generate_implicit_links(self):
        """
        Generate implicit links based on similarity between entities.

        Creates edges between:
        - Repair shops with similar characteristics
        - Locations in proximity (using geohash proximity)
        - Vehicles of same category/year range
        """
        if not self.enable_implicit_links:
            return

        # Repair shop similarity
        self._link_similar_shops()

        # Location proximity
        self._link_nearby_locations()

        # Vehicle similarity
        self._link_similar_vehicles()

    def _link_similar_shops(self):
        """Link repair shops that may be part of the same network."""
        shops = [
            (nid, data)
            for nid, data in self.graph.graph.nodes(data=True)
            if data.get("node_type") == NodeType.REPAIR_SHOP.value
        ]

        for i, (idx1, shop1) in enumerate(shops):
            for idx2, shop2 in shops[i+1:]:
                similarity = self._shop_similarity(shop1, shop2)
                if similarity >= self.implicit_threshold:
                    self.graph.graph.add_edge(
                        idx1, idx2,
                        edge_type=EdgeType.SIMILAR_SHOP.value,
                        weight=similarity
                    )

    def _shop_similarity(self, shop1: Dict, shop2: Dict) -> float:
        """Calculate similarity score between two repair shops."""
        cache_key = (shop1["shop_id"], shop2["shop_id"])
        if cache_key in self._shop_similarity_cache:
            return self._shop_similarity_cache[cache_key]

        score = 0.0

        # City match
        if shop1.get("city") and shop1.get("city") == shop2.get("city"):
            score += 0.3

        # State match
        if shop1.get("state") and shop1.get("state") == shop2.get("state"):
            score += 0.2

        # Tier similarity (lower tier difference = higher similarity)
        tier1 = shop1.get("tier", "C")
        tier2 = shop2.get("tier", "C")
        if tier1 == tier2:
            score += 0.3

        # Claims count similarity
        count1 = shop1.get("claims_count", 0)
        count2 = shop2.get("claims_count", 0)
        if count1 > 0 and count2 > 0:
            max_count = max(count1, count2)
            similarity = 1 - abs(count1 - count2) / max_count
            score += 0.2 * similarity

        self._shop_similarity_cache[cache_key] = score
        return score

    def _link_nearby_locations(self):
        """Link locations that are in proximity using geohash."""
        locations = [
            (nid, data)
            for nid, data in self.graph.graph.nodes(data=True)
            if data.get("node_type") == NodeType.LOCATION.value
        ]

        # Group by geohash prefix (precision 4 = ~20km)
        prefix_groups: Dict[str, List[int]] = {}
        for idx, loc in locations:
            geohash = loc.get("geohash", "")
            if geohash:
                prefix = geohash[:4]
                prefix_groups.setdefault(prefix, []).append(idx)

        # Link locations in same geographic area
        for prefix, indices in prefix_groups.items():
            if len(indices) > 1:
                for i, idx1 in enumerate(indices):
                    for idx2 in indices[i+1:]:
                        self.graph.graph.add_edge(
                            idx1, idx2,
                            edge_type=EdgeType.SAME_LOCATION.value,
                            weight=0.8
                        )

    def _link_similar_vehicles(self):
        """Link vehicles with similar characteristics."""
        vehicles = [
            (nid, data)
            for nid, data in self.graph.graph.nodes(data=True)
            if data.get("node_type") == NodeType.VEHICLE.value
        ]

        for i, (idx1, veh1) in enumerate(vehicles):
            for idx2, veh2 in vehicles[i+1:]:
                score = 0.0

                # Same category
                if veh1.get("category") and veh1.get("category") == veh2.get("category"):
                    score += 0.5

                # Same year
                if veh1.get("year") and veh1.get("year") == veh2.get("year"):
                    score += 0.3

                # Same make
                if veh1.get("make") and veh1.get("make") == veh2.get("make"):
                    score += 0.2

                if score >= self.implicit_threshold:
                    self.graph.graph.add_edge(
                        idx1, idx2,
                        edge_type="similar_vehicle",
                        weight=score
                    )

    def build_from_claims(self, claims: List[Dict[str, Any]]) -> HeterogeneousGraph:
        """
        Build a complete graph from a list of claims.

        Args:
            claims: List of claim dictionaries

        Returns:
            The constructed heterogeneous graph
        """
        for claim in claims:
            try:
                self.add_claim(claim)
            except Exception as e:
                # Log error but continue processing
                print(f"Error adding claim {claim.get('claim_id')}: {e}")

        # Generate implicit links after all nodes are added
        self.generate_implicit_links()

        return self.graph

    def get_graph_stats(self) -> Dict[str, Any]:
        """Return statistics about the constructed graph."""
        return {
            "total_nodes": self.graph.graph.number_of_nodes(),
            "total_edges": self.graph.graph.number_of_edges(),
            "nodes_by_type": {
                nt.value: len(indices)
                for nt, indices in self.graph.node_indices.items()
            },
            "is_acyclic": nx.is_directed_acyclic_graph(self.graph.graph),
        }

    @staticmethod
    def _parse_date(date_str: Optional[str]) -> Optional[datetime]:
        """Parse various date formats."""
        if not date_str:
            return None
        try:
            return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        except:
            try:
                return datetime.strptime(date_str, "%Y-%m-%d")
            except:
                return None

    # Neo4j Persistence Methods

    def save_to_neo4j(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "ghost123",
        batch_size: int = 1000,
    ) -> Dict[str, int]:
        """
        Save the current graph to Neo4j.

        Args:
            uri: Neo4j bolt URI
            user: Neo4j username
            password: Neo4j password
            batch_size: Number of nodes per batch

        Returns:
            Dictionary with counts of saved nodes and relationships
        """
        from backend.data.neo4j_persistence import create_neo4j_persistence

        persistence = create_neo4j_persistence(uri=uri, user=user, password=password)
        counts = persistence.save_graph(self.graph.graph, batch_size=batch_size)
        persistence.disconnect()

        logger.info(f"Saved graph to Neo4j: {counts['nodes']} nodes, {counts['relationships']} relationships")
        return counts

    def load_from_neo4j(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "ghost123",
        node_types: Optional[List[NodeType]] = None,
    ):
        """
        Load graph from Neo4j, replacing current graph.

        Args:
            uri: Neo4j bolt URI
            user: Neo4j username
            password: Neo4j password
            node_types: Filter by node types (None = all)
        """
        from backend.data.neo4j_persistence import create_neo4j_persistence

        persistence = create_neo4j_persistence(uri=uri, user=user, password=password)

        # Convert node types to strings
        type_strings = [nt.value for nt in node_types] if node_types else None

        loaded_graph = persistence.load_graph(node_types=type_strings)
        persistence.disconnect()

        # Replace current graph
        self.graph = HeterogeneousGraph()
        self.graph.graph = loaded_graph

        # Rebuild node indices
        for node_id, node_data in loaded_graph.nodes(data=True):
            node_type_str = node_data.get("node_type", NodeType.CLAIM.value)
            try:
                node_type = NodeType(node_type_str)
                original_id = node_data.get("original_id", node_id)
                self.graph.node_indices[node_type][original_id] = node_id
            except ValueError:
                logger.warning(f"Unknown node type: {node_type_str}")

        logger.info(f"Loaded graph from Neo4j: {loaded_graph.number_of_nodes()} nodes")

    def merge_claim_to_neo4j(
        self,
        claim_data: Dict[str, Any],
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "ghost123",
    ) -> str:
        """
        Merge a single claim to Neo4j (upsert).

        Args:
            claim_data: Claim dictionary
            uri: Neo4j bolt URI
            user: Neo4j username
            password: Neo4j password

        Returns:
            Claim ID
        """
        from backend.data.neo4j_persistence import create_neo4j_persistence

        persistence = create_neo4j_persistence(uri=uri, user=user, password=password)
        claim_id = persistence.merge_claim(claim_data)
        persistence.disconnect()

        logger.info(f"Merged claim {claim_id} to Neo4j")
        return claim_id

    def sync_to_neo4j(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "ghost123",
    ) -> Dict[str, int]:
        """
        Synchronize all claims in the graph to Neo4j using merge operations.

        This is more efficient than save_to_neo4j for incremental updates.

        Args:
            uri: Neo4j bolt URI
            user: Neo4j username
            password: Neo4j password

        Returns:
            Dictionary with merge counts
        """
        from backend.data.neo4j_persistence import create_neo4j_persistence

        persistence = create_neo4j_persistence(uri=uri, user=user, password=password)

        merged_claims = 0

        # Merge each claim
        for claim_id in self.graph.node_indices[NodeType.CLAIM].keys():
            claim_data = self._extract_claim_data(claim_id)
            if claim_data:
                persistence.merge_claim(claim_data)
                merged_claims += 1

        persistence.disconnect()

        logger.info(f"Synced {merged_claims} claims to Neo4j")
        return {"merged_claims": merged_claims}

    def _extract_claim_data(self, claim_id: str) -> Optional[Dict[str, Any]]:
        """Extract claim data from the graph for Neo4j merge."""
        claim_idx = self.graph.get_node_index(claim_id, NodeType.CLAIM)
        if claim_idx is None:
            return None

        claim_node_data = self.graph.graph.nodes[claim_idx]

        # Build claim data structure
        claim_data = {
            "claim_id": claim_id,
            "policy_number": claim_node_data.get("policy_number"),
            "claim_date": claim_node_data.get("claim_date"),
            "claim_type": claim_node_data.get("claim_type"),
            "status": claim_node_data.get("status"),
            "amount": claim_node_data.get("amount"),
            "estimated_damage": claim_node_data.get("estimated_damage"),
        }

        # Extract connected entities
        for _, neighbor_idx, edge_data in self.graph.graph.out_edges(claim_idx, data=True):
            neighbor_data = self.graph.graph.nodes[neighbor_idx]
            neighbor_type = neighbor_data.get("node_type")
            edge_type = edge_data.get("edge_type")

            if edge_type == EdgeType.FILED_BY.value and neighbor_type == NodeType.DRIVER.value:
                claim_data["driver"] = {
                    "driver_id": neighbor_data.get("original_id"),
                    "age": neighbor_data.get("age"),
                    "risk_score": neighbor_data.get("risk_score"),
                    "claims_count": neighbor_data.get("claims_count"),
                }
            elif edge_type == EdgeType.INVOLVED.value and neighbor_type == NodeType.VEHICLE.value:
                claim_data["vehicle"] = {
                    "vehicle_id": neighbor_data.get("original_id"),
                    "vin_hash": neighbor_data.get("vin_hash"),
                    "make": neighbor_data.get("make"),
                    "model": neighbor_data.get("model"),
                    "year": neighbor_data.get("year"),
                    "category": neighbor_data.get("category"),
                }
            elif edge_type == EdgeType.OCCURRED_AT.value and neighbor_type == NodeType.LOCATION.value:
                claim_data["location"] = {
                    "geohash": neighbor_data.get("geohash"),
                    "latitude": neighbor_data.get("latitude"),
                    "longitude": neighbor_data.get("longitude"),
                    "city": neighbor_data.get("city"),
                    "state": neighbor_data.get("state"),
                    "zip_code": neighbor_data.get("zip_code"),
                }
            elif edge_type == EdgeType.ASSIGNED_TO.value and neighbor_type == NodeType.REPAIR_SHOP.value:
                claim_data["repair_shop"] = {
                    "shop_id": neighbor_data.get("original_id"),
                    "name_hash": neighbor_data.get("name_hash"),
                    "address": neighbor_data.get("address"),
                    "tier": neighbor_data.get("tier"),
                }

        return claim_data

    def query_fraud_patterns_neo4j(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "ghost123",
        min_claims: int = 3,
        min_probability: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """
        Query Neo4j for fraud patterns.

        Args:
            uri: Neo4j bolt URI
            user: Neo4j username
            password: Neo4j password
            min_claims: Minimum claim count for pattern detection
            min_probability: Minimum fraud probability threshold

        Returns:
            List of detected fraud patterns
        """
        from backend.data.neo4j_persistence import create_neo4j_persistence

        persistence = create_neo4j_persistence(uri=uri, user=user, password=password)
        patterns = persistence.query_fraud_patterns(min_claims=min_claims, min_probability=min_probability)
        persistence.disconnect()

        return patterns
