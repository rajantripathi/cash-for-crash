"""
Neo4j Graph Persistence Module

Provides functionality to persist and retrieve graph data from Neo4j.
Handles conversion between NetworkX graphs and Neo4j property graphs.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import hashlib

import networkx as nx
from py2neo import Graph, Node, Relationship, Subgraph

from backend.data.schema import NodeType, EdgeType

logger = logging.getLogger(__name__)


class Neo4jPersistence:
    """
    Handles persistence of fraud detection graphs to Neo4j.

    Provides methods to:
    - Save NetworkX graphs to Neo4j
    - Load graphs from Neo4j
    - Query graph patterns
    - Merge incremental updates
    """

    # Constraint names
    CLAIM_ID_CONSTRAINT = "claim_claim_id_unique"
    DRIVER_ID_CONSTRAINT = "driver_driver_id_unique"
    VEHICLE_ID_CONSTRAINT = "vehicle_vehicle_id_unique"
    LOCATION_GEOHASH_CONSTRAINT = "location_geohash_unique"
    SHOP_ID_CONSTRAINT = "shop_shop_id_unique"

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "ghost123",
    ):
        """
        Initialize Neo4j connection.

        Args:
            uri: Neo4j bolt URI
            user: Neo4j username
            password: Neo4j password
        """
        self.uri = uri
        self.user = user
        self.password = password
        self._graph: Optional[Graph] = None

    def connect(self) -> Graph:
        """
        Establish connection to Neo4j.

        Returns:
            Connected py2neo Graph object

        Raises:
            ConnectionError: If connection fails
        """
        try:
            self._graph = Graph(self.uri, auth=(self.user, self.password))
            logger.info(f"Connected to Neo4j at {self.uri}")

            # Initialize schema
            self._create_constraints()
            self._create_indexes()

            return self._graph

        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise ConnectionError(f"Neo4j connection failed: {e}")

    def disconnect(self):
        """Close Neo4j connection."""
        self._graph = None
        logger.info("Disconnected from Neo4j")

    @property
    def graph(self) -> Graph:
        """
        Get Neo4j graph connection.

        Returns:
            Connected Graph object

        Raises:
            RuntimeError: If not connected
        """
        if self._graph is None:
            raise RuntimeError("Not connected to Neo4j. Call connect() first.")
        return self._graph

    def _create_constraints(self):
        """Create uniqueness constraints for node IDs."""
        constraints = [
            f"CREATE CONSTRAINT {self.CLAIM_ID_CONSTRAINT} IF NOT EXISTS "
            f"FOR (c:Claim) REQUIRE c.claim_id IS UNIQUE",
            f"CREATE CONSTRAINT {self.DRIVER_ID_CONSTRAINT} IF NOT EXISTS "
            f"FOR (d:Driver) REQUIRE d.driver_id IS UNIQUE",
            f"CREATE CONSTRAINT {self.VEHICLE_ID_CONSTRAINT} IF NOT EXISTS "
            f"FOR (v:Vehicle) REQUIRE v.vehicle_id IS UNIQUE",
            f"CREATE CONSTRAINT {self.LOCATION_GEOHASH_CONSTRAINT} IF NOT EXISTS "
            f"FOR (l:Location) REQUIRE l.geohash IS UNIQUE",
            f"CREATE CONSTRAINT {self.SHOP_ID_CONSTRAINT} IF NOT EXISTS "
            f"FOR (s:RepairShop) REQUIRE s.shop_id IS UNIQUE",
        ]

        for constraint in constraints:
            try:
                self.graph.run(constraint)
            except Exception as e:
                logger.debug(f"Constraint creation info: {e}")

    def _create_indexes(self):
        """Create indexes for common query patterns."""
        indexes = [
            "CREATE INDEX claim_date_index IF NOT EXISTS FOR (c:Claim) ON (c.claim_date)",
            "CREATE INDEX claim_amount_index IF NOT EXISTS FOR (c:Claim) ON (c.amount)",
            "CREATE INDEX claim_fraud_prob_index IF NOT EXISTS FOR (c:Claim) ON (c.fraud_probability)",
            "CREATE INDEX driver_risk_score_index IF NOT EXISTS FOR (d:Driver) ON (d.risk_score)",
            "CREATE INDEX shop_tier_index IF NOT EXISTS FOR (s:RepairShop) ON (s.tier)",
        ]

        for index in indexes:
            try:
                self.graph.run(index)
            except Exception as e:
                logger.debug(f"Index creation info: {e}")

    def save_graph(
        self,
        nx_graph: nx.Graph,
        batch_size: int = 1000,
        clear_existing: bool = False,
    ) -> Dict[str, int]:
        """
        Save NetworkX graph to Neo4j.

        Args:
            nx_graph: NetworkX graph to save
            batch_size: Number of nodes/relationships per transaction
            clear_existing: Whether to clear existing data first

        Returns:
            Dictionary with counts of created nodes and relationships
        """
        if clear_existing:
            self.clear_all_data()

        counts = {"nodes": 0, "relationships": 0}

        # Create nodes first
        logger.info(f"Saving {nx_graph.number_of_nodes()} nodes to Neo4j...")
        tx = self.graph.begin()

        for i, (node_id, node_data) in enumerate(nx_graph.nodes(data=True)):
            node = self._create_neo4j_node(node_id, node_data)
            tx.create(node)
            counts["nodes"] += 1

            if (i + 1) % batch_size == 0:
                tx.commit()
                logger.debug(f"Committed {i + 1} nodes")
                tx = self.graph.begin()

        tx.commit()
        logger.info(f"Saved {counts['nodes']} nodes")

        # Create relationships
        logger.info(f"Saving {nx_graph.number_of_edges()} relationships to Neo4j...")
        tx = self.graph.begin()

        for i, (source, target, edge_data) in enumerate(nx_graph.edges(data=True)):
            try:
                relationship = self._create_neo4j_relationship(source, target, edge_data)
                if relationship:
                    tx.create(relationship)
                    counts["relationships"] += 1

                    if (i + 1) % batch_size == 0:
                        tx.commit()
                        logger.debug(f"Committed {i + 1} relationships")
                        tx = self.graph.begin()
            except Exception as e:
                logger.warning(f"Failed to create relationship {source}-{target}: {e}")

        tx.commit()
        logger.info(f"Saved {counts['relationships']} relationships")

        return counts

    def _create_neo4j_node(self, node_id: str, node_data: Dict[str, Any]) -> Node:
        """
        Create a Neo4j node from NetworkX node data.

        Args:
            node_id: Node identifier
            node_data: Node attributes

        Returns:
            py2neo Node object
        """
        node_type = node_data.get('type', NodeType.CLAIM.value)

        # Map node types to Neo4j labels
        label_map = {
            NodeType.CLAIM.value: "Claim",
            NodeType.DRIVER.value: "Driver",
            NodeType.VEHICLE.value: "Vehicle",
            NodeType.LOCATION.value: "Location",
            NodeType.REPAIR_SHOP.value: "RepairShop",
            NodeType.WITNESS.value: "Witness",
        }

        label = label_map.get(node_type, "Entity")

        # Prepare properties
        properties = {"node_id": node_id}

        # Add all properties except 'type'
        for key, value in node_data.items():
            if key != 'type' and value is not None:
                # Convert complex types to strings
                if isinstance(value, (list, dict)):
                    properties[key] = str(value)
                else:
                    properties[key] = value

        # Add timestamps
        properties["created_at"] = datetime.utcnow().isoformat()
        properties["updated_at"] = datetime.utcnow().isoformat()

        # Create node with label and properties
        return Node(label, **properties)

    def _create_neo4j_relationship(
        self,
        source: str,
        target: str,
        edge_data: Dict[str, Any],
    ) -> Optional[Relationship]:
        """
        Create a Neo4j relationship from NetworkX edge data.

        Args:
            source: Source node ID
            target: Target node ID
            edge_data: Edge attributes

        Returns:
            py2neo Relationship object or None if creation fails
        """
        edge_type = edge_data.get('type', 'CONNECTED_TO')

        # Map edge types to Neo4j relationship types
        rel_type_map = {
            EdgeType.FILED_BY.value: "FILED_BY",
            EdgeType.INVOLVED.value: "INVOLVED",
            EdgeType.OCCURRED_AT.value: "OCCURRED_AT",
            EdgeType.ASSIGNED_TO.value: "ASSIGNED_TO",
            EdgeType.REPORTED_BY.value: "REPORTED_BY",
            EdgeType.OWNS.value: "OWNS",
            EdgeType.SHOP_SIMILAR.value: "SIMILAR_TO",
            EdgeType.LOCATION_NEARBY.value: "NEARBY",
            EdgeType.VEHICLE_SAME.value: "SAME_VEHICLE",
        }

        rel_type = rel_type_map.get(edge_type, "CONNECTED_TO")

        try:
            # Find source and target nodes
            source_node = self.graph.nodes.match(node_id=source).first()
            target_node = self.graph.nodes.match(node_id=target).first()

            if source_node is None or target_node is None:
                logger.warning(f"Could not find nodes for relationship: {source} -> {target}")
                return None

            # Prepare properties
            properties = {}
            for key, value in edge_data.items():
                if key != 'type' and value is not None:
                    if isinstance(value, (list, dict)):
                        properties[key] = str(value)
                    else:
                        properties[key] = value

            properties["created_at"] = datetime.utcnow().isoformat()

            return Relationship(source_node, rel_type, target_node, **properties)

        except Exception as e:
            logger.warning(f"Failed to create relationship {source}-[{rel_type}]->{target}: {e}")
            return None

    def load_graph(
        self,
        node_types: Optional[List[str]] = None,
        max_nodes: Optional[int] = None,
    ) -> nx.Graph:
        """
        Load graph from Neo4j into NetworkX.

        Args:
            node_types: Filter by node types (None = all)
            max_nodes: Maximum number of nodes to load (None = all)

        Returns:
            NetworkX Graph object
        """
        nx_graph = nx.Graph()

        # Build Cypher query
        node_filter = ""
        if node_types:
            # Map internal types to Neo4j labels
            label_map = {
                NodeType.CLAIM: "Claim",
                NodeType.DRIVER: "Driver",
                NodeType.VEHICLE: "Vehicle",
                NodeType.LOCATION: "Location",
                NodeType.REPAIR_SHOP: "RepairShop",
                NodeType.WITNESS: "Witness",
            }
            labels = [label_map.get(nt, nt) for nt in node_types]
            node_filter = " WHERE " + " OR ".join([f"n:{label}" for label in labels])

        limit_clause = f" LIMIT {max_nodes}" if max_nodes else ""

        # Query nodes and relationships together
        query = f"""
        MATCH (n)-[r]-(m)
        {node_filter}
        RETURN n, r, m
        {limit_clause}
        """

        results = self.graph.run(query)

        for record in results:
            # Add nodes
            for node_key in ['n', 'm']:
                neo_node = record[node_key]
                node_id = neo_node['node_id']

                if node_id not in nx_graph:
                    # Convert Neo4j node to NetworkX node data
                    node_data = dict(neo_node)
                    # Map label back to type
                    labels = list(neo_node.labels)
                    node_data['type'] = self._label_to_type(labels[0] if labels else 'Entity')
                    nx_graph.add_node(node_id, **node_data)

            # Add edge
            rel = record['r']
            source_id = rel.start_node['node_id']
            target_id = rel.end_node['node_id']

            edge_data = dict(rel)
            edge_data['type'] = rel.__class__.__name__
            nx_graph.add_edge(source_id, target_id, **edge_data)

        logger.info(f"Loaded graph with {nx_graph.number_of_nodes()} nodes and {nx_graph.number_of_edges()} edges")
        return nx_graph

    def _label_to_type(self, label: str) -> str:
        """Convert Neo4j label to internal node type."""
        label_map = {
            "Claim": NodeType.CLAIM.value,
            "Driver": NodeType.DRIVER.value,
            "Vehicle": NodeType.VEHICLE.value,
            "Location": NodeType.LOCATION.value,
            "RepairShop": NodeType.REPAIR_SHOP.value,
            "Witness": NodeType.WITNESS.value,
        }
        return label_map.get(label, label.lower())

    def merge_claim(self, claim_data: Dict[str, Any]) -> str:
        """
        Merge a single claim into Neo4j (upsert).

        Args:
            claim_data: Claim dictionary with all entities

        Returns:
            Created/updated claim ID
        """
        claim_id = claim_data.get("claim_id")

        # Start transaction
        tx = self.graph.begin()

        try:
            # Create/update claim node
            claim_node = self._merge_claim_node(tx, claim_data)

            # Merge related entities
            self._merge_driver_node(tx, claim_data.get("driver", {}))
            self._merge_vehicle_node(tx, claim_data.get("vehicle", {}))
            self._merge_location_node(tx, claim_data.get("location", {}))

            if claim_data.get("repair_shop"):
                self._merge_shop_node(tx, claim_data["repair_shop"])

            # Create relationships
            self._create_claim_relationships(tx, claim_data)

            tx.commit()
            logger.info(f"Merged claim {claim_id} into Neo4j")

            return claim_id

        except Exception as e:
            tx.rollback()
            logger.error(f"Failed to merge claim {claim_id}: {e}")
            raise

    def _merge_claim_node(self, tx, claim_data: Dict[str, Any]) -> Node:
        """Merge claim node using MERGE clause."""
        claim_id = claim_data["claim_id"]

        properties = {
            "claim_id": claim_id,
            "policy_number": claim_data.get("policy_number"),
            "claim_date": claim_data.get("claim_date"),
            "claim_type": claim_data.get("claim_type"),
            "amount": claim_data.get("amount"),
            "estimated_damage": claim_data.get("estimated_damage"),
            "status": claim_data.get("status", "pending"),
            "fraud_probability": claim_data.get("fraud_probability"),
            "risk_level": claim_data.get("risk_level"),
            "updated_at": datetime.utcnow().isoformat(),
        }

        # Use MERGE to create or update
        query = """
        MERGE (c:Claim {claim_id: $claim_id})
        SET c += $properties
        RETURN c
        """

        result = tx.run(query, claim_id=claim_id, properties=properties)
        return result.single()[0]

    def _merge_driver_node(self, tx, driver_data: Dict[str, Any]) -> Optional[Node]:
        """Merge driver node."""
        driver_id = driver_data.get("driver_id")
        if not driver_id:
            return None

        properties = {
            "driver_id": driver_id,
            "age": driver_data.get("age"),
            "risk_score": driver_data.get("risk_score"),
            "claims_count": driver_data.get("claims_count", 0),
            "updated_at": datetime.utcnow().isoformat(),
        }

        query = """
        MERGE (d:Driver {driver_id: $driver_id})
        SET d += $properties
        RETURN d
        """

        result = tx.run(query, driver_id=driver_id, properties=properties)
        return result.single()[0]

    def _merge_vehicle_node(self, tx, vehicle_data: Dict[str, Any]) -> Optional[Node]:
        """Merge vehicle node."""
        vehicle_id = vehicle_data.get("vehicle_id")
        if not vehicle_id:
            return None

        properties = {
            "vehicle_id": vehicle_id,
            "vin_hash": vehicle_data.get("vin_hash"),
            "make": vehicle_data.get("make"),
            "model": vehicle_data.get("model"),
            "year": vehicle_data.get("year"),
            "category": vehicle_data.get("category"),
            "updated_at": datetime.utcnow().isoformat(),
        }

        query = """
        MERGE (v:Vehicle {vehicle_id: $vehicle_id})
        SET v += $properties
        RETURN v
        """

        result = tx.run(query, vehicle_id=vehicle_id, properties=properties)
        return result.single()[0]

    def _merge_location_node(self, tx, location_data: Dict[str, Any]) -> Optional[Node]:
        """Merge location node."""
        geohash = location_data.get("geohash")
        if not geohash:
            return None

        properties = {
            "geohash": geohash,
            "latitude": location_data.get("latitude"),
            "longitude": location_data.get("longitude"),
            "city": location_data.get("city"),
            "state": location_data.get("state"),
            "zip_code": location_data.get("zip_code"),
            "updated_at": datetime.utcnow().isoformat(),
        }

        query = """
        MERGE (l:Location {geohash: $geohash})
        SET l += $properties
        RETURN l
        """

        result = tx.run(query, geohash=geohash, properties=properties)
        return result.single()[0]

    def _merge_shop_node(self, tx, shop_data: Dict[str, Any]) -> Optional[Node]:
        """Merge repair shop node."""
        shop_id = shop_data.get("shop_id")
        if not shop_id:
            return None

        properties = {
            "shop_id": shop_id,
            "name_hash": shop_data.get("name_hash"),
            "address": shop_data.get("address"),
            "city": shop_data.get("city"),
            "state": shop_data.get("state"),
            "tier": shop_data.get("tier"),
            "updated_at": datetime.utcnow().isoformat(),
        }

        query = """
        MERGE (s:RepairShop {shop_id: $shop_id})
        SET s += $properties
        RETURN s
        """

        result = tx.run(query, shop_id=shop_id, properties=properties)
        return result.single()[0]

    def _create_claim_relationships(self, tx, claim_data: Dict[str, Any]):
        """Create relationships for claim entities."""
        claim_id = claim_data["claim_id"]

        relationships = []

        # Driver relationship
        if claim_data.get("driver"):
            driver_id = claim_data["driver"].get("driver_id")
            if driver_id:
                relationships.append("""
                MATCH (c:Claim {claim_id: $claim_id})
                MATCH (d:Driver {driver_id: $driver_id})
                MERGE (c)-[:FILED_BY]->(d)
                """)

        # Vehicle relationship
        if claim_data.get("vehicle"):
            vehicle_id = claim_data["vehicle"].get("vehicle_id")
            if vehicle_id:
                relationships.append("""
                MATCH (c:Claim {claim_id: $claim_id})
                MATCH (v:Vehicle {vehicle_id: $vehicle_id})
                MERGE (c)-[:INVOLVED]->(v)
                """)

        # Location relationship
        if claim_data.get("location"):
            geohash = claim_data["location"].get("geohash")
            if geohash:
                relationships.append(f"""
                MATCH (c:Claim {{claim_id: '{claim_id}'}})
                MATCH (l:Location {{geohash: '{geohash}'}})
                MERGE (c)-[:OCCURRED_AT]->(l)
                """)

        # Shop relationship
        if claim_data.get("repair_shop"):
            shop_id = claim_data["repair_shop"].get("shop_id")
            if shop_id:
                relationships.append(f"""
                MATCH (c:Claim {{claim_id: '{claim_id}'}})
                MATCH (s:RepairShop {{shop_id: '{shop_id}'}})
                MERGE (c)-[:ASSIGNED_TO]->(s)
                """)

        for rel_query in relationships:
            try:
                tx.run(rel_query)
            except Exception as e:
                logger.warning(f"Failed to create relationship: {e}")

    def query_fraud_patterns(
        self,
        min_claims: int = 3,
        min_probability: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """
        Query for potential fraud patterns in the graph.

        Args:
            min_claims: Minimum number of claims to flag
            min_probability: Minimum fraud probability

        Returns:
            List of detected fraud patterns
        """
        # Find drivers with multiple high-risk claims
        query = """
        MATCH (d:Driver)<-[:FILED_BY]-(c:Claim)
        WHERE c.fraud_probability >= $min_prob
        WITH d, collect(c) as claims, count(c) as claim_count
        WHERE claim_count >= $min_claims
        RETURN d.driver_id as driver_id,
               claim_count,
               [c IN claims | {claim_id: c.claim_id, amount: c.amount, fraud_probability: c.fraud_probability}] as claims
        ORDER BY claim_count DESC
        """

        results = self.graph.run(query, min_prob=min_probability, min_claims=min_claims)

        patterns = []
        for record in results:
            patterns.append({
                "pattern_type": "repeat_offender",
                "driver_id": record["driver_id"],
                "claim_count": record["claim_count"],
                "claims": record["claims"],
            })

        # Find repair shops with high fraud rate
        shop_query = """
        MATCH (s:RepairShop)<-[:ASSIGNED_TO]-(c:Claim)
        WITH s, count(c) as total_claims,
             sum(CASE WHEN c.fraud_probability >= $min_prob THEN 1 ELSE 0 END) as fraud_claims
        WHERE total_claims >= 5
        WITH s, total_claims, fraud_claims,
             (fraud_claims * 1.0 / total_claims) as fraud_rate
        WHERE fraud_rate >= 0.3
        RETURN s.shop_id as shop_id,
               s.tier as tier,
               total_claims,
               fraud_claims,
               fraud_rate
        ORDER BY fraud_rate DESC
        """

        shop_results = self.graph.run(shop_query, min_prob=min_probability)

        for record in shop_results:
            patterns.append({
                "pattern_type": "high_fraud_shop",
                "shop_id": record["shop_id"],
                "tier": record["tier"],
                "total_claims": record["total_claims"],
                "fraud_claims": record["fraud_claims"],
                "fraud_rate": round(record["fraud_rate"], 2),
            })

        return patterns

    def get_connected_components(
        self,
        min_size: int = 2,
    ) -> List[Dict[str, Any]]:
        """
        Find connected components in the graph.

        Args:
            min_size: Minimum component size to return

        Returns:
            List of connected components with metadata
        """
        query = """
        CALL {
            MATCH (c:Claim)
            WITH c, id(c) as nodeId
            RETURN collect(nodeId) as componentNodes
        }
        WITH componentNodes, size(componentNodes) as componentSize
        WHERE componentSize >= $min_size
        UNWIND componentNodes as nodeId
        MATCH (n)
        WHERE id(n) = nodeId
        RETURN componentSize, collect(n.claim_id) as claim_ids
        ORDER BY componentSize DESC
        """

        results = self.graph.run(query, min_size=min_size)

        components = []
        for record in results:
            components.append({
                "component_size": record["componentSize"],
                "claim_ids": record["claim_ids"],
            })

        return components

    def clear_all_data(self):
        """Delete all nodes and relationships from the database."""
        logger.warning("Clearing all data from Neo4j...")
        self.graph.run("MATCH (n) DETACH DELETE n")
        logger.info("All data cleared from Neo4j")

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get database statistics.

        Returns:
            Dictionary with node and relationship counts
        """
        stats = {}

        # Count nodes by type
        node_counts = self.graph.run("""
        MATCH (n)
        RETURN labels(n)[0] as label, count(n) as count
        """)

        stats["nodes"] = {record["label"]: record["count"] for record in node_counts}
        stats["total_nodes"] = sum(stats["nodes"].values())

        # Count relationships by type
        rel_counts = self.graph.run("""
        MATCH ()-[r]->()
        RETURN type(r) as type, count(r) as count
        """)

        stats["relationships"] = {record["type"]: record["count"] for record in rel_counts}
        stats["total_relationships"] = sum(stats["relationships"].values())

        return stats

    def export_to_json(self, output_path: str) -> bool:
        """
        Export entire graph to JSON file.

        Args:
            output_path: Path to output JSON file

        Returns:
            True if export successful
        """
        import json

        # Export nodes
        nodes_query = "MATCH (n) RETURN n"
        nodes = self.graph.run(nodes_query)

        node_list = []
        for record in nodes:
            node = record["n"]
            node_data = dict(node)
            node_data["_labels"] = list(node.labels)
            node_list.append(node_data)

        # Export relationships
        rels_query = "MATCH ()-[r]->() RETURN r"
        relationships = self.graph.run(rels_query)

        rel_list = []
        for record in relationships:
            rel = record["r"]
            rel_data = dict(rel)
            rel_data["_type"] = type(rel).__name__
            rel_data["_source_id"] = rel.start_node["node_id"]
            rel_data["_target_id"] = rel.end_node["node_id"]
            rel_list.append(rel_data)

        export_data = {
            "nodes": node_list,
            "relationships": rel_list,
            "export_timestamp": datetime.utcnow().isoformat(),
            "total_nodes": len(node_list),
            "total_relationships": len(rel_list),
        }

        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)

        logger.info(f"Exported graph to {output_path}")
        return True

    def import_from_json(self, input_path: str, batch_size: int = 1000) -> Dict[str, int]:
        """
        Import graph from JSON file.

        Args:
            input_path: Path to input JSON file
            batch_size: Batch size for transactions

        Returns:
            Dictionary with counts of imported nodes and relationships
        """
        import json

        with open(input_path, 'r') as f:
            data = json.load(f)

        counts = {"nodes": 0, "relationships": 0}
        tx = self.graph.begin()

        # Import nodes
        for i, node_data in enumerate(data["nodes"]):
            labels = node_data.pop("_labels", [])
            label = labels[0] if labels else "Entity"

            node = Node(label, **node_data)
            tx.create(node)
            counts["nodes"] += 1

            if (i + 1) % batch_size == 0:
                tx.commit()
                tx = self.graph.begin()

        tx.commit()

        # Import relationships
        tx = self.graph.begin()

        for i, rel_data in enumerate(data["relationships"]):
            rel_type = rel_data.pop("_type", "CONNECTED_TO")
            source_id = rel_data.pop("_source_id")
            target_id = rel_data.pop("_target_id")

            source = self.graph.nodes.match(node_id=source_id).first()
            target = self.graph.nodes.match(node_id=target_id).first()

            if source and target:
                rel = Relationship(source, rel_type, target, **rel_data)
                tx.create(rel)
                counts["relationships"] += 1

                if (i + 1) % batch_size == 0:
                    tx.commit()
                    tx = self.graph.begin()

        tx.commit()

        logger.info(f"Imported {counts['nodes']} nodes and {counts['relationships']} relationships from {input_path}")
        return counts


def create_neo4j_persistence(
    uri: str = "bolt://localhost:7687",
    user: str = "neo4j",
    password: str = "ghost123",
) -> Neo4jPersistence:
    """
    Factory function to create Neo4jPersistence instance.

    Args:
        uri: Neo4j bolt URI
        user: Neo4j username
        password: Neo4j password

    Returns:
        Connected Neo4jPersistence instance
    """
    persistence = Neo4jPersistence(uri=uri, user=user, password=password)
    persistence.connect()
    return persistence
