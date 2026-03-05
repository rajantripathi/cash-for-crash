"""
Evidence Gatherer Agent

Collects supporting documents and evidence for investigation.
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
import time

logger = logging.getLogger(__name__)


@dataclass
class EvidencePackage:
    """
    Collected evidence for investigation.

    Attributes:
        claim_id: The claim being investigated
        documents: List of collected documents
        photos: List of photos
        police_reports: Police report information
        witness_statements: Witness statement summaries
        related_claims: IDs of related claims
        document_count: Total number of documents
        collection_summary: Summary of what was collected
    """
    claim_id: str
    documents: List[Dict[str, Any]]
    photos: List[Dict[str, Any]]
    police_reports: List[Dict[str, Any]]
    witness_statements: List[Dict[str, Any]]
    related_claims: List[str]
    document_count: int
    collection_summary: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "claim_id": self.claim_id,
            "documents": self.documents,
            "photos": self.photos,
            "police_reports": self.police_reports,
            "witness_statements": self.witness_statements,
            "related_claims": self.related_claims,
            "document_count": self.document_count,
            "collection_summary": self.collection_summary,
        }


class EvidenceGathererAgent:
    """
    Collects supporting evidence for investigation.

    In production, this would interface with:
    - Document management systems
    - Police databases
    - Claims management systems
    - External data sources

    For POC, returns mock data.

    Args:
        fetch_external_data: Whether to fetch from external systems
        timeout_seconds: Timeout for external requests
    """

    def __init__(
        self,
        fetch_external_data: bool = False,
        timeout_seconds: int = 30,
    ):
        self.fetch_external_data = fetch_external_data
        self.timeout_seconds = timeout_seconds

    async def gather(
        self,
        claim_id: str,
        graph,
    ) -> Dict[str, Any]:
        """
        Gather evidence for a claim.

        Args:
            claim_id: The claim to gather evidence for
            graph: The heterogeneous graph

        Returns:
            Evidence package with collected documents
        """
        try:
            start_time = time.time()

            # Initialize evidence package
            documents = []
            photos = []
            police_reports = []
            witness_statements = []
            related_claims = []

            # Fetch police report
            police_report = await self._fetch_police_report(claim_id, graph)
            if police_report:
                police_reports.append(police_report)
                documents.append({
                    "type": "police_report",
                    "description": "Police accident report",
                    "available": True,
                })

            # Collect photos
            photos_data = await self._collect_photos(claim_id, graph)
            photos.extend(photos_data)
            if photos_data:
                documents.append({
                    "type": "photos",
                    "description": f"{len(photos_data)} claim photos",
                    "available": True,
                })

            # Gather witness statements
            witness_data = await self._get_witness_statements(claim_id, graph)
            witness_statements.extend(witness_data)
            if witness_data:
                documents.append({
                    "type": "witness_statements",
                    "description": f"{len(witness_data)} witness statement(s)",
                    "available": True,
                })

            # Find related claims
            related = await self._retrieve_related_claims(claim_id, graph)
            related_claims.extend(related)
            if related:
                documents.append({
                    "type": "related_claims",
                    "description": f"{len(related)} related claim(s)",
                    "available": True,
                })

            # Generate summary
            summary = self._generate_summary(
                documents,
                photos,
                police_reports,
                witness_statements,
                related_claims,
            )

            duration_ms = (time.time() - start_time) * 1000

            return EvidencePackage(
                claim_id=claim_id,
                documents=documents,
                photos=photos,
                police_reports=police_reports,
                witness_statements=witness_statements,
                related_claims=related_claims,
                document_count=len(documents),
                collection_summary=summary,
            ).to_dict()

        except Exception as e:
            logger.error(f"Error gathering evidence for {claim_id}: {e}")
            return {
                "error": str(e),
                "claim_id": claim_id,
                "documents": [],
                "document_count": 0,
            }

    async def _fetch_police_report(
        self,
        claim_id: str,
        graph,
    ) -> Optional[Dict[str, Any]]:
        """Fetch police report for the claim."""
        if not self.fetch_external_data:
            # Mock data for POC
            return {
                "report_number": f"PR-{claim_id[-6:]}",
                "reporting_officer": "Officer Smith",
                "report_date": datetime.utcnow().isoformat(),
                "jurisdiction": "Local",
                "available": True,
                "notes": "Standard accident report filed",
            }

        # In production, would fetch from actual police database
        try:
            # Placeholder for actual API call
            return None
        except Exception as e:
            logger.warning(f"Failed to fetch police report: {e}")
            return None

    async def _collect_photos(
        self,
        claim_id: str,
        graph,
    ) -> List[Dict[str, Any]]:
        """Collect photos related to the claim."""
        photos = []

        if not self.fetch_external_data:
            # Mock data for POC
            for i in range(3):
                photos.append({
                    "photo_id": f"{claim_id}-photo-{i+1}",
                    "type": "damage_photo" if i < 2 else "scene_photo",
                    "description": f"Photo {i+1} of accident scene",
                    "date_taken": datetime.utcnow().isoformat(),
                    "available": True,
                })
            return photos

        # In production, would fetch from document management system
        return photos

    async def _get_witness_statements(
        self,
        claim_id: str,
        graph,
    ) -> List[Dict[str, Any]]:
        """Get witness statements for the claim."""
        statements = []

        try:
            # Get witnesses from graph
            from backend.data.schema import NodeType, EdgeType

            claim_idx = graph.get_node_index(claim_id, NodeType.CLAIM)
            if claim_idx is None:
                return statements

            # Find connected witnesses
            witnesses = graph.get_neighbors(claim_idx, NodeType.CLAIM, EdgeType.REPORTED_BY)

            for witness_idx in witnesses[:3]:  # Max 3 witnesses
                witness_data = graph.graph.nodes[witness_idx]
                witness_id = witness_data.get("original_id", "")

                if self.fetch_external_data:
                    # Would fetch actual statement
                    statement = f"Witness {witness_id} statement"
                else:
                    statement = f"Witness {witness_id[-4:]} provided statement regarding the accident"

                statements.append({
                    "witness_id": witness_id,
                    "statement": statement,
                    "date": datetime.utcnow().isoformat(),
                    "available": True,
                })

        except Exception as e:
            logger.warning(f"Error getting witness statements: {e}")

        return statements

    async def _retrieve_related_claims(
        self,
        claim_id: str,
        graph,
    ) -> List[str]:
        """Retrieve IDs of related claims."""
        related = []

        try:
            from backend.data.schema import NodeType

            claim_idx = graph.get_node_index(claim_id, NodeType.CLAIM)
            if claim_idx is None:
                return related

            # Find claims sharing entities
            # Check drivers
            for _, target, _ in graph.graph.out_edges(claim_idx):
                target_data = graph.graph.nodes[target]
                if target_data.get("node_type") == NodeType.DRIVER.value:
                    # Find other claims with this driver
                    for source, _ in graph.graph.in_edges(target):
                        if source != claim_idx:
                            source_data = graph.graph.nodes[source]
                            if source_data.get("node_type") == NodeType.CLAIM.value:
                                related.append(source_data.get("original_id", ""))

            # Check vehicles
            for _, target, _ in graph.graph.out_edges(claim_idx):
                target_data = graph.graph.nodes[target]
                if target_data.get("node_type") == NodeType.VEHICLE.value:
                    for source, _ in graph.graph.in_edges(target):
                        if source != claim_idx and source_data.get("original_id", "") not in related:
                            source_data = graph.graph.nodes[source]
                            if source_data.get("node_type") == NodeType.CLAIM.value:
                                related.append(source_data.get("original_id", ""))

        except Exception as e:
            logger.warning(f"Error retrieving related claims: {e}")

        return list(set(related))[:10]  # Return unique, max 10

    def _generate_summary(
        self,
        documents: List[Dict[str, Any]],
        photos: List[Dict[str, Any]],
        police_reports: List[Dict[str, Any]],
        witness_statements: List[Dict[str, Any]],
        related_claims: List[str],
    ) -> str:
        """Generate a summary of collected evidence."""
        parts = []

        parts.append(f"Collected {len(documents)} document category/categories")

        if police_reports:
            parts.append("including police report")

        if witness_statements:
            parts.append(f"{len(witness_statements)} witness statement(s)")

        if related_claims:
            parts.append(f"and {len(related_claims)} related claim(s)")

        if not self.fetch_external_data:
            parts.append("(mock data - actual documents not retrieved)")

        return ". ".join(parts).capitalize() + "."


def create_evidence_gatherer(**kwargs) -> EvidenceGathererAgent:
    """Factory function to create an EvidenceGathererAgent."""
    return EvidenceGathererAgent(**kwargs)
