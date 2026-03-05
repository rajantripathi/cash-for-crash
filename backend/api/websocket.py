"""
WebSocket Manager for Real-time Updates

Provides WebSocket connections for real-time notifications including:
- Claim status updates
- Fraud alerts
- Investigation progress
- Batch job updates
- System notifications
"""

import asyncio
import json
import logging
from typing import Dict, List, Optional, Set, Any
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, asdict
import uuid

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)


class NotificationType(str, Enum):
    """Types of notifications sent over WebSocket."""

    # Claim-related
    CLAIM_SUBMITTED = "claim_submitted"
    CLAIM_SCORED = "claim_scored"
    CLAIM_STATUS_CHANGED = "claim_status_changed"

    # Fraud alerts
    FRAUD_DETECTED = "fraud_detected"
    HIGH_RISK_ALERT = "high_risk_alert"
    FRAUD_RING_DETECTED = "fraud_ring_detected"

    # Investigation
    INVESTIGATION_STARTED = "investigation_started"
    INVESTIGATION_UPDATE = "investigation_update"
    INVESTIGATION_COMPLETED = "investigation_completed"
    EVIDENCE_GATHERED = "evidence_gathered"

    # Batch processing
    BATCH_JOB_SUBMITTED = "batch_job_submitted"
    BATCH_JOB_PROGRESS = "batch_job_progress"
    BATCH_JOB_COMPLETED = "batch_job_completed"

    # System
    SYSTEM_NOTIFICATION = "system_notification"
    USER_MESSAGE = "user_message"


@dataclass
class WebSocketMessage:
    """Message sent over WebSocket connection."""

    type: NotificationType
    data: Dict[str, Any]
    timestamp: str = None
    id: str = None

    def __post_init__(self):
        """Set default values after initialization."""
        if self.timestamp is None:
            self.timestamp = datetime.utcnow().isoformat()
        if self.id is None:
            self.id = str(uuid.uuid4())

    def to_json(self) -> str:
        """Convert message to JSON string."""
        return json.dumps({
            "type": self.type.value,
            "data": self.data,
            "timestamp": self.timestamp,
            "id": self.id,
        })


class ConnectionManager:
    """
    WebSocket connection manager.

    Manages active WebSocket connections and broadcasts messages
    to connected clients. Supports topic-based subscriptions.

    Example:
        >>> manager = ConnectionManager()
        >>> # In WebSocket endpoint
        >>> await manager.connect(websocket, client_id)
        >>> # Broadcast to all
        >>> await manager.broadcast(message)
        >>> # Send to specific client
        >>> await manager.send_to_client(client_id, message)
    """

    def __init__(self):
        """Initialize connection manager."""
        # Active connections: {client_id: websocket}
        self.active_connections: Dict[str, WebSocket] = {}

        # Client subscriptions: {client_id: Set[topic]}
        self.subscriptions: Dict[str, Set[str]] = set()

        # Topic subscribers: {topic: Set[client_id]}
        self.topic_subscribers: Dict[str, Set[str]] = {}

        # User connections: {user_id: Set[client_id]}
        self.user_connections: Dict[str, Set[str]] = {}

    async def connect(
        self,
        websocket: WebSocket,
        client_id: str,
        user_id: Optional[str] = None,
    ) -> None:
        """
        Connect a new WebSocket client.

        Args:
            websocket: WebSocket connection
            client_id: Unique client identifier
            user_id: Optional user ID for user-specific messaging
        """
        await websocket.accept()
        self.active_connections[client_id] = websocket
        self.subscriptions[client_id] = set()

        if user_id:
            if user_id not in self.user_connections:
                self.user_connections[user_id] = set()
            self.user_connections[user_id].add(client_id)

        logger.info(f"WebSocket client connected: {client_id} (user: {user_id})")

        # Send welcome message
        await self.send_to_client(
            client_id,
            WebSocketMessage(
                type=NotificationType.SYSTEM_NOTIFICATION,
                data={
                    "message": "Connected to Ghost Network real-time updates",
                    "client_id": client_id,
                },
            ),
        )

    def disconnect(self, client_id: str, user_id: Optional[str] = None) -> None:
        """
        Disconnect a WebSocket client.

        Args:
            client_id: Client identifier
            user_id: Optional user ID
        """
        # Remove from active connections
        if client_id in self.active_connections:
            del self.active_connections[client_id]

        # Remove subscriptions
        if client_id in self.subscriptions:
            for topic in self.subscriptions[client_id]:
                if topic in self.topic_subscribers:
                    self.topic_subscribers[topic].discard(client_id)
            del self.subscriptions[client_id]

        # Remove from user connections
        if user_id and user_id in self.user_connections:
            self.user_connections[user_id].discard(client_id)
            if not self.user_connections[user_id]:
                del self.user_connections[user_id]

        logger.info(f"WebSocket client disconnected: {client_id}")

    async def send_to_client(
        self,
        client_id: str,
        message: WebSocketMessage,
    ) -> bool:
        """
        Send a message to a specific client.

        Args:
            client_id: Client identifier
            message: Message to send

        Returns:
            True if sent successfully, False otherwise
        """
        websocket = self.active_connections.get(client_id)
        if not websocket:
            return False

        try:
            await websocket.send_text(message.to_json())
            return True
        except Exception as e:
            logger.error(f"Error sending to client {client_id}: {e}")
            # Disconnect failed client
            self.disconnect(client_id)
            return False

    async def broadcast(
        self,
        message: WebSocketMessage,
        exclude_client: Optional[str] = None,
    ) -> int:
        """
        Broadcast a message to all connected clients.

        Args:
            message: Message to broadcast
            exclude_client: Optional client ID to exclude

        Returns:
            Number of clients message was sent to
        """
        sent_count = 0
        failed_clients = []

        for client_id, websocket in self.active_connections.items():
            if exclude_client and client_id == exclude_client:
                continue

            try:
                await websocket.send_text(message.to_json())
                sent_count += 1
            except Exception as e:
                logger.error(f"Error broadcasting to {client_id}: {e}")
                failed_clients.append(client_id)

        # Clean up failed clients
        for client_id in failed_clients:
            self.disconnect(client_id)

        return sent_count

    async def send_to_user(
        self,
        user_id: str,
        message: WebSocketMessage,
    ) -> int:
        """
        Send a message to all connections for a specific user.

        Args:
            user_id: User identifier
            message: Message to send

        Returns:
            Number of clients message was sent to
        """
        if user_id not in self.user_connections:
            return 0

        sent_count = 0
        for client_id in list(self.user_connections[user_id]):
            if await self.send_to_client(client_id, message):
                sent_count += 1

        return sent_count

    def subscribe(
        self,
        client_id: str,
        topic: str,
    ) -> bool:
        """
        Subscribe a client to a topic.

        Args:
            client_id: Client identifier
            topic: Topic to subscribe to

        Returns:
            True if subscribed successfully
        """
        if client_id not in self.active_connections:
            return False

        # Add to client subscriptions
        self.subscriptions[client_id].add(topic)

        # Add to topic subscribers
        if topic not in self.topic_subscribers:
            self.topic_subscribers[topic] = set()
        self.topic_subscribers[topic].add(client_id)

        logger.debug(f"Client {client_id} subscribed to topic: {topic}")
        return True

    def unsubscribe(
        self,
        client_id: str,
        topic: Optional[str] = None,
    ) -> bool:
        """
        Unsubscribe a client from a topic or all topics.

        Args:
            client_id: Client identifier
            topic: Topic to unsubscribe from, or None for all topics

        Returns:
            True if unsubscribed successfully
        """
        if client_id not in self.subscriptions:
            return False

        if topic:
            # Unsubscribe from specific topic
            self.subscriptions[client_id].discard(topic)
            if topic in self.topic_subscribers:
                self.topic_subscribers[topic].discard(client_id)
            logger.debug(f"Client {client_id} unsubscribed from topic: {topic}")
        else:
            # Unsubscribe from all topics
            for t in self.subscriptions[client_id]:
                if t in self.topic_subscribers:
                    self.topic_subscribers[t].discard(client_id)
            self.subscriptions[client_id].clear()
            logger.debug(f"Client {client_id} unsubscribed from all topics")

        return True

    async def publish_to_topic(
        self,
        topic: str,
        message: WebSocketMessage,
    ) -> int:
        """
        Publish a message to all subscribers of a topic.

        Args:
            topic: Topic to publish to
            message: Message to publish

        Returns:
            Number of clients message was sent to
        """
        if topic not in self.topic_subscribers:
            return 0

        sent_count = 0
        for client_id in list(self.topic_subscribers[topic]):
            if await self.send_to_client(client_id, message):
                sent_count += 1

        return sent_count

    def get_connected_clients(self) -> List[str]:
        """Get list of connected client IDs."""
        return list(self.active_connections.keys())

    def get_client_count(self) -> int:
        """Get number of connected clients."""
        return len(self.active_connections)

    def get_topic_subscribers(self, topic: str) -> Set[str]:
        """Get subscribers for a specific topic."""
        return self.topic_subscribers.get(topic, set()).copy()


# Global connection manager instance
_manager: Optional[ConnectionManager] = None


def get_websocket_manager() -> ConnectionManager:
    """Get the global WebSocket manager instance."""
    global _manager
    if _manager is None:
        _manager = ConnectionManager()
    return _manager


class NotificationHelper:
    """
    Helper class for sending common notifications.

    Provides convenience methods for sending various types of
    notifications through WebSocket.

    Example:
        >>> helper = NotificationHelper()
        >>> await helper.claim_scored(claim_id, score_result)
        >>> await helper.high_risk_alert(claim_id, probability)
        >>> await helper.investigation_started(claim_id, investigation_id)
    """

    def __init__(self, manager: Optional[ConnectionManager] = None):
        """
        Initialize notification helper.

        Args:
            manager: Optional connection manager (uses global if not provided)
        """
        self.manager = manager or get_websocket_manager()

    async def claim_submitted(
        self,
        claim_id: str,
        submitter_id: Optional[str] = None,
    ) -> int:
        """Notify about new claim submission."""
        message = WebSocketMessage(
            type=NotificationType.CLAIM_SUBMITTED,
            data={
                "claim_id": claim_id,
                "message": f"New claim submitted: {claim_id}",
            },
        )

        if submitter_id:
            return await self.manager.send_to_user(submitter_id, message)
        return await self.manager.broadcast(message)

    async def claim_scored(
        self,
        claim_id: str,
        score_data: Dict[str, Any],
    ) -> int:
        """Notify about claim scoring completion."""
        return await self.manager.broadcast(
            WebSocketMessage(
                type=NotificationType.CLAIM_SCORED,
                data={
                    "claim_id": claim_id,
                    "fraud_probability": score_data.get("fraud_probability"),
                    "risk_level": score_data.get("risk_level"),
                    "confidence": score_data.get("confidence"),
                },
            )
        )

    async def high_risk_alert(
        self,
        claim_id: str,
        fraud_probability: float,
        details: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Send high-risk fraud alert."""
        return await self.manager.broadcast(
            WebSocketMessage(
                type=NotificationType.HIGH_RISK_ALERT,
                data={
                    "claim_id": claim_id,
                    "fraud_probability": fraud_probability,
                    "severity": "critical" if fraud_probability > 0.8 else "high",
                    "details": details or {},
                },
            )
        )

    async def fraud_ring_detected(
        self,
        ring_members: List[str],
        evidence: Dict[str, Any],
    ) -> int:
        """Notify about detected fraud ring."""
        return await self.manager.broadcast(
            WebSocketMessage(
                type=NotificationType.FRAUD_RING_DETECTED,
                data={
                    "member_count": len(ring_members),
                    "claim_ids": ring_members,
                    "evidence": evidence,
                    "message": f"Potential fraud ring detected with {len(ring_members)} connected claims",
                },
            )
        )

    async def investigation_started(
        self,
        claim_id: str,
        investigation_id: str,
    ) -> int:
        """Notify about investigation start."""
        return await self.manager.publish_to_topic(
            f"investigation:{claim_id}",
            WebSocketMessage(
                type=NotificationType.INVESTIGATION_STARTED,
                data={
                    "claim_id": claim_id,
                    "investigation_id": investigation_id,
                    "message": f"Investigation started for claim {claim_id}",
                },
            ),
        )

    async def investigation_update(
        self,
        claim_id: str,
        investigation_id: str,
        update: Dict[str, Any],
    ) -> int:
        """Send investigation progress update."""
        return await self.manager.publish_to_topic(
            f"investigation:{claim_id}",
            WebSocketMessage(
                type=NotificationType.INVESTIGATION_UPDATE,
                data={
                    "claim_id": claim_id,
                    "investigation_id": investigation_id,
                    "update": update,
                },
            ),
        )

    async def investigation_completed(
        self,
        claim_id: str,
        investigation_id: str,
        findings: Dict[str, Any],
    ) -> int:
        """Notify about investigation completion."""
        return await self.manager.publish_to_topic(
            f"investigation:{claim_id}",
            WebSocketMessage(
                type=NotificationType.INVESTIGATION_COMPLETED,
                data={
                    "claim_id": claim_id,
                    "investigation_id": investigation_id,
                    "findings": findings,
                    "message": f"Investigation completed for claim {claim_id}",
                },
            ),
        )

    async def batch_job_progress(
        self,
        job_id: str,
        progress: float,
        completed: int,
        total: int,
    ) -> int:
        """Send batch job progress update."""
        return await self.manager.publish_to_topic(
            f"batch:{job_id}",
            WebSocketMessage(
                type=NotificationType.BATCH_JOB_PROGRESS,
                data={
                    "job_id": job_id,
                    "progress": progress,
                    "completed": completed,
                    "total": total,
                },
            ),
        )

    async def batch_job_completed(
        self,
        job_id: str,
        summary: Dict[str, Any],
    ) -> int:
        """Notify about batch job completion."""
        return await self.manager.publish_to_topic(
            f"batch:{job_id}",
            WebSocketMessage(
                type=NotificationType.BATCH_JOB_COMPLETED,
                data={
                    "job_id": job_id,
                    "summary": summary,
                    "message": f"Batch job {job_id} completed",
                },
            ),
        )

    async def system_notification(
        self,
        message: str,
        severity: str = "info",
    ) -> int:
        """Send system-wide notification."""
        return await self.manager.broadcast(
            WebSocketMessage(
                type=NotificationType.SYSTEM_NOTIFICATION,
                data={
                    "message": message,
                    "severity": severity,
                },
            )
        )


def get_notification_helper() -> NotificationHelper:
    """Get the global notification helper instance."""
    return NotificationHelper()
