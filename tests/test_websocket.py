"""
Unit tests for WebSocket module

Tests ConnectionManager, NotificationHelper, and WebSocket functionality.
"""

import pytest
import json
from unittest.mock import Mock, MagicMock, AsyncMock
from datetime import datetime

from backend.api.websocket import (
    NotificationType,
    WebSocketMessage,
    ConnectionManager,
    NotificationHelper,
    get_websocket_manager,
    get_notification_helper,
)


@pytest.fixture
def mock_websocket():
    """Create a mock WebSocket connection."""
    ws = MagicMock()
    ws.accept = AsyncMock()
    ws.send_text = AsyncMock()
    return ws


@pytest.fixture
def connection_manager():
    """Create a ConnectionManager instance."""
    return ConnectionManager()


class TestNotificationType:
    """Tests for NotificationType enum."""

    def test_claim_notification_types(self):
        """Test claim-related notification types."""
        assert NotificationType.CLAIM_SUBMITTED == "claim_submitted"
        assert NotificationType.CLAIM_SCORED == "claim_scored"
        assert NotificationType.CLAIM_STATUS_CHANGED == "claim_status_changed"

    def test_fraud_alert_types(self):
        """Test fraud alert notification types."""
        assert NotificationType.FRAUD_DETECTED == "fraud_detected"
        assert NotificationType.HIGH_RISK_ALERT == "high_risk_alert"
        assert NotificationType.FRAUD_RING_DETECTED == "fraud_ring_detected"

    def test_investigation_types(self):
        """Test investigation notification types."""
        assert NotificationType.INVESTIGATION_STARTED == "investigation_started"
        assert NotificationType.INVESTIGATION_UPDATE == "investigation_update"
        assert NotificationType.INVESTIGATION_COMPLETED == "investigation_completed"


class TestWebSocketMessage:
    """Tests for WebSocketMessage class."""

    def test_initialization(self):
        """Test message initialization."""
        msg = WebSocketMessage(
            type=NotificationType.CLAIM_SCORED,
            data={"claim_id": "CLM001", "fraud_probability": 0.85},
        )
        assert msg.type == NotificationType.CLAIM_SCORED
        assert msg.data["claim_id"] == "CLM001"
        assert msg.timestamp is not None
        assert msg.id is not None

    def test_to_json(self):
        """Test JSON serialization."""
        msg = WebSocketMessage(
            type=NotificationType.HIGH_RISK_ALERT,
            data={"claim_id": "CLM001", "probability": 0.9},
        )
        json_str = msg.to_json()

        assert isinstance(json_str, str)
        data = json.loads(json_str)
        assert data["type"] == "high_risk_alert"
        assert data["data"]["claim_id"] == "CLM001"
        assert "timestamp" in data
        assert "id" in data

    def test_custom_id_and_timestamp(self):
        """Test custom ID and timestamp."""
        custom_time = "2024-01-15T10:00:00"
        custom_id = "msg-123"

        msg = WebSocketMessage(
            type=NotificationType.SYSTEM_NOTIFICATION,
            data={"message": "Test"},
            timestamp=custom_time,
            id=custom_id,
        )

        assert msg.timestamp == custom_time
        assert msg.id == custom_id


class TestConnectionManager:
    """Tests for ConnectionManager class."""

    @pytest.mark.asyncio
    async def test_connect(self, connection_manager, mock_websocket):
        """Test connecting a client."""
        client_id = "client-001"
        user_id = "user-001"

        await connection_manager.connect(mock_websocket, client_id, user_id)

        assert client_id in connection_manager.active_connections
        assert client_id in connection_manager.subscriptions
        assert user_id in connection_manager.user_connections
        mock_websocket.accept.assert_called_once()

    @pytest.mark.asyncio
    async def test_disconnect(self, connection_manager, mock_websocket):
        """Test disconnecting a client."""
        client_id = "client-001"
        user_id = "user-001"

        await connection_manager.connect(mock_websocket, client_id, user_id)
        connection_manager.disconnect(client_id, user_id)

        assert client_id not in connection_manager.active_connections
        assert client_id not in connection_manager.subscriptions

    @pytest.mark.asyncio
    async def test_send_to_client(self, connection_manager, mock_websocket):
        """Test sending message to specific client."""
        client_id = "client-001"

        await connection_manager.connect(mock_websocket, client_id, None)

        msg = WebSocketMessage(
            type=NotificationType.CLAIM_SCORED,
            data={"claim_id": "CLM001"},
        )

        result = await connection_manager.send_to_client(client_id, msg)

        assert result is True
        mock_websocket.send_text.assert_called_once()

    @pytest.mark.asyncio
    async def test_send_to_client_not_connected(self, connection_manager):
        """Test sending to non-connected client."""
        msg = WebSocketMessage(
            type=NotificationType.CLAIM_SCORED,
            data={"claim_id": "CLM001"},
        )

        result = await connection_manager.send_to_client("nonexistent", msg)
        assert result is False

    @pytest.mark.asyncio
    async def test_broadcast(self, connection_manager):
        """Test broadcasting to all clients."""
        # Create multiple mock websockets
        ws1 = MagicMock()
        ws1.accept = AsyncMock()
        ws1.send_text = AsyncMock()

        ws2 = MagicMock()
        ws2.accept = AsyncMock()
        ws2.send_text = AsyncMock()

        await connection_manager.connect(ws1, "client-001", None)
        await connection_manager.connect(ws2, "client-002", None)

        msg = WebSocketMessage(
            type=NotificationType.SYSTEM_NOTIFICATION,
            data={"message": "System maintenance"},
        )

        count = await connection_manager.broadcast(msg)

        assert count == 2
        ws1.send_text.assert_called_once()
        ws2.send_text.assert_called_once()

    @pytest.mark.asyncio
    async def test_broadcast_exclude_client(self, connection_manager):
        """Test broadcast excluding specific client."""
        ws1 = MagicMock()
        ws1.accept = AsyncMock()
        ws1.send_text = AsyncMock()

        ws2 = MagicMock()
        ws2.accept = AsyncMock()
        ws2.send_text = AsyncMock()

        await connection_manager.connect(ws1, "client-001", None)
        await connection_manager.connect(ws2, "client-002", None)

        msg = WebSocketMessage(
            type=NotificationType.CLAIM_SCORED,
            data={"claim_id": "CLM001"},
        )

        count = await connection_manager.broadcast(msg, exclude_client="client-001")

        assert count == 1
        ws1.send_text.assert_not_called()
        ws2.send_text.assert_called_once()

    @pytest.mark.asyncio
    async def test_send_to_user(self, connection_manager):
        """Test sending to all connections for a user."""
        ws1 = MagicMock()
        ws1.accept = AsyncMock()
        ws1.send_text = AsyncMock()

        ws2 = MagicMock()
        ws2.accept = AsyncMock()
        ws2.send_text = AsyncMock()

        user_id = "user-001"
        await connection_manager.connect(ws1, "client-001", user_id)
        await connection_manager.connect(ws2, "client-002", user_id)

        msg = WebSocketMessage(
            type=NotificationType.HIGH_RISK_ALERT,
            data={"claim_id": "CLM001"},
        )

        count = await connection_manager.send_to_user(user_id, msg)

        assert count == 2

    @pytest.mark.asyncio
    async def test_subscribe(self, connection_manager, mock_websocket):
        """Test subscribing to a topic."""
        client_id = "client-001"
        await connection_manager.connect(mock_websocket, client_id, None)

        result = connection_manager.subscribe(client_id, "claims")

        assert result is True
        assert "claims" in connection_manager.subscriptions[client_id]
        assert client_id in connection_manager.topic_subscribers["claims"]

    @pytest.mark.asyncio
    async def test_unsubscribe(self, connection_manager, mock_websocket):
        """Test unsubscribing from a topic."""
        client_id = "client-001"
        await connection_manager.connect(mock_websocket, client_id, None)
        connection_manager.subscribe(client_id, "claims")

        result = connection_manager.unsubscribe(client_id, "claims")

        assert result is True
        assert "claims" not in connection_manager.subscriptions[client_id]

    @pytest.mark.asyncio
    async def test_unsubscribe_all(self, connection_manager, mock_websocket):
        """Test unsubscribing from all topics."""
        client_id = "client-001"
        await connection_manager.connect(mock_websocket, client_id, None)
        connection_manager.subscribe(client_id, "claims")
        connection_manager.subscribe(client_id, "alerts")

        result = connection_manager.unsubscribe(client_id)

        assert result is True
        assert len(connection_manager.subscriptions[client_id]) == 0

    @pytest.mark.asyncio
    async def test_publish_to_topic(self, connection_manager):
        """Test publishing to a topic."""
        ws1 = MagicMock()
        ws1.accept = AsyncMock()
        ws1.send_text = AsyncMock()

        ws2 = MagicMock()
        ws2.accept = AsyncMock()
        ws2.send_text = AsyncMock()

        await connection_manager.connect(ws1, "client-001", None)
        await connection_manager.connect(ws2, "client-002", None)

        connection_manager.subscribe("client-001", "claims")
        connection_manager.subscribe("client-002", "claims")

        msg = WebSocketMessage(
            type=NotificationType.CLAIM_SUBMITTED,
            data={"claim_id": "CLM001"},
        )

        count = await connection_manager.publish_to_topic("claims", msg)

        assert count == 2

    def test_get_connected_clients(self, connection_manager):
        """Test getting list of connected clients."""
        clients = connection_manager.get_connected_clients()
        assert isinstance(clients, list)

    def test_get_client_count(self, connection_manager):
        """Test getting number of connected clients."""
        count = connection_manager.get_client_count()
        assert count == 0

    def test_get_topic_subscribers(self, connection_manager):
        """Test getting subscribers for a topic."""
        subscribers = connection_manager.get_topic_subscribers("claims")
        assert isinstance(subscribers, set)


class TestNotificationHelper:
    """Tests for NotificationHelper class."""

    @pytest.fixture
    def helper(self, connection_manager):
        """Create a NotificationHelper instance."""
        return NotificationHelper(manager=connection_manager)

    @pytest.mark.asyncio
    async def test_claim_submitted(self, helper, mock_websocket):
        """Test claim submitted notification."""
        await helper.manager.connect(mock_websocket, "client-001", "user-001")

        count = await helper.claim_submitted("CLM001", "user-001")
        assert count >= 0

    @pytest.mark.asyncio
    async def test_claim_scored(self, helper):
        """Test claim scored notification."""
        # Mock broadcast method
        helper.manager.broadcast = AsyncMock(return_value=2)

        score_data = {
            "fraud_probability": 0.85,
            "risk_level": "HIGH",
            "confidence": 0.92,
        }

        count = await helper.claim_scored("CLM001", score_data)
        assert count >= 0

    @pytest.mark.asyncio
    async def test_high_risk_alert(self, helper):
        """Test high-risk fraud alert."""
        helper.manager.broadcast = AsyncMock(return_value=5)

        count = await helper.high_risk_alert(
            "CLM001",
            0.9,
            {"indicators": ["connected_to_high_fraud_shop"]},
        )
        assert count >= 0

    @pytest.mark.asyncio
    async def test_fraud_ring_detected(self, helper):
        """Test fraud ring detected notification."""
        helper.manager.broadcast = AsyncMock(return_value=3)

        count = await helper.fraud_ring_detected(
            ["CLM001", "CLM002", "CLM003"],
            {"pattern": "staged_accident"},
        )
        assert count >= 0

    @pytest.mark.asyncio
    async def test_investigation_started(self, helper, mock_websocket):
        """Test investigation started notification."""
        await helper.manager.connect(mock_websocket, "client-001", None)
        helper.manager.subscribe("client-001", "investigation:CLM001")

        count = await helper.investigation_started("CLM001", "INV-001")
        assert count >= 0

    @pytest.mark.asyncio
    async def test_investigation_update(self, helper):
        """Test investigation progress update."""
        helper.manager.publish_to_topic = AsyncMock(return_value=2)

        count = await helper.investigation_update(
            "CLM001",
            "INV-001",
            {"stage": "evidence_gathering", "progress": 50},
        )
        assert count >= 0

    @pytest.mark.asyncio
    async def test_investigation_completed(self, helper):
        """Test investigation completed notification."""
        helper.manager.publish_to_topic = AsyncMock(return_value=2)

        findings = {
            "fraud_confirmed": True,
            "pattern_type": "staged_accident",
        }

        count = await helper.investigation_completed("CLM001", "INV-001", findings)
        assert count >= 0

    @pytest.mark.asyncio
    async def test_batch_job_progress(self, helper):
        """Test batch job progress notification."""
        helper.manager.publish_to_topic = AsyncMock(return_value=1)

        count = await helper.batch_job_progress("JOB-001", 50.0, 5, 10)
        assert count >= 0

    @pytest.mark.asyncio
    async def test_batch_job_completed(self, helper):
        """Test batch job completed notification."""
        helper.manager.publish_to_topic = AsyncMock(return_value=1)

        summary = {
            "total": 10,
            "completed": 10,
            "failed": 0,
        }

        count = await helper.batch_job_completed("JOB-001", summary)
        assert count >= 0

    @pytest.mark.asyncio
    async def test_system_notification(self, helper):
        """Test system-wide notification."""
        helper.manager.broadcast = AsyncMock(return_value=10)

        count = await helper.system_notification(
            "System maintenance in 1 hour",
            severity="warning",
        )
        assert count >= 0


class TestGlobalFunctions:
    """Tests for global utility functions."""

    def test_get_websocket_manager(self):
        """Test getting global WebSocket manager."""
        manager = get_websocket_manager()
        assert isinstance(manager, ConnectionManager)

    def test_get_notification_helper(self):
        """Test getting global notification helper."""
        helper = get_notification_helper()
        assert isinstance(helper, NotificationHelper)


class TestMessageFormats:
    """Tests for WebSocket message formats."""

    def test_claim_scored_message_format(self):
        """Test claim scored message has correct format."""
        msg = WebSocketMessage(
            type=NotificationType.CLAIM_SCORED,
            data={
                "claim_id": "CLM001",
                "fraud_probability": 0.85,
                "risk_level": "HIGH",
                "confidence": 0.92,
            },
        )

        json_str = msg.to_json()
        data = json.loads(json_str)

        assert data["type"] == "claim_scored"
        assert data["data"]["claim_id"] == "CLM001"
        assert data["data"]["fraud_probability"] == 0.85
        assert "timestamp" in data
        assert "id" in data

    def test_high_risk_alert_message_format(self):
        """Test high-risk alert message has correct format."""
        msg = WebSocketMessage(
            type=NotificationType.HIGH_RISK_ALERT,
            data={
                "claim_id": "CLM001",
                "fraud_probability": 0.92,
                "severity": "critical",
                "indicators": ["connected_to_high_fraud_shop", "multiple_claims_same_location"],
            },
        )

        json_str = msg.to_json()
        data = json.loads(json_str)

        assert data["type"] == "high_risk_alert"
        assert data["data"]["severity"] == "critical"

    def test_fraud_ring_message_format(self):
        """Test fraud ring detected message format."""
        msg = WebSocketMessage(
            type=NotificationType.FRAUD_RING_DETECTED,
            data={
                "member_count": 15,
                "claim_ids": ["CLM001", "CLM002", "CLM003"],
                "evidence": {"pattern": "staged_accident"},
            },
        )

        json_str = msg.to_json()
        data = json.loads(json_str)

        assert data["type"] == "fraud_ring_detected"
        assert data["data"]["member_count"] == 15

    def test_investigation_message_format(self):
        """Test investigation message format."""
        msg = WebSocketMessage(
            type=NotificationType.INVESTIGATION_UPDATE,
            data={
                "claim_id": "CLM001",
                "investigation_id": "INV-001",
                "update": {"stage": "network_analysis", "findings": []},
            },
        )

        json_str = msg.to_json()
        data = json.loads(json_str)

        assert data["type"] == "investigation_update"
        assert data["data"]["investigation_id"] == "INV-001"


class TestConnectionManagement:
    """Tests for connection lifecycle management."""

    @pytest.mark.asyncio
    async def test_multiple_connections_same_user(self, connection_manager):
        """Test multiple connections for the same user."""
        ws1 = MagicMock()
        ws1.accept = AsyncMock()
        ws2 = MagicMock()
        ws2.accept = AsyncMock()

        user_id = "user-001"
        await connection_manager.connect(ws1, "client-001", user_id)
        await connection_manager.connect(ws2, "client-002", user_id)

        assert len(connection_manager.user_connections[user_id]) == 2

    @pytest.mark.asyncio
    async def test_topic_isolation(self, connection_manager):
        """Test that topics are properly isolated."""
        ws1 = MagicMock()
        ws1.accept = AsyncMock()
        ws1.send_text = AsyncMock()

        ws2 = MagicMock()
        ws2.accept = AsyncMock()
        ws2.send_text = AsyncMock()

        await connection_manager.connect(ws1, "client-001", None)
        await connection_manager.connect(ws2, "client-002", None)

        connection_manager.subscribe("client-001", "claims")
        connection_manager.subscribe("client-002", "alerts")

        msg = WebSocketMessage(
            type=NotificationType.CLAIM_SUBMITTED,
            data={"claim_id": "CLM001"},
        )

        await connection_manager.publish_to_topic("claims", msg)

        # Only client-001 should receive the message
        ws1.send_text.assert_called_once()
        ws2.send_text.assert_not_called()

    @pytest.mark.asyncio
    async def test_failed_send_cleanup(self, connection_manager):
        """Test that failed sends clean up the connection."""
        ws = MagicMock()
        ws.accept = AsyncMock()
        ws.send_text = AsyncMock(side_effect=Exception("Connection lost"))

        await connection_manager.connect(ws, "client-001", None)

        msg = WebSocketMessage(
            type=NotificationType.CLAIM_SCORED,
            data={"claim_id": "CLM001"},
        )

        # Send should fail and clean up
        result = await connection_manager.send_to_client("client-001", msg)

        assert result is False
        assert "client-001" not in connection_manager.active_connections
