"""
WebSocket API Routes

Endpoints for real-time WebSocket connections and notifications.
"""

import logging
from typing import Optional, Set

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends, Query
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from backend.api.websocket import (
    ConnectionManager,
    NotificationType,
    get_websocket_manager,
    get_notification_helper,
)
from backend.api.routes.auth import decode_token, UserRole

logger = logging.getLogger(__name__)

router = APIRouter()
security = HTTPBearer(auto_error=False)


async def get_ws_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> Optional[dict]:
    """
    Get user from WebSocket token if provided.

    Unlike HTTP endpoints, WebSocket connections can optionally
    include authentication for public notifications.
    """
    if credentials:
        token = credentials.credentials
        payload = decode_token(token)
        if payload:
            return {
                "user_id": payload.user_id,
                "role": payload.role,
            }
    return None


@router.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket,
    token: Optional[str] = Query(None, description="JWT authentication token"),
    topics: Optional[str] = Query(None, description="Comma-separated topics to subscribe to"),
):
    """
    Main WebSocket endpoint for real-time updates.

    Connect to receive real-time notifications about:
    - Claim submissions and scoring
    - High-risk fraud alerts
    - Investigation progress
    - Batch job updates
    - System notifications

    **Authentication:**
    - Optional: Include `?token=<jwt_token>` for user-specific messages
    - Without token: receives public notifications only

    **Topics:**
    - Subscribe to specific topics with `?topics=claim:CLM001,batch:JOB123`
    - Available topics:
      - `claims` - All claim updates
      - `claim:{claim_id}` - Specific claim updates
      - `batch:{job_id}` - Batch job updates
      - `investigation:{claim_id}` - Investigation updates
      - `alerts` - High-risk alerts only
      - `system` - System notifications

    **Message Format:**
    ```json
    {
        "type": "notification_type",
        "data": {...},
        "timestamp": "2024-01-01T00:00:00Z",
        "id": "unique_message_id"
    }
    ```

    **Client Commands:**
    Send JSON messages to subscribe/unsubscribe:
    ```json
    {"action": "subscribe", "topic": "claims"}
    {"action": "unsubscribe", "topic": "claims"}
    {"action": "ping"}
    ```
    """
    manager = get_websocket_manager()
    client_id = f"ws_{id(websocket)}"

    # Get authenticated user if token provided
    user = None
    if token:
        payload = decode_token(token)
        if payload:
            user = {
                "user_id": payload.user_id,
                "role": payload.role,
            }

    # Connect client
    user_id = user.get("user_id") if user else None
    await manager.connect(websocket, client_id, user_id)

    # Subscribe to initial topics if provided
    if topics:
        for topic in topics.split(","):
            topic = topic.strip()
            if topic:
                manager.subscribe(client_id, topic)

    try:
        while True:
            # Receive message from client
            data = await websocket.receive_json()

            # Handle client commands
            action = data.get("action")

            if action == "subscribe":
                topic = data.get("topic")
                if topic:
                    manager.subscribe(client_id, topic)
                    await websocket.send_json({
                        "type": "subscription_confirmed",
                        "topic": topic,
                    })

            elif action == "unsubscribe":
                topic = data.get("topic")
                if topic:
                    manager.unsubscribe(client_id, topic)
                    await websocket.send_json({
                        "type": "unsubscription_confirmed",
                        "topic": topic,
                    })

            elif action == "ping":
                await websocket.send_json({
                    "type": "pong",
                    "timestamp": data.get("timestamp"),
                })

            elif action == "get_topics":
                # Return list of topics client is subscribed to
                subs = manager.subscriptions.get(client_id, set())
                await websocket.send_json({
                    "type": "topics",
                    "topics": list(subs),
                })

            else:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Unknown action: {action}",
                })

    except WebSocketDisconnect:
        manager.disconnect(client_id, user_id)
        logger.info(f"WebSocket client disconnected normally: {client_id}")

    except Exception as e:
        logger.error(f"WebSocket error for {client_id}: {e}")
        manager.disconnect(client_id, user_id)


@router.websocket("/ws/claims")
async def claims_websocket(
    websocket: WebSocket,
    token: Optional[str] = Query(None),
):
    """
    WebSocket endpoint for claim-specific updates only.

    Automatically subscribes to the `claims` topic.
    """
    manager = get_websocket_manager()
    client_id = f"ws_claims_{id(websocket)}"

    # Get authenticated user
    user = None
    if token:
        payload = decode_token(token)
        if payload:
            user = {
                "user_id": payload.user_id,
                "role": payload.role,
            }

    # Connect and subscribe to claims
    user_id = user.get("user_id") if user else None
    await manager.connect(websocket, client_id, user_id)
    manager.subscribe(client_id, "claims")

    try:
        while True:
            data = await websocket.receive_json()
            # Handle any client commands
            if data.get("action") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        manager.disconnect(client_id, user_id)

    except Exception as e:
        logger.error(f"Claims WebSocket error: {e}")
        manager.disconnect(client_id, user_id)


@router.websocket("/ws/batch/{job_id}")
async def batch_websocket(
    job_id: str,
    websocket: WebSocket,
    token: Optional[str] = Query(None),
):
    """
    WebSocket endpoint for batch job progress updates.

    Automatically subscribes to the specific batch job topic.
    """
    manager = get_websocket_manager()
    client_id = f"ws_batch_{job_id}_{id(websocket)}"

    # Get authenticated user
    user = None
    if token:
        payload = decode_token(token)
        if payload:
            user = {
                "user_id": payload.user_id,
                "role": payload.role,
            }

    # Connect and subscribe to batch job
    user_id = user.get("user_id") if user else None
    await manager.connect(websocket, client_id, user_id)
    manager.subscribe(client_id, f"batch:{job_id}")

    # Send initial status
    from backend.core.batch_processor import get_batch_processor
    processor = get_batch_processor()
    job = processor.get_job(job_id)

    if job:
        await websocket.send_json({
            "type": "batch_job_status",
            "data": job.to_dict(),
        })

    try:
        while True:
            # Handle client commands
            data = await websocket.receive_json()
            if data.get("action") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        manager.disconnect(client_id, user_id)

    except Exception as e:
        logger.error(f"Batch WebSocket error: {e}")
        manager.disconnect(client_id, user_id)


@router.websocket("/ws/investigation/{claim_id}")
async def investigation_websocket(
    claim_id: str,
    websocket: WebSocket,
    token: Optional[str] = Query(None),
):
    """
    WebSocket endpoint for investigation progress updates.

    Automatically subscribes to the specific investigation topic.
    """
    manager = get_websocket_manager()
    client_id = f"ws_inv_{claim_id}_{id(websocket)}"

    # Get authenticated user
    user = None
    if token:
        payload = decode_token(token)
        if payload:
            user = {
                "user_id": payload.user_id,
                "role": payload.role,
            }

    # Connect and subscribe to investigation
    user_id = user.get("user_id") if user else None
    await manager.connect(websocket, client_id, user_id)
    manager.subscribe(client_id, f"investigation:{claim_id}")

    try:
        while True:
            # Handle client commands
            data = await websocket.receive_json()
            if data.get("action") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        manager.disconnect(client_id, user_id)

    except Exception as e:
        logger.error(f"Investigation WebSocket error: {e}")
        manager.disconnect(client_id, user_id)


@router.get(
    "/ws/stats",
    tags=["websocket"],
    summary="WebSocket statistics",
    description="Get statistics about active WebSocket connections.",
)
async def websocket_stats(
    _current_user: dict = Depends(get_current_user),
):
    """
    Get WebSocket connection statistics.

    Returns information about active connections, topics,
    and subscription counts.

    **Requires:** Admin role
    """
    from backend.api.routes.auth import UserRole

    # Check admin role
    if _current_user.get("role") != UserRole.ADMIN:
        from fastapi import HTTPException, status
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required",
        )

    manager = get_websocket_manager()

    return {
        "active_connections": manager.get_client_count(),
        "topics": {
            topic: len(subscribers)
            for topic, subscribers in manager.topic_subscribers.items()
        },
        "user_connections": {
            user_id: len(connections)
            for user_id, connections in manager.user_connections.items()
        },
    }
