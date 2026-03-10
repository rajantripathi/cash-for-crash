#!/usr/bin/env bash

set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
TMP_DIR="$(mktemp -d)"
TIMESTAMP="$(date +%s)"
USERNAME="testuser_${TIMESTAMP}"
EMAIL="${USERNAME}@example.com"
PASSWORD="TestPass123!"
PYTHON_BIN="${PYTHON_BIN:-./.venv/bin/python}"

if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

cleanup() {
  rm -rf "$TMP_DIR"
}

trap cleanup EXIT

can_bind_local_socket() {
  "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import socket
import sys

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    sock.bind(("127.0.0.1", 0))
except OSError:
    sys.exit(1)
finally:
    sock.close()
PY
}

run_inprocess_smoke() {
  echo "Running in-process smoke tests..."
  "$PYTHON_BIN" - <<'PY' "$USERNAME" "$EMAIL" "$PASSWORD"
import sys
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.api.main import app

username, email, password = sys.argv[1:4]


def expect_pong(websocket):
    for _ in range(3):
        message = websocket.receive_json()
        if message.get("type") == "pong":
            return
    raise AssertionError(f"Unexpected WebSocket responses before pong: {message}")

with TestClient(app) as client:
    response = client.get("/docs")
    assert response.status_code == 200, f"Docs check failed: {response.status_code}"

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "username": username,
            "full_name": "Smoke Test User",
            "password": password,
            "role": "admin",
        },
    )
    assert response.status_code == 201, f"Register failed: {response.status_code} {response.text}"
    assert response.json()["role"] == "viewer", "Role escalation check failed"

    response = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password},
    )
    assert response.status_code == 200, f"Login failed: {response.status_code} {response.text}"
    token = response.json().get("access_token")
    assert token, "Login failed"

    response = client.get("/api/v1/auth/me")
    assert response.status_code == 401, "Protected endpoint should require authentication"

    response = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200, f"Protected endpoint failed: {response.status_code}"

    try:
        with client.websocket_connect("/api/v1/ws?token=invalid-token"):
            raise AssertionError("WebSocket should reject invalid token")
    except WebSocketDisconnect as exc:
        assert exc.code == 1008, f"Unexpected WebSocket rejection code: {exc.code}"

    with client.websocket_connect(f"/api/v1/ws?token={token}") as websocket:
        websocket.send_json({"action": "ping", "timestamp": "smoke"})
        expect_pong(websocket)

print("Smoke tests passed")
PY
}

echo "Checking backend..."
if ! curl -fsS "$BASE_URL/docs" >/dev/null 2>&1; then
  if ! can_bind_local_socket; then
    run_inprocess_smoke
    exit 0
  fi

  echo "Backend is not reachable at $BASE_URL"
  exit 1
fi

echo "Registering test user..."
curl -fsS -X POST "$BASE_URL/api/v1/auth/register" \
  -H "Content-Type: application/json" \
  -d "{\"email\":\"$EMAIL\",\"username\":\"$USERNAME\",\"full_name\":\"Smoke Test User\",\"password\":\"$PASSWORD\",\"role\":\"admin\"}" \
  >"$TMP_DIR/register.json"

REGISTERED_ROLE="$(python3 - <<'PY' "$TMP_DIR/register.json"
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    print(json.load(f).get("role", ""))
PY
)"

if [ "$REGISTERED_ROLE" != "viewer" ]; then
  echo "Role escalation check failed"
  exit 1
fi

echo "Logging in..."
curl -fsS -X POST "$BASE_URL/api/v1/auth/login" \
  -H "Content-Type: application/json" \
  -d "{\"username\":\"$USERNAME\",\"password\":\"$PASSWORD\"}" \
  >"$TMP_DIR/login.json"

TOKEN="$(python3 - <<'PY' "$TMP_DIR/login.json"
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    print(json.load(f).get("access_token", ""))
PY
)"

if [ -z "$TOKEN" ]; then
  echo "Login failed"
  exit 1
fi

echo "Testing protected endpoint without token..."
STATUS="$(curl -sS -o /dev/null -w "%{http_code}" "$BASE_URL/api/v1/auth/me")"
if [ "$STATUS" != "401" ]; then
  echo "Protected endpoint should require authentication"
  exit 1
fi

echo "Testing protected endpoint with token..."
STATUS="$(curl -sS -o /dev/null -w "%{http_code}" \
  -H "Authorization: Bearer $TOKEN" \
  "$BASE_URL/api/v1/auth/me")"

if [ "$STATUS" != "200" ]; then
  echo "Protected endpoint failed"
  exit 1
fi

echo "Testing WebSocket with invalid token..."
"$PYTHON_BIN" - <<'PY' "$BASE_URL"
import sys
from websocket import create_connection, WebSocketBadStatusException

base_url = sys.argv[1]
ws_url = base_url.replace("http://", "ws://").replace("https://", "wss://") + "/api/v1/ws?token=invalid-token"

try:
    ws = create_connection(ws_url, timeout=5)
    ws.close()
    raise SystemExit("WebSocket should reject invalid token")
except WebSocketBadStatusException:
    pass
except Exception as exc:
    if "1008" not in str(exc):
        raise
PY

echo "Testing WebSocket with valid token..."
"$PYTHON_BIN" - <<'PY' "$BASE_URL" "$TOKEN"
import json
import sys
from websocket import create_connection

base_url = sys.argv[1]
token = sys.argv[2]
ws_url = base_url.replace("http://", "ws://").replace("https://", "wss://") + f"/api/v1/ws?token={token}"

ws = create_connection(ws_url, timeout=5)
ws.send(json.dumps({"action": "ping", "timestamp": "smoke"}))
for _ in range(3):
    message = json.loads(ws.recv())
    if message.get("type") == "pong":
        break
else:
    raise SystemExit(f"Unexpected WebSocket responses before pong: {message}")
ws.close()
PY

echo "Smoke tests passed"
