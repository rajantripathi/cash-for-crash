#!/usr/bin/env bash
# Upload processed training data to shared cluster storage.

set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash scripts/isambard/upload_data.sh <local-data-path> <remote-data-dir>"
  exit 1
fi

LOCAL_DATA_PATH="$1"
REMOTE_DATA_DIR="$2"
REMOTE_HOST="${REMOTE_HOST:-}"

if [ -z "$REMOTE_HOST" ]; then
  echo "Set REMOTE_HOST=user@cluster before running this script."
  exit 1
fi

if [ ! -e "$LOCAL_DATA_PATH" ]; then
  echo "Local data path not found: $LOCAL_DATA_PATH"
  exit 1
fi

echo "=========================================="
echo "Ghost Network Training Data Upload"
echo "=========================================="
echo "Local:  $LOCAL_DATA_PATH"
echo "Remote: $REMOTE_HOST:$REMOTE_DATA_DIR"
echo "=========================================="

ssh "$REMOTE_HOST" "mkdir -p '$REMOTE_DATA_DIR'"

if [ -d "$LOCAL_DATA_PATH" ]; then
  rsync -avh --progress "$LOCAL_DATA_PATH"/ "$REMOTE_HOST:$REMOTE_DATA_DIR/"
else
  rsync -avh --progress "$LOCAL_DATA_PATH" "$REMOTE_HOST:$REMOTE_DATA_DIR/"
fi

echo
echo "Upload complete."
ssh "$REMOTE_HOST" "ls -lh '$REMOTE_DATA_DIR'"
