#!/bin/bash
# Ghost Network TensorBoard Launcher for Isambard AI
# Run this on Isambard to start TensorBoard with SSH tunneling

set -e

# Configuration
PORT="${PORT:-6006}"
PROJECT_ROOT="${PROJECT_ROOT:-${SCRATCH:-$HOME}/ghost-network}"
LOGDIR="${LOGDIR:-$PROJECT_ROOT/runs}"

echo "=========================================="
echo "Ghost Network TensorBoard Launcher"
echo "=========================================="
echo "Port: $PORT"
echo "Log Directory: $LOGDIR"
echo ""

# Check if log directory exists
if [ ! -d "$LOGDIR" ]; then
  echo "ERROR: Log directory not found: $LOGDIR"
  echo "Please run some training first."
  exit 1
fi

# Check for existing TensorBoard processes
EXISTING=$(pgrep -f "tensorboard.*$LOGDIR" || true)
if [ -n "$EXISTING" ]; then
  echo "WARNING: TensorBoard is already running (PID: $EXISTING)"
  echo "To stop it, run: pkill -f 'tensorboard.*$LOGDIR'"
  echo ""
  read -p "Continue anyway? (y/N) " -n 1 -r
  echo
  if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    exit 1
  fi
  pkill -f "tensorboard.*$LOGDIR"
  sleep 2
fi

# Activate training environment if present
VENV_DIR="${VENV_DIR:-$HOME/.venvs/ghostnet-train}"
if [ -d "$VENV_DIR" ]; then
  # shellcheck disable=SC1090
  source "$VENV_DIR/bin/activate"
fi

# Check if tensorboard is installed
if ! python -c "import tensorboard" 2>/dev/null; then
  echo "ERROR: TensorBoard not installed. Installing..."
  pip install tensorboard
fi

# Get hostname
HOSTNAME=$(hostname -f)

echo "=========================================="
echo "Starting TensorBoard..."
echo "=========================================="
echo ""
echo "TensorBoard will be available at:"
echo "  http://localhost:$PORT"
echo ""
echo "To access from your local machine, open a new terminal and run:"
echo "  ssh -L $PORT:localhost:$PORT <user>@<cluster> -N"
echo ""
echo "Then open your browser to:"
echo "  http://localhost:$PORT"
echo ""
echo "Press Ctrl+C to stop TensorBoard"
echo "=========================================="
echo ""

# Start TensorBoard
tensorboard --logdir "$LOGDIR" --host 0.0.0.0 --port "$PORT"
