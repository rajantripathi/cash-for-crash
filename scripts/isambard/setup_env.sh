#!/usr/bin/env bash
# Prepare a training-only environment on a Slurm GPU cluster.

set -euo pipefail

REPO_DIR="${REPO_DIR:-$PWD}"
VENV_DIR="${VENV_DIR:-$HOME/.venvs/ghostnet-train}"
TORCH_WHL_INDEX="${TORCH_WHL_INDEX:-https://download.pytorch.org/whl/cu121}"
PYG_WHL_URL="${PYG_WHL_URL:-https://data.pyg.org/whl/torch-2.5.0+cu121.html}"
PROJECT_ROOT="${PROJECT_ROOT:-${SCRATCH:-$HOME}/ghost-network}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/runs}"

echo "=========================================="
echo "Ghost Network HPC Training Environment"
echo "=========================================="
echo "Repo:       $REPO_DIR"
echo "Venv:       $VENV_DIR"
echo "Project:    $PROJECT_ROOT"
echo "Data root:  $DATA_ROOT"
echo "Run root:   $RUN_ROOT"
echo "=========================================="

if command -v module >/dev/null 2>&1; then
  module purge || true
  module load python/3.11 2>/dev/null || true
  module load cuda/12.1 2>/dev/null || true
fi

python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip setuptools wheel

python -m pip install --index-url "$TORCH_WHL_INDEX" torch torchvision torchaudio
python -m pip install pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv -f "$PYG_WHL_URL"
python -m pip install torch-geometric

# Training-only dependencies. Keep API/runtime packages out of the cluster env.
python -m pip install \
  numpy pandas scipy scikit-learn networkx python-louvain igraph \
  pyyaml python-dotenv tqdm requests httpx tensorboard

mkdir -p "$PROJECT_ROOT" "$DATA_ROOT/raw" "$DATA_ROOT/processed" "$RUN_ROOT"

echo
echo "Environment ready."
echo "Activate with: source \"$VENV_DIR/bin/activate\""
echo "Submit jobs from: $REPO_DIR"
