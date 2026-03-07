#!/usr/bin/env bash
#SBATCH --job-name=ghostnet-multi
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --time=08:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=32
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

REPO_DIR="${REPO_DIR:-$PWD}"
PROJECT_ROOT="${PROJECT_ROOT:-${SCRATCH:-$HOME}/ghost-network}"
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/runs}"
DATA_PATH="${DATA_PATH:-$PROJECT_ROOT/data/processed/training_claims.json}"
MODEL_TYPE="${MODEL_TYPE:-graphsage}"
PRESET="${PRESET:-large}"
NUM_EPOCHS="${NUM_EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
GPU_COUNT="${GPU_COUNT:-${SLURM_GPUS_ON_NODE:-4}}"
RUN_ID="${RUN_ID:-ddp-${SLURM_JOB_ID:-$(date +%s)}}"
RUN_DIR="${RUN_DIR:-$RUN_ROOT/$RUN_ID}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$RUN_DIR/checkpoints}"
LOG_DIR="${LOG_DIR:-$RUN_DIR/logs}"
VENV_DIR="${VENV_DIR:-$HOME/.venvs/ghostnet-train}"

mkdir -p "$RUN_DIR" "$CHECKPOINT_DIR" "$LOG_DIR"
exec > >(tee "$RUN_DIR/stdout.log") 2> >(tee "$RUN_DIR/stderr.log" >&2)

echo "=========================================="
echo "Ghost Network Single-Node Multi-GPU Training"
echo "=========================================="
echo "Job ID:         ${SLURM_JOB_ID:-local}"
echo "Repo:           $REPO_DIR"
echo "Run dir:        $RUN_DIR"
echo "Data path:      $DATA_PATH"
echo "Model:          $MODEL_TYPE"
echo "Preset:         $PRESET"
echo "Epochs:         $NUM_EPOCHS"
echo "Batch size:     $BATCH_SIZE"
echo "Workers:        $NUM_WORKERS"
echo "GPU count:      $GPU_COUNT"
echo "Master port:    $MASTER_PORT"
echo "=========================================="

if command -v module >/dev/null 2>&1; then
  module purge || true
  module load cray-python/3.11.7 2>/dev/null || true
  module load cpe-cuda/25.03 2>/dev/null || true
fi

source "$VENV_DIR/bin/activate"
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export OMP_NUM_THREADS="$NUM_WORKERS"

if [ ! -f "$DATA_PATH" ]; then
  echo "Training data not found: $DATA_PATH"
  exit 1
fi

cd "$REPO_DIR"

torchrun \
  --standalone \
  --nproc_per_node="$GPU_COUNT" \
  --master_port="$MASTER_PORT" \
  train_model.py \
  --data_path "$DATA_PATH" \
  --model_type "$MODEL_TYPE" \
  --preset "$PRESET" \
  --device cuda \
  --distributed_backend nccl \
  --master_port "$MASTER_PORT" \
  --checkpoint_dir "$CHECKPOINT_DIR" \
  --log_dir "$LOG_DIR" \
  --run_name "$RUN_ID" \
  --num_workers "$NUM_WORKERS" \
  --batch_size "$BATCH_SIZE" \
  --num_epochs "$NUM_EPOCHS" \
  --enable_implicit_links
