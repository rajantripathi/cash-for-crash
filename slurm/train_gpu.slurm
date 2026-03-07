#!/bin/bash
#SBATCH --job-name=ghostnet-train
#SBATCH --partition=workq
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=12
#SBATCH --output=%j.stdout.log
#SBATCH --error=%j.stderr.log

# Ghost Network GPU Training Job
# Uses the virtualenv created by scripts/isambard/setup_env.sh

set -euo pipefail

VENV_DIR="${VENV_DIR:-$HOME/.venvs/ghostnet-train}"

echo "=========================================="
echo "Ghost Network GPU Training"
echo "=========================================="
echo "Node:        $(hostname)"
echo "GPUs:        $CUDA_VISIBLE_DEVICES"
echo "Started at:  $(date)"
echo "=========================================="

# Load cluster modules used by the training environment.
module purge
module load cray-python/3.11.7
module load cudatoolkit/24.11_12.6

# Set paths after module initialization because module commands can unset SCRATCH.
MY_USER=$(whoami)
PROJECT_CODE=$(echo "$MY_USER" | cut -d. -f2)
export SCRATCH="/scratch/${PROJECT_CODE}/${MY_USER}"
REPO_DIR="$SCRATCH/ghost-network/repo"
DATA_PATH="${DATA_PATH:-$SCRATCH/ghost-network/data/processed/training_claims.json}"

source "$VENV_DIR/bin/activate"
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"

if [ ! -f "$DATA_PATH" ]; then
  echo "Training data not found: $DATA_PATH"
  exit 1
fi

# Verify CUDA is available
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available!'; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0)}')"

echo "Scratch:     $SCRATCH"
echo "Repo:        $REPO_DIR"
echo "=========================================="

# Change to repo directory
cd "$REPO_DIR"

# Run training with quick_test preset
echo ""
echo "Starting training..."
echo "=========================================="

python train_model.py \
  --data_path "$DATA_PATH" \
  --preset quick_test \
  --device cuda

echo ""
echo "=========================================="
echo "Training completed at: $(date)"
echo "=========================================="
