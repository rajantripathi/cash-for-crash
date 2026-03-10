#!/bin/bash
#SBATCH --job-name=ghostnet-cpu
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --time=08:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/slurm-cpu-%j.out
#SBATCH --error=logs/slurm-cpu-%j.err

# Ghost Network CPU Training on Isambard AI
# Useful for testing or when GPU resources are unavailable
# Usage: sbatch slurm/train_cpu.slurm

echo "=========================================="
echo "Ghost Network CPU Training"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "CPUs: 32"
echo "Started at: $(date)"
echo "=========================================="

# Load Python module
module load cray-python/3.11.7

# Activate venv
source $HOME/.venvs/ghostnet-train/bin/activate

# Set environment variables for CPU training
export PYTHONPATH=$SCRATCH/ghost-network/repo:$PYTHONPATH
export OMP_NUM_THREADS=32
export MKL_NUM_THREADS=32
export OPENBLAS_NUM_THREADS=32

# Change to project directory
cd $SCRATCH/ghost-network/repo

# Create necessary directories
mkdir -p $SCRATCH/ghost-network/runs/cpu_train

# Display system info
echo "CPU Info:"
lscpu | grep -E "^Model name|^CPU\(s\)|^Thread"
echo ""
echo "Available memory:"
free -h
echo ""

echo "=========================================="
echo "Starting CPU training..."
echo "=========================================="

# Run training with CPU-optimized settings
DATA_PATH="${DATA_PATH:-$SCRATCH/ghost-network/data/processed/training_claims.json}"
PRESET="${PRESET:-small}"  # Use smaller preset for CPU
NUM_EPOCHS="${NUM_EPOCHS:-50}"

srun python train_model.py \
  --data_path $DATA_PATH \
  --preset $PRESET \
  --checkpoint_dir $SCRATCH/ghost-network/runs/cpu_train/checkpoints \
  --log_dir $SCRATCH/ghost-network/runs/cpu_train/logs \
  --device cpu \
  --num_workers 16 \
  --enable_implicit_links

# Check exit status
EXIT_CODE=$?
echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
  echo "CPU training completed successfully at $(date)"
else
  echo "CPU training failed with exit code $EXIT_CODE at $(date)"
fi
echo "=========================================="

exit $EXIT_CODE
