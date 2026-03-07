#!/bin/bash
#SBATCH --job-name=ghostnet-batch
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --array=1-4
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/slurm-batch-%A-%a.out
#SBATCH --error=logs/slurm-batch-%A-%a.err

# Ghost Network Batch Hyperparameter Tuning on Isambard AI
# Usage: sbatch slurm/train_batch.slurm

echo "=========================================="
echo "Ghost Network Batch Training - Task $SLURM_ARRAY_TASK_ID"
echo "=========================================="
echo "Array Job ID: $SLURM_ARRAY_JOB_ID"
echo "Task ID: $SLURM_ARRAY_TASK_ID"
echo "Node: $SLURM_NODELIST"
echo "Started at: $(date)"
echo "=========================================="

# Load modules
module load cray-python/3.11.7
module load cpe-cuda/25.03

# Activate venv
source $HOME/.venvs/ghostnet-train/bin/activate

# Set environment variables
export PYTHONPATH=$SCRATCH/ghost-network/repo:$PYTHONPATH
export OMP_NUM_THREADS=8

# Change to project directory
cd $SCRATCH/ghost-network/repo

# Create checkpoint directory for this task
CHECKPOINT_DIR="$SCRATCH/ghost-network/runs/batch_$SLURM_ARRAY_TASK_ID/checkpoints"
mkdir -p $CHECKPOINT_DIR
mkdir -p $CHECKPOINT_DIR

# Hyperparameter combinations based on array task ID
case $SLURM_ARRAY_TASK_ID in
  1)
    HIDDEN="128"
    LR="0.001"
    BS="32"
    LAYERS="3"
    ;;
  2)
    HIDDEN="256"
    LR="0.001"
    BS="32"
    LAYERS="3"
    ;;
  3)
    HIDDEN="128"
    LR="0.0001"
    BS="64"
    LAYERS="2"
    ;;
  4)
    HIDDEN="256"
    LR="0.0001"
    BS="64"
    LAYERS="4"
    ;;
  *)
    echo "Unknown task ID: $SLURM_ARRAY_TASK_ID"
    exit 1
    ;;
esac

DATA_PATH="${DATA_PATH:-$SCRATCH/ghost-network/data/processed/training_claims.json}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"

echo "Hyperparameters:"
echo "  Hidden Dim: $HIDDEN"
echo "  Learning Rate: $LR"
echo "  Batch Size: $BS"
echo "  Num Layers: $LAYERS"
echo "  Epochs: $NUM_EPOCHS"
echo ""

# Run training
srun python train_model.py \
  --data_path $DATA_PATH \
  --hidden_dim $HIDDEN \
  --learning_rate $LR \
  --batch_size $BS \
  --num_layers $LAYERS \
  --num_epochs $NUM_EPOCHS \
  --checkpoint_dir $CHECKPOINT_DIR \
  --log_dir $SCRATCH/ghost-network/runs/batch_$SLURM_ARRAY_TASK_ID/logs \
  --device cuda \
  --num_workers 8 \
  --enable_implicit_links

# Check exit status
EXIT_CODE=$?
echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
  echo "Task $SLURM_ARRAY_TASK_ID completed successfully at $(date)"
else
  echo "Task $SLURM_ARRAY_TASK_ID failed with exit code $EXIT_CODE at $(date)"
fi
echo "=========================================="

exit $EXIT_CODE
