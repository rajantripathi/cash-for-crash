#!/bin/bash
# Ghost Network Interactive Testing Script for Isambard AI
# Request an interactive GPU session and run tests

set -e

echo "=========================================="
echo "Ghost Network Interactive Testing"
echo "=========================================="

# Configuration
PARTITION="${PARTITION:-workq}"
GPUS="${GPUS:-1}"
TIME="${TIME:-01:00:00}"
CPUS="${CPUS:-8}"
MEMORY="${MEMORY:-32G}"

echo "Requesting interactive GPU session..."
echo "  Partition: $PARTITION"
echo "  GPUs: $GPUS"
echo "  Time: $TIME"
echo "  CPUs: $CPUS"
echo "  Memory: $MEMORY"
echo ""

# Request interactive session
echo "Starting srun..."
echo "Note: This may wait in queue if GPUs are unavailable."
echo ""

srun --partition=$PARTITION \
     --gres=gpu:$GPUS \
     --time=$TIME \
     --cpus-per-task=$CPUS \
     --mem=$MEMORY \
     --pty bash -c '
echo "=========================================="
echo "Interactive GPU Session Started"
echo "=========================================="
echo "Node: $SLURM_NODELIST"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo ""

# Load modules
module load cpe-cuda/25.03

# Activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ghostnet

# Set environment
export PYTHONPATH=~/ghost-network:$PYTHONPATH

# Display info
echo "Python version: $(python --version)"
echo ""
echo "GPU Status:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo ""

# Run quick test
echo "=========================================="
echo "Running Quick Test"
echo "=========================================="
echo ""

# Check if data exists
if [ ! -f "$SCRATCH/data/claims.json" ]; then
  echo "WARNING: Training data not found at $SCRATCH/data/claims.json"
  echo "Generating synthetic test data..."
  cd ~/ghost-network
  python generate_training_data.py --output test_data.json --num_claims 500
  DATA_FILE="test_data.json"
else
  DATA_FILE="$SCRATCH/data/claims.json"
  echo "Using training data: $DATA_FILE"
fi

echo ""
echo "Running training with quick_test preset..."
echo ""

cd ~/ghost-network
python train_model.py \
  --data_path $DATA_FILE \
  --preset quick_test \
  --device cuda \
  --num_workers 4 \
  --verbose

EXIT_CODE=$?

echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
  echo "Quick test completed successfully!"
  echo ""
  echo "You can now:"
  echo "  1. Run more tests with different parameters"
  echo "  2. Start TensorBoard: tensorboard --logdir logs"
  echo "  3. Submit a full training job when you exit"
else
  echo "Quick test failed with exit code $EXIT_CODE"
  echo "Check the error messages above."
fi
echo "=========================================="
echo ""
echo "Type Ctrl+D to exit the interactive session"

# Keep session open
bash
'
