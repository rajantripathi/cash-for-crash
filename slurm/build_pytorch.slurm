#!/usr/bin/env bash
#SBATCH --job-name=build-pytorch
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=12
#SBATCH --output=%j.stdout.log
#SBATCH --error=%j.stderr.log

# Build PyTorch from source with CUDA support
# This job takes 1-2 hours to complete

set -euo pipefail

echo "=========================================="
echo "PyTorch CUDA Build Job"
echo "=========================================="
echo "Node:        $(hostname)"
echo "GPUs:        $CUDA_VISIBLE_DEVICES"
echo "Started at:  $(date)"
echo "=========================================="

module purge
module load cray-python/3.11.7
module load cudatoolkit/24.11_12.6

# Set environment variables
# Username format is user.project (e.g., rajantripathi.u6ef)
# Scratch path is /scratch/<project>/<user>/ (e.g., /scratch/u6ef/rajantripathi.u6ef/)
MY_USER=$(whoami)
PROJECT_CODE=$(echo "$MY_USER" | cut -d. -f2)
export SCRATCH="/scratch/${PROJECT_CODE}/${MY_USER}"
REPO_DIR="$SCRATCH/ghost-network/repo"
echo "Scratch:     $SCRATCH"
echo "Repo:        $REPO_DIR"

# Run the build script
cd "$REPO_DIR"
bash scripts/isambard/build_pytorch_cuda.sh

echo ""
echo "=========================================="
echo "Build job completed at: $(date)"
echo "=========================================="
