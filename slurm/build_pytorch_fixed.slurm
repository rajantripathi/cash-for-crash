#!/bin/bash
#SBATCH --job-name=build-pyt-fixed
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%j.stdout.log
#SBATCH --error=%j.stderr.log
#SBATCH --export=NONE

# Build PyTorch from source with CUDA support for ARM64 on Isambard AI
# Fixed version that handles missing conda and correct scratch path

set -euo pipefail

# Set paths
MY_USER=$(whoami)
PROJECT_CODE=$(echo "$MY_USER" | cut -d. -f2)
export SCRATCH="/scratch/${PROJECT_CODE}/${MY_USER}"
REPO_DIR="$SCRATCH/ghost-network/repo"

echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "User: $MY_USER, Project: $PROJECT_CODE"
echo "Scratch: $SCRATCH"
echo "Repo dir: $REPO_DIR"

# Change to repo directory
cd "$REPO_DIR"

# Run the fixed build script
bash scripts/isambard/build_pytorch_cuda_fixed.sh

echo "Job completed at: $(date)"
