#!/usr/bin/env bash
# One-time setup script for Ghost Network training on Isambard AI
# This script installs Miniforge and creates the Conda environment
# with PyTorch 2.7.0 + CUDA support
#
# IMPORTANT: Run this on a GPU compute node, not the login node!
#
# Usage:
#   srun --gpus=1 --time=01:00:00 --pty bash scripts/isambard/setup_conda.sh

set -euo pipefail

echo "=========================================="
echo "Ghost Network Isambard Setup"
echo "=========================================="

# Set paths
MY_USER=$(whoami)
PROJECT_CODE=$(echo "$MY_USER" | cut -d. -f2)
export SCRATCH="/scratch/${PROJECT_CODE}/${MY_USER}"
REPO_DIR="$SCRATCH/ghost-network/repo"

# Set temp directory to scratch (fixes filesystem errors in SLURM jobs)
export TMPDIR="$SCRATCH/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
mkdir -p "$TMPDIR"

echo "User:        $MY_USER"
echo "Project:     $PROJECT_CODE"
echo "Scratch:     $SCRATCH"
echo "Repo:        $REPO_DIR"
echo "=========================================="

# Check if we're on a GPU node
echo "Checking GPU availability..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --list-gpus
    echo "✓ GPU detected"
else
    echo "⚠ WARNING: No GPU detected. This script should be run on a GPU compute node!"
    echo "  Use: srun --gpus=1 --time=01:00:00 --pty bash scripts/isambard/setup_conda.sh"
fi

# Step 1: Install Miniforge
echo ""
echo "Step 1: Installing Miniforge..."
echo "=========================================="

cd ~
if [ -d "miniforge3" ]; then
    echo "✓ Miniforge already installed at ~/miniforge3"
else
    echo "Downloading Miniforge..."
    curl --location --remote-name "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"

    echo "Installing Miniforge to $HOME/miniforge3..."
    # Use explicit temp directory to avoid filesystem errors
    bash Miniforge3-$(uname)-$(uname -m).sh -b -p "$HOME/miniforge3"

    echo "✓ Miniforge installed"
fi

# Initialize conda
eval "$(~/miniforge3/bin/conda shell.bash hook)"

# Step 2: Create PyTorch environment
echo ""
echo "Step 2: Creating PyTorch Conda environment..."
echo "=========================================="

cd "$REPO_DIR"

if conda env list | grep -q "ghostnet-train"; then
    echo "✓ Conda environment 'ghostnet-train' already exists"
    echo "  To recreate: conda env remove -n ghostnet-train -y"
else
    echo "Creating environment from pytorch_conda_env.yaml..."
    conda env create -f pytorch_conda_env.yaml -y
    echo "✓ Environment created"
fi

# Step 3: Verify installation
echo ""
echo "Step 3: Verifying installation..."
echo "=========================================="

conda activate ghostnet-train

echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"

CUDA_AVAILABLE=$(python -c "import torch; print(torch.cuda.is_available())")
echo "CUDA available: $CUDA_AVAILABLE"

if [ "$CUDA_AVAILABLE" = "True" ]; then
    GPU_NAME=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
    echo "GPU: $GPU_NAME"
    echo ""
    echo "✓ Setup complete! PyTorch with CUDA is ready."
else
    echo ""
    echo "⚠ WARNING: CUDA is not available."
    echo "  This may be because you're not on a GPU compute node."
fi

# Step 4: Install Ghost Network package
echo ""
echo "Step 4: Installing Ghost Network package..."
echo "=========================================="

pip install -e .
echo "✓ Ghost Network package installed"

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "To use the environment:"
echo "  conda activate ghostnet-train"
echo ""
echo "To run training:"
echo "  sbatch slurm/train_gpu.slurm"
echo ""
echo "For interactive GPU session:"
echo "  srun --gpus=1 --time=01:00:00 --pty bash"
echo "  conda activate ghostnet-train"
echo "  python train_model.py --data_path ... --device cuda"
echo ""
