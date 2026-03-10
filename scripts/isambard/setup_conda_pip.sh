#!/usr/bin/env bash
# Setup script for Ghost Network training on Isambard AI
# Uses pip to install PyTorch from official wheels (works around conda-forge issues)
#
# IMPORTANT: Run this on a GPU compute node!
#
# Usage:
#   sbatch --gpus=1 --time=02:00:00 --wrap="cd /scratch/u6ef/rajantripathi.u6ef/ghost-network/repo && bash scripts/isambard/setup_conda_pip.sh"

set -euo pipefail

echo "=========================================="
echo "Ghost Network Setup (Pip-based PyTorch)"
echo "=========================================="

# Set paths
MY_USER=$(whoami)
PROJECT_CODE=$(echo "$MY_USER" | cut -d. -f2)
export SCRATCH="/scratch/${PROJECT_CODE}/${MY_USER}"
REPO_DIR="$SCRATCH/ghost-network/repo"

# Set temp directory to scratch (fixes filesystem errors)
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
    echo "⚠ WARNING: No GPU detected!"
fi

# Initialize conda
if [ -d "$HOME/miniforge3" ]; then
    echo ""
    echo "Miniforge already installed"
    eval "$(~/miniforge3/bin/conda shell.bash hook)"
else
    echo ""
    echo "ERROR: Miniforge not found. Please run the full setup first."
    exit 1
fi

# Remove existing environment if it exists (to start fresh)
if conda env list | grep -q "ghostnet-train"; then
    echo ""
    echo "Removing existing ghostnet-train environment..."
    conda env remove -n ghostnet-train -y
fi

# Create new environment
echo ""
echo "Creating environment from pytorch_conda_pip.yaml..."
cd "$REPO_DIR"
conda env create -f pytorch_conda_pip.yaml -y

# Verify installation
echo ""
echo "=========================================="
echo "Verifying installation..."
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
    echo "✓ SUCCESS! PyTorch with CUDA is working."
else
    echo ""
    echo "⚠ WARNING: CUDA is not available."
    exit 1
fi

# Verify PyTorch Geometric
echo ""
echo "PyTorch Geometric: $(python -c 'import torch_geometric; print(torch_geometric.__version__)')"

# Install Ghost Network package
echo ""
echo "=========================================="
echo "Installing Ghost Network package..."
echo "=========================================="
pip install -e .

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
