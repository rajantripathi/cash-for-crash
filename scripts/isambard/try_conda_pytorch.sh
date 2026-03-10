#!/usr/bin/env bash
# Alternative: Try installing PyTorch via conda-forge with CUDA
# This is faster than building from source if aarch64 wheels exist

set -euo pipefail

CONDA_ENV="${CONDA_ENV:-$HOME/.conda/envs/ghostnet-train}"
PYTORCH_VERSION="${PYTORCH_VERSION:-2.5.0}"
CUDA_VERSION="${CUDA_VERSION:-12.6}"

echo "=========================================="
echo "Install PyTorch via Conda (CUDA)"
echo "=========================================="
echo "Conda env:  $CONDA_ENV"
echo "PyTorch:    $PYTORCH_VERSION"
echo "CUDA:       $CUDA_VERSION"
echo "=========================================="

# Load modules
module purge
module load cray-python/3.11.7
module load cudatoolkit/24.11_12.6

# Initialize conda (if not already initialized)
if [ ! -d "$HOME/.conda" ]; then
    echo "Initializing conda..."
    python -m pip install --user conda
    export PATH="$HOME/.local/bin:$PATH"
fi

# Create or update conda environment
if [ -d "$CONDA_ENV" ]; then
    echo "Conda environment already exists, removing..."
    rm -rf "$CONDA_ENV"
fi

echo ""
echo "Creating conda environment with PyTorch CUDA..."

# Try installing from conda-forge with CUDA
conda create -y -p "$CONDA_ENV" \
    python=3.11 \
    pytorch=${PYTORCH_VERSION} \
    torchvision \
    torchaudio \
    pytorch-cuda=${CUDA_VERSION//.} \
    -c pytorch -c nvidia

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "Conda installation successful!"
    echo "=========================================="

    # Verify
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"

    python << 'EOF'
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
EOF

    echo ""
    echo "Activate with: conda activate $CONDA_ENV"

else
    echo ""
    echo "Conda installation failed."
    echo "Falling back to building PyTorch from source..."
    echo "Run: bash scripts/isambard/build_pytorch_cuda.sh"
fi
