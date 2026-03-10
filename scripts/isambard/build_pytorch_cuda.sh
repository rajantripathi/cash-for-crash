#!/usr/bin/env bash
# Build PyTorch from source with CUDA support for ARM64 on Isambard AI.
#
# This script requires significant time (1-2 hours) and should be run on
# a GPU compute node with sufficient memory.
#
# Usage:
#   # Run interactively on GPU node
#   srun --partition=workq --gres=gpu:1 --mem=64G --time=04:00:00 --pty bash
#   cd $SCRATCH/ghost-network/repo
#   bash scripts/isambard/build_pytorch_cuda.sh
#
#   # Or submit as a batch job
#   sbatch scripts/isambard/build_pytorch.slurm

set -euo pipefail

# Configuration
PYTORCH_VERSION="${PYTORCH_VERSION:-v2.5.0}"
# Find the correct scratch directory
MY_USER=$(whoami)
export SCRATCH="${SCRATCH:-/scratch/${MY_USER}}"
BUILD_DIR="${BUILD_DIR:-$SCRATCH/pytorch-build}"
INSTALL_DIR="${INSTALL_DIR:-$HOME/.venvs/ghostnet-train}"
CUDA_VERSION="${CUDA_VERSION:-12.6}"

echo "=========================================="
echo "PyTorch CUDA Build for Isambard AI"
echo "=========================================="
echo "PyTorch:     $PYTORCH_VERSION"
echo "CUDA:        $CUDA_VERSION"
echo "Build dir:   $BUILD_DIR"
echo "Install to:  $INSTALL_DIR"
echo "=========================================="

# Load required modules
module purge
module load cray-python/3.11.7
module load cudatoolkit/24.11_12.6  # CUDA 12.6

echo "Loaded modules:"
module list

# Set CUDA environment variables
export CUDA_HOME="/opt/nvidia/hpc_sdk/Linux_aarch64/24.11/cuda/$CUDA_VERSION"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"

echo "CUDA_HOME: $CUDA_HOME"
echo "nvcc version:"
nvcc --version

# Install build dependencies
echo ""
echo "Installing build dependencies..."
python -m pip install --upgrade pip setuptools wheel
python -m pip install \
    cmake \
    ninja \
    numpy \
    typing_extensions \
    pyyaml \
    requests \
    fsspec \
    sympy \
    pillow \
    psutil

# Create build directory
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Clone PyTorch if not already present
if [ ! -d "pytorch" ]; then
    echo ""
    echo "Cloning PyTorch $PYTORCH_VERSION..."
    git clone --recursive --branch "$PYTORCH_VERSION" https://github.com/pytorch/pytorch.git
    cd pytorch
else
    cd pytorch
    git fetch origin
    git checkout "$PYTORCH_VERSION"
    git submodule update --init --recursive
fi

# Build PyTorch with CUDA
echo ""
echo "=========================================="
echo "Building PyTorch with CUDA support..."
echo "This will take 1-2 hours."
echo "=========================================="

# Build configuration
export CMAKE_PREFIX_PATH="$(dirname $(which conda))/../"

# For ARM64 with CUDA 12.6
python setup.py install \
    --cmake \
    --distributed \
    --cuda \
    --cuda-native \
    --nvtx \
    --cudnn \
    --python-only

echo ""
echo "=========================================="
echo "Build complete!"
echo "=========================================="

# Verify installation
echo ""
echo "Verifying PyTorch installation..."
source "$INSTALL_DIR/bin/activate"

python << 'EOF'
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
else:
    print("WARNING: CUDA is not available!")
    exit(1)
EOF

echo ""
echo "=========================================="
echo "PyTorch with CUDA installed successfully!"
echo "=========================================="
