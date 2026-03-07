#!/usr/bin/env bash
# Install PyTorch with CUDA support using micromamba
# This is faster than building from source

set -euo pipefail

MICROMAMBA_DIR="${MICROMAMBA_DIR:-$SCRATCH/ghost-network/repo}"
CONDA_ENV="${CONDA_ENV:-$HOME/.conda/envs/ghostnet-cuda}"
PYTORCH_VERSION="${PYTORCH_VERSION:-2.5.0}"

echo "=========================================="
echo "PyTorch CUDA via Micromamba"
echo "=========================================="
echo "Micromamba:  $MICROMAMBA_DIR/bin/micromamba"
echo "Conda env:   $CONDA_ENV"
echo "PyTorch:     $PYTORCH_VERSION"
echo "=========================================="

# Load CUDA module
module load cudatoolkit/24.11_12.6

# Set CUDA environment
export CUDA_HOME="/opt/nvidia/hpc_sdk/Linux_aarch64/24.11/cuda/12.6"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"

# Remove existing environment if present
if [ -d "$CONDA_ENV" ]; then
    echo "Removing existing environment..."
    "$MICROMAMBA_DIR/bin/micromamba" env remove -p "$CONDA_ENV" -y
fi

# Create environment with PyTorch CUDA
echo ""
echo "Creating conda environment with PyTorch CUDA..."
echo "This may take a few minutes..."

"$MICROMAMBA_DIR/bin/micromamba" create -y -p "$CONDA_ENV" \
    python=3.11 \
    pytorch=$PYTORCH_VERSION \
    torchvision \
    torchaudio \
    pytorch-cuda=12.4 \
    -c pytorch -c nvidia

echo ""
echo "=========================================="
echo "Verifying installation..."
echo "=========================================="

# Activate and test
"$MICROMAMBA_DIR/bin/micromamba" shell -p "$CONDA_ENV" bash -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
else:
    print('ERROR: CUDA not available!')
    exit(1)
" 2>/dev/null || python << 'EOF'
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
else:
    print("ERROR: CUDA not available!")
    exit(1)
EOF

echo ""
echo "=========================================="
echo "Installation complete!"
echo "=========================================="
echo "Activate with: $MICROMAMBA_DIR/bin/micromamba shell -p $CONDA_ENV"
