#!/usr/bin/env bash
# Quick test to check if CUDA can be accessed from Python
# Run this on a GPU compute node

set -euo pipefail

echo "=========================================="
echo "CUDA Availability Test"
echo "=========================================="

# Load CUDA module
module load cudatoolkit/24.11_12.6

# Activate venv
source "$HOME/.venvs/ghostnet-train/bin/activate"

# Set CUDA library paths
export CUDA_HOME="/opt/nvidia/hpc_sdk/Linux_aarch64/24.11/cuda/12.6"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
export PATH="$CUDA_HOME/bin:$PATH"

echo "CUDA_HOME: $CUDA_HOME"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo ""

# Test PyTorch CUDA availability
echo "Testing PyTorch CUDA availability..."
python << 'EOF'
import sys
import torch

print(f"Python:      {sys.version}")
print(f"PyTorch:     {torch.__version__}")
print(f"CUDA built:  {torch.version.cuda}")
print(f"CUDA avail:  {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU count:   {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name} ({props.total_memory / 1024**3:.1f}GB)")
else:
    print("\nERROR: CUDA is not available!")
    print("\nPossible solutions:")
    print("1. Rebuild PyTorch from source with CUDA support")
    print("2. Install PyTorch via conda with CUDA (may have ARM64 support)")
    print("3. Use CPU training (fallback)")
    sys.exit(1)
EOF

echo ""
echo "=========================================="
echo "CUDA test PASSED"
echo "=========================================="
