#!/usr/bin/env bash
# Install PyTorch Geometric after PyTorch CUDA build is complete.
# Run this script AFTER build_pytorch_cuda.sh succeeds.

set -euo pipefail

VENV_DIR="${VENV_DIR:-$HOME/.venvs/ghostnet-train}"
PYTORCH_VERSION="${PYTORCH_VERSION:-2.5.0}"
CUDA_VERSION="${CUDA_VERSION:-12.6}"

echo "=========================================="
echo "Install PyTorch Geometric (CUDA)"
echo "=========================================="
echo "Venv:       $VENV_DIR"
echo "PyTorch:    $PYTORCH_VERSION"
echo "CUDA:       $CUDA_VERSION"
echo "=========================================="

# Activate venv
source "$VENV_DIR/bin/activate"

# Check PyTorch installation
python << 'EOF'
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("ERROR: PyTorch is not built with CUDA support!")
    exit(1)
EOF

# Install PyTorch Geometric and dependencies
echo ""
echo "Installing PyTorch Geometric..."

# Install core dependencies
python -m pip install --upgrade pip
python -m pip install \
    torch-geometric \
    torch-scatter \
    torch-sparse \
    pyg-lib \
    --extra-index-url https://data.pyg.org/whl/torch-${PYTORCH_VERSION}+cu${CUDA_VERSION//.}.html

# If the above fails (common for ARM64), fall back to source builds
if [ $? -ne 0 ]; then
    echo ""
    echo "Binary install failed, installing from source..."
    python -m pip install torch-geometric
    python -m pip install torch-scatter torch-sparse pyg-lib \
        --no-binary :all: \
        --extra-index-url https://data.pyg.org/whl/torch-${PYTORCH_VERSION}+cu${CUDA_VERSION//.}.html
fi

# Install remaining training dependencies
echo ""
echo "Installing remaining dependencies..."
python -m pip install \
    numpy pandas scipy scikit-learn \
    networkx python-louvain igraph \
    pyyaml python-dotenv tqdm \
    requests httpx tensorboard

# Verify installation
echo ""
echo "=========================================="
echo "Verifying installation..."
echo "=========================================="

python << 'EOF'
import torch
import torch_geometric

print(f"PyTorch:         {torch.__version__}")
print(f"CUDA available:  {torch.cuda.is_available()}")
print(f"PyG:             {torch_geometric.__version__}")

if torch.cuda.is_available():
    # Test CUDA tensor creation
    x = torch.randn(100, 16).cuda()
    print(f"CUDA tensor test: PASS (shape: {x.shape})")

    # Test PyG with CUDA
    from torch_geometric.data import Data
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long).cuda()
    x = torch.randn(3, 4).cuda()
    data = Data(x=x, edge_index=edge_index)
    print(f"PyG CUDA test:     PASS")
else:
    print("ERROR: CUDA not available!")
    exit(1)
EOF

echo ""
echo "=========================================="
echo "PyTorch Geometric installation complete!"
echo "=========================================="
