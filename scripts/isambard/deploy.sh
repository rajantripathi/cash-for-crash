#!/bin/bash
# Ghost Network Deployment Script for Isambard AI
# Run this from your local machine to upload project to Isambard

set -e

# Configuration
REMOTE_HOST="${REMOTE_HOST:-u6ef.aip2.isambard}"
PROJECT_DIR="${PROJECT_DIR:-/Users/Freelance Project/cash for crash}"
REMOTE_DIR="${REMOTE_DIR:-\$SCRATCH/ghost-network/repo}"

echo "=========================================="
echo "Ghost Network Deployment to Isambard AI"
echo "=========================================="
echo "Remote Host: $REMOTE_HOST"
echo "Remote Directory: $REMOTE_DIR"
echo "Local Directory: $PROJECT_DIR"
echo "=========================================="

# Check if SSH connection is available
echo ""
echo "Testing SSH connection..."
ssh -o ConnectTimeout=10 "$REMOTE_HOST" "echo 'Connection successful'" || {
  echo "ERROR: Cannot connect to Isambard. Please check:"
  echo "  1. SSH access is configured"
  echo "  2. VPN is connected if required"
  echo "  3. REMOTE_HOST is correct: $REMOTE_HOST"
  exit 1
}

# Create remote directory structure
echo ""
echo "Creating remote directory structure..."
ssh "$REMOTE_HOST" "mkdir -p $REMOTE_DIR $REMOTE_DIR/slurm $REMOTE_DIR/scripts/isambard \$SCRATCH/ghost-network/data/processed \$SCRATCH/ghost-network/runs"

# Upload SLURM scripts
echo ""
echo "Uploading SLURM scripts..."
rsync -avz --progress \
  "$PROJECT_DIR/slurm/" \
  "$REMOTE_HOST:$REMOTE_DIR/slurm/"

# Upload scripts
echo ""
echo "Uploading scripts..."
rsync -avz --progress \
  "$PROJECT_DIR/scripts/" \
  "$REMOTE_HOST:$REMOTE_DIR/scripts/"

# Upload Python source code
echo ""
echo "Uploading backend source code..."
rsync -avz --progress \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache' \
  --exclude='*.pyo' \
  "$PROJECT_DIR/backend/" \
  "$REMOTE_HOST:$REMOTE_DIR/backend/"

# Upload models
echo ""
echo "Uploading model definitions..."
rsync -avz --progress \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache' \
  --exclude='checkpoints/*' \
  "$PROJECT_DIR/models/" \
  "$REMOTE_HOST:$REMOTE_DIR/models/"

# Upload training scripts
echo ""
echo "Uploading training scripts..."
rsync -avz --progress \
  "$PROJECT_DIR/train_model.py" \
  "$PROJECT_DIR/generate_training_data.py" \
  "$PROJECT_DIR/run_training_pipeline.py" \
  "$REMOTE_HOST:$REMOTE_DIR/"

# Upload configuration files
echo ""
echo "Uploading configuration files..."
rsync -avz --progress \
  "$PROJECT_DIR/requirements.txt" \
  "$PROJECT_DIR/.env.example" \
  "$PROJECT_DIR/CLAUDE.md" \
  "$REMOTE_HOST:$REMOTE_DIR/"

# Create .env file if it doesn't exist
echo ""
echo "Checking for .env file..."
ssh "$REMOTE_HOST" "cd $REMOTE_DIR && if [ ! -f .env ]; then cp .env.example .env && echo 'Created .env from .env.example'; fi"

# Set permissions on SLURM scripts
echo ""
echo "Setting permissions on SLURM scripts..."
ssh "$REMOTE_HOST" "chmod +x $REMOTE_DIR/slurm/*.slurm $REMOTE_DIR/scripts/isambard/*.sh"

# Verify installation
echo ""
echo "=========================================="
echo "Verifying installation..."
echo "=========================================="
ssh "$REMOTE_HOST" "REMOTE_DIR=$REMOTE_DIR bash -s" << 'ENDSSH'
cd "$REMOTE_DIR"
echo ""
echo "Files uploaded:"
echo "  SLURM scripts: $(ls slurm/*.slurm 2>/dev/null | wc -l)"
echo "  Python modules: $(find backend -name '*.py' 2>/dev/null | wc -l)"
echo "  Model modules: $(find models -name '*.py' 2>/dev/null | wc -l)"
echo "  Training scripts: $(ls -1 *.py 2>/dev/null | wc -l)"
ENDSSH

echo ""
echo "=========================================="
echo "Deployment complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Upload training data:"
echo "     REMOTE_HOST=$REMOTE_HOST bash scripts/isambard/upload_data.sh data/processed/training_claims.json \$SCRATCH/ghost-network/data/processed"
echo ""
echo "  2. SSH to Isambard and setup environment:"
echo "     ssh $REMOTE_HOST"
echo "     cd $REMOTE_DIR"
echo "     bash scripts/isambard/setup_env.sh"
echo ""
echo "  3. Submit training job:"
echo "     ssh $REMOTE_HOST 'cd $REMOTE_DIR && sbatch slurm/train_gpu.slurm'"
echo ""
echo "  4. Monitor job:"
echo "     ssh $REMOTE_HOST 'cd $REMOTE_DIR && bash scripts/isambard/monitor.sh'"
echo ""
echo "  5. Check logs:"
echo "     ssh $REMOTE_HOST 'tail -f \$SCRATCH/ghost-network/runs/<RUN_ID>/stdout.log'"
