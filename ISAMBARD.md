# Ghost Network on Isambard AI

Guide for deploying and training Ghost Network GNN models on the Isambard AI supercomputer.

## Table of Contents
- [Overview](#overview)
- [Quick Start](#quick-start)
- [Environment Setup](#environment-setup)
- [Deployment](#deployment)
- [Training Jobs](#training-jobs)
- [Monitoring](#monitoring)
- [Troubleshooting](#troubleshooting)
- [Reference](#reference)

---

## Overview

### Isambard AI Resources

**Account Details:**
- **Username:** `rajantripathi.u6ef` (project `u6ef`)
- **Project:** `/projects/u6ef`
- **Login Node:** `u6ef.aip2.isambard`
- **Home Directory:** `/home/u6ef/rajantripathi.u6ef` (14PB available)
- **Scratch Directory:** `/scratch/u6ef/rajantripathi.u6ef` (fast I/O, recommended for data)

**Compute Resources:**
- **Partition:** `workq`
- **GPUs per Node:** 4x (H100/A100)
- **CUDA Versions:** 11.8, 12.6 (via `cudatoolkit/24.11_12.6`)
- **Python:** `cray-python/3.11.7` or conda environment

**Project Location:**
- **Remote repo:** `$SCRATCH/ghost-network/repo`
- **Data:** `$SCRATCH/ghost-network/data/processed/`
- **Runs/logs:** `$SCRATCH/ghost-network/runs/`

---

## Quick Start

Latest verified status on 2026-03-07:

- Quick GPU smoke training completed successfully.
- Successful Slurm job: `2669754`
- Summary metrics:
  - best epoch: `4`
  - best val loss: `0.5147`
  - test AUC: `0.4817`

Treat that run as environment and pipeline validation, not as a model-quality signoff.

### 1. Initial Setup (run once)

From your local machine:

```bash
# Authenticate with Isambard
clifton auth

# Deploy project
cd "/Users/Freelance Project/cash for crash"
./scripts/isambard/deploy.sh

# Upload processed training data
REMOTE_HOST=u6ef.aip2.isambard \
  bash scripts/isambard/upload_data.sh \
  data/processed/training_claims.json \
  '$SCRATCH/ghost-network/data/processed'

# SSH to Isambard
ssh u6ef.aip2.isambard

# Setup Python environment
cd "$SCRATCH/ghost-network/repo"
bash scripts/isambard/setup_env.sh
source ~/.venvs/ghostnet-train/bin/activate
```

### 2. Upload Training Data

```bash
# From local machine
REMOTE_HOST=u6ef.aip2.isambard \
  bash scripts/isambard/upload_data.sh \
  data/processed/training_claims.json \
  '$SCRATCH/ghost-network/data/processed'

# Or manually
scp data/processed/training_claims.json \
  u6ef.aip2.isambard:/scratch/u6ef/rajantripathi.u6ef/ghost-network/data/processed/
```

### 3. Submit Training Job

```bash
# SSH to Isambard
ssh u6ef.aip2.isambard

# Submit GPU training job
cd "$SCRATCH/ghost-network/repo"
sbatch slurm/train_gpu.slurm

# Monitor job
watch -n 5 squeue -u $USER
```

### 4. View Results

```bash
# Check logs from the repo checkout
tail -f "$SCRATCH/ghost-network/repo/<JOB_ID>.stdout.log"

# Or use monitoring script
cd "$SCRATCH/ghost-network/repo"
bash scripts/isambard/monitor.sh
```

---

## Environment Setup

### Option 1: Automated Setup

```bash
ssh u6ef.aip2.isambard
cd "$SCRATCH/ghost-network/repo"
bash scripts/isambard/setup_env.sh
```

This script will:
1. Load the cluster Python/CUDA modules
2. Create the `~/.venvs/ghostnet-train` virtualenv
3. Install PyTorch with CUDA support
4. Install PyTorch Geometric
5. Install training-only project dependencies
6. Create directory structure

### Option 2: Manual Setup

```bash
# Load cluster modules
module purge
module load cray-python/3.11.7
module load cudatoolkit/24.11_12.6

# Create environment
python3 -m venv "$HOME/.venvs/ghostnet-train"
source "$HOME/.venvs/ghostnet-train/bin/activate"

# Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install PyTorch Geometric
pip install torch-geometric

# Install dependencies used by cluster training
pip install \
  numpy pandas scipy scikit-learn networkx python-louvain igraph \
  pyyaml python-dotenv tqdm requests httpx tensorboard
```

### Verify Installation

```bash
source ~/.venvs/ghostnet-train/bin/activate

python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
python -c "import torch_geometric; print(f'PyG: {torch_geometric.__version__}')"
```

---

## Deployment

### Deploy Project Files

From your local machine:

```bash
cd "/Users/Freelance Project/cash for crash"

# Automated deployment
./scripts/isambard/deploy.sh

# This will upload:
# - SLURM scripts
# - Python source code
# - Training scripts
# - Configuration files
```

### Manual Deployment

```bash
# Upload project
rsync -avz --exclude='.venv' \
  --exclude='__pycache__' \
  --exclude='node_modules' \
  --exclude='htmlcov' \
  --exclude='.pytest_cache' \
  . u6ef.aip2.isambard:'$SCRATCH/ghost-network/repo/'

# Upload specific files
scp train_model.py u6ef.aip2.isambard:'$SCRATCH/ghost-network/repo/'
scp -r backend u6ef.aip2.isambard:'$SCRATCH/ghost-network/repo/'
scp -r models u6ef.aip2.isambard:'$SCRATCH/ghost-network/repo/'
```

### Upload Training Data

```bash
# Automated
REMOTE_HOST=u6ef.aip2.isambard \
  bash scripts/isambard/upload_data.sh \
  data/processed/training_claims.json \
  '$SCRATCH/ghost-network/data/processed'

# Manual (to scratch for fast I/O)
scp data/processed/training_claims.json \
  u6ef.aip2.isambard:/scratch/u6ef/rajantripathi.u6ef/ghost-network/data/processed/
```

---

## Training Jobs

### SLURM Scripts

| Script | Purpose | GPUs | Time | Memory |
|--------|---------|------|------|--------|
| `train_gpu.slurm` | Single GPU training | 1 | 4hr | 64GB |
| `train_batch.slurm` | Hyperparameter tuning (array job) | 1 | 2hr | 32GB |
| `train_multi_gpu.slurm` | 4-GPU distributed training | 4 | 6hr | 128GB |
| `train_cpu.slurm` | CPU-only training | 0 | 8hr | 64GB |

### Submit Jobs

#### Basic GPU Training

```bash
cd "$SCRATCH/ghost-network/repo"
sbatch slurm/train_gpu.slurm
```

#### With Custom Parameters

```bash
# Via environment variables
cd "$SCRATCH/ghost-network/repo"
sbatch --export=PRESET=large,NUM_EPOCHS=200,HIDDEN_DIM=256 slurm/train_gpu.slurm

# Or edit the script directly
```

#### Batch Hyperparameter Tuning

```bash
# Runs 4 jobs with different hyperparameters
cd "$SCRATCH/ghost-network/repo"
sbatch slurm/train_batch.slurm

# Check results
ls "$SCRATCH/ghost-network/runs"/batch_*/
```

#### Interactive GPU Session

```bash
# Request interactive session
srun --partition=workq --gres=gpu:1 --time=01:00:00 --pty bash

# Load environment
module purge
module load cray-python/3.11.7
module load cudatoolkit/24.11_12.6
source ~/.venvs/ghostnet-train/bin/activate

# Run training
cd "$SCRATCH/ghost-network/repo"
python train_model.py --data_path "$SCRATCH/ghost-network/data/processed/training_claims.json" --preset quick_test --device cuda
```

### Job Configuration

The training scripts support many parameters via environment variables:

```bash
# Set variables before submitting sbatch
export DATA_PATH="$SCRATCH/ghost-network/data/processed/training_claims.json"
export PRESET="medium"
export MODEL_TYPE="graphsage"
export NUM_EPOCHS="100"
export HIDDEN_DIM="128"
export BATCH_SIZE="64"
export LEARNING_RATE="0.001"
export USE_TENSORBOARD="true"

cd "$SCRATCH/ghost-network/repo"
sbatch slurm/train_gpu.slurm
```

---

## Monitoring

### Job Status

```bash
# Check your jobs
squeue -u $USER

# Detailed view
squeue -u $USER -o "%.10i %.20j %.8u %.8T %.10M %.9l %.6D %R"

# Job details
scontrol show job <JOB_ID>
```

### View Logs

```bash
# Follow log in real-time
tail -f "$SCRATCH/ghost-network/repo/<JOB_ID>.stdout.log"

# View error log
tail -f "$SCRATCH/ghost-network/repo/<JOB_ID>.stderr.log"

# Use monitoring script
cd "$SCRATCH/ghost-network/repo"
bash scripts/isambard/monitor.sh
```

### TensorBoard

#### Start TensorBoard on Isambard

```bash
ssh u6ef.aip2.isambard
cd "$SCRATCH/ghost-network/repo"
bash scripts/isambard/tensorboard.sh
```

#### Access from Local Machine

In a new terminal on your local machine:

```bash
# Create SSH tunnel
ssh -L 6006:localhost:6006 u6ef.aip2.isambard -N

# Open browser to http://localhost:6006
```

#### Alternative: Start TensorBoard Directly

```bash
# On Isambard
ssh u6ef.aip2.isambard
module purge
module load cray-python/3.11.7
module load cudatoolkit/24.11_12.6
source ~/.venvs/ghostnet-train/bin/activate
cd "$SCRATCH/ghost-network/repo"
tensorboard --logdir "$SCRATCH/ghost-network/runs" --host 0.0.0.0 --port 6006

# Then create SSH tunnel from local machine
```

### GPU Monitoring

```bash
# On a compute node with GPU
nvidia-smi

# Continuous monitoring
watch -n 1 nvidia-smi
```

---

## Troubleshooting

### Common Issues

#### 1. Out of Memory

**Symptoms:** Job fails with CUDA OOM error

**Solutions:**
- Reduce batch size: `export BATCH_SIZE=32`
- Use smaller model: `export PRESET=small`
- Reduce graph size: Add `--max_graph_size 50000`

#### 2. Module Not Found

**Symptoms:** ImportError for torch_geometric or similar

**Solutions:**
```bash
# Reinstall PyTorch Geometric in the training virtualenv
source ~/.venvs/ghostnet-train/bin/activate
pip install --upgrade torch-geometric
```

#### 3. Connection Refused

**Symptoms:** Cannot SSH to Isambard

**Solutions:**
```bash
# Re-authenticate
clifton auth

# Check VPN if required
# Verify hostname: u6ef.aip2.isambard
```

#### 4. Data File Not Found

**Symptoms:** FileNotFoundError for training data

**Solutions:**
```bash
# Check data location
ls "$SCRATCH/ghost-network/data/processed/"

# Upload data if missing
# From local machine:
scp data/processed/training_claims.json \
  u6ef.aip2.isambard:/scratch/u6ef/rajantripathi.u6ef/ghost-network/data/processed/
```

#### 5. Job Stuck in Queue

**Symptoms:** Job shows "PD" (pending) status

**Solutions:**
```bash
# Check queue status
sinfo

# Check why job is pending
squeue -u $USER --start

# Try different partition or time
cd "$SCRATCH/ghost-network/repo"
sbatch --partition=workq --time=02:00:00 slurm/train_gpu.slurm
```

### Debug Mode

For debugging, run an interactive session:

```bash
srun --partition=workq --gres=gpu:1 --time=01:00:00 --pty bash

# Then run with verbose logging
cd "$SCRATCH/ghost-network/repo"
python train_model.py --data_path "$SCRATCH/ghost-network/data/processed/training_claims.json" --preset quick_test --verbose --device cuda
```

---

## Reference

### Directory Structure

```
$SCRATCH/ghost-network/repo/
├── backend/
│   ├── api/          # FastAPI routes and schemas
│   ├── core/         # GNN models, graph builder, feature extractor
│   ├── agents/       # LangGraph multi-agent system
│   ├── rag/          # Vector store and LLM explanation
│   └── data/         # Schema definitions, data loaders
├── models/
│   └── gnn/          # GNN training and configuration
├── slurm/            # SLURM job scripts
├── scripts/
│   └── isambard/     # Isambard-specific utilities
└── *.py              # Training entry points

$SCRATCH/ghost-network/data/processed/   # Training data (fast I/O)
$SCRATCH/ghost-network/runs/             # Checkpoints, TensorBoard logs, run output
```

### Useful Commands

```bash
# Connection
ssh u6ef.aip2.isambard              # SSH to Isambard
clifton auth                         # Re-authenticate

# File operations
scp local-file u6ef.aip2.isambard:'$SCRATCH/ghost-network/repo/'
rsync -avz dir/ u6ef.aip2.isambard:'$SCRATCH/ghost-network/repo/'

# Job management
sbatch job.slurm                     # Submit job
squeue -u $USER                      # Check queue
scancel <JOB_ID>                     # Cancel job
scontrol show job <JOB_ID>           # Job details

# Monitoring
tail -f "$SCRATCH/ghost-network/repo/<JOB_ID>.stdout.log"  # Watch output
nvidia-smi                           # GPU status
df -h $SCRATCH                       # Disk usage

# Environment
source ~/.venvs/ghostnet-train/bin/activate  # Activate environment
ls ~/.venvs                          # List virtualenvs
module avail                         # Available modules
```

### Training Presets

| Preset | Epochs | Hidden Dim | Batch Size | Use Case |
|--------|--------|------------|------------|----------|
| `quick_test` | 5 | 64 | 16 | Quick verification |
| `small` | 50 | 64 | 32 | Fast iteration |
| `medium` | 100 | 128 | 64 | Default training |
| `large` | 200 | 256 | 128 | Production model |

### Model Types

| Type | Description | Best For |
|------|-------------|----------|
| `graphsage` | GraphSAGE GNN | General purpose |
| `gat` | Graph Attention Network | Attention-based analysis |
| `heterogeneous` | Heterogeneous GNN | Multi-type node/edge graphs |

---

## Support

For issues specific to Ghost Network:
1. Check the logs in `$SCRATCH/ghost-network/repo/` and `$SCRATCH/ghost-network/runs/`
2. Verify data files exist in `$SCRATCH/ghost-network/data/processed/`
3. Test with `quick_test` preset first
4. Check GPU availability with `nvidia-smi`

For Isambard-specific issues:
- Documentation: https://www.isambard.ai/
- Support: isambard-support@bris.ac.uk
- Queue status: https://monitoring.isambard.ai/
