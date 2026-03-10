# Isambard AI Utilities

Utility scripts for deploying and managing Ghost Network on Isambard AI supercomputer.

## Scripts

| Script | Purpose | Run From |
|--------|---------|----------|
| `setup_env.sh` | Install Python environment and dependencies | Isambard |
| `deploy.sh` | Deploy project files to Isambard | Local machine |
| `upload_data.sh` | Upload training data to scratch storage | Local machine |
| `monitor.sh` | Monitor jobs, GPUs, and disk usage | Isambard |
| `tensorboard.sh` | Start TensorBoard with SSH tunnel setup | Isambard |
| `interactive_test.sh` | Request interactive GPU session for testing | Isambard |

## Quick Start

### 1. Initial Setup (one time)

From your local machine:
```bash
cd "/Users/Freelance Project/cash for crash"
./scripts/isambard/deploy.sh
```

Then on Isambard:
```bash
ssh u6ef.aip2.isambard
cd "$SCRATCH/ghost-network/repo"
bash scripts/isambard/setup_env.sh
source ~/.venvs/ghostnet-train/bin/activate
```

### 2. Upload Data

From your local machine:
```bash
REMOTE_HOST=u6ef.aip2.isambard \
  bash scripts/isambard/upload_data.sh \
  data/processed/training_claims.json \
  '$SCRATCH/ghost-network/data/processed'
```

### 3. Submit Training Job

On Isambard:
```bash
cd "$SCRATCH/ghost-network/repo"
sbatch slurm/train_gpu.slurm
```

### 4. Monitor Progress

```bash
# Check job status
squeue -u $USER

# Use monitoring script
bash "$SCRATCH/ghost-network/repo/scripts/isambard/monitor.sh"

# View logs written by Slurm in the repo checkout
tail -f "$SCRATCH/ghost-network/repo/<JOB_ID>.stdout.log"
```

## Script Details

### setup_env.sh

Sets up the training virtualenv on Isambard:
- Loads the cluster Python and CUDA modules
- Creates `~/.venvs/ghostnet-train`
- Installs PyTorch with CUDA support
- Installs PyTorch Geometric
- Installs training-only project dependencies
- Creates directory structure

### deploy.sh

Uploads project files to Isambard:
- SLURM scripts
- Python source code
- Training scripts
- Configuration files

### upload_data.sh

Uploads training data to scratch storage (fast I/O):
- Processed `training_claims.json` artifact
- Targets `$SCRATCH/ghost-network/data/processed/` on Isambard

### monitor.sh

Displays comprehensive status:
- Active jobs
- Recent checkpoints
- Recent logs
- GPU utilization
- Disk usage

### tensorboard.sh

Starts TensorBoard server:
- Opens port 6006
- Displays SSH tunnel command
- Instructions for accessing from local browser

### interactive_test.sh

Requests interactive GPU session:
- Allocates GPU for 1 hour
- Loads environment
- Runs quick test
- Keeps session open for further testing

## Environment Variables

Some scripts accept environment variables for customization:

```bash
# deploy.sh
export ISAMBARD_USER="u6ef.aip2.isambard"
export PROJECT_DIR="/Users/Freelance Project/cash for crash"
export REMOTE_ROOT="$SCRATCH/ghost-network"

# upload_data.sh
export ISAMBARD_USER="u6ef.aip2.isambard"
export REMOTE_DATA_DIR="$SCRATCH/ghost-network/data/processed"

# tensorboard.sh
export PORT="6006"
export LOGDIR="$SCRATCH/ghost-network/runs"
```

## See Also

- [Isambard Documentation](../../ISAMBARD.md)
- [Quick Reference](quick_reference.md)
- [SLURM Scripts](../../slurm/)
