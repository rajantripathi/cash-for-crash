# Isambard AI Quick Reference

## SSH Connection
```bash
clifton auth                          # Authenticate
ssh u6ef.aip2.isambard               # Connect
```

## Environment
```bash
source ~/.venvs/ghostnet-train/bin/activate
```

## Check GPU Status
```bash
nvidia-smi                            # Show GPUs
nvidia-smi -l 1                       # Continuous update
```

## Training Jobs
```bash
# Submit job
cd "$SCRATCH/ghost-network"
sbatch slurm/train_gpu.slurm

# Check status
squeue -u $USER

# Cancel job
scancel <JOB_ID>

# Interactive GPU session
srun --partition=workq --gres=gpu:1 --time=01:00:00 --pty bash
```

## File Transfer
```bash
# Upload project
cd "/Users/Freelance Project/cash for crash"
./scripts/isambard/deploy.sh

# Upload data
./scripts/isambard/upload_data.sh data/processed/training_claims.json /scratch/$USER/ghost-network/data/processed/

# Manual upload
scp training_claims.json u6ef.aip2.isambard:/scratch/$USER/ghost-network/data/processed/
```

## Monitoring
```bash
# View logs
tail -f "$SCRATCH/ghost-network/runs/train-<JOB_ID>/stdout.log"

# Monitor script
bash "$SCRATCH/ghost-network/scripts/isambard/monitor.sh"

# Start TensorBoard
bash "$SCRATCH/ghost-network/scripts/isambard/tensorboard.sh"

# SSH tunnel for TensorBoard (from local machine)
ssh -L 6006:localhost:6006 u6ef.aip2.isambard -N
```

## Quick Test
```bash
# Interactive session with quick test
bash "$SCRATCH/ghost-network/scripts/isambard/interactive_test.sh"

# Or manual
srun --partition=workq --gres=gpu:1 --time=00:30:00 --pty bash
source ~/.venvs/ghostnet-train/bin/activate
cd "$SCRATCH/ghost-network"
python train_model.py --data_path "$SCRATCH/ghost-network/data/processed/training_claims.json" --preset quick_test --device cuda
```

## Environment Variables
```bash
export DATA_PATH="$SCRATCH/ghost-network/data/processed/training_claims.json"  # Training data
export PRESET="medium"                            # Config preset
export MODEL_TYPE="graphsage"                     # GNN type
export NUM_EPOCHS="100"                           # Training epochs
export BATCH_SIZE="64"                            # Batch size
export NUM_WORKERS="8"                            # Data workers
export RUN_ROOT="$SCRATCH/ghost-network/runs"     # Run artifacts
```

## Presets
| Preset | Description |
|--------|-------------|
| `quick_test` | 5 epochs, for testing |
| `small` | 50 epochs, 64 hidden dim |
| `medium` | 100 epochs, 128 hidden dim |
| `large` | 200 epochs, 256 hidden dim |

## SLURM Scripts
| Script | Purpose |
|--------|---------|
| `train_gpu.slurm` | Single GPU training |
| `train_batch.slurm` | Hyperparameter tuning (array) |
| `train_multi_gpu.slurm` | 4-GPU distributed |
| `train_cpu.slurm` | CPU-only training |

## Troubleshooting
```bash
# Check job details
scontrol show job <JOB_ID>

# Check why job is pending
squeue -u $USER --start

# Check available resources
sinfo

# Check disk usage
df -h "$SCRATCH/ghost-network"
df -h $SCRATCH

# Check Python environment
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
python -c "import torch_geometric; print(torch_geometric.__version__)"
```

## Paths
```
$SCRATCH/ghost-network/                  # Project root on scratch
$SCRATCH/ghost-network/backend/          # Source code
$SCRATCH/ghost-network/models/           # Model definitions
$SCRATCH/ghost-network/slurm/            # SLURM scripts
$SCRATCH/ghost-network/scripts/          # Utility scripts
$SCRATCH/ghost-network/data/processed/   # Training data
$SCRATCH/ghost-network/runs/             # Run artifacts
```

## Training Command Examples
```bash
# Basic training
python train_model.py --data_path "$SCRATCH/ghost-network/data/processed/training_claims.json" --preset medium --device cuda

# Custom parameters
python train_model.py --data_path "$SCRATCH/ghost-network/data/processed/training_claims.json" --num_epochs 200 --batch_size 128

# With specific model
python train_model.py --data_path "$SCRATCH/ghost-network/data/processed/training_claims.json" --model_type gat --preset large

# Resume from checkpoint
python train_model.py --data_path "$SCRATCH/ghost-network/data/processed/training_claims.json" --resume_from "$SCRATCH/ghost-network/runs/<RUN_ID>/checkpoints/best_model.pt"
```
