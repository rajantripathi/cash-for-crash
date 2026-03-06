# SLURM Job Scripts for Isambard AI

This directory contains SLURM job scripts for training Ghost Network GNN models on the Isambard AI supercomputer.

## Available Scripts

### Training Scripts

| Script | Description | GPUs | Time | Memory |
|--------|-------------|------|------|--------|
| `train_gpu.slurm` | Single GPU training (default) | 1 | 4hr | 64GB |
| `train_multi_gpu.slurm` | 4-GPU distributed training | 4 | 6hr | 128GB |
| `train_batch.slurm` | Hyperparameter tuning (array job) | 1 | 2hr | 32GB |
| `train_cpu.slurm` | CPU-only training (fallback) | 0 | 8hr | 64GB |

## Usage

### Basic Job Submission

```bash
# Submit single GPU training job
sbatch ~/ghost-network/slurm/train_gpu.slurm

# Submit batch hyperparameter tuning (4 jobs)
sbatch ~/ghost-network/slurm/train_batch.slurm

# Submit multi-GPU training
sbatch ~/ghost-network/slurm/train_multi_gpu.slurm
```

### Custom Parameters

Set environment variables before submitting:

```bash
export PRESET="large"
export NUM_EPOCHS="200"
export HIDDEN_DIM="256"
export BATCH_SIZE="128"
export LEARNING_RATE="0.0001"
export MODEL_TYPE="gat"
sbatch ~/ghost-network/slurm/train_gpu.slurm
```

### Check Job Status

```bash
# View your jobs
squeue -u $USER

# View job output
tail -f ~/ghost-network/logs/slurm-<JOB_ID>.out

# Cancel job
scancel <JOB_ID>
```

## Configuration

### Presets
- `quick_test` - 5 epochs, fast verification
- `small` - 50 epochs, 64 hidden dim
- `medium` - 100 epochs, 128 hidden dim (default)
- `large` - 200 epochs, 256 hidden dim

### Model Types
- `graphsage` - GraphSAGE GNN (default)
- `gat` - Graph Attention Network
- `heterogeneous` - Heterogeneous GNN

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DATA_PATH` | Path to training data | `$SCRATCH/data/claims.json` |
| `PRESET` | Configuration preset | `medium` |
| `MODEL_TYPE` | GNN model type | `graphsage` |
| `NUM_EPOCHS` | Training epochs | Varies by preset |
| `HIDDEN_DIM` | Hidden dimension | Varies by preset |
| `BATCH_SIZE` | Batch size | Varies by preset |
| `LEARNING_RATE` | Learning rate | `0.001` |
| `USE_TENSORBOARD` | Enable TensorBoard | `true` |

## Output

All scripts save outputs to:
- **Checkpoints:** `~/ghost-network/checkpoints/`
- **Logs:** `~/ghost-network/logs/`
- **SLURM Output:** `~/ghost-network/logs/slurm-<JOB_ID>.out`
- **SLURM Errors:** `~/ghost-network/logs/slurm-<JOB_ID>.err`

## Tips

1. **Start with `quick_test`** to verify everything works
2. **Use `$SCRATCH/data/`** for training data (fast I/O)
3. **Monitor with TensorBoard** to track training progress
4. **Check logs** if job fails
5. **Use interactive sessions** for debugging

## See Also

- [Isambard Documentation](../ISAMBARD.md)
- [Quick Reference](../scripts/isambard/quick_reference.md)
