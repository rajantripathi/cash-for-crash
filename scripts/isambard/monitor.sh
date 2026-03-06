#!/usr/bin/env bash
# Monitor Ghost Network training jobs and run artifacts on a Slurm cluster.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SCRATCH:-$HOME}/ghost-network}"
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/runs}"

echo "=========================================="
echo "Ghost Network Job Monitor"
echo "=========================================="
echo "Updated at: $(date)"
echo "Run root:   $RUN_ROOT"
echo

if command -v squeue >/dev/null 2>&1; then
  JOBS="$(squeue -u "$USER" --noheader | wc -l | tr -d ' ')"
  if [ "$JOBS" = "0" ]; then
    echo "No jobs currently running or queued."
  else
    echo "Active jobs: $JOBS"
    squeue -u "$USER" -o "%.10i %.20j %.8u %.8T %.10M %.9l %.6D %R"
  fi
else
  echo "squeue not available on this host."
fi

echo
echo "=========================================="
echo "Recent run directories"
echo "=========================================="
if [ -d "$RUN_ROOT" ]; then
  find "$RUN_ROOT" -maxdepth 1 -mindepth 1 -type d -print | sort | tail -5
else
  echo "Run root not found."
fi

echo
echo "=========================================="
echo "Recent checkpoints"
echo "=========================================="
if [ -d "$RUN_ROOT" ]; then
  find "$RUN_ROOT" -type f \( -name "best_model.pt" -o -name "final_model.pt" \) -mtime -2 -print | sort | tail -10
else
  echo "No run root available."
fi

echo
echo "=========================================="
echo "GPU Usage"
echo "=========================================="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader || true
else
  echo "nvidia-smi not available."
fi
