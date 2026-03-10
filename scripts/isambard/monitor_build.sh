#!/usr/bin/env bash
# Monitor the PyTorch build progress

JOB_ID="${1:-}"

if [ -z "$JOB_ID" ]; then
    # Find the latest build job
    JOB_ID=$(squeue -u $USER -o "%.18i %.9j" | grep build-py | tail -1 | awk '{print $1}')
fi

if [ -z "$JOB_ID" ]; then
    echo "No build job found. Usage: $0 [JOB_ID]"
    exit 1
fi

echo "Monitoring PyTorch build job: $JOB_ID"
echo "Press Ctrl+C to stop monitoring"
echo ""

while true; do
    clear
    echo "=========================================="
    echo "PyTorch Build Monitor - Job $JOB_ID"
    echo "=========================================="
    echo "Time: $(date)"
    echo ""

    # Check job status
    JOB_INFO=$(squeue -j $JOB_ID -o "%.18i %.9P %.8j %.2t %.10M %.6D %R" 2>/dev/null)
    if [ -n "$JOB_INFO" ]; then
        echo "Job Status:"
        echo "$JOB_INFO"
        echo ""
    else
        echo "Job not found in queue (may have completed)"
        echo ""

        # Check if log files exist
        if [ -f "~/${JOB_ID}.stdout.log" ]; then
            echo "Log files exist, showing completion status..."
        fi
    fi

    # Show last 20 lines of stdout
    echo "=== STDOUT (last 20 lines) ==="
    tail -20 ~/2660330.stdout.log 2>/dev/null || echo "No stdout log yet"
    echo ""

    # Show last 10 lines of stderr
    echo "=== STDERR (last 10 lines) ==="
    tail -10 ~/2660330.stderr.log 2>/dev/null || echo "No stderr log yet"
    echo ""

    sleep 10
done
