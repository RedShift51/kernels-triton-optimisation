#!/bin/bash
# Launch script for 3x H100 Multi-GPU Training
# Usage: ./launch_3gpu.sh

set -e

echo "======================================"
echo "KERNEL RFT - 3x H100 TRAINING"
echo "======================================"

# Check GPUs
NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
echo "Found $NUM_GPUS GPUs"

if [ "$NUM_GPUS" -lt 3 ]; then
    echo "Error: Need at least 3 GPUs, found $NUM_GPUS"
    exit 1
fi

# Default settings
MODEL="${MODEL:-Qwen/Qwen3-Coder-Next}"
NUM_PROBLEMS="${NUM_PROBLEMS:-100}"
NUM_ROUNDS="${NUM_ROUNDS:-5}"
ROLLOUTS="${ROLLOUTS:-4}"
MIN_DIFF="${MIN_DIFF:-2}"
MAX_DIFF="${MAX_DIFF:-4}"

echo ""
echo "Configuration:"
echo "  Model: $MODEL"
echo "  Problems: $NUM_PROBLEMS"
echo "  Rounds: $NUM_ROUNDS"
echo "  Rollouts: $ROLLOUTS"
echo "  Difficulty: $MIN_DIFF - $MAX_DIFF"
echo ""

# Check DeepSpeed config
if [ ! -f "ds_config_3gpu.json" ]; then
    echo "Error: ds_config_3gpu.json not found"
    exit 1
fi

# Launch training
echo "Launching DeepSpeed with 3 GPUs..."
echo ""

deepspeed --num_gpus 3 train_multigpu.py \
    --model "$MODEL" \
    --num_problems $NUM_PROBLEMS \
    --num_rounds $NUM_ROUNDS \
    --rollouts $ROLLOUTS \
    --min_difficulty $MIN_DIFF \
    --max_difficulty $MAX_DIFF \
    --ds_config ds_config_3gpu.json

echo ""
echo "======================================"
echo "TRAINING COMPLETE"
echo "======================================"
