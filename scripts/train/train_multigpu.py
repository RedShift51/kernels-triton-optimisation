#!/usr/bin/env python3
"""
Multi-GPU Training for 80B model on 3x H100.

Usage:
    deepspeed --num_gpus 3 scripts/train/train_multigpu.py
    deepspeed --num_gpus 3 scripts/train/train_multigpu.py --num_problems 100 --num_rounds 5
"""

import argparse
import os
from datetime import datetime
from pathlib import Path

import torch
import deepspeed

from kernel_rft.trainer_multigpu import MultiGPUTrainer, MultiGPUConfig
from kernel_rft.dataset import ALL_PROBLEMS, get_problems_by_difficulty


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-GPU Kernel RFT Training")
    
    # Model
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-Coder-Next",
                        help="Model name")
    
    # Training
    parser.add_argument("--num_problems", type=int, default=100,
                        help="Number of problems")
    parser.add_argument("--num_rounds", type=int, default=5,
                        help="Number of training rounds")
    parser.add_argument("--rollouts", type=int, default=4,
                        help="Rollouts per problem")
    
    # LoRA
    parser.add_argument("--lora_r", type=int, default=32,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=64,
                        help="LoRA alpha")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="./outputs",
                        help="Output directory")
    
    # DeepSpeed config
    parser.add_argument("--ds_config", type=str, default="configs/ds_config_3gpu.json",
                        help="DeepSpeed config file")
    
    # Difficulty filter
    parser.add_argument("--min_difficulty", type=int, default=2,
                        help="Minimum problem difficulty")
    parser.add_argument("--max_difficulty", type=int, default=4,
                        help="Maximum problem difficulty (start easier)")
    
    # DeepSpeed args (added automatically)
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="Local rank for distributed training")
    
    parser = deepspeed.add_config_arguments(parser)
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Setup distributed
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    
    if local_rank == 0:
        print("\n" + "=" * 60)
        print("MULTI-GPU KERNEL RFT")
        print("=" * 60)
        print(f"GPUs: {world_size}")
        print(f"Model: {args.model}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print("=" * 60)
    
    # Create config
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{args.output_dir}/multigpu_run_{timestamp}"
    
    config = MultiGPUConfig(
        model_name=args.model,
        num_rounds=args.num_rounds,
        num_problems=args.num_problems,
        rollouts_per_problem=args.rollouts,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        output_dir=output_dir,
    )
    
    # Select problems
    problems = get_problems_by_difficulty(
        min_level=args.min_difficulty,
        max_level=args.max_difficulty
    )[:args.num_problems]
    
    if local_rank == 0:
        print(f"\nSelected {len(problems)} problems (difficulty {args.min_difficulty}-{args.max_difficulty})")
    
    # Create trainer
    trainer = MultiGPUTrainer(
        config=config,
        ds_config_path=args.ds_config,
        problems=problems,
    )
    
    # Setup and train
    trainer.setup()
    trainer.train()
    
    if local_rank == 0:
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)


if __name__ == "__main__":
    main()
