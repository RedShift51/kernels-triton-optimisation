#!/usr/bin/env python3
"""
Kernel RFT Phase 1 - Main Entry Point
Iterative Reinforcement Fine-Tuning for Triton kernel generation.

Usage:
    python scripts/train/main.py --config configs/config.yaml
    python scripts/train/main.py --num_problems 50 --num_rounds 3
"""

import argparse
import yaml
import torch
from pathlib import Path
from datetime import datetime

from kernel_rft.model import ModelManager
from kernel_rft.evaluator import KernelEvaluator
from kernel_rft.trainer import IterativeRFTTrainer, TrainingConfig
from kernel_rft.dataset import ALL_PROBLEMS, get_problems_by_difficulty


def parse_args():
    parser = argparse.ArgumentParser(description="Kernel RFT Phase 1 Training")
    
    # Config file
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                        help="Path to config file")
    
    # Model
    parser.add_argument("--model", type=str, default=None,
                        help="Model name (overrides config)")
    
    # Training
    parser.add_argument("--num_problems", type=int, default=None,
                        help="Number of problems to train on")
    parser.add_argument("--num_rounds", type=int, default=None,
                        help="Number of training rounds")
    parser.add_argument("--rollouts", type=int, default=None,
                        help="Rollouts per problem")
    
    # Hardware
    parser.add_argument("--device", type=int, default=0,
                        help="CUDA device ID")
    
    # Output
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory")
    
    # Difficulty filter
    parser.add_argument("--min_difficulty", type=int, default=2,
                        help="Minimum problem difficulty (2-5)")
    parser.add_argument("--max_difficulty", type=int, default=5,
                        help="Maximum problem difficulty (2-5)")
    
    # Debug
    parser.add_argument("--debug", action="store_true",
                        help="Debug mode (fewer problems, shorter generation)")
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    
    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        config = load_config(str(config_path))
        print(f"Loaded config from {config_path}")
    else:
        print(f"Config file not found: {config_path}, using defaults")
        config = {}
    
    # Check CUDA
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for kernel RFT training")
    
    device_id = args.device
    print(f"\n{'='*60}")
    print("KERNEL RFT PHASE 1")
    print(f"{'='*60}")
    print(f"GPU: {torch.cuda.get_device_name(device_id)}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"{'='*60}")
    
    # Model configuration
    model_config = config.get("model", {})
    model_name = args.model or model_config.get("name", "Qwen/Qwen3-Coder-Next")
    
    # LoRA configuration
    lora_config = config.get("lora", {})
    if lora_config.get("enabled", True):
        lora_params = {
            "r": lora_config.get("r", 32),
            "lora_alpha": lora_config.get("lora_alpha", 64),
            "target_modules": lora_config.get("target_modules", [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ]),
            "lora_dropout": lora_config.get("lora_dropout", 0.05),
            "bias": lora_config.get("bias", "none"),
            "task_type": lora_config.get("task_type", "CAUSAL_LM"),
        }
    else:
        lora_params = None
    
    # Training configuration
    train_config = config.get("training", {})
    gen_config = config.get("generation", {})
    
    # Debug mode overrides
    if args.debug:
        num_problems = 5
        num_rounds = 2
        rollouts = 2
        max_new_tokens = 1024
    else:
        num_problems = args.num_problems or train_config.get("num_problems", 50)
        num_rounds = args.num_rounds or train_config.get("num_rounds", 3)
        rollouts = args.rollouts or train_config.get("rollouts_per_problem", 4)
        max_new_tokens = gen_config.get("max_new_tokens", 2048)
    
    # Output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or config.get("logging", {}).get("output_dir", "./outputs")
    output_dir = f"{output_dir}/run_{timestamp}"
    
    training_config = TrainingConfig(
        num_rounds=num_rounds,
        num_problems=num_problems,
        rollouts_per_problem=rollouts,
        learning_rate=train_config.get("learning_rate", 5e-6),
        weight_decay=train_config.get("weight_decay", 0.01),
        warmup_ratio=train_config.get("warmup_ratio", 0.1),
        micro_batch_size=train_config.get("micro_batch_size", 1),
        gradient_accumulation_steps=train_config.get("gradient_accumulation_steps", 4),
        kl_coef=train_config.get("kl_coef", 0.05),
        reward_delta=train_config.get("reward_delta", 1.8),
        max_new_tokens=max_new_tokens,
        temperature=gen_config.get("temperature", 1.0),
        top_p=gen_config.get("top_p", 0.95),
        top_k=gen_config.get("top_k", 40),
        output_dir=output_dir,
        log_every_n_steps=config.get("logging", {}).get("log_every_n_steps", 10),
        save_every_n_rounds=config.get("logging", {}).get("save_every_n_rounds", 1),
    )
    
    print(f"\nTraining Configuration:")
    print(f"  Model: {model_name}")
    print(f"  Problems: {num_problems}")
    print(f"  Rounds: {num_rounds}")
    print(f"  Rollouts per problem: {rollouts}")
    print(f"  LoRA: {'enabled' if lora_params else 'disabled'}")
    print(f"  Output: {output_dir}")
    
    # Load model
    print(f"\nLoading model...")
    model_manager = ModelManager(
        model_name=model_name,
        torch_dtype=model_config.get("torch_dtype", "bfloat16"),
        device_map=model_config.get("device_map", "cuda"),
        trust_remote_code=model_config.get("trust_remote_code", True),
        attn_implementation=model_config.get("attn_implementation", "flash_attention_2"),
        lora_config=lora_params,
    )
    model_manager.load()
    
    # Setup evaluator
    eval_config = config.get("evaluation", {})
    evaluator = KernelEvaluator(
        device_id=device_id,
        timeout_sec=eval_config.get("timeout_sec", 30.0),
        n_warmup=eval_config.get("n_warmup", 10),
        n_benchmark_runs=eval_config.get("n_benchmark_runs", 100),
        rtol=eval_config.get("rtol", 1e-3),
        atol=eval_config.get("atol", 1e-3),
        reward_delta=train_config.get("reward_delta", 1.8),
        cache_enabled=eval_config.get("cache_enabled", True),
        cache_dir=eval_config.get("cache_dir", "./cache"),
    )
    
    # Select problems
    problems = get_problems_by_difficulty(
        min_level=args.min_difficulty,
        max_level=args.max_difficulty
    )[:num_problems]
    
    print(f"\nSelected {len(problems)} problems (difficulty {args.min_difficulty}-{args.max_difficulty})")
    
    # Create trainer
    trainer = IterativeRFTTrainer(
        model_manager=model_manager,
        evaluator=evaluator,
        config=training_config,
        problems=problems,
    )
    
    # Train
    print("\nStarting training...")
    trainer.train()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Results saved to: {output_dir}")
    
    # Print final stats
    eval_stats = evaluator.get_stats()
    print(f"\nEvaluation Stats:")
    print(f"  Total evals: {eval_stats['total_evals']}")
    print(f"  Success rate: {eval_stats['success_rate']*100:.1f}%")
    if "cache_hit_rate" in eval_stats:
        print(f"  Cache hit rate: {eval_stats['cache_hit_rate']*100:.1f}%")
    
    bank_stats = trainer.kernel_bank.get_stats()
    print(f"\nKernel Bank Stats:")
    print(f"  Size: {bank_stats['size']}")
    if bank_stats['size'] > 0:
        print(f"  Mean speedup: {bank_stats['mean_speedup']:.2f}x")
        print(f"  Max speedup: {bank_stats['max_speedup']:.2f}x")
        print(f"  Geomean speedup: {bank_stats['geomean_speedup']:.2f}x")


if __name__ == "__main__":
    main()
