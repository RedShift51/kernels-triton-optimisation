#!/usr/bin/env python3
"""
Kernel RFT with Unsloth + QLoRA on 1x H100.

Usage:
    # Quick test
    python scripts/train/train_unsloth.py --debug

    # Full Phase 1
    python scripts/train/train_unsloth.py --num_problems 100 --num_rounds 5
"""

import argparse
import json
import time
import os
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import numpy as np
from tqdm import tqdm

import torch

# Unsloth - must be imported before transformers
from unsloth import FastLanguageModel

from kernel_rft.evaluator import KernelEvaluator, HackDetector
from kernel_rft.dataset import (
    Problem, ALL_PROBLEMS, PROBLEMS_L2, PROBLEMS_L3, PROBLEMS_L4, PROBLEMS_L5,
    get_problems_by_difficulty
)
from kernel_rft.prompts import select_prompt, build_initial_prompt, extract_code


# ============================================================
# Configuration
# ============================================================

@dataclass
class Config:
    # Model
    model_name: str = "Qwen/Qwen3-Coder-Next"
    max_seq_length: int = 4096
    
    # QLoRA
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    
    # Training
    num_rounds: int = 3
    num_problems: int = 50
    rollouts_per_problem: int = 4
    learning_rate: float = 5e-6
    
    # Generation
    max_new_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.95
    
    # Output
    output_dir: str = "./outputs"


# ============================================================
# Prompts moved to prompts.py
# ============================================================


# ============================================================
# Kernel Bank
# ============================================================

@dataclass
class KernelBank:
    """Stores best kernels for each problem."""
    bank: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    def get(self, problem_id: str) -> Optional[Dict[str, Any]]:
        return self.bank.get(problem_id)
    
    def update(self, problem_id: str, kernel: str, speedup: float, reward: float, error: str = None) -> bool:
        current = self.bank.get(problem_id)
        if current is None or reward > current.get("reward", -1):
            self.bank[problem_id] = {
                "kernel": kernel,
                "speedup": speedup,
                "reward": reward,
                "correct": reward > 0,
                "error": error,
                "updated_at": datetime.now().isoformat()
            }
            return True
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        if not self.bank:
            return {"size": 0}
        speedups = [v["speedup"] for v in self.bank.values() if v["speedup"] > 0]
        rewards = [v["reward"] for v in self.bank.values()]
        return {
            "size": len(self.bank),
            "mean_speedup": np.mean(speedups) if speedups else 0,
            "max_speedup": np.max(speedups) if speedups else 0,
            "mean_reward": np.mean(rewards),
            "geomean_speedup": np.exp(np.mean(np.log(np.array(speedups) + 1e-8))) if speedups else 0
        }
    
    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.bank, f, indent=2, default=str)


# ============================================================
# Trainer
# ============================================================

class UnslothTrainer:
    """RFT Trainer using Unsloth + QLoRA on single GPU."""
    
    def __init__(self, config: Config, problems: List[Problem]):
        self.config = config
        self.problems = problems
        self.kernel_bank = KernelBank()
        self.hack_detector = HackDetector()
        self.evaluator = KernelEvaluator()
        
        # Setup output dir
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(config.output_dir) / f"unsloth_run_{timestamp}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.tokenizer = None
    
    def setup(self):
        """Load model with Unsloth + QLoRA."""
        print("\n" + "=" * 60)
        print("LOADING MODEL WITH UNSLOTH")
        print("=" * 60)
        print(f"Model: {self.config.model_name}")
        print(f"LoRA r={self.config.lora_r}, alpha={self.config.lora_alpha}")
        
        # Load model with 4-bit quantization
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.config.model_name,
            max_seq_length=self.config.max_seq_length,
            load_in_4bit=True,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        
        # Add LoRA adapters
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"],
            lora_dropout=self.config.lora_dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",  # Saves memory
            random_state=42,
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Print memory usage
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"\nMemory: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved")
        print("Setup complete!")
    
    def generate(self, prompt: str, num_sequences: int = 1) -> List[str]:
        """Generate completions."""
        FastLanguageModel.for_inference(self.model)
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_seq_length,
        ).to("cuda")
        
        completions = []
        for _ in range(num_sequences):
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            
            prompt_len = inputs["input_ids"].shape[1]
            completion = self.tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
            completions.append(completion)
        
        return completions
    
    def train(self):
        """Run full training loop."""
        print("\n" + "=" * 60)
        print("STARTING UNSLOTH RFT TRAINING")
        print("=" * 60)
        print(f"Problems: {len(self.problems)}")
        print(f"Rounds: {self.config.num_rounds}")
        print(f"Rollouts per problem: {self.config.rollouts_per_problem}")
        print(f"Output: {self.output_dir}")
        print("=" * 60)
        
        metrics_history = []
        
        for round_idx in range(self.config.num_rounds):
            round_start = time.time()
            
            print(f"\n{'='*50}")
            print(f"ROUND {round_idx + 1}/{self.config.num_rounds}")
            print(f"{'='*50}")
            
            round_data = self._run_round(round_idx)
            
            # Compute metrics
            rewards = [d["reward"] for d in round_data]
            speedups = [d["speedup"] for d in round_data if d["correct"]]
            correct_count = sum(1 for d in round_data if d["correct"])
            
            metrics = {
                "round": round_idx + 1,
                "correct_rate": correct_count / len(round_data) if round_data else 0,
                "correct_count": correct_count,
                "total_count": len(round_data),
                "mean_reward": np.mean(rewards) if rewards else 0,
                "mean_speedup": np.mean(speedups) if speedups else 0,
                "geomean_speedup": np.exp(np.mean(np.log(np.array(speedups) + 1e-8))) if speedups else 0,
                "duration_sec": time.time() - round_start,
            }
            metrics_history.append(metrics)
            
            print(f"\nRound {round_idx + 1} Complete:")
            print(f"  Correct: {correct_count}/{len(round_data)} ({metrics['correct_rate']*100:.1f}%)")
            print(f"  Mean reward: {metrics['mean_reward']:.3f}")
            if speedups:
                print(f"  Geomean speedup: {metrics['geomean_speedup']:.2f}x")
            
            # GRPO update
            self._grpo_update(round_data)
            
            # Save checkpoint
            self._save_checkpoint(round_idx + 1, metrics_history)
        
        # Final save
        self._save_final(metrics_history)
        self._print_summary(metrics_history)
    
    def _run_round(self, round_idx: int) -> List[Dict[str, Any]]:
        """Run one round of generation and evaluation."""
        round_data = []
        
        for problem in tqdm(self.problems, desc=f"Round {round_idx + 1}"):
            # Smart prompt selection based on previous results
            prev = self.kernel_bank.get(problem.id)
            prompt = select_prompt(
                reference=problem.reference,
                round_idx=round_idx,
                prev_result=prev
            )
            
            # Generate rollouts
            completions = self.generate(prompt, num_sequences=self.config.rollouts_per_problem)
            
            best_reward = -1
            best_kernel = None
            best_speedup = 0
            best_error = None
            
            for completion in completions:
                kernel_code = extract_code(completion)
                
                # Hack detection
                hack_type = self.hack_detector.detect(kernel_code, problem.reference)
                if hack_type:
                    result = {
                        "compiles": False, "correct": False,
                        "speedup": 0, "reward": 0, "error": f"Hack: {hack_type}"
                    }
                else:
                    eval_result = self.evaluator.evaluate(kernel_code, problem.reference)
                    result = {
                        "compiles": eval_result.compiles,
                        "correct": eval_result.correct,
                        "speedup": eval_result.speedup,
                        "reward": eval_result.reward,
                        "error": eval_result.error,
                    }
                
                round_data.append({
                    "problem_id": problem.id,
                    "prompt": prompt,
                    "completion": completion,
                    "kernel": kernel_code,
                    **result
                })
                
                if result["reward"] > best_reward:
                    best_reward = result["reward"]
                    best_kernel = kernel_code
                    best_speedup = result["speedup"]
                    best_error = result.get("error")
            
            # Update kernel bank with error info for smart prompting
            if best_kernel:
                self.kernel_bank.update(
                    problem.id, 
                    best_kernel, 
                    best_speedup, 
                    best_reward,
                    error=best_error
                )
        
        return round_data
    
    def _grpo_update(self, round_data: List[Dict[str, Any]]):
        """GRPO-style policy update with gradient accumulation."""
        # Compute baselines per problem
        problem_rewards = {}
        for d in round_data:
            pid = d["problem_id"]
            if pid not in problem_rewards:
                problem_rewards[pid] = []
            problem_rewards[pid].append(d["reward"])
        
        baselines = {pid: np.mean(rewards) for pid, rewards in problem_rewards.items()}
        
        # Filter positive advantage samples
        positive_samples = []
        for d in round_data:
            advantage = d["reward"] - baselines[d["problem_id"]]
            if advantage > 0:
                positive_samples.append({**d, "advantage": advantage})
        
        if not positive_samples:
            print("  No positive advantage samples, skipping update")
            return
        
        print(f"  Training on {len(positive_samples)} positive samples")
        
        # Switch to training mode
        FastLanguageModel.for_training(self.model)
        
        # Clear memory before training
        torch.cuda.empty_cache()
        
        # Simple optimizer with lower memory footprint
        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.config.learning_rate * 10,  # SGD needs higher LR
        )
        
        total_loss = 0
        successful_samples = 0
        self.model.train()
        
        # Gradient accumulation - process one at a time
        optimizer.zero_grad()
        
        for i, sample in enumerate(positive_samples):
            try:
                # Use reduced max_length for training
                full_text = sample["prompt"] + sample["completion"]
                inputs = self.tokenizer(
                    full_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=3072,  # For 2x H100 will work, 1x H100 may OOM
                ).to("cuda")
                
                outputs = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    labels=inputs["input_ids"],
                )
                
                # Scale loss by advantage
                loss = outputs.loss * sample["advantage"]
                loss.backward()
                
                total_loss += loss.item()
                successful_samples += 1
                
                # Clear cache after each sample
                del outputs, inputs, loss
                torch.cuda.empty_cache()
                
            except torch.cuda.OutOfMemoryError:
                print(f"  OOM on sample {i+1}, skipping")
                torch.cuda.empty_cache()
                continue
        
        # Only step if we have gradients
        if successful_samples > 0:
            try:
                optimizer.step()
                avg_loss = total_loss / successful_samples
                print(f"  Training loss: {avg_loss:.4f} ({successful_samples} samples)")
            except torch.cuda.OutOfMemoryError:
                print("  OOM during optimizer.step(), skipping update")
                torch.cuda.empty_cache()
        else:
            print("  All samples OOM, skipping update")
        
        optimizer.zero_grad()
        
        # Clear memory
        del optimizer
        torch.cuda.empty_cache()
        
        # Switch back to inference mode
        FastLanguageModel.for_inference(self.model)
    
    def _save_checkpoint(self, round_idx: int, metrics_history: List[Dict]):
        """Save checkpoint."""
        checkpoint_dir = self.output_dir / f"round-{round_idx}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save LoRA weights
        self.model.save_pretrained(str(checkpoint_dir / "lora"))
        
        # Save kernel bank and metrics
        self.kernel_bank.save(str(checkpoint_dir / "kernel_bank.json"))
        with open(checkpoint_dir / "metrics.json", "w") as f:
            json.dump(metrics_history, f, indent=2, default=str)
        
        print(f"  Checkpoint saved to {checkpoint_dir}")
    
    def _save_final(self, metrics_history: List[Dict]):
        """Save final results."""
        final_dir = self.output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save_pretrained(str(final_dir / "lora"))
        self.tokenizer.save_pretrained(str(final_dir / "lora"))
        
        # Save kernel bank
        self.kernel_bank.save(str(final_dir / "kernel_bank.json"))
        
        # Save metrics
        with open(final_dir / "metrics.json", "w") as f:
            json.dump(metrics_history, f, indent=2, default=str)
        
        # Save config
        with open(final_dir / "config.json", "w") as f:
            json.dump(self.config.__dict__, f, indent=2)
        
        # Save eval stats
        eval_stats = self.evaluator.get_stats()
        with open(final_dir / "eval_stats.json", "w") as f:
            json.dump(eval_stats, f, indent=2, default=str)
        
        print(f"\nFinal results saved to {final_dir}")
    
    def _print_summary(self, metrics_history: List[Dict]):
        """Print training summary."""
        print("\n" + "=" * 60)
        print("TRAINING SUMMARY")
        print("=" * 60)
        
        for m in metrics_history:
            print(f"\nRound {m['round']}:")
            print(f"  Correct: {m['correct_count']}/{m['total_count']} ({m['correct_rate']*100:.1f}%)")
            print(f"  Mean reward: {m['mean_reward']:.3f}")
            print(f"  Geomean speedup: {m['geomean_speedup']:.2f}x")
            print(f"  Duration: {m['duration_sec']:.1f}s")
        
        print("\n" + "=" * 60)
        print("KERNEL BANK STATS")
        print("=" * 60)
        stats = self.kernel_bank.get_stats()
        print(f"  Size: {stats['size']}")
        if stats['size'] > 0:
            print(f"  Mean speedup: {stats['mean_speedup']:.2f}x")
            print(f"  Max speedup: {stats['max_speedup']:.2f}x")
            print(f"  Geomean speedup: {stats['geomean_speedup']:.2f}x")
        
        print("\n" + "=" * 60)
        print("EVALUATOR STATS")
        print("=" * 60)
        eval_stats = self.evaluator.get_stats()
        print(f"  Total evals: {eval_stats.get('total_evals', 0)}")
        print(f"  Success rate: {eval_stats.get('success_rate', 0)*100:.1f}%")
        print(f"  Cache hit rate: {eval_stats.get('cache_hit_rate', 0)*100:.1f}%")


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Kernel RFT with Unsloth")
    
    # Model
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-Coder-Next")
    
    # Training
    parser.add_argument("--num_problems", type=int, default=50)
    parser.add_argument("--num_rounds", type=int, default=3)
    parser.add_argument("--rollouts", type=int, default=4)
    
    # LoRA
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    
    # Generation
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    
    # Debug
    parser.add_argument("--debug", action="store_true", help="Quick test: 5 problems, 2 rounds")
    
    # Difficulty
    parser.add_argument("--min_difficulty", type=int, default=2)
    parser.add_argument("--max_difficulty", type=int, default=4)
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Debug mode
    if args.debug:
        args.num_problems = 5
        args.num_rounds = 2
        args.rollouts = 2
    
    print("\n" + "=" * 60)
    print("KERNEL RFT - UNSLOTH + QLORA")
    print("=" * 60)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Model: {args.model}")
    print(f"Problems: {args.num_problems}")
    print(f"Rounds: {args.num_rounds}")
    print(f"LoRA: r={args.lora_r}, alpha={args.lora_alpha}")
    print("=" * 60)
    
    # Create config
    config = Config(
        model_name=args.model,
        num_rounds=args.num_rounds,
        num_problems=args.num_problems,
        rollouts_per_problem=args.rollouts,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    
    # Select problems
    problems = get_problems_by_difficulty(
        min_level=args.min_difficulty,
        max_level=args.max_difficulty
    )[:args.num_problems]
    
    print(f"\nSelected {len(problems)} problems (difficulty {args.min_difficulty}-{args.max_difficulty})")
    
    # Create trainer
    trainer = UnslothTrainer(config=config, problems=problems)
    
    # Setup and train
    trainer.setup()
    trainer.train()
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
