"""
Iterative Reinforcement Fine-Tuning Trainer.
Implements the training loop with automatic kernel evaluation.
"""

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import json
import time
from datetime import datetime
from tqdm import tqdm
import math

from .model import ModelManager, PromptBuilder, extract_code_from_completion
from .evaluator import KernelEvaluator, EvalResult, HackDetector
from .dataset import Problem, ALL_PROBLEMS


@dataclass
class TrainingConfig:
    """Configuration for RFT training."""
    # Training
    num_rounds: int = 3
    num_problems: int = 50
    rollouts_per_problem: int = 4
    
    # Optimizer
    learning_rate: float = 5e-6
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    
    # Batch
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    
    # RL
    kl_coef: float = 0.05
    reward_delta: float = 1.8
    
    # Generation
    max_new_tokens: int = 2048
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 40
    
    # Logging
    output_dir: str = "./outputs"
    log_every_n_steps: int = 10
    save_every_n_rounds: int = 1


@dataclass
class KernelBank:
    """
    Stores best kernels found for each problem.
    Used for iterative improvement.
    """
    bank: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    def get(self, problem_id: str) -> Optional[Dict[str, Any]]:
        return self.bank.get(problem_id)
    
    def update(self, problem_id: str, kernel: str, speedup: float, reward: float):
        """Update if this kernel is better than current best."""
        current = self.bank.get(problem_id)
        
        if current is None or reward > current["reward"]:
            self.bank[problem_id] = {
                "kernel": kernel,
                "speedup": speedup,
                "reward": reward,
                "updated_at": datetime.now().isoformat()
            }
            return True
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the kernel bank."""
        if not self.bank:
            return {"size": 0}
        
        speedups = [v["speedup"] for v in self.bank.values()]
        rewards = [v["reward"] for v in self.bank.values()]
        
        return {
            "size": len(self.bank),
            "mean_speedup": np.mean(speedups),
            "max_speedup": np.max(speedups),
            "mean_reward": np.mean(rewards),
            "geomean_speedup": np.exp(np.mean(np.log(np.array(speedups) + 1e-8)))
        }
    
    def save(self, path: str):
        """Save kernel bank to JSON."""
        with open(path, "w") as f:
            json.dump(self.bank, f, indent=2)
    
    def load(self, path: str):
        """Load kernel bank from JSON."""
        with open(path, "r") as f:
            self.bank = json.load(f)


@dataclass
class TrainingMetrics:
    """Tracks training metrics."""
    round_metrics: List[Dict[str, Any]] = field(default_factory=list)
    
    def add_round(
        self,
        round_idx: int,
        rewards: List[float],
        speedups: List[float],
        correct_count: int,
        total_count: int,
        duration_sec: float,
    ):
        """Add metrics for a completed round."""
        metrics = {
            "round": round_idx,
            "mean_reward": np.mean(rewards) if rewards else 0,
            "max_reward": np.max(rewards) if rewards else 0,
            "mean_speedup": np.mean(speedups) if speedups else 0,
            "correct_rate": correct_count / total_count if total_count > 0 else 0,
            "correct_count": correct_count,
            "total_count": total_count,
            "duration_sec": duration_sec,
            "timestamp": datetime.now().isoformat()
        }
        
        if speedups:
            metrics["geomean_speedup"] = np.exp(np.mean(np.log(np.array(speedups) + 1e-8)))
        
        self.round_metrics.append(metrics)
    
    def save(self, path: str):
        """Save metrics to JSON."""
        with open(path, "w") as f:
            json.dump(self.round_metrics, f, indent=2)
    
    def print_summary(self):
        """Print summary of all rounds."""
        print("\n" + "=" * 60)
        print("TRAINING SUMMARY")
        print("=" * 60)
        
        for m in self.round_metrics:
            print(f"\nRound {m['round']}:")
            print(f"  Correct: {m['correct_count']}/{m['total_count']} ({m['correct_rate']*100:.1f}%)")
            print(f"  Mean reward: {m['mean_reward']:.3f}")
            print(f"  Mean speedup: {m['mean_speedup']:.2f}x")
            if "geomean_speedup" in m:
                print(f"  Geomean speedup: {m['geomean_speedup']:.2f}x")
            print(f"  Duration: {m['duration_sec']:.1f}s")


class IterativeRFTTrainer:
    """
    Iterative Reinforcement Fine-Tuning Trainer.
    
    Each round:
    1. Generate kernel rollouts for each problem
    2. Evaluate kernels automatically (compile, verify, benchmark)
    3. Compute rewards based on correctness and speedup
    4. Update model using GRPO-style training
    5. Update kernel bank with best solutions
    """
    
    def __init__(
        self,
        model_manager: ModelManager,
        evaluator: KernelEvaluator,
        config: TrainingConfig,
        problems: Optional[List[Problem]] = None,
    ):
        self.model = model_manager
        self.evaluator = evaluator
        self.config = config
        self.problems = problems or ALL_PROBLEMS[:config.num_problems]
        
        self.kernel_bank = KernelBank()
        self.metrics = TrainingMetrics()
        self.hack_detector = HackDetector()
        
        # Setup output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup optimizer (for LoRA parameters)
        self.optimizer = None
        self.scheduler = None
        
    def setup_optimizer(self):
        """Setup optimizer for LoRA parameters."""
        trainable_params = [p for p in self.model.model.parameters() if p.requires_grad]
        
        self.optimizer = AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        
        # Simple scheduler
        total_steps = self.config.num_rounds * len(self.problems)
        warmup_steps = int(total_steps * self.config.warmup_ratio)
        
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_steps
        )
    
    def train(self):
        """Run full training loop."""
        print("\n" + "=" * 60)
        print("STARTING ITERATIVE RFT TRAINING")
        print("=" * 60)
        print(f"Problems: {len(self.problems)}")
        print(f"Rounds: {self.config.num_rounds}")
        print(f"Rollouts per problem: {self.config.rollouts_per_problem}")
        print(f"Output: {self.output_dir}")
        print("=" * 60)
        
        self.setup_optimizer()
        
        for round_idx in range(self.config.num_rounds):
            round_start = time.time()
            
            print(f"\n{'='*50}")
            print(f"ROUND {round_idx + 1}/{self.config.num_rounds}")
            print(f"{'='*50}")
            
            # Train one round
            round_data = self.train_round(round_idx)
            
            # Collect metrics
            rewards = [d["reward"] for d in round_data]
            speedups = [d["speedup"] for d in round_data if d["correct"]]
            correct_count = sum(1 for d in round_data if d["correct"])
            
            self.metrics.add_round(
                round_idx=round_idx + 1,
                rewards=rewards,
                speedups=speedups,
                correct_count=correct_count,
                total_count=len(round_data),
                duration_sec=time.time() - round_start,
            )
            
            # Print round summary
            print(f"\nRound {round_idx + 1} Complete:")
            print(f"  Correct: {correct_count}/{len(round_data)} ({100*correct_count/len(round_data):.1f}%)")
            print(f"  Mean reward: {np.mean(rewards):.3f}")
            if speedups:
                print(f"  Geomean speedup: {np.exp(np.mean(np.log(np.array(speedups)+1e-8))):.2f}x")
            
            # Save checkpoint
            if (round_idx + 1) % self.config.save_every_n_rounds == 0:
                self.save_checkpoint(round_idx + 1)
        
        # Final save
        self.save_final()
        self.metrics.print_summary()
    
    def train_round(self, round_idx: int) -> List[Dict[str, Any]]:
        """Train one round."""
        round_data = []
        
        for problem in tqdm(self.problems, desc=f"Round {round_idx + 1}"):
            # Build prompt
            prev = self.kernel_bank.get(problem.id)
            
            if prev is not None and round_idx > 0:
                prompt = PromptBuilder.build_improvement_prompt(
                    reference=problem.reference,
                    current_kernel=prev["kernel"],
                    speedup=prev["speedup"]
                )
            else:
                prompt = PromptBuilder.build_initial_prompt(problem.reference)
            
            # Generate rollouts
            completions = self.model.generate(
                prompt,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                num_return_sequences=self.config.rollouts_per_problem,
            )
            
            # Evaluate each rollout
            best_reward = -1
            best_kernel = None
            best_speedup = 0
            
            for completion in completions:
                kernel_code = extract_code_from_completion(completion)
                
                # Hack detection
                hack_type = self.hack_detector.detect(kernel_code, problem.reference)
                if hack_type:
                    result = EvalResult(error=f"Hack detected: {hack_type}")
                else:
                    # Full evaluation
                    result = self.evaluator.evaluate(
                        kernel_code=kernel_code,
                        reference_code=problem.reference,
                    )
                
                # Collect data for training
                round_data.append({
                    "problem_id": problem.id,
                    "prompt": prompt,
                    "completion": completion,
                    "kernel": kernel_code,
                    "reward": result.reward,
                    "speedup": result.speedup,
                    "correct": result.correct,
                    "error": result.error,
                })
                
                # Track best
                if result.reward > best_reward:
                    best_reward = result.reward
                    best_kernel = kernel_code
                    best_speedup = result.speedup
            
            # Update kernel bank
            if best_kernel and best_reward > 0:
                self.kernel_bank.update(
                    problem.id, best_kernel, best_speedup, best_reward
                )
        
        # GRPO-style update
        self.grpo_update(round_data)
        
        return round_data
    
    def grpo_update(self, round_data: List[Dict[str, Any]]):
        """
        GRPO-style policy update.
        
        Simplified version: weight completions by advantage (reward - baseline)
        """
        if not round_data:
            return
        
        self.model.model.train()
        
        # Compute baseline (mean reward per problem)
        problem_rewards = {}
        for d in round_data:
            pid = d["problem_id"]
            if pid not in problem_rewards:
                problem_rewards[pid] = []
            problem_rewards[pid].append(d["reward"])
        
        baselines = {pid: np.mean(rewards) for pid, rewards in problem_rewards.items()}
        
        # Filter to positive advantage samples
        positive_samples = []
        for d in round_data:
            advantage = d["reward"] - baselines[d["problem_id"]]
            if advantage > 0:
                positive_samples.append({**d, "advantage": advantage})
        
        if not positive_samples:
            print("  No positive advantage samples, skipping update")
            return
        
        print(f"  Training on {len(positive_samples)} positive samples")
        
        # Training loop
        total_loss = 0
        num_batches = 0
        
        self.optimizer.zero_grad()
        
        for i, sample in enumerate(positive_samples):
            # Tokenize
            full_text = sample["prompt"] + sample["completion"]
            inputs = self.model.tokenizer(
                full_text,
                return_tensors="pt",
                truncation=True,
                max_length=4096,
            ).to(self.model.model.device)
            
            # Forward pass
            outputs = self.model.model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss * sample["advantage"]  # Weight by advantage
            
            # Normalize by gradient accumulation
            loss = loss / self.config.gradient_accumulation_steps
            loss.backward()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Gradient accumulation step
            if (i + 1) % self.config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.model.parameters(), max_norm=1.0
                )
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
        
        # Final step if needed
        if num_batches % self.config.gradient_accumulation_steps != 0:
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()
        
        self.model.model.eval()
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        print(f"  Training loss: {avg_loss:.4f}")
    
    def save_checkpoint(self, round_idx: int):
        """Save checkpoint after a round."""
        checkpoint_dir = self.output_dir / f"round-{round_idx}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save_checkpoint(str(checkpoint_dir), round_idx)
        
        # Save kernel bank
        self.kernel_bank.save(str(checkpoint_dir / "kernel_bank.json"))
        
        # Save metrics
        self.metrics.save(str(checkpoint_dir / "metrics.json"))
        
        print(f"  Checkpoint saved to {checkpoint_dir}")
    
    def save_final(self):
        """Save final results."""
        final_dir = self.output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save_checkpoint(str(final_dir), -1)
        
        # Save kernel bank
        self.kernel_bank.save(str(final_dir / "kernel_bank.json"))
        
        # Save metrics
        self.metrics.save(str(final_dir / "metrics.json"))
        
        # Save eval stats
        eval_stats = self.evaluator.get_stats()
        with open(final_dir / "eval_stats.json", "w") as f:
            json.dump(eval_stats, f, indent=2)
        
        # Save config
        with open(final_dir / "config.json", "w") as f:
            json.dump(self.config.__dict__, f, indent=2)
        
        print(f"\nFinal results saved to {final_dir}")
        print(f"Kernel bank stats: {self.kernel_bank.get_stats()}")


if __name__ == "__main__":
    # Quick test
    print("Trainer module loaded successfully")
    
    config = TrainingConfig(
        num_rounds=2,
        num_problems=5,
        rollouts_per_problem=2,
    )
    
    print(f"Config: {config}")
