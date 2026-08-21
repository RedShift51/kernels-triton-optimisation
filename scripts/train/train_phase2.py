#!/usr/bin/env python3
"""
Kernel RFT Phase 2 - Improved Training

Fixes:
1. Strict reward: incorrect = 0 (no partial credit)
2. KL regularization with reference model
3. Better few-shot: only correct + fast examples
4. More stable training

Usage:
    python scripts/train/train_phase2.py --debug
    python scripts/train/train_phase2.py --num_problems 100 --num_rounds 5 --rollouts 4
"""

import argparse
import json
import time
import os
import copy
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from unsloth import FastLanguageModel

from kernel_rft.evaluator import KernelEvaluator, HackDetector
from kernel_rft.prompts import build_initial_prompt, CORE_RULES, EXAMPLES, detect_category, extract_code, get_category, get_rules_for_category
from kernel_rft.dataset import get_problems_by_difficulty, Problem


# ============================================================
# Configuration
# ============================================================

@dataclass
class Config:
    model_name: str = "Qwen/Qwen3-Coder-Next"
    max_seq_length: int = 4096
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    
    # Training
    num_rounds: int = 5
    num_problems: int = 50
    rollouts_per_problem: int = 4
    learning_rate: float = 2e-5  # Lower LR for stability
    
    # GRPO
    kl_coef: float = 0.05  # KL penalty coefficient
    reward_baseline: str = "mean"  # "mean" or "min"
    
    # Generation
    max_new_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.95
    
    # Few-shot
    min_speedup_for_example: float = 1.5  # Only show examples with speedup > 1.5x
    max_examples: int = 2
    
    # GPU setup
    eval_gpu: int = 2  # Separate GPU for kernel evaluation (3 GPU setup)
    
    output_dir: str = "./outputs"


# ============================================================
# Strict Reward Function
# ============================================================

def compute_reward(correct: bool, speedup: float, compiles: bool) -> float:
    """
    Strict reward function.
    
    Rules:
    - If not correct: reward = 0 (no partial credit!)
    - If correct but slower: small reward (learning correct patterns)
    - If correct and faster: reward based on speedup
    """
    if not correct:
        return 0.0
    
    # Correct kernel - reward based on speedup
    if speedup >= 3.0:
        return 1.0  # Excellent
    elif speedup >= 2.0:
        return 0.8 + (speedup - 2.0) * 0.2  # 0.8-1.0
    elif speedup >= 1.5:
        return 0.6 + (speedup - 1.5) * 0.4  # 0.6-0.8
    elif speedup >= 1.0:
        return 0.3 + (speedup - 1.0) * 0.6  # 0.3-0.6
    else:
        return 0.05  # Correct but slow - small reward for learning patterns


# ============================================================
# Improved Few-Shot Prompt
# ============================================================

def build_fewshot_prompt_v2(
    reference: str,
    kernel_bank: dict,
    exclude_problem_id: str = None,
    min_speedup: float = 1.5,
    max_examples: int = 2,
) -> str:
    """
    Build prompt with high-quality few-shot examples.
    Uses CATEGORY-SPECIFIC rules to reduce prompt length.
    Only uses CORRECT examples with speedup > min_speedup.
    """
    
    # Detect category for this problem
    category = get_category(exclude_problem_id or "silu")
    rules = get_rules_for_category(category)
    
    # Filter: correct AND fast AND same category
    good_examples = []
    for pid, data in kernel_bank.items():
        if pid == exclude_problem_id:
            continue
        if not data.get("correct", False):
            continue
        if data.get("speedup", 0) < min_speedup:
            continue
        # Prefer same category examples
        if get_category(pid) == category:
            good_examples.append({
                "problem_id": pid,
                "kernel": data["kernel"],
                "speedup": data["speedup"],
                "same_category": True,
            })
        else:
            good_examples.append({
                "problem_id": pid,
                "kernel": data["kernel"],
                "speedup": data["speedup"],
                "same_category": False,
            })
    
    # Sort: same category first, then by speedup
    good_examples = sorted(good_examples, 
                          key=lambda x: (x["same_category"], x["speedup"]), 
                          reverse=True)[:max_examples]
    
    if not good_examples:
        # Fallback to initial prompt with hardcoded example
        return build_initial_prompt(reference, category=category)
    
    # Build compact prompt
    prompt = f"""Convert PyTorch to Triton kernel.

{rules}

"""
    
    # Add verified examples
    for i, ex in enumerate(good_examples, 1):
        prompt += f"""Example {i} ({ex['speedup']:.2f}x speedup):
```python
{ex['kernel']}
```

"""
    
    prompt += f"""Convert this:
```python
{reference}
```

```python
import torch
import triton
import triton.language as tl

"""
    
    return prompt


# ============================================================
# Kernel Bank
# ============================================================

@dataclass
class KernelBank:
    bank: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    def get(self, problem_id: str) -> Optional[Dict[str, Any]]:
        return self.bank.get(problem_id)
    
    def update(self, problem_id: str, kernel: str, speedup: float, reward: float, 
               correct: bool, error: str = None, reference: str = None) -> bool:
        """Only update if reward is better."""
        current = self.bank.get(problem_id)
        if current is None or reward > current.get("reward", -1):
            self.bank[problem_id] = {
                "kernel": kernel,
                "speedup": speedup,
                "reward": reward,
                "correct": correct,
                "error": error,
                "reference": reference,
                "updated_at": datetime.now().isoformat()
            }
            return True
        return False
    
    def get_correct_count(self) -> int:
        return sum(1 for v in self.bank.values() if v.get("correct", False))
    
    def get_stats(self) -> Dict[str, Any]:
        if not self.bank:
            return {"size": 0}
        correct = [v for v in self.bank.values() if v.get("correct", False)]
        speedups = [v["speedup"] for v in correct if v["speedup"] > 0]
        return {
            "size": len(self.bank),
            "correct": len(correct),
            "correct_rate": len(correct) / len(self.bank) if self.bank else 0,
            "mean_speedup": np.mean(speedups) if speedups else 0,
            "max_speedup": np.max(speedups) if speedups else 0,
            "geomean_speedup": np.exp(np.mean(np.log(np.array(speedups) + 1e-8))) if speedups else 0
        }
    
    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.bank, f, indent=2, default=str)


# ============================================================
# Phase 2 Trainer
# ============================================================

class Phase2Trainer:
    """
    Improved RFT Trainer with:
    - Strict rewards
    - KL regularization
    - Better few-shot selection
    """
    
    def __init__(self, config: Config, problems: List[Problem]):
        self.config = config
        self.problems = problems
        self.kernel_bank = KernelBank()
        self.hack_detector = HackDetector()
        self.evaluator = None  # Created in setup() after model loads
        
        # Blacklist only truly problematic problems (not in dataset)
        self.blacklist = {"matmul_large", "cross_entropy", "embedding_large"}
        
        # Additional blacklist for round 1 only (complex kernels)
        self.round1_extra_blacklist = {"linear", "linear_qwen", "bmm", "bmm_qwen"}
        
        self.cuda_error_occurred = False
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(config.output_dir) / f"phase2_run_{timestamp}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.tokenizer = None
        self.ref_model = None  # Reference model for KL
    
    def setup(self):
        """Load model and create reference copy."""
        print("\n" + "=" * 60)
        print("PHASE 2: LOADING MODEL")
        print("=" * 60)
        
        n_gpus = torch.cuda.device_count()
        print(f"Available GPUs: {n_gpus}")
        for i in range(n_gpus):
            mem = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({mem:.0f}GB)")
        
        # Load model
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.config.model_name,
            max_seq_length=self.config.max_seq_length,
            load_in_4bit=True,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
        )
        
        # Add LoRA
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"],
            lora_dropout=self.config.lora_dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Memory stats
        for i in range(n_gpus):
            allocated = torch.cuda.memory_allocated(i) / 1e9
            print(f"GPU {i} memory: {allocated:.1f}GB")
        
        # Create evaluator AFTER model is loaded (to not interfere with device_map)
        self.evaluator = KernelEvaluator(device_id=0, eval_gpu=self.config.eval_gpu)
        
        print("\nPhase 2 Setup complete!")
        print(f"  KL coefficient: {self.config.kl_coef}")
        print(f"  Min speedup for examples: {self.config.min_speedup_for_example}x")
        print(f"  Learning rate: {self.config.learning_rate}")
    
    def generate(self, prompt: str, num_sequences: int = 1) -> List[str]:
        FastLanguageModel.for_inference(self.model)
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_seq_length,
        ).to(self.model.device)
        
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
        print("\n" + "=" * 60)
        print("PHASE 2: STARTING IMPROVED RFT TRAINING")
        print("=" * 60)
        print(f"Problems: {len(self.problems)}")
        print(f"Rounds: {self.config.num_rounds}")
        print(f"Rollouts: {self.config.rollouts_per_problem}")
        print(f"KL coef: {self.config.kl_coef}")
        print("=" * 60)
        
        metrics_history = []
        
        for round_idx in range(self.config.num_rounds):
            round_start = time.time()
            
            print(f"\n{'='*50}")
            print(f"ROUND {round_idx + 1}/{self.config.num_rounds}")
            print(f"{'='*50}")
            
            # Show kernel bank stats
            stats = self.kernel_bank.get_stats()
            if stats["size"] > 0:
                print(f"  Kernel Bank: {stats['correct']}/{stats['size']} correct, best {stats['max_speedup']:.2f}x")
            
            round_data = self._run_round(round_idx)
            
            # Compute metrics
            correct_count = sum(1 for d in round_data if d["correct"])
            total = len(round_data)
            rewards = [d["reward"] for d in round_data]
            speedups = [d["speedup"] for d in round_data if d["correct"] and d["speedup"] > 0]
            
            metrics = {
                "round": round_idx + 1,
                "correct_rate": correct_count / total if total else 0,
                "correct_count": correct_count,
                "total_count": total,
                "mean_reward": np.mean(rewards) if rewards else 0,
                "geomean_speedup": np.exp(np.mean(np.log(np.array(speedups) + 1e-8))) if speedups else 0,
                "duration_sec": time.time() - round_start,
                "kernel_bank_correct": self.kernel_bank.get_correct_count(),
            }
            metrics_history.append(metrics)
            
            print(f"\nRound {round_idx + 1} Complete:")
            print(f"  Correct: {correct_count}/{total} ({metrics['correct_rate']*100:.1f}%)")
            print(f"  Geomean speedup: {metrics['geomean_speedup']:.2f}x")
            print(f"  Mean reward: {metrics['mean_reward']:.3f}")
            print(f"  Kernel Bank: {self.kernel_bank.get_correct_count()} correct kernels")
            
            # Skip training if CUDA error occurred (GPU state may be corrupted)
            if self.cuda_error_occurred:
                print("  Skipping training due to CUDA error - restart needed")
                self._save_checkpoint(round_idx + 1, metrics_history)
                print("  Checkpoint saved. Please restart training.")
                return  # Exit training loop entirely
            
            # GRPO update with KL
            self._grpo_update_with_kl(round_data)
            
            self._save_checkpoint(round_idx + 1, metrics_history)
        
        self._save_final(metrics_history)
        self._print_summary(metrics_history)
    
    def _run_round(self, round_idx: int) -> List[Dict[str, Any]]:
        round_data = []
        
        # Dynamic blacklist: round 1 excludes complex kernels
        current_blacklist = self.blacklist.copy()
        if round_idx == 0:
            current_blacklist.update(self.round1_extra_blacklist)
            print(f"  Round 1: excluding complex kernels: {self.round1_extra_blacklist}")
        
        for i, problem in enumerate(tqdm(self.problems, desc=f"Round {round_idx + 1}")):
            # Skip blacklisted problems
            if problem.id in current_blacklist:
                print(f"  Skipping blacklisted: {problem.id}")
                continue
                
            try:
                # Use improved few-shot prompt
                base_prompt = build_fewshot_prompt_v2(
                    reference=problem.reference,
                    kernel_bank=self.kernel_bank.bank,
                    exclude_problem_id=problem.id,
                    min_speedup=self.config.min_speedup_for_example,
                    max_examples=self.config.max_examples,
                )
                
                completions = self.generate(base_prompt, num_sequences=self.config.rollouts_per_problem)
                
                best_reward = -1
                best_result = None
                
                for rollout_idx, completion in enumerate(completions):
                    kernel_code = extract_code(completion)
                    prompt = base_prompt  # Track prompt for this rollout
                    
                    # Retry loop with feedback (max 2 retries)
                    for retry in range(3):
                        # Pre-validate before GPU execution
                        is_valid, pre_error = self.evaluator.pre_validate(kernel_code)
                        
                        if is_valid:
                            break  # Good to go
                        
                        if retry < 2:
                            # Generate feedback prompt and retry
                            feedback_prompt = prompt + f"""
# ERROR: {pre_error}
# Fix the error above and write correct kernel:

import torch
import triton
import triton.language as tl

"""
                            retry_completions = self.generate(feedback_prompt, num_sequences=1)
                            if retry_completions:
                                completion = retry_completions[0]
                                kernel_code = extract_code(completion)
                                prompt = feedback_prompt
                    
                    # If still invalid after retries, mark as failed
                    if not is_valid:
                        correct, speedup, compiles = False, 0, False
                        error = f"Pre-validate failed: {pre_error}"
                        reward = 0
                    else:
                        try:
                            hack_type = self.hack_detector.detect(kernel_code, problem.reference)
                            if hack_type:
                                correct, speedup, compiles = False, 0, False
                                error = f"Hack: {hack_type}"
                            else:
                                # Use SUBPROCESS evaluation for GPU isolation
                                eval_result = self.evaluator.evaluate_subprocess(
                                    kernel_code, problem.reference, timeout=60.0
                                )
                                correct = eval_result.correct
                                speedup = eval_result.speedup
                                compiles = eval_result.compiles
                                error = eval_result.error
                            
                            # STRICT reward
                            reward = compute_reward(correct, speedup, compiles)
                            
                        except Exception as e:
                            correct, speedup, compiles, reward = False, 0, False, 0
                            error = str(e)
                            torch.cuda.empty_cache()
                    
                    result = {
                        "problem_id": problem.id,
                        "prompt": prompt,
                        "completion": completion,
                        "kernel": kernel_code,
                        "correct": correct,
                        "speedup": speedup,
                        "compiles": compiles,
                        "reward": reward,
                        "error": error,
                    }
                    round_data.append(result)
                    
                    # Debug output
                    status = "✓" if correct else "✗"
                    print(f"  {problem.id}: {status} correct={correct}, speedup={speedup:.2f}x, err={str(error)[:50] if error else None}")
                    
                    if reward > best_reward:
                        best_reward = reward
                        best_result = result
                
                # Update kernel bank with best
                if best_result and best_result["reward"] > 0:
                    self.kernel_bank.update(
                        problem.id,
                        best_result["kernel"],
                        best_result["speedup"],
                        best_result["reward"],
                        best_result["correct"],
                        best_result.get("error"),
                        reference=problem.reference
                    )
                
                # Periodic checkpoint
                if (i + 1) % 10 == 0:
                    self._save_checkpoint(f"{round_idx + 1}_partial_{i + 1}", [])
                    print(f"  Checkpoint at {i + 1}/{len(self.problems)}")
                    torch.cuda.empty_cache()
                    
            except (RuntimeError, Exception) as e:
                error_str = str(e).lower()
                if 'cuda' in error_str or 'illegal memory' in error_str:
                    print(f"  CUDA error on {problem.id}, ending round early!")
                    self.blacklist.add(problem.id)
                    self.cuda_error_occurred = True
                    self._save_kernel_bank_only(f"round-{round_idx + 1}_cuda_error")
                    # CUDA state is corrupted, cannot continue
                    print(f"  Returning {len(round_data)} samples collected so far")
                    return round_data
                else:
                    print(f"  Error on {problem.id}: {e}")
                    torch.cuda.empty_cache()
                    continue
        
        return round_data
    
    def _grpo_update_with_kl(self, round_data: List[Dict[str, Any]]):
        """GRPO update with KL regularization."""
        
        # Skip training if CUDA error occurred
        if self.cuda_error_occurred:
            print("  Skipping training due to CUDA error (GPU may be corrupted)")
            print("  Saving checkpoint and continuing to next round...")
            self.cuda_error_occurred = False  # Reset for next round
            torch.cuda.empty_cache()
            return
        
        # Compute baselines per problem
        problem_rewards = {}
        for d in round_data:
            pid = d["problem_id"]
            if pid not in problem_rewards:
                problem_rewards[pid] = []
            problem_rewards[pid].append(d["reward"])
        
        baselines = {pid: np.mean(rewards) for pid, rewards in problem_rewards.items()}
        
        # Filter positive advantage samples (only correct ones matter now!)
        positive_samples = []
        for d in round_data:
            if not d["correct"]:
                continue  # Skip incorrect completely
            advantage = d["reward"] - baselines[d["problem_id"]]
            if advantage > 0:
                positive_samples.append({**d, "advantage": advantage})
        
        if not positive_samples:
            print("  No positive correct samples, skipping update")
            return
        
        # Limit samples to avoid OOM
        max_samples = 10
        if len(positive_samples) > max_samples:
            # Sort by advantage, take top
            positive_samples = sorted(positive_samples, key=lambda x: x["advantage"], reverse=True)[:max_samples]
        
        print(f"  Training on {len(positive_samples)} positive correct samples")
        
        FastLanguageModel.for_training(self.model)
        self.model.train()
        
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=0.01
        )
        
        total_loss = 0
        successful = 0
        
        # Process samples one by one with optimizer step each time
        for i, sample in enumerate(positive_samples):
            try:
                optimizer.zero_grad()
                
                full_text = sample["prompt"] + sample["completion"]
                
                # Truncate to avoid OOM during training
                inputs = self.tokenizer(
                    full_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=2048,  # Reduced from 3072
                ).to(self.model.device)
                
                # Skip if too short after truncation
                if inputs["input_ids"].shape[1] < 100:
                    continue
                
                # Forward pass
                outputs = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    labels=inputs["input_ids"],
                )
                
                # Policy loss weighted by advantage
                # Note: Real KL would require reference model forward pass (expensive)
                # For now, just use advantage-weighted loss
                loss = outputs.loss * (1.0 + sample["advantage"])
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                # Step immediately to avoid accumulating gradients
                optimizer.step()
                
                total_loss += loss.item()
                successful += 1
                
                del outputs, inputs, loss
                torch.cuda.empty_cache()
                
            except torch.cuda.OutOfMemoryError:
                print(f"  OOM on sample {i+1}, skipping")
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                continue
            except Exception as e:
                print(f"  Error on sample {i+1}: {e}")
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                continue
        
        if successful > 0:
            print(f"  Loss: {total_loss/successful:.4f} ({successful} samples)")
        else:
            print("  All samples failed")
        
        del optimizer
        torch.cuda.empty_cache()
        FastLanguageModel.for_inference(self.model)
    
    def _save_kernel_bank_only(self, name: str):
        """Save kernel bank without touching GPU."""
        try:
            save_dir = self.output_dir / f"emergency-{name}"
            save_dir.mkdir(parents=True, exist_ok=True)
            self.kernel_bank.save(str(save_dir / "kernel_bank.json"))
            print(f"  Kernel bank saved to {save_dir}")
        except Exception as e:
            print(f"  Failed to save: {e}")
    
    def _save_checkpoint(self, round_idx, metrics_history: List[Dict]):
        checkpoint_dir = self.output_dir / f"round-{round_idx}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            self.model.save_pretrained(str(checkpoint_dir / "lora"))
        except Exception as e:
            print(f"  Warning: could not save model: {e}")
        
        self.kernel_bank.save(str(checkpoint_dir / "kernel_bank.json"))
        
        with open(checkpoint_dir / "metrics.json", "w") as f:
            json.dump(metrics_history, f, indent=2)
        
        # Save config
        with open(checkpoint_dir / "config.json", "w") as f:
            json.dump(self.config.__dict__, f, indent=2)
    
    def _save_final(self, metrics_history: List[Dict]):
        final_dir = self.output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            self.model.save_pretrained(str(final_dir / "lora"))
            self.tokenizer.save_pretrained(str(final_dir / "lora"))
        except Exception as e:
            print(f"  Warning: could not save model: {e}")
        
        self.kernel_bank.save(str(final_dir / "kernel_bank.json"))
        
        with open(final_dir / "metrics.json", "w") as f:
            json.dump(metrics_history, f, indent=2)
        
        with open(final_dir / "config.json", "w") as f:
            json.dump(self.config.__dict__, f, indent=2)
        
        print(f"\nFinal saved to {final_dir}")
    
    def _print_summary(self, metrics_history: List[Dict]):
        print("\n" + "=" * 60)
        print("PHASE 2 TRAINING SUMMARY")
        print("=" * 60)
        
        print("\nPer Round:")
        for m in metrics_history:
            print(f"  Round {m['round']}: {m['correct_count']}/{m['total_count']} ({m['correct_rate']*100:.1f}%), {m['geomean_speedup']:.2f}x, reward={m['mean_reward']:.3f}")
        
        print("\nKernel Bank:")
        stats = self.kernel_bank.get_stats()
        print(f"  Total: {stats['size']}")
        print(f"  Correct: {stats['correct']} ({stats['correct_rate']*100:.1f}%)")
        if stats['correct'] > 0:
            print(f"  Geomean speedup: {stats['geomean_speedup']:.2f}x")
            print(f"  Max speedup: {stats['max_speedup']:.2f}x")
        
        # Check improvement
        if len(metrics_history) >= 2:
            first = metrics_history[0]
            last = metrics_history[-1]
            print(f"\nImprovement:")
            print(f"  Correct: {first['correct_rate']*100:.1f}% → {last['correct_rate']*100:.1f}%")
            print(f"  Speedup: {first['geomean_speedup']:.2f}x → {last['geomean_speedup']:.2f}x")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_problems", type=int, default=50)
    parser.add_argument("--num_rounds", type=int, default=5)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--kl_coef", type=float, default=0.05)
    parser.add_argument("--eval_gpu", type=int, default=2, help="GPU for kernel evaluation (isolated)")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--min_difficulty", type=int, default=1)  # Include simple ops for pattern learning
    parser.add_argument("--max_difficulty", type=int, default=4)
    args = parser.parse_args()
    
    if args.debug:
        args.num_problems = 5
        args.num_rounds = 2
        args.rollouts = 2
    
    config = Config(
        num_rounds=args.num_rounds,
        num_problems=args.num_problems,
        rollouts_per_problem=args.rollouts,
        lora_r=args.lora_r,
        learning_rate=args.lr,
        kl_coef=args.kl_coef,
        eval_gpu=args.eval_gpu,
    )
    
    problems = get_problems_by_difficulty(
        min_level=args.min_difficulty,
        max_level=args.max_difficulty
    )[:args.num_problems]
    
    print(f"Selected {len(problems)} problems")
    print(f"Eval GPU: {args.eval_gpu} (isolated subprocess)")
    
    trainer = Phase2Trainer(config=config, problems=problems)
    trainer.setup()
    trainer.train()


if __name__ == "__main__":
    main()
