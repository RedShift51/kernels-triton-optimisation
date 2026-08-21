#!/usr/bin/env python3
"""
Kernel RFT with Unsloth + QLoRA on 2x H100.

Uses device_map="auto" to spread model across GPUs.
NO Accelerate, NO DDP - single process, multi-GPU via device_map.

Usage:
    python scripts/train/train_2gpu.py --debug
    python scripts/train/train_2gpu.py --num_problems 100 --num_rounds 5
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

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from unsloth import FastLanguageModel

from kernel_rft.evaluator import KernelEvaluator, HackDetector
from kernel_rft.prompts import select_prompt, extract_code
from kernel_rft.dataset import get_problems_by_difficulty, Problem


@dataclass
class Config:
    model_name: str = "Qwen/Qwen3-Coder-Next"
    max_seq_length: int = 4096
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    num_rounds: int = 3
    num_problems: int = 50
    rollouts_per_problem: int = 4
    learning_rate: float = 5e-5
    max_new_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.95
    output_dir: str = "./outputs"


@dataclass
class KernelBank:
    bank: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    def get(self, problem_id: str) -> Optional[Dict[str, Any]]:
        return self.bank.get(problem_id)
    
    def update(self, problem_id: str, kernel: str, speedup: float, reward: float, error: str = None, reference: str = None) -> bool:
        current = self.bank.get(problem_id)
        if current is None or reward > current.get("reward", -1):
            self.bank[problem_id] = {
                "kernel": kernel,
                "speedup": speedup,
                "reward": reward,
                "correct": reward > 0,
                "error": error,
                "reference": reference,  # Store for few-shot
                "updated_at": datetime.now().isoformat()
            }
            return True
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        if not self.bank:
            return {"size": 0}
        speedups = [v["speedup"] for v in self.bank.values() if v["speedup"] > 0]
        return {
            "size": len(self.bank),
            "mean_speedup": np.mean(speedups) if speedups else 0,
            "max_speedup": np.max(speedups) if speedups else 0,
            "geomean_speedup": np.exp(np.mean(np.log(np.array(speedups) + 1e-8))) if speedups else 0
        }
    
    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.bank, f, indent=2, default=str)


class Trainer2GPU:
    """
    RFT Trainer for 2x H100 using device_map="auto".
    Model layers spread across both GPUs automatically.
    """
    
    def __init__(self, config: Config, problems: List[Problem]):
        self.config = config
        self.problems = problems
        self.kernel_bank = KernelBank()
        self.hack_detector = HackDetector()
        self.evaluator = KernelEvaluator()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(config.output_dir) / f"2gpu_run_{timestamp}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.tokenizer = None
    
    def setup(self):
        """Load model across 2 GPUs with device_map=auto."""
        print("\n" + "=" * 60)
        print("LOADING MODEL (2x H100, device_map=auto)")
        print("=" * 60)
        
        n_gpus = torch.cuda.device_count()
        print(f"Available GPUs: {n_gpus}")
        for i in range(n_gpus):
            mem = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({mem:.0f}GB)")
        
        # Load with device_map="auto" - spreads layers across GPUs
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
        
        print("Setup complete!")
    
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
        print("STARTING 2-GPU RFT TRAINING")
        print("=" * 60)
        print(f"Problems: {len(self.problems)}")
        print(f"Rounds: {self.config.num_rounds}")
        print(f"Rollouts: {self.config.rollouts_per_problem}")
        print("=" * 60)
        
        metrics_history = []
        
        for round_idx in range(self.config.num_rounds):
            round_start = time.time()
            
            print(f"\n{'='*50}")
            print(f"ROUND {round_idx + 1}/{self.config.num_rounds}")
            print(f"{'='*50}")
            
            round_data = self._run_round(round_idx)
            
            rewards = [d["reward"] for d in round_data]
            speedups = [d["speedup"] for d in round_data if d["correct"]]
            correct_count = sum(1 for d in round_data if d["correct"])
            
            metrics = {
                "round": round_idx + 1,
                "correct_rate": correct_count / len(round_data) if round_data else 0,
                "correct_count": correct_count,
                "total_count": len(round_data),
                "mean_reward": np.mean(rewards) if rewards else 0,
                "geomean_speedup": np.exp(np.mean(np.log(np.array(speedups) + 1e-8))) if speedups else 0,
                "duration_sec": time.time() - round_start,
            }
            metrics_history.append(metrics)
            
            print(f"\nRound {round_idx + 1} Complete:")
            print(f"  Correct: {correct_count}/{len(round_data)} ({metrics['correct_rate']*100:.1f}%)")
            print(f"  Geomean speedup: {metrics['geomean_speedup']:.2f}x")
            
            self._grpo_update(round_data)
            self._save_checkpoint(round_idx + 1, metrics_history)
        
        self._save_final(metrics_history)
        self._print_summary(metrics_history)
    
    def _run_round(self, round_idx: int) -> List[Dict[str, Any]]:
        round_data = []
        
        for i, problem in enumerate(tqdm(self.problems, desc=f"Round {round_idx + 1}")):
            try:
                prev = self.kernel_bank.get(problem.id)
                prompt = select_prompt(
                    reference=problem.reference,
                    round_idx=round_idx,
                    prev_result=prev,
                    kernel_bank=self.kernel_bank.bank,
                    current_problem_id=problem.id,
                )
                
                completions = self.generate(prompt, num_sequences=self.config.rollouts_per_problem)
                
                best_reward = -1
                best_kernel = None
                best_speedup = 0
                best_error = None
                
                for completion in completions:
                    kernel_code = extract_code(completion)
                    
                    try:
                        hack_type = self.hack_detector.detect(kernel_code, problem.reference)
                        if hack_type:
                            result = {"compiles": False, "correct": False, "speedup": 0, "reward": 0, "error": f"Hack: {hack_type}"}
                        else:
                            eval_result = self.evaluator.evaluate(kernel_code, problem.reference)
                            result = {
                                "compiles": eval_result.compiles,
                                "correct": eval_result.correct,
                                "speedup": eval_result.speedup,
                                "reward": eval_result.reward,
                                "error": eval_result.error,
                            }
                    except Exception as e:
                        print(f"  Eval error: {e}")
                        result = {"compiles": False, "correct": False, "speedup": 0, "reward": 0, "error": str(e)}
                        torch.cuda.empty_cache()
                    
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
                
                if best_kernel:
                    self.kernel_bank.update(
                        problem.id, best_kernel, best_speedup, best_reward, 
                        best_error, reference=problem.reference
                    )
                
                # Periodic checkpoint every 10 problems
                if (i + 1) % 10 == 0:
                    self._save_checkpoint(f"{round_idx + 1}_partial_{i + 1}", [])
                    print(f"  Partial checkpoint at {i + 1}/{len(self.problems)}")
                    torch.cuda.empty_cache()
                    
            except (torch.cuda.CudaError, RuntimeError) as e:
                error_str = str(e).lower()
                if 'cuda' in error_str or 'illegal memory' in error_str or 'accelerator' in error_str:
                    print(f"  CUDA error on problem {problem.id}: {e}")
                    print(f"  Saving kernel_bank only (GPU corrupted)...")
                    self._save_kernel_bank_only(f"{round_idx + 1}_cuda_error_{i}")
                    # CUDA is corrupted, we need to stop
                    print(f"  CUDA corrupted, stopping round early with {len(round_data)} samples")
                    break
                else:
                    print(f"  Error on problem {problem.id}: {e}")
                    torch.cuda.empty_cache()
                    continue
                    
            except Exception as e:
                print(f"  Error on problem {problem.id}: {e}")
                torch.cuda.empty_cache()
                # Continue to next problem
                continue
        
        return round_data
    
    def _save_kernel_bank_only(self, name: str):
        """Save kernel bank without touching GPU (for CUDA errors)."""
        try:
            save_dir = self.output_dir / f"emergency-{name}"
            save_dir.mkdir(parents=True, exist_ok=True)
            self.kernel_bank.save(str(save_dir / "kernel_bank.json"))
            print(f"  Kernel bank saved to {save_dir}")
        except Exception as e:
            print(f"  Failed to save kernel bank: {e}")
    
    def _grpo_update(self, round_data: List[Dict[str, Any]]):
        """GRPO update - now should fit with 2 GPUs!"""
        problem_rewards = {}
        for d in round_data:
            pid = d["problem_id"]
            if pid not in problem_rewards:
                problem_rewards[pid] = []
            problem_rewards[pid].append(d["reward"])
        
        baselines = {pid: np.mean(rewards) for pid, rewards in problem_rewards.items()}
        
        positive_samples = []
        for d in round_data:
            advantage = d["reward"] - baselines[d["problem_id"]]
            if advantage > 0:
                positive_samples.append({**d, "advantage": advantage})
        
        if not positive_samples:
            print("  No positive samples, skipping update")
            return
        
        print(f"  Training on {len(positive_samples)} positive samples")
        
        FastLanguageModel.for_training(self.model)
        self.model.train()
        
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.config.learning_rate * 10)
        
        total_loss = 0
        successful = 0
        optimizer.zero_grad()
        
        for i, sample in enumerate(positive_samples):
            try:
                full_text = sample["prompt"] + sample["completion"]
                inputs = self.tokenizer(
                    full_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=3072,
                ).to(self.model.device)
                
                outputs = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    labels=inputs["input_ids"],
                )
                
                loss = outputs.loss * sample["advantage"] / len(positive_samples)
                loss.backward()
                
                total_loss += loss.item() * len(positive_samples)
                successful += 1
                
                del outputs, inputs
                torch.cuda.empty_cache()
                
            except torch.cuda.OutOfMemoryError:
                print(f"  OOM on sample {i+1}, skipping")
                torch.cuda.empty_cache()
                continue
        
        if successful > 0:
            try:
                optimizer.step()
                print(f"  Loss: {total_loss/successful:.4f} ({successful} samples)")
            except torch.cuda.OutOfMemoryError:
                print("  OOM during optimizer.step(), skipping")
        else:
            print("  All samples OOM")
        
        optimizer.zero_grad()
        del optimizer
        torch.cuda.empty_cache()
        FastLanguageModel.for_inference(self.model)
    
    def _save_checkpoint(self, round_idx, metrics_history: List[Dict]):
        """Save checkpoint. round_idx can be int or string for partial saves."""
        checkpoint_dir = self.output_dir / f"round-{round_idx}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(checkpoint_dir / "lora"))
        self.kernel_bank.save(str(checkpoint_dir / "kernel_bank.json"))
        with open(checkpoint_dir / "metrics.json", "w") as f:
            json.dump(metrics_history, f, indent=2)
        print(f"  Saved to {checkpoint_dir}")
    
    def _save_final(self, metrics_history: List[Dict]):
        final_dir = self.output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(final_dir / "lora"))
        self.tokenizer.save_pretrained(str(final_dir / "lora"))
        self.kernel_bank.save(str(final_dir / "kernel_bank.json"))
        with open(final_dir / "metrics.json", "w") as f:
            json.dump(metrics_history, f, indent=2)
        print(f"\nFinal saved to {final_dir}")
    
    def _print_summary(self, metrics_history: List[Dict]):
        print("\n" + "=" * 60)
        print("TRAINING SUMMARY")
        print("=" * 60)
        for m in metrics_history:
            print(f"\nRound {m['round']}: {m['correct_count']}/{m['total_count']} ({m['correct_rate']*100:.1f}%), {m['geomean_speedup']:.2f}x")
        stats = self.kernel_bank.get_stats()
        print(f"\nKernel Bank: {stats['size']} kernels, max {stats.get('max_speedup', 0):.2f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_problems", type=int, default=50)
    parser.add_argument("--num_rounds", type=int, default=3)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--min_difficulty", type=int, default=2)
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
    )
    
    problems = get_problems_by_difficulty(
        min_level=args.min_difficulty,
        max_level=args.max_difficulty
    )[:args.num_problems]
    
    print(f"Selected {len(problems)} problems")
    
    trainer = Trainer2GPU(config=config, problems=problems)
    trainer.setup()
    trainer.train()


if __name__ == "__main__":
    main()
