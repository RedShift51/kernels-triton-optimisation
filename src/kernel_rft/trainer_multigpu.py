"""
Multi-GPU Trainer with DeepSpeed ZeRO-3 support.
For training 80B models on 3x H100.
"""

import torch
import torch.distributed as dist
import deepspeed
from deepspeed.ops.adam import DeepSpeedCPUAdam
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from pathlib import Path
import json
import time
import os
from datetime import datetime
from tqdm import tqdm

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from .model import PromptBuilder, extract_code_from_completion
from .evaluator import KernelEvaluator, HackDetector
from .dataset import Problem, ALL_PROBLEMS


@dataclass
class MultiGPUConfig:
    """Configuration for multi-GPU RFT training."""
    # Model
    model_name: str = "Qwen/Qwen3-Coder-Next"
    
    # Training
    num_rounds: int = 5
    num_problems: int = 100
    rollouts_per_problem: int = 4
    
    # Optimizer
    learning_rate: float = 5e-6
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    
    # LoRA
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    
    # Generation
    max_new_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.95
    
    # DeepSpeed
    gradient_accumulation_steps: int = 4
    
    # Logging
    output_dir: str = "./outputs"
    save_every_n_rounds: int = 1


@dataclass
class KernelBank:
    """Stores best kernels found for each problem."""
    bank: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    def get(self, problem_id: str) -> Optional[Dict[str, Any]]:
        return self.bank.get(problem_id)
    
    def update(self, problem_id: str, kernel: str, speedup: float, reward: float) -> bool:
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
        with open(path, "w") as f:
            json.dump(self.bank, f, indent=2, default=str)
    
    def load(self, path: str):
        with open(path, "r") as f:
            self.bank = json.load(f)


class MultiGPUTrainer:
    """
    Multi-GPU RFT Trainer using DeepSpeed ZeRO-3.
    
    Architecture for 3x H100:
    - All 3 GPUs: Model sharded via ZeRO-3
    - GPU 0: Also runs evaluation (sequential)
    - CPU: Optimizer states offloaded
    """
    
    def __init__(
        self,
        config: MultiGPUConfig,
        ds_config_path: str = "configs/ds_config_3gpu.json",
        problems: Optional[List[Problem]] = None,
    ):
        self.config = config
        self.ds_config_path = ds_config_path
        self.problems = problems or ALL_PROBLEMS[:config.num_problems]
        
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.is_main_process = self.local_rank == 0
        
        self.kernel_bank = KernelBank()
        self.hack_detector = HackDetector()
        
        # Only main process runs evaluation
        if self.is_main_process:
            self.evaluator = KernelEvaluator(device_id=0)
        
        # Setup output directory
        self.output_dir = Path(config.output_dir)
        if self.is_main_process:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.model_engine = None
        self.tokenizer = None
    
    def setup(self):
        """Initialize model with DeepSpeed."""
        if self.is_main_process:
            print(f"Setting up Multi-GPU training...")
            print(f"  World size: {self.world_size}")
            print(f"  Model: {self.config.model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        if self.is_main_process:
            print("Loading model...")
        
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="sdpa",
        )
        
        # Apply LoRA
        if self.is_main_process:
            print("Applying LoRA...")
        
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", 
                          "gate_proj", "up_proj", "down_proj"],
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        
        if self.is_main_process:
            model.print_trainable_parameters()
        
        # Enable gradient checkpointing
        model.gradient_checkpointing_enable()
        
        # Load DeepSpeed config
        with open(self.ds_config_path, "r") as f:
            ds_config = json.load(f)
        
        # Initialize DeepSpeed
        self.model_engine, optimizer, _, _ = deepspeed.initialize(
            model=model,
            config=ds_config,
            model_parameters=model.parameters(),
        )
        
        self.model = self.model_engine.module
        
        if self.is_main_process:
            print("Setup complete!")
            self._print_memory_usage()
    
    def _print_memory_usage(self):
        """Print GPU memory usage."""
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1e9
            reserved = torch.cuda.memory_reserved(i) / 1e9
            print(f"  GPU {i}: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved")
    
    def generate(self, prompt: str, num_sequences: int = 1) -> List[str]:
        """Generate completions using the model."""
        self.model_engine.eval()
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        ).to(self.model_engine.device)
        
        with torch.no_grad():
            outputs = self.model_engine.module.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                do_sample=True,
                num_return_sequences=num_sequences,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        prompt_len = inputs["input_ids"].shape[1]
        completions = []
        for output in outputs:
            completion = self.tokenizer.decode(output[prompt_len:], skip_special_tokens=True)
            completions.append(completion)
        
        return completions
    
    def train(self):
        """Run full training loop."""
        if self.is_main_process:
            print("\n" + "=" * 60)
            print("STARTING MULTI-GPU RFT TRAINING")
            print("=" * 60)
            print(f"Problems: {len(self.problems)}")
            print(f"Rounds: {self.config.num_rounds}")
            print(f"GPUs: {self.world_size}")
            print("=" * 60)
        
        metrics_history = []
        
        for round_idx in range(self.config.num_rounds):
            round_start = time.time()
            
            if self.is_main_process:
                print(f"\n{'='*50}")
                print(f"ROUND {round_idx + 1}/{self.config.num_rounds}")
                print(f"{'='*50}")
            
            round_data = self._train_round(round_idx)
            
            # Collect metrics (main process only)
            if self.is_main_process:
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
                
                # Save checkpoint
                if (round_idx + 1) % self.config.save_every_n_rounds == 0:
                    self._save_checkpoint(round_idx + 1, metrics_history)
            
            # Synchronize
            if self.world_size > 1:
                dist.barrier()
        
        # Final save
        if self.is_main_process:
            self._save_final(metrics_history)
            self._print_summary(metrics_history)
    
    def _train_round(self, round_idx: int) -> List[Dict[str, Any]]:
        """Train one round."""
        round_data = []
        
        # Progress bar only on main process
        problems_iter = self.problems
        if self.is_main_process:
            problems_iter = tqdm(self.problems, desc=f"Round {round_idx + 1}")
        
        for problem in problems_iter:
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
            
            # Generate rollouts (all GPUs participate via DeepSpeed)
            completions = self.generate(prompt, num_sequences=self.config.rollouts_per_problem)
            
            # Evaluate (main process only)
            if self.is_main_process:
                best_reward = -1
                best_kernel = None
                best_speedup = 0
                
                for completion in completions:
                    kernel_code = extract_code_from_completion(completion)
                    
                    # Hack detection
                    hack_type = self.hack_detector.detect(kernel_code, problem.reference)
                    if hack_type:
                        result_dict = {
                            "compiles": False, "correct": False, 
                            "speedup": 0, "reward": 0, "error": f"Hack: {hack_type}"
                        }
                    else:
                        result = self.evaluator.evaluate(kernel_code, problem.reference)
                        result_dict = {
                            "compiles": result.compiles,
                            "correct": result.correct,
                            "speedup": result.speedup,
                            "reward": result.reward,
                            "error": result.error,
                        }
                    
                    round_data.append({
                        "problem_id": problem.id,
                        "prompt": prompt,
                        "completion": completion,
                        "kernel": kernel_code,
                        **result_dict
                    })
                    
                    if result_dict["reward"] > best_reward:
                        best_reward = result_dict["reward"]
                        best_kernel = kernel_code
                        best_speedup = result_dict["speedup"]
                
                # Update kernel bank
                if best_kernel and best_reward > 0:
                    self.kernel_bank.update(problem.id, best_kernel, best_speedup, best_reward)
        
        # GRPO update (all GPUs)
        if self.is_main_process and round_data:
            self._grpo_update(round_data)
        
        # Synchronize
        if self.world_size > 1:
            dist.barrier()
        
        return round_data
    
    def _grpo_update(self, round_data: List[Dict[str, Any]]):
        """GRPO-style policy update with DeepSpeed."""
        # Compute baseline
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
        
        # Training
        self.model_engine.train()
        total_loss = 0
        
        for sample in positive_samples:
            full_text = sample["prompt"] + sample["completion"]
            inputs = self.tokenizer(
                full_text,
                return_tensors="pt",
                truncation=True,
                max_length=4096,
            ).to(self.model_engine.device)
            
            outputs = self.model_engine(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                labels=inputs["input_ids"],
            )
            
            loss = outputs.loss * sample["advantage"]
            self.model_engine.backward(loss)
            self.model_engine.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(positive_samples)
        print(f"  Training loss: {avg_loss:.4f}")
    
    def _save_checkpoint(self, round_idx: int, metrics_history: List[Dict]):
        """Save checkpoint."""
        checkpoint_dir = self.output_dir / f"round-{round_idx}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model (DeepSpeed handles sharding)
        self.model_engine.save_checkpoint(str(checkpoint_dir))
        
        # Save kernel bank and metrics
        self.kernel_bank.save(str(checkpoint_dir / "kernel_bank.json"))
        with open(checkpoint_dir / "metrics.json", "w") as f:
            json.dump(metrics_history, f, indent=2, default=str)
        
        print(f"  Checkpoint saved to {checkpoint_dir}")
    
    def _save_final(self, metrics_history: List[Dict]):
        """Save final results."""
        final_dir = self.output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        
        self.model_engine.save_checkpoint(str(final_dir))
        self.kernel_bank.save(str(final_dir / "kernel_bank.json"))
        
        with open(final_dir / "metrics.json", "w") as f:
            json.dump(metrics_history, f, indent=2, default=str)
        
        with open(final_dir / "config.json", "w") as f:
            json.dump(self.config.__dict__, f, indent=2)
        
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
