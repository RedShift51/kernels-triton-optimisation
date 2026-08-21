# Kernel RFT Phase 1

Iterative Reinforcement Fine-Tuning for Triton GPU kernel generation.

Based on the Makora paper: "Fine-Tuning GPT-5 for GPU Kernel Generation" (Feb 2026)

## Requirements

### System Requirements
- **Python**: 3.11 or 3.12 (recommended: 3.11)
- **CUDA**: 12.8
- **GPU**: NVIDIA H100 80GB (recommended) or A100 80GB
- **RAM**: 64GB+ recommended
- **Disk**: 50GB+ for model weights and cache

### Tested Configurations
| GPU | VRAM | Model | LoRA | Status |
|-----|------|-------|------|--------|
| H100 80GB | 80GB | Qwen3-Coder-Next | Yes | ✅ Recommended |
| A100 80GB | 80GB | Qwen3-Coder-Next | Yes | ✅ Works |
| A100 40GB | 40GB | Qwen3-Coder-Next | Yes | ✅ Works |
| RTX 4090 | 24GB | Qwen2.5-Coder-7B | Yes | ⚠️ Limited |

## Quick Start (Recommended: Unsloth + 1x H100)

### 1. Setup Environment

```bash
# Create conda environment
conda create -n kernel-rft python=3.11 -y
conda activate kernel-rft

# Install PyTorch 2.8.0 with CUDA 12.8
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128

# Install Unsloth (fast QLoRA training)
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install bitsandbytes

# Install other dependencies
pip install -r requirements.txt
```

### Why Unsloth?

| | DeepSpeed (3x H100) | Unsloth (1x H100) |
|---|---|---|
| GPUs needed | 3 | **1** |
| Memory | ~70GB/GPU | **~40GB** |
| Load time | ~50 min | **~5 min** |
| Training speed | 1x | **2-3x faster** |
| Cost | $24/hr | **$8/hr** |

### 2. Verify Setup

```bash
python test_setup.py
```

Expected output:
```
✓ Python version: 3.11.x
✓ CUDA available: True
✓ GPU: NVIDIA H100 80GB HBM3
✓ PyTorch version: 2.9.1+cu128
✓ Triton version: 3.2.x
✓ All imports successful
```

### 3. Run Training

```bash
# Quick test (5 problems, 2 rounds)
python main.py --debug

# Full Phase 1 training
python main.py --num_problems 50 --num_rounds 3

# Custom configuration
python main.py --config config.yaml
```

## Project Structure

```
kernel-rft/
├── main.py              # Entry point
├── config.yaml          # Configuration file
├── requirements.txt     # Python dependencies
├── model.py             # Model loading and generation
├── evaluator.py         # Kernel evaluation pipeline
├── trainer.py           # RFT training loop
├── dataset.py           # Problem definitions
├── test_setup.py        # Setup verification
└── README.md            # This file
```

## Configuration

Edit `config.yaml` to customize training:

```yaml
# Model
model:
  name: "Qwen/Qwen3-Coder-Next"  # or Qwen2.5-Coder-7B for testing

# Training
training:
  num_rounds: 3           # Number of iterative rounds
  num_problems: 50        # Problems to train on
  rollouts_per_problem: 4 # Generations per problem
  learning_rate: 5.0e-6
  
# LoRA (memory efficient fine-tuning)
lora:
  enabled: true
  r: 32
  lora_alpha: 64
```

## How It Works

### Iterative RFT Pipeline

```
Round 1: PyTorch Reference → Model → Kernel_v1 → Eval → Reward
                                         ↓
Round 2: Kernel_v1 → Model → Kernel_v2 → Eval → Reward (improvement)
                                         ↓
Round 3: Kernel_v2 → Model → Kernel_v3 → Eval → Reward (further improvement)
```

### Automatic Evaluation

Each generated kernel is automatically:
1. **Compiled** - Syntax and Triton JIT check
2. **Verified** - Output compared to PyTorch reference
3. **Benchmarked** - Speedup vs torch.compile measured
4. **Rewarded** - RLVR reward computed

### Reward Function (Makora formula)

```python
reward = 0                           # if incorrect
reward = sigmoid(1 + speedup - 1.8)  # if correct

# Examples:
# speedup = 1.0x → reward ≈ 0.45
# speedup = 2.0x → reward ≈ 0.77
# speedup = 3.0x → reward ≈ 0.92
```

## Expected Results

### Phase 1 (50 problems, 3 rounds, ~$100)

| Round | Correctness | Geomean Speedup |
|-------|-------------|-----------------|
| 1 | ~40-50% | ~0.6x |
| 2 | ~55-65% | ~0.8x |
| 3 | ~65-75% | ~0.9x |

### Training Time

| Setup | Time | Cost |
|-------|------|------|
| 1x H100 80GB | ~20-30 hours | ~$50-75 |
| 4x A100 40GB | ~30-40 hours | ~$90-120 |

## Outputs

After training, results are saved to `outputs/run_TIMESTAMP/`:

```
outputs/run_20260224_120000/
├── final/
│   ├── kernel_bank.json    # Best kernels found
│   ├── metrics.json        # Training metrics
│   ├── eval_stats.json     # Evaluation statistics
│   └── config.json         # Training config
└── round-N/                # Checkpoints per round
    ├── adapter_model.safetensors
    └── kernel_bank.json
```

## Troubleshooting

### Flash Attention Installation Issues

Flash Attention is **optional**. If installation fails, use SDPA instead:

```yaml
# config.yaml
model:
  attn_implementation: "sdpa"  # Instead of "flash_attention_2"
```

SDPA is built into PyTorch 2.9+ and works great.

### CUDA Out of Memory

```bash
# Use smaller model
python main.py --debug --model Qwen/Qwen2.5-Coder-7B-Instruct

# Or use 14B (recommended)
python main.py --debug --model Qwen/Qwen2.5-Coder-14B-Instruct
```

### 0% Correctness

Run the debug script to see what's happening:

```bash
python debug_eval.py
```

This will show:
- What code the model generates
- What errors occur during evaluation
- Whether kernels compile and run correctly

### Triton JIT Error: "should be defined in a Python file"

This is fixed in the latest version. The evaluator now writes code to temp files before execution, which is required for Triton JIT compilation.

## Multi-GPU Training (3x H100 + 80B)

For training the full 80B model with LoRA on 3x H100:

### Setup

```bash
# Install DeepSpeed
pip install deepspeed

# Verify GPUs
nvidia-smi
```

### Launch Training

```bash
# Quick test (10 problems, 2 rounds)
NUM_PROBLEMS=10 NUM_ROUNDS=2 ./launch_3gpu.sh

# Full training (100 problems, 5 rounds)
./launch_3gpu.sh

# Or with custom parameters
deepspeed --num_gpus 3 train_multigpu.py \
    --model Qwen/Qwen3-Coder-Next \
    --num_problems 100 \
    --num_rounds 5 \
    --rollouts 4
```

### Memory Layout (3x H100 80GB)

```
GPU 0: ~70GB (model shard + eval)
GPU 1: ~55GB (model shard)
GPU 2: ~55GB (model shard)
CPU:   Optimizer states offloaded
```

### Expected Results

| Round | Correctness | Geomean Speedup |
|-------|-------------|-----------------|
| 1 | ~40-50% | ~1.5x |
| 3 | ~55-65% | ~2.0x |
| 5 | ~70-80% | ~2.5x |

### Cost Estimate

```
3x H100 @ ~$8-10/hr = ~$24-30/hr
Full training (~100 hours) = ~$2,400-3,000
```

## Advanced Usage

### Resume from Checkpoint

```python
from trainer import IterativeRFTTrainer

trainer = IterativeRFTTrainer(...)
trainer.kernel_bank.load("outputs/run_xxx/round-2/kernel_bank.json")
trainer.model.load_checkpoint("outputs/run_xxx/round-2")
trainer.train()  # Continues from round 3
```

### Custom Problems

```python
from dataset import Problem

custom_problem = Problem(
    id="my_kernel",
    difficulty=3,
    category="custom",
    description="My custom kernel",
    reference="""
import torch

def forward(x):
    return x * 2

x = torch.randn(1024, 1024, device='cuda')
"""
)
```

### Evaluation Only

```python
from evaluator import KernelEvaluator

evaluator = KernelEvaluator()
result = evaluator.evaluate(kernel_code, reference_code)
print(f"Correct: {result.correct}, Speedup: {result.speedup:.2f}x")
```

## References

- [Makora Paper](https://arxiv.org/abs/2602.11000) - Fine-Tuning GPT-5 for GPU Kernel Generation
- [Triton Documentation](https://triton-lang.org/)
- [Qwen3-Coder](https://github.com/QwenLM/Qwen3-Coder)
- [KernelBench](https://github.com/ScalingIntelligence/KernelBench)

## License

MIT License - See LICENSE file for details.

## Citation

```bibtex
@misc{kernel-rft-phase1,
  title={Kernel RFT: Iterative Reinforcement Fine-Tuning for Triton Kernel Generation},
  year={2026},
  url={https://github.com/your-repo/kernel-rft}
}
```
