# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Kernel RFT: iterative Reinforcement Fine-Tuning of an LLM (Qwen3-Coder / Qwen2.5-Coder) to generate
Triton GPU kernels that reproduce PyTorch reference ops with a speedup. Based on the Makora paper
("Fine-Tuning GPT-5 for GPU Kernel Generation"). Each round: generate kernel candidates → compile/verify/
benchmark them automatically → compute an RLVR reward → update the model with a GRPO-style weighted loss →
keep the best kernel per problem in a "kernel bank" to seed the next round's prompt.

This is GPU-only, experimental research code (no CI; `scripts/debug/test_setup.py` is a manual
environment-verification script). Automated tests (`pytest tests`) cover the
evaluator and reward-hack checks on CPU with Triton and CUDA stubbed; everything else needs a real CUDA device.

## Layout

```
src/kernel_rft/    installable package (pip install -e .) — the shared core: trainer.py, trainer_multigpu.py,
                    model.py, evaluator.py, anti_hack.py, dataset.py, dataset_real.py, prompts.py, utils.py
scripts/train/      independent training entry points (main.py + all train_*.py variants, launch_3gpu.sh)
tests/              CPU tests for the evaluator and anti_hack.py
scripts/debug/      debug_eval.py, debug_unsloth.py, test_setup.py, scrape_problems.py
configs/            config.yaml, accelerate_config.yaml, ds_config_zero2.json, ds_config_3gpu.json
serverless/          RunPod/Modal serverless deploy scripts for training jobs — see serverless/README.md
```

`src/kernel_rft` is only a Python **package** boundary (relative imports between its modules); it is not a
shared trainer abstraction — see "Training script variants" below.

## Commands

```bash
# Environment setup (Ubuntu, CUDA 12.1-12.8, conda-based); also pip installs this repo editable (`pip install -e .`)
./setup.sh

# Verify environment (Python/CUDA/PyTorch/Triton versions, imports)
python scripts/debug/test_setup.py

# Single-GPU training (the "Phase 1" entry point)
python scripts/train/main.py --debug                              # 5 problems, 2 rounds, smoke test
python scripts/train/main.py --num_problems 50 --num_rounds 3      # full run
python scripts/train/main.py --config configs/config.yaml          # explicit config
python scripts/train/main.py --min_difficulty 2 --max_difficulty 5 # filter kernel_rft.dataset problems by difficulty

# Debugging generation/eval issues on a single problem
python scripts/debug/debug_eval.py
python scripts/debug/debug_unsloth.py

# 2x/3x GPU variants (see "Training script variants" below)
python scripts/train/train_unsloth.py --debug
python scripts/train/train_2gpu.py --debug
accelerate launch scripts/train/train_2gpu_trl.py --debug
deepspeed --num_gpus 3 scripts/train/train_multigpu.py --num_problems 100 --num_rounds 5
./scripts/train/launch_3gpu.sh                                      # wraps the deepspeed command above; cd's to repo root itself
NUM_PROBLEMS=10 NUM_ROUNDS=2 ./scripts/train/launch_3gpu.sh

# Regenerate dataset_real.py from real ML repos (diffusers/transformers/timm)
git clone https://github.com/huggingface/diffusers.git
git clone https://github.com/huggingface/transformers.git
python scripts/debug/scrape_problems.py --output src/kernel_rft/dataset_real.py
```

All commands above assume you're running from the repo root. There is no lint/format command configured in
this repo.

## Architecture

### The RFT loop (`kernel_rft.trainer.IterativeRFTTrainer`, driven by `scripts/train/main.py`)

Per round, for each `Problem` in `kernel_rft.dataset`:
1. **Prompt** — `PromptBuilder` in `kernel_rft.model` builds an initial prompt (round 0) or an "improve this
   kernel, current speedup is X" prompt seeded from the `KernelBank` (later rounds).
2. **Generate** — `ModelManager.generate()` samples `rollouts_per_problem` completions from the (LoRA-wrapped)
   model.
3. **Extract + hack-check** — `extract_code_from_completion()` pulls code out of the completion;
   `HackDetector` (in `kernel_rft.evaluator`) statically rejects reward-hacking patterns (calling `torch.*`
   directly instead of a Triton kernel, defining a `@triton.jit` kernel but never invoking it, tampering with
   the checks) before any GPU work happens. What `forward()` actually does is verified at runtime by
   `kernel_rft.anti_hack` during evaluation (torch compute ops, unused kernels, input mutation, cached results).
   When changing verification, bump `EVAL_VERSION` in `evaluator.py` so cached results are not reused.
   Every rejection is logged and appended, with the kernel source, to `cache/hacks.jsonl`.
4. **Evaluate** — `KernelEvaluator.evaluate()` (or `.evaluate_subprocess()` for crash isolation) runs a
   compile → correctness → benchmark pipeline and returns an `EvalResult` (see below).
5. **Reward + bank update** — reward uses the Makora sigmoid formula (`_compute_reward`); the best-reward
   kernel per problem replaces the current entry in `KernelBank` (`kernel_rft.trainer`) if it beats it.
6. **Policy update** — `grpo_update()` computes a per-problem mean-reward baseline, keeps only samples with
   positive advantage, and does a simple REINFORCE-style backward pass (`loss = LM loss * advantage`) with
   gradient accumulation — this is a simplified GRPO, not a full PPO/TRL implementation.

Checkpoints, `kernel_bank.json`, and `metrics.json` are written every `save_every_n_rounds` under
`outputs/run_<timestamp>/round-N/`, with a final summary in `outputs/run_<timestamp>/final/`.

### Evaluator internals (`kernel_rft.evaluator`)

- Triton's JIT requires kernels to be defined in an actual `.py` file (not `exec()`'d in-memory), so both the
  in-process (`_safe_exec`) and subprocess (`_eval_worker`'s `exec_as_module`) paths hash the code and write it
  to `cache/kernels/<hash>.py` before importing it as a module.
- `evaluate_subprocess()` spawns a fresh CUDA process (via `multiprocessing.get_context("spawn")`) pinned to
  `eval_gpu` (default GPU index **2** — a third, physically separate GPU) so a kernel that segfaults/does an
  illegal memory access doesn't take down the training process's CUDA context; the subprocess is killed after
  `timeout_sec`. This was added specifically because a generated kernel corrupting memory used to crash the
  *entire* training run, not just that one evaluation — subprocess isolation contains the blast radius to the
  child process. `evaluate()` is the equivalent in-process path (faster, no isolation).
  **Important**: `evaluate_subprocess()` is only actually wired up in `scripts/train/train_phase2.py`
  (`--eval_gpu`). `main.py`, `train_unsloth.py`, `train_2gpu.py`, and `train_2gpu_trl.py` all call the
  in-process `.evaluate()` — the crash-isolation this class supports does not apply to those scripts, despite
  `KernelEvaluator()` defaulting `eval_gpu=2` regardless of which method ends up called.
- `pre_validate()` runs pure-AST/regex checks before touching the GPU at all — catches missing `@triton.jit`,
  use of nonexistent `tl.*` functions (`tl.relu`, `tl.sigmoid`, etc. — must use `tl.where`/`tl.libdevice.*`),
  missing `forward()`, oversized `BLOCK_SIZE`, etc. This is the fast-fail layer; look here first when kernels
  are failing before ever running.
- `EvalCache` is a SQLite cache (`cache/eval_cache.db`) keyed by an AST-normalized hash (docstrings stripped)
  of the kernel source (plus `EVAL_VERSION`), so semantically-identical completions reuse results instead of re-benchmarking.
  Correctness is `torch.allclose` against the PyTorch reference (`rtol`/`atol` from config); speedup is
  measured against a `torch.compile(mode="reduce-overhead")` baseline (falls back to eager if compile fails).
- Behaviour changes worth noting are recorded in `CHANGELOG.md`.
- Reward = `0` if incorrect or hacked, else `sigmoid(1 + speedup - reward_delta)` (`reward_delta` defaults to 1.8 —
  speedup 1.0x ≈ 0.55 reward, 2.0x ≈ 0.77, 3.0x ≈ 0.90).

### Model layer (`kernel_rft.model`)

`ModelManager` wraps `AutoModelForCausalLM` + optional PEFT LoRA (`target_modules` typically the attention/MLP
projections). `PromptBuilder.SYSTEM_PROMPT` encodes the hard Triton constraints the model must follow (no
`tl.relu`/`tl.sigmoid`, `BLOCK_SIZE` must be `tl.constexpr`, output function must be named exactly `forward`,
etc.) — this is the primary lever for improving generation quality without retraining.

### Dataset (`kernel_rft.dataset`, `kernel_rft.dataset_real`)

`Problem(id, difficulty, category, description, reference)` where `reference` is a self-contained PyTorch
snippet defining a `forward()` plus module-level example tensors. Problems are organized in difficulty tiers
(`LEVEL_1_PROBLEMS` … `LEVEL_5_PROBLEMS`, concatenated into `ALL_PROBLEMS`) targeting ops from three real DiT
model configs (Flux.1, Z-Image, Qwen-Image — hidden size/head count/intermediate size constants at the top of
the file), moving from simple elementwise ops up through fused attention/MoE-style ops. `dataset_real.py` is a
separately-scraped set of problems pulled from real repos (diffusers/transformers) via `scrape_problems.py`, in
a slightly different `Problem` shape (`name`/`level` instead of `category`/`difficulty`).
`get_problems_by_difficulty()`/`_by_category()`/`_by_model()` in `kernel_rft.dataset` are the selection helpers
`main.py` uses.

### Training script variants — these are parallel, mostly-independent entry points, not shared infra

The single canonical pipeline (`scripts/train/main.py` + `kernel_rft.trainer` + `kernel_rft.model`) targets
**1x H100 with LoRA**. The other `train_*.py` files under `scripts/train/` are separate, largely self-contained
experiments for different hardware/library combinations — expect duplication rather than shared abstractions:
- `train_unsloth.py` — Unsloth-accelerated QLoRA on 1x GPU.
- `train_2gpu.py` — Unsloth + `device_map="auto"` model-parallel across 2 GPUs, no distributed framework.
  In-process eval (no crash isolation), SGD optimizer with real advantage-weighted gradient accumulation
  (backward per positive sample, one `optimizer.step()` per round), plus real production hardening: catches
  `CudaError`/`RuntimeError` mentioning "illegal memory"/"accelerator", emergency-saves the kernel bank, and
  checkpoints every 10 problems.
- `train_2gpu_trl.py` — same 2-GPU target but via `accelerate launch` + TRL `SFTTrainer` + DeepSpeed ZeRO-2
  (`configs/ds_config_zero2.json` / `configs/accelerate_config.yaml`) — more standard distributed-training
  infra than `train_2gpu.py`'s manual `device_map="auto"` + hand-rolled SGD loop, but the RL signal is weaker:
  advantage is only used as a >0 filter (SFT on "good enough" samples), not as a loss weight, and there's no
  CUDA-crash recovery (only `OutOfMemoryError` is caught).
- `train_multigpu.py` + `kernel_rft.trainer_multigpu` (`MultiGPUTrainer`/`MultiGPUConfig`) — DeepSpeed ZeRO-3
  for an 80B model across 3 H100s (`configs/ds_config_3gpu.json`), launched via `scripts/train/launch_3gpu.sh`.
  Steps the optimizer **per individual sample** inside the positive-sample loop (via `model_engine.step()`),
  not accumulated across the round — noisier updates than `main.py`/`train_unsloth.py`/`train_2gpu.py`.
- `train_phase2.py` — the most feature-laden variant: strict reward (no partial credit for incorrect kernels),
  category-aware few-shot filtered to correct+fast prior kernels, a pre-validate retry-with-feedback loop (up
  to 3 attempts), problem blacklisting, and CUDA-error round-abort logic. Also the only script that actually
  wires up `evaluate_subprocess()`/`eval_gpu` isolation (see evaluator section above). Its docstring claims
  "KL regularization with reference model" as a fix over Phase 1, but this is **not implemented** —
  `self.ref_model` is set to `None` and never loaded or used; the code has an explicit comment ("Real KL would
  require reference model forward pass (expensive) — For now, just use advantage-weighted loss"). Also steps
  the optimizer per individual sample like `trainer_multigpu.py`, not accumulated. Treat Phase 2 as "Phase 1 +
  patches, some half-finished," not a strict methodological upgrade.

**Training-update-loop soundness, most to least "accumulate-then-step" (lower noise per update):**
`main.py`/`kernel_rft.trainer` (explicit `gradient_accumulation_steps` + `LinearLR` warmup, most textbook) →
`train_unsloth.py` / `train_2gpu.py` (accumulate all positive samples, one step per round) →
`train_phase2.py` / `trainer_multigpu.py` (optimizer step per individual sample — much higher variance).

**Empirically, the most successful training run observed in this repo was `train_unsloth.py`** — plausibly
because it combines a real advantage-weighted, accumulated gradient update with the simplest/fewest moving
parts among the Unsloth-based variants (no half-implemented KL, no aggressive blacklisting/strict-reward
sample starvation, no per-sample-noisy optimizer stepping). When choosing a default entry point for new
experiments (including serverless jobs — see `serverless/README.md`), prefer `train_unsloth.py` unless you
have a specific reason to reach for one of the others.

When changing shared behavior (prompt format, reward formula, hack detection, eval pipeline), check whether it
needs to be mirrored across these variants — they do not import a common trainer base class.

### `kernel_rft.prompts` vs `kernel_rft.model`'s `PromptBuilder`

`prompts.py` is a second, more modular prompt-block system (explicit note in its docstring: "Round 2 failed
because prompt was too complex; keep prompts SHORT and focused") used by the newer/experimental training
scripts, distinct from `PromptBuilder` in `model.py` used by the canonical `main.py` pipeline. Check which one
a given `train_*.py` script imports before editing prompt text.

### Serverless deployment (`serverless/`)

RunPod (`deploy_runpod.py` + `handler.py`) and Modal (`modal_app.py`, untested template) deploy scripts that
shell out to `scripts/train/<entrypoint>.py`, adapted from patterns in sibling repos (`~/code/gnnfin`'s
fraud-diffusion project). Both default to `train_unsloth` as the entrypoint (see empirical finding above) and
both auto-substitute `eval_gpu=0` for `train_phase2` jobs, since a serverless worker normally has only one
physical GPU — see `serverless/README.md` for the full rationale. `train_multigpu.py`/`launch_3gpu.sh` are
excluded from both since they need 3 physical GPUs on one machine.
