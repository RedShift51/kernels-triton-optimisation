# Serverless deployment (RunPod / Modal)

Two ways to run `scripts/train/*.py` as a serverless GPU job instead of on a persistent pod.
Both adapted from patterns used in `~/code/gnnfin`'s `fraud-diffusion` project and `~/code/reels`'
Modal deployment — not literal copies, since those repos ship different applications entirely.

## Files

- `Dockerfile` — RunPod worker image: base CUDA/PyTorch image + `pip install -r requirements.txt`
  + `pip install -e .` + bakes in the repo code (unlike the fraud-diffusion pattern this was
  adapted from, this image does NOT git-pull code at container start — training jobs run for
  hours, so a rebuild-per-code-change is a rounding error here).
- `handler.py` — RunPod worker entrypoint. Shells out to whichever `scripts/train/<entrypoint>.py`
  the job requests (see job input shape in its docstring) rather than importing a shared training
  function — the `train_*.py` scripts are independent, self-contained entry points, not a unified
  library API (see the repo's `CLAUDE.md`, "Training script variants").
- `deploy_runpod.py` — run from your machine to build/push the image and create/invoke the
  RunPod endpoint. `python serverless/deploy_runpod.py build|deploy|invoke`.
- `modal_app.py` — Modal equivalent (image + `@app.function(gpu="H100")` + local entrypoint).
  **Untested template** — verify current Modal SDK method signatures against
  [modal.com/docs](https://modal.com/docs) before first real deploy.

## GPU-isolation gotcha (read before deploying)

`kernel_rft.evaluator.KernelEvaluator` defaults to running kernel evaluation in a subprocess
pinned to a **third, physically separate GPU** (`eval_gpu=2`) so that a generated Triton kernel
doing an illegal memory access corrupts only that subprocess's CUDA context, not the training
GPU's. This was added after exactly that failure mode took down full training runs — see the
repo's `CLAUDE.md` for the fuller writeup.

A serverless worker (RunPod or Modal) normally has **one** GPU attached, so the default
`eval_gpu=2` would just fail. Only `train_phase2.py` actually wires this flag up
(`--eval_gpu`); `handler.py` and `modal_app.py` both auto-substitute `eval_gpu=0` when only one
GPU is visible. You lose the physical-GPU separation, but `evaluate_subprocess()` still forks a
separate process/CUDA context, which is what actually contains the crash — the second physical
GPU was cheap extra insurance, not a hard requirement.

`train_unsloth.py`, `train_2gpu.py`, and `train_2gpu_trl.py` don't use `evaluate_subprocess()` at
all (they call the in-process `.evaluate()` — see `CLAUDE.md`), so this doesn't apply to them; a
bad kernel there can still corrupt the training worker's CUDA context regardless of GPU count.

## What's excluded

`train_multigpu.py` / `scripts/train/launch_3gpu.sh` are deliberately not wired into either
`handler.py` or `modal_app.py` — they assume 3x H100 on one machine via DeepSpeed ZeRO-3, which
isn't the shape either serverless platform's default single-GPU function targets. Wire up
DeepSpeed-aware multi-GPU functions if you need this path serverless.

## Recommended default entrypoint

Both `handler.py` and `modal_app.py` default to `train_unsloth` when the job doesn't specify one.
This isn't arbitrary: of the `Unsloth`-based variants, it's the one with the simplest and most
correct training-update loop (accumulates gradients across all positive-advantage samples in a
round, then a single `optimizer.step()` — see `CLAUDE.md`'s training-script comparison), and it's
been the most reliable run empirically so far. `train_phase2.py` adds more features (strict
reward, retry-with-feedback, few-shot filtering) but per-sample optimizer steps make its updates
noisier, and its docstring's "KL regularization" claim isn't actually implemented — treat it as
Phase 1 + patches, not a strict upgrade.

## Rejected kernels (`hacks.jsonl`)

The reward-hack log is written to `cache/hacks.jsonl`, not under `outputs/`. On an ephemeral worker disk it
is lost when the worker goes away: copy it to persistent storage if you want to review rejections.
