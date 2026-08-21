"""RunPod Serverless worker entrypoint for kernel-rft training jobs.

Structural pattern adapted from ~/code/gnnfin's fraud-diffusion/serverless/handler.py: this file
runs *inside* the container on every job; serverless/deploy_runpod.py builds/pushes the image and
creates/invokes the endpoint from your machine.

Unlike that repo, this handler does NOT import the training loop as a library function. The
train_*.py scripts under scripts/train/ are independent, self-contained entry points (see
CLAUDE.md's "Training script variants" section) rather than a shared importable API, so the
handler shells out to whichever one the job asks for, translating job_input["args"] into CLI
flags. That also gets us process-level crash isolation for free: if a generated kernel corrupts
the training subprocess's CUDA context, only that subprocess dies — the long-lived worker process
handling future jobs is unaffected. (No os._exit(1)-on-OOM trick needed here, unlike a handler
that trains in-process.)

Job input shape:
    {
        "entrypoint": "train_unsloth",   # which scripts/train/<entrypoint>.py to run.
                                          # Defaults to train_unsloth — empirically the most
                                          # stable/successful run in this repo so far (simple
                                          # accumulate-then-step GRPO update, no half-implemented
                                          # KL, no per-sample-noisy optimizer stepping — see
                                          # CLAUDE.md's training-script comparison).
        "args": {                        # forwarded as --key value CLI flags to that script
            "num_problems": 20,
            "num_rounds": 2,
            "rollouts": 4,
            "min_difficulty": 2,
            "max_difficulty": 4
        },
        "timeout_sec": 21600              # optional, default 6h
    }

IMPORTANT — GPU isolation gotcha:
kernel_rft.evaluator.KernelEvaluator defaults to isolating kernel evaluation on a THIRD, physically
separate GPU (eval_gpu=2) so a generated kernel that does an illegal memory access corrupts only
that subprocess's CUDA context, not the training GPU's — see CLAUDE.md. A serverless worker
normally has exactly ONE GPU attached, so the default eval_gpu=2 would fail outright. Only
train_phase2.py actually wires this up (--eval_gpu). On a single-GPU worker, run it with
--eval_gpu 0: you lose the *physical* GPU separation, but evaluate_subprocess() still forks a
separate process/CUDA context, which is what actually contains the crash — a second physical GPU
was never strictly required for that, just cheap insurance when you have one. This handler does
that substitution automatically below when only one GPU is visible and the caller didn't set it.
"""

import glob
import logging
import os
import subprocess
import time

import runpod
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = os.environ.get("KERNEL_RFT_REPO_ROOT", "/root/kernel-rft")

# train_multigpu.py / launch_3gpu.sh deliberately excluded: they assume >1 physical GPU on one
# machine (DeepSpeed ZeRO-3 across 3x H100), which is not the shape of a RunPod serverless worker.
ALLOWED_ENTRYPOINTS = {
    "main", "train_unsloth", "train_2gpu", "train_2gpu_trl", "train_phase2",
}


def _args_to_flags(args: dict) -> list:
    flags = []
    for key, value in args.items():
        flag = f"--{key}"
        if isinstance(value, bool):
            if value:
                flags.append(flag)
        else:
            flags += [flag, str(value)]
    return flags


def _latest_output_dir() -> str:
    """Best-effort: report which outputs/run_* (or */final) dir this job produced, for whoever
    reads the job result to know where to fetch kernel_bank.json / metrics.json from — assumes
    the container's outputs/ dir is on a mounted network volume; a purely ephemeral worker disk
    loses this on job completion."""
    candidates = sorted(
        glob.glob(os.path.join(REPO_ROOT, "outputs", "*")),
        key=os.path.getmtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def handler(job):
    job_input = job.get("input", {})
    logger.info(f"Received job_input: {job_input}")

    entrypoint = job_input.get("entrypoint", "train_unsloth")
    if entrypoint not in ALLOWED_ENTRYPOINTS:
        raise ValueError(f"Unknown/unsupported entrypoint {entrypoint!r}; expected one of {ALLOWED_ENTRYPOINTS}")

    args = dict(job_input.get("args", {}))

    if entrypoint == "train_phase2" and "eval_gpu" not in args:
        n_gpus = torch.cuda.device_count()
        args["eval_gpu"] = 2 if n_gpus > 2 else 0
        logger.info(f"No eval_gpu given; defaulting to {args['eval_gpu']} ({n_gpus} GPU(s) visible on this worker)")

    cmd = ["python", f"scripts/train/{entrypoint}.py"] + _args_to_flags(args)
    logger.info(f"Running: {' '.join(cmd)}")

    timeout_sec = job_input.get("timeout_sec", 6 * 3600)
    start = time.time()
    try:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired as e:
        logger.error(f"Job exceeded timeout_sec={timeout_sec}")
        return {
            "status": "timeout",
            "duration_sec": time.time() - start,
            "stdout_tail": (e.stdout or "")[-8000:],
            "stderr_tail": (e.stderr or "")[-4000:],
        }

    return {
        "status": "completed" if proc.returncode == 0 else "failed",
        "returncode": proc.returncode,
        "duration_sec": time.time() - start,
        "stdout_tail": proc.stdout[-8000:],
        "stderr_tail": proc.stderr[-4000:],
        "output_dir": _latest_output_dir(),
    }


runpod.serverless.start({"handler": handler})
