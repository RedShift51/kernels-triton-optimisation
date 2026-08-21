"""Modal deployment for kernel-rft training jobs.

The Modal analogue of serverless/deploy_runpod.py + serverless/handler.py combined: Modal
collapses "define function -> build image -> deploy -> invoke" into one decorated Python function
you call with `.remote()`, instead of RunPod's separate build/deploy/invoke steps.

Like serverless/handler.py, this shells out to scripts/train/<entrypoint>.py rather than importing
a training loop as a library — those scripts are independent, self-contained entry points (see
CLAUDE.md), not a unified importable API.

Untested template — verify current Modal SDK method names/signatures (Image.*, App.function
kwargs) against https://modal.com/docs before first real deploy; this was written from the
existing serverless/deploy_runpod.py pattern, not run against a live Modal account.

Usage:
    modal run serverless/modal_app.py --entrypoint train_unsloth --num-problems 20 --num-rounds 2 --debug
    modal deploy serverless/modal_app.py   # persistent deployment; invoke via train.remote(...)
"""

import subprocess

import modal

app = modal.App("kernel-rft")

# Same version targets as serverless/Dockerfile (torch 2.9.1, CUDA 12.8, Python 3.11 per README.md)
image = (
    modal.Image.from_registry("nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git")
    .pip_install("torch==2.9.1", "torchvision==0.24.1", "torchaudio==2.9.1",
                 index_url="https://download.pytorch.org/whl/cu128")
    .pip_install_from_requirements("requirements.txt")
    .add_local_dir(".", remote_path="/root/kernel-rft", copy=True)
    .pip_install("-e", "/root/kernel-rft")
)

REPO_ROOT = "/root/kernel-rft"

# train_multigpu.py / launch_3gpu.sh excluded: they assume 3x H100 on one machine (DeepSpeed
# ZeRO-3), which needs Modal's multi-GPU function config, not this single-GPU pattern.
ALLOWED_ENTRYPOINTS = {"main", "train_unsloth", "train_2gpu", "train_2gpu_trl", "train_phase2"}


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


@app.function(image=image, gpu="H100", timeout=8 * 3600)
def train(entrypoint: str = "train_unsloth", args: dict = None) -> dict:
    args = dict(args or {})
    if entrypoint not in ALLOWED_ENTRYPOINTS:
        raise ValueError(f"Unknown/unsupported entrypoint {entrypoint!r}; expected one of {ALLOWED_ENTRYPOINTS}")

    # See serverless/handler.py's docstring: KernelEvaluator's default eval_gpu=2 assumes a 3rd,
    # physically separate GPU that a single-GPU Modal function doesn't have. Only train_phase2.py
    # wires this up; substitute GPU 0 when the caller didn't specify one — subprocess isolation
    # still contains a crashed kernel's CUDA context even on one physical GPU.
    if entrypoint == "train_phase2" and "eval_gpu" not in args:
        args["eval_gpu"] = 0

    cmd = ["python", f"scripts/train/{entrypoint}.py"] + _args_to_flags(args)
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    return {
        "status": "completed" if proc.returncode == 0 else "failed",
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-8000:],
        "stderr_tail": proc.stderr[-4000:],
    }


@app.local_entrypoint()
def main(
    entrypoint: str = "train_unsloth",
    num_problems: int = 5,
    num_rounds: int = 2,
    debug: bool = True,
):
    result = train.remote(
        entrypoint=entrypoint,
        args={"num_problems": num_problems, "num_rounds": num_rounds, "debug": debug},
    )
    print(result)
