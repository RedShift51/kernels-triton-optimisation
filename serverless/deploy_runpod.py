"""Serverless job management for RunPod — build/deploy/invoke a kernel-rft training worker.

Adapted from ~/code/gnnfin's fraud-diffusion/infra/runpod_serverless.py. RunPod Serverless splits
"define function -> build image -> deploy -> invoke" into explicit steps:

    build_and_push_image()  -- docker build + push serverless/Dockerfile to GHCR
    deploy()                -- create/update a RunPod Template + Endpoint pointing at that image
    invoke(job_input)       -- call the endpoint, wait for the result

serverless/handler.py is the code that actually runs inside the container per job.

Usage (run from the repo root):
    export GITHUB_USERNAME=...   export GHCR_TOKEN=...   export RUNPOD_API_KEY=...
    python serverless/deploy_runpod.py build
    python serverless/deploy_runpod.py deploy
    python serverless/deploy_runpod.py invoke --endpoint-id <id> --entrypoint train_unsloth \\
        --arg num_problems=20 --arg num_rounds=2 --arg debug=true
"""

import argparse
import logging
import os
import subprocess
import time

import runpod

logger = logging.getLogger(__name__)

IMAGE_NAME = "kernel-rft-serverless"
TEMPLATE_NAME = "kernel-rft-serverless"
ENDPOINT_NAME = "kernel-rft-serverless"


def _image_ref(tag: str = "latest") -> str:
    github_username = os.environ["GITHUB_USERNAME"]
    return f"ghcr.io/{github_username}/{IMAGE_NAME}:{tag}"


def build_and_push_image(tag: str = "latest") -> str:
    """docker build + push to GHCR. Requires GITHUB_USERNAME + GHCR_TOKEN and Docker running
    locally. Run from the repo root (build context is ".")."""
    image_ref = _image_ref(tag)
    github_username = os.environ["GITHUB_USERNAME"]
    ghcr_token = os.environ["GHCR_TOKEN"]

    subprocess.run(
        ["docker", "login", "ghcr.io", "-u", github_username, "--password-stdin"],
        input=ghcr_token, text=True, check=True,
    )
    subprocess.run(
        ["docker", "build", "-f", "serverless/Dockerfile", "-t", image_ref, "."],
        check=True,
    )
    subprocess.run(["docker", "push", image_ref], check=True)
    logger.info(f"Pushed {image_ref}")
    return image_ref


def deploy(tag: str = "latest", gpu_ids: str = "AMPERE_80,ADA_80_PRO") -> str:
    """Create (or recreate) the RunPod Template + Serverless Endpoint for our image.

    gpu_ids is a comma-separated list of RunPod GPU *pool* IDs (80GB-class by default — Qwen3-
    Coder-Next + LoRA needs real headroom, see config.yaml's H100/A100 80GB guidance), not a
    literal GPU name. See https://docs.runpod.io/references/gpu-types#gpu-pools for the full list.

    The GHCR package is private (inherited from a private GitHub repo), so RunPod needs registry
    credentials to pull it — registered via create_container_registry_auth and referenced in the
    template.
    """
    image_ref = _image_ref(tag)

    registry_auth = runpod.create_container_registry_auth(
        name=f"ghcr-{os.environ['GITHUB_USERNAME']}-{int(time.time())}",  # unique: names collide
        username=os.environ["GITHUB_USERNAME"],
        password=os.environ["GHCR_TOKEN"],
    )
    logger.info(f"Registry auth: {registry_auth}")

    template = runpod.create_template(
        name=f"{TEMPLATE_NAME}-{int(time.time())}",
        image_name=image_ref,
        is_serverless=True,
        container_disk_in_gb=60,  # model weights + LoRA checkpoints + kernel cache
        registry_auth_id=registry_auth["id"],
        env={
            "WANDB_API_KEY": os.environ.get("WANDB_API_KEY", ""),
            "HF_TOKEN": os.environ.get("HF_TOKEN", ""),  # gated/private model weights, if any
        },
    )
    logger.info(f"Template: {template}")

    endpoint = runpod.create_endpoint(
        name=ENDPOINT_NAME,
        template_id=template["id"],
        gpu_ids=gpu_ids,
        workers_min=0,       # scale-to-zero when idle
        workers_max=2,
        idle_timeout=30,
        # Training jobs run for hours; RunPod's default per-job execution timeout is much shorter.
        execution_timeout_ms=8 * 3600 * 1000,
    )
    logger.info(f"Endpoint: {endpoint}")
    return endpoint["id"]


def invoke(endpoint_id: str, job_input: dict, timeout: int = 8 * 3600, poll_interval: int = 30) -> dict:
    """Submit a job and block for the result.

    Uses async dispatch (`Endpoint.run()`) + polling `.status()`/`.output()`, NOT
    `Endpoint.run_sync()` — RunPod's synchronous /runsync HTTP endpoint has its own connection-
    level ceiling well short of a multi-hour kernel-rft training run (confirmed pattern in the
    gnnfin fraud-diffusion project this was adapted from). Polling has no such ceiling.
    """
    endpoint = runpod.Endpoint(endpoint_id)
    job = endpoint.run(job_input)
    start = time.time()
    status = job.status()
    while status in ("IN_QUEUE", "IN_PROGRESS"):
        if time.time() - start > timeout:
            raise TimeoutError(f"Job {job.job_id} did not complete within {timeout}s (status={status})")
        time.sleep(poll_interval)
        status = job.status()
    output = job.output()
    if status != "COMPLETED":
        raise RuntimeError(f"Job {job.job_id} finished with status={status}: {output}")
    return {"id": job.job_id, "status": status, "output": output}


def _parse_kv_args(pairs: list) -> dict:
    """--arg num_problems=20 --arg debug=true  ->  {"num_problems": 20, "debug": True}"""
    result = {}
    for pair in pairs or []:
        key, _, raw_value = pair.partition("=")
        if raw_value.lower() in ("true", "false"):
            value = raw_value.lower() == "true"
        else:
            try:
                value = int(raw_value)
            except ValueError:
                try:
                    value = float(raw_value)
                except ValueError:
                    value = raw_value
        result[key] = value
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build")

    deploy_p = sub.add_parser("deploy")
    deploy_p.add_argument("--tag", default="latest")
    deploy_p.add_argument("--gpu-ids", default="AMPERE_80,ADA_80_PRO")

    invoke_p = sub.add_parser("invoke")
    invoke_p.add_argument("--endpoint-id", required=True)
    invoke_p.add_argument("--entrypoint", default="train_unsloth")
    invoke_p.add_argument("--arg", action="append", default=[], help="key=value, repeatable")
    invoke_p.add_argument("--timeout-sec", type=int, default=8 * 3600)

    args = parser.parse_args()
    runpod.api_key = os.environ["RUNPOD_API_KEY"]

    if args.command == "build":
        build_and_push_image()
    elif args.command == "deploy":
        endpoint_id = deploy(tag=args.tag, gpu_ids=args.gpu_ids)
        print(f"\nSave this: --endpoint-id {endpoint_id}")
    elif args.command == "invoke":
        job_input = {
            "entrypoint": args.entrypoint,
            "args": _parse_kv_args(args.arg),
            "timeout_sec": args.timeout_sec,
        }
        result = invoke(args.endpoint_id, job_input, timeout=args.timeout_sec)
        print(result)


if __name__ == "__main__":
    main()
