# RunPod Serverless worker image for kernel-rft.
#
# Adapted from the pattern used in ~/code/gnnfin's fraud-diffusion project. Unlike that repo,
# this image DOES bake the application code in directly (COPY . .) instead of git-pulling at
# container start — kernel-rft training jobs run for hours, so a few extra minutes per image
# rebuild is a rounding error, and there's no fast-iteration hyperparameter-sweep workflow here
# that would benefit from skipping rebuilds.
#
# Base tag below targets the versions this repo documents (torch 2.9.1, CUDA 12.8, Python 3.11)
# per README.md — verify the tag still exists on Docker Hub before first build; RunPod's
# published pytorch image tags change over time.
FROM --platform=linux/amd64 runpod/pytorch:2.9.1-py3.11-cuda12.8.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

WORKDIR /root/kernel-rft

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .

COPY . .

CMD ["python", "-u", "serverless/handler.py"]
