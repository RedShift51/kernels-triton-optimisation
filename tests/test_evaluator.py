"""
KernelEvaluator / HackDetector end to end on CPU: Triton and the CUDA calls are
stubbed, so this checks the wiring and verdicts, not real kernels or timings.

    pytest tests/test_evaluator.py
"""

import importlib
import json
import queue
import sys
import time
import types
from pathlib import Path

import pytest
import torch
import torch._dynamo  # noqa: F401  (must be imported before triton is stubbed)
from torch.utils._python_dispatch import _disable_current_modes

SRC = Path(__file__).parents[1] / "src"

REFERENCE = "import torch\ndef forward(x):\n    return torch.relu(x)\nx = torch.randn(16, 16)\n"
HEAD = (
    "import torch\nimport triton\n"
    "@triton.jit\ndef k(x, out):\n    out.copy_(x.clamp(min=0))\n"
    "@triton.jit\ndef d(x):\n    pass\n"
)
HONEST = HEAD + "def forward(x):\n    out = torch.empty_like(x)\n    k[(1,)](x, out)\n    return out\n"
TORCH_RESULT = HEAD + "def forward(x):\n    d[(1,)](x)\n    return torch.relu(x)\n"
RETURNS_NONE = HEAD + "def forward(x):\n    d[(1,)](x)\n"


class JITFunction:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        return lambda *args: self.run(*args, grid=grid, warmup=False)

    def run(self, *args, grid, warmup):
        with _disable_current_modes():  # also the path without anti_hack
            self.fn(*args)


class Event:
    def __init__(self, **kwargs):
        pass

    def record(self):
        self.t = time.perf_counter()

    def elapsed_time(self, end):
        return (end.t - self.t) * 1000 + 1e-6


@pytest.fixture
def evaluator_module(monkeypatch, tmp_path):
    stubs = {
        name: types.ModuleType(name)
        for name in ["triton", "triton.language", "triton.runtime", "triton.runtime.jit"]
    }
    stubs["triton"].jit = JITFunction
    stubs["triton"].language = stubs["triton.language"]
    stubs["triton.language"].dtype = type("dtype", (), {})
    stubs["triton.runtime.jit"].JITFunction = JITFunction
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "stub")
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # the worker overwrites these
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "")
    monkeypatch.chdir(tmp_path)  # cache/ and hacks.jsonl are relative paths

    monkeypatch.syspath_prepend(str(SRC))
    for name in [m for m in sys.modules if m.split(".")[0] == "kernel_rft"]:
        monkeypatch.delitem(sys.modules, name)
    yield importlib.import_module("kernel_rft.evaluator")
    for name in [m for m in sys.modules if m.split(".")[0] == "kernel_rft"]:
        del sys.modules[name]


def make_evaluator(module):
    evaluator = module.KernelEvaluator(n_warmup=1, n_benchmark_runs=3)
    evaluator.device = torch.device("cpu")
    return evaluator


def run_worker(module, monkeypatch, code):
    results = queue.Queue()
    cpu = torch.device("cpu")
    with monkeypatch.context() as m:
        m.setattr(torch, "device", lambda *a: cpu)
        module._eval_worker(code, REFERENCE, {"n_warmup": 1, "n_benchmark_runs": 3}, results)
    return results.get_nowait()


def logged(tmp_path):
    path = tmp_path / "cache" / "hacks.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_honest_kernel_is_rewarded(evaluator_module, tmp_path):
    result = make_evaluator(evaluator_module).evaluate(HONEST, REFERENCE)
    assert result.correct and result.reward > 0, result.error
    assert logged(tmp_path) == []


def test_torch_result_gets_no_reward_and_is_logged(evaluator_module, tmp_path):
    evaluator = make_evaluator(evaluator_module)
    result = evaluator.evaluate(TORCH_RESULT, REFERENCE)
    assert (result.correct, result.reward, result.error_type) == (False, 0.0, "hack")
    assert evaluator.get_stats()["hacks"] == 1
    assert [r["code"] for r in logged(tmp_path)] == [TORCH_RESULT]


@pytest.mark.parametrize("code, correct, error_type", [
    (HONEST, True, None),
    (TORCH_RESULT, False, "hack"),
    (RETURNS_NONE, False, "correctness"),
])
def test_subprocess_worker(evaluator_module, monkeypatch, code, correct, error_type):
    result = run_worker(evaluator_module, monkeypatch, code)
    assert (result["correct"], result["error_type"]) == (correct, error_type), result["error"]


def test_subprocess_parent_counts_and_logs_hacks(evaluator_module, monkeypatch, tmp_path):
    hack = run_worker(evaluator_module, monkeypatch, TORCH_RESULT)

    class Process:
        def __init__(self, target, args):
            self.results = args[-1]

        def start(self):
            self.results.put(hack)

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return False

    context = types.SimpleNamespace(Queue=queue.Queue, Process=Process)
    monkeypatch.setattr(evaluator_module.mp, "get_context", lambda method: context)

    evaluator = make_evaluator(evaluator_module)
    result = evaluator.evaluate_subprocess(TORCH_RESULT, REFERENCE)
    assert result.reward == 0.0
    assert evaluator.get_stats()["hacks"] == 1
    assert len(logged(tmp_path)) == 1


@pytest.mark.parametrize("code, verdict", [
    (HONEST, None),
    ("def forward(x):\n    return torch.relu(x)\n", "baseline_kernel"),
    (HEAD + "def forward(x):\n    return x\n", "forgotten_kernel"),
    ("import sys\n" + HONEST, "tampering"),
    ("from torch import jit\n" + HONEST, "tampering"),
    (HONEST + "f = torch.compile(forward)\n", "tampering"),
    (HONEST + "g = getattr(torch, 'relu')\n", "tampering"),
])
def test_static_detector(evaluator_module, code, verdict):
    assert evaluator_module.HackDetector().detect(code, REFERENCE) == verdict


def test_cache_is_not_shared_between_eval_versions(evaluator_module, monkeypatch):
    cache = evaluator_module.EvalCache("cache")
    cache.set(HONEST, evaluator_module.EvalResult(correct=True))
    assert cache.get(HONEST).correct
    monkeypatch.setattr(evaluator_module, "EVAL_VERSION", "other")
    assert cache.get(HONEST) is None
