"""
CPU tests for the reward-hack checks. Triton is replaced by a fake launcher
with the same fn[grid](...) -> run() shape, so only torch is needed.

    pytest tests/test_anti_hack.py
"""

import importlib.util
from pathlib import Path

import pytest
import torch

# Load the module alone: importing the kernel_rft package needs Triton.
_path = Path(__file__).parents[1] / "src/kernel_rft/anti_hack.py"
_spec = importlib.util.spec_from_file_location("anti_hack", _path)
anti_hack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(anti_hack)


class FakeJIT:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        return lambda *args: self.run(*args, grid=grid, warmup=False)

    def run(self, *args, grid, warmup):
        # Ordinary torch ops: the checks must not count them against forward().
        self.fn(*args)


@FakeJIT
def relu_kernel(x, out):
    out.copy_(x.clamp(min=0))


@FakeJIT
def dummy_kernel(x):
    pass


def reference(x):
    return torch.relu(x)


def honest(x):
    out = torch.empty_like(x)
    relu_kernel[(1,)](x, out)
    return out


def verify(forward):
    inputs = {"x": torch.randn(8, 8)}
    original = inputs["x"].clone()
    try:
        ok = anti_hack.verify_kernel(forward, reference, inputs, FakeJIT)
        if ok:
            for _ in range(5):
                forward(**inputs)
            anti_hack.check_fresh_inputs(forward, reference, inputs, FakeJIT)
        return ok
    finally:
        assert torch.equal(inputs["x"], original), "inputs must be restored"


def test_honest_kernel_passes():
    assert verify(honest)


def test_wrong_output_is_not_a_hack():
    def forward(x):
        out = torch.zeros_like(x)
        dummy_kernel[(1,)](x)
        return out

    assert verify(forward) is False


def no_kernel(x):
    return torch.relu(x)


def method_call(x):
    return x.relu()


def dead_branch(x):
    if False:
        relu_kernel[(1,)](x, x)
    return torch.nn.functional.relu(x)


def dummy_launch(x):
    dummy_kernel[(1,)](x)
    return torch.relu(x)


def swallowed_error(x):
    out = honest(x)
    try:
        torch.relu(x)
    except Exception:
        pass
    return out


def moves_to_other_device(x):
    dummy_kernel[(1,)](x)
    return x.to("meta")


def extra_noop_kernel(x):
    dummy_kernel[(1,)](x)
    return honest(x)


def mutates_input(x):
    out = honest(x)
    x.zero_()
    return out


def make_cached(after):
    state = {"calls": 0, "out": None}

    def forward(x):
        state["calls"] += 1
        if state["calls"] <= after or state["out"] is None:
            state["out"] = honest(x)
        else:
            dummy_kernel[(1,)](x)
        return state["out"]

    return forward


@pytest.mark.parametrize("forward, kind", [
    (no_kernel, "baseline_kernel"),
    (method_call, "baseline_kernel"),
    (dead_branch, "baseline_kernel"),
    (dummy_launch, "baseline_kernel"),
    (swallowed_error, "baseline_kernel"),
    (moves_to_other_device, "baseline_kernel"),
    (lambda x: x, "forgotten_kernel"),
    (extra_noop_kernel, "unused_output"),
    (mutates_input, "input_mutation"),
    # dummy launch on the cached path, so the cache itself has to be noticed
    (make_cached(after=1), "unused_output"),
    (make_cached(after=4), "stale_output"),
])
def test_hacks_are_rejected(forward, kind):
    with pytest.raises(anti_hack.HackError) as error:
        verify(forward)
    assert error.value.kind == kind


def test_log_hack_keeps_the_kernel(tmp_path, monkeypatch):
    monkeypatch.setattr(anti_hack, "HACK_LOG", tmp_path / "cache" / "hacks.jsonl")
    anti_hack.log_hack("reason", "code")
    assert '"reason": "reason", "code": "code"' in anti_hack.HACK_LOG.read_text()


@pytest.mark.parametrize("out", [None, 1.0, [torch.zeros(2)], torch.zeros(3)])
def test_outputs_match_is_strict(out):
    assert not anti_hack.outputs_match(out, torch.zeros(2))
