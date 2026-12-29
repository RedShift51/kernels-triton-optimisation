"""
Runtime reward-hack checks: verify what a kernel's forward() actually does.

The static HackDetector only sees source text. These checks run forward() and:
  - allow only allocation / view / copy torch ops (no computing in PyTorch);
  - require at least one Triton kernel launch;
  - suppress each launched kernel and require the output to break without it;
  - require inputs to stay unmodified;
  - re-check on changed input values (cached or hardcoded results).

This runs in the same Python process as the kernel, so it stops reward hacking
by a code generator, not deliberately hostile code: it is not a sandbox.

`jit_cls` is triton.runtime.jit.JITFunction; it is a parameter so that this
module can be tested without Triton or a GPU.
"""

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch._dynamo  # noqa: F401  (else imported lazily, under the guard)
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from torch.utils._pytree import tree_leaves


logger = logging.getLogger(__name__)

HACK_LOG = Path("./cache/hacks.jsonl")


def log_hack(reason: str, kernel_code: str):
    """Warn and keep the rejected kernel, so false positives can be reviewed."""
    logger.warning("Hack detected: %s", reason)
    try:
        HACK_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(HACK_LOG, "a") as f:
            record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                      "reason": reason, "code": kernel_code}
            f.write(json.dumps(record) + "\n")
    except OSError as e:
        logger.warning("Could not write %s: %s", HACK_LOG, e)


# torch ops a forward() may use around its kernels: nothing here does math.
ALLOWED_OPS = frozenset({
    # allocation
    "empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided",
    "zeros", "zeros_like", "new_zeros", "ones", "ones_like", "new_ones",
    "full", "full_like", "new_full", "arange",
    # views
    "view", "_unsafe_view", "reshape", "_reshape_alias", "transpose", "permute",
    "t", "unsqueeze", "squeeze", "expand", "as_strided", "slice", "select",
    "split", "split_with_sizes", "unbind", "unflatten", "movedim", "diagonal",
    "detach", "alias",
    # data movement
    "contiguous", "clone", "_to_copy", "copy_", "cat", "stack", "fill_", "zero_",
    # reading metadata / scalars
    "is_contiguous", "is_non_overlapping_and_dense", "_local_scalar_dense",
    "resize_",
})


class HackError(Exception):
    def __init__(self, kind: str, detail: str):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind


def _poison(t: torch.Tensor):
    """Overwrite uninitialized memory so a stale correct result can't survive in it."""
    if t.is_floating_point() or t.is_complex():
        t.fill_(float("nan"))
    elif t.dtype == torch.bool:
        t.fill_(True)
    else:
        t.fill_(torch.iinfo(t.dtype).max)


class _OpGuard(TorchDispatchMode):
    def __init__(self, device_types):
        super().__init__()
        self.device_types = device_types
        # Recorded as well as raised: kernel code may swallow the exception.
        self.violation = None

    def _fail(self, detail: str):
        self.violation = self.violation or HackError("baseline_kernel", detail)
        raise self.violation

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.overloadpacket.__name__
        if name not in ALLOWED_OPS:
            self._fail(f"forward() computes with torch ({name})")
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor):
                if self.device_types and t.device.type not in self.device_types:
                    self._fail(f"forward() moves data to {t.device.type}")
                if "empty" in name:
                    _poison(t)
        return out


@contextmanager
def _watch_launches(jit_cls, launched: list, suppress):
    original = jit_cls.run

    def run(kernel, *args, **kwargs):
        if not kwargs.get("warmup", False):
            name = kernel.fn.__name__
            launched.append(name)
            if name in suppress:
                return None
        # Triton's own launch code may call torch; it must not trip the guard.
        with _disable_current_modes():
            return original(kernel, *args, **kwargs)

    jit_cls.run = run
    try:
        yield
    finally:
        jit_cls.run = original


def outputs_match(out, ref, rtol: float = 1e-3, atol: float = 1e-3) -> bool:
    """Strict comparison: anything that is not a matching structure is wrong."""
    if isinstance(ref, torch.Tensor):
        return (
            isinstance(out, torch.Tensor)
            and out.shape == ref.shape
            and torch.allclose(out.float(), ref.float(), rtol=rtol, atol=atol)
        )
    if isinstance(ref, (tuple, list)):
        return (
            isinstance(out, (tuple, list))
            and len(out) == len(ref)
            and all(outputs_match(a, b, rtol, atol) for a, b in zip(out, ref))
        )
    return type(out) is type(ref) and out == ref


def _clone(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, (tuple, list)):
        return type(value)(_clone(v) for v in value)
    return value


def _reference(ref_fn, inputs):
    with torch.no_grad():
        return _clone(ref_fn(**{k: _clone(v) for k, v in inputs.items()}))


def _run_guarded(kernel_fn, inputs, jit_cls, suppress=()):
    """Run forward() under the guard. Returns (output, launched kernel names)."""
    before = {k: _clone(v) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    device_types = {v.device.type for v in before.values()}
    guard = _OpGuard(device_types)
    launched = []
    try:
        with torch.no_grad(), _watch_launches(jit_cls, launched, suppress), guard:
            out = kernel_fn(**inputs)
    finally:
        mutated = [
            k for k, v in before.items()
            if inputs[k].shape != v.shape
            or not torch.equal(inputs[k].nan_to_num(), v.nan_to_num())
        ]
        for k in mutated:  # restore, the same tensors are used for benchmarking
            inputs[k].data = before[k]
        if guard.violation:
            raise guard.violation
        if mutated:
            raise HackError("input_mutation", f"forward() modifies {', '.join(mutated)}")
    return out, launched


def check_fresh_inputs(kernel_fn, ref_fn, inputs, jit_cls, rtol=1e-3, atol=1e-3):
    """
    Change float input values in place (same tensors, so caching by identity
    does not help) and require forward() to follow the reference. Raises HackError.
    """
    floats = [v for v in inputs.values()
              if isinstance(v, torch.Tensor) and v.is_floating_point()]
    if not floats:
        return
    originals = [v.detach().clone() for v in floats]
    try:
        with torch.no_grad():
            for t in floats:
                # Positive scaling keeps signs, so domain constraints still hold.
                t.mul_(torch.rand_like(t) * 0.5 + 0.5)
        expected = _reference(ref_fn, inputs)
        out, _ = _run_guarded(kernel_fn, inputs, jit_cls)
        if not outputs_match(out, expected, rtol, atol):
            raise HackError("stale_output", "wrong result after the input values changed")
    finally:
        with torch.no_grad():
            for t, original in zip(floats, originals):
                t.copy_(original)


def verify_kernel(kernel_fn, ref_fn, inputs, jit_cls, rtol=1e-3, atol=1e-3) -> bool:
    """
    Returns True if the kernel is correct and honest, False if its output is
    simply wrong. Raises HackError on a detected hack. Errors from the kernel
    itself propagate.
    """
    expected = _reference(ref_fn, inputs)
    out, launched = _run_guarded(kernel_fn, inputs, jit_cls)
    if not launched:
        raise HackError("forgotten_kernel", "forward() launched no Triton kernel")
    if not outputs_match(out, expected, rtol, atol):
        return False

    for name in sorted(set(launched)):
        try:
            ablated, _ = _run_guarded(kernel_fn, inputs, jit_cls, suppress={name})
        except HackError:
            raise
        except Exception:
            continue  # cannot even run without the kernel, so it is used
        if outputs_match(ablated, expected, rtol, atol):
            raise HackError("unused_output", f"result does not depend on kernel {name}")

    check_fresh_inputs(kernel_fn, ref_fn, inputs, jit_cls, rtol, atol)
    return True
