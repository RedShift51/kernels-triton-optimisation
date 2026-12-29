# Changelog

## 2026-12-29 — reward-hack checks

Not yet run on a GPU: tested on CPU with a fake Triton launcher.

### Added
- Runtime checks in `src/kernel_rft/anti_hack.py`, used by both `evaluate()` and `evaluate_subprocess()`:
  only allocation/view/copy torch ops inside `forward()`, at least one Triton launch, every launched kernel
  must affect the output, inputs stay unmodified, results must follow changed input values.
- Static `tampering` verdict in `HackDetector` (`sys`, `eval`, `torch.compile`, ...).
- Rejections are logged and appended with the kernel source to `cache/hacks.jsonl`;
  `get_stats()` reports a `hacks` count.
- `tests/test_anti_hack.py` and `tests/test_evaluator.py` (CPU, Triton and CUDA stubbed).

### Fixed
- Subprocess evaluation accepted a `forward()` returning `None` (or any non-tensor) as correct.
- A kernel could call a dummy Triton kernel, compute the result in PyTorch and collect the reward.

### Changed
- The eval cache key includes `EVAL_VERSION`, so earlier cached verdicts are not reused.

### Known limitations
- An honest kernel that computes something in torch outside the kernel (e.g. `cos`/`sin` tables, `cumsum`)
  is now rejected; see `ALLOWED_OPS`.
- `kernel_bank.json` files from earlier runs are not re-verified.
- The checks run in the kernel's own process and are not a sandbox.
