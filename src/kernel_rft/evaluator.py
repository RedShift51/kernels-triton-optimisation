"""
Automatic Kernel Evaluator for RFT.
Compiles, verifies correctness, and benchmarks Triton kernels.

Features:
- Subprocess isolation to protect from CUDA crashes
- AST-normalized caching
- Hack detection
"""

import torch
import triton
import triton.language as tl
import numpy as np
import ast
import hashlib
import time
import traceback
import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Callable
from pathlib import Path
import json
import sqlite3

from .anti_hack import HackError, check_fresh_inputs, log_hack, outputs_match, verify_kernel

# Bump when verification changes, so results from weaker checks are not reused.
EVAL_VERSION = "2-anti-hack"
from contextlib import contextmanager


# ============ Subprocess Worker ============

def _eval_worker(kernel_code: str, reference_code: str, config: dict, result_queue: mp.Queue):
    """
    Worker function that runs in subprocess.
    Isolates CUDA errors from main process by using separate GPU.
    """
    import os
    import sys
    import hashlib
    import importlib.util
    from pathlib import Path
    
    # CRITICAL: Isolate to eval GPU BEFORE importing torch
    # This creates separate CUDA context that won't affect main process
    eval_gpu = config.get('eval_gpu', 2)  # Default GPU 2 for isolation
    os.environ["CUDA_VISIBLE_DEVICES"] = str(eval_gpu)
    
    # Make CUDA errors synchronous
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    
    def exec_as_module(code: str, name_prefix: str):
        """Execute code by writing to temp file (required for Triton JIT)."""
        # Create cache dir
        cache_dir = Path("./cache/kernels")
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Use hash for filename
        code_hash = hashlib.sha256(code.encode()).hexdigest()[:16]
        temp_path = cache_dir / f"{name_prefix}_{code_hash}.py"
        
        # Write code to file
        with open(temp_path, 'w') as f:
            f.write(code)
        
        # Import as module
        module_name = f"{name_prefix}_{code_hash}"
        if module_name in sys.modules:
            del sys.modules[module_name]
        
        spec = importlib.util.spec_from_file_location(module_name, str(temp_path))
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        
        # Return namespace as dict
        namespace = {k: getattr(module, k) for k in dir(module) if not k.startswith('_')}
        return namespace
    
    try:
        import torch
        import triton
        import triton.language as tl
        import numpy as np
        
        device = torch.device("cuda:0")  # Always 0 because CUDA_VISIBLE_DEVICES isolates
        torch.cuda.set_device(device)
        
        result = {
            "compiles": False,
            "correct": False,
            "speedup": 0.0,
            "kernel_time_ms": 0.0,
            "baseline_time_ms": 0.0,
            "error": None,
            "error_type": None,
        }
        
        # 1. Compile kernel (via file for Triton JIT)
        try:
            kernel_namespace = exec_as_module(kernel_code, "kernel")
            kernel_namespace["torch"] = torch
            kernel_namespace["triton"] = triton
            kernel_namespace["tl"] = tl
            kernel_namespace["np"] = np
            kernel_namespace["F"] = torch.nn.functional
            result["compiles"] = True
        except Exception as e:
            result["error"] = f"Compile error: {str(e)[:200]}"
            result["error_type"] = "compile"
            result_queue.put(result)
            return
        
        # 2. Compile reference (via file)
        try:
            ref_namespace = exec_as_module(reference_code, "ref")
            ref_namespace["torch"] = torch
            ref_namespace["triton"] = triton
            ref_namespace["tl"] = tl
            ref_namespace["np"] = np
            ref_namespace["F"] = torch.nn.functional
        except Exception as e:
            result["error"] = f"Reference compile error: {str(e)[:200]}"
            result["error_type"] = "runtime"
            result_queue.put(result)
            return
        
        # 3. Extract inputs
        inputs = {}
        for name, value in ref_namespace.items():
            if isinstance(value, torch.Tensor):
                inputs[name] = value.to(device)
            elif isinstance(value, (int, float)):
                inputs[name] = value
        
        # 4. Find forward functions
        def find_forward(ns):
            for name in ["forward", "kernel", "fn", "main"]:
                if name in ns and callable(ns[name]):
                    return ns[name]
            for name, obj in ns.items():
                if callable(obj) and not name.startswith("_"):
                    if name not in {"torch", "triton", "tl", "np", "F"}:
                        return obj
            raise ValueError("No forward function")
        
        kernel_fn = find_forward(kernel_namespace)
        ref_fn = find_forward(ref_namespace)
        
        # 5. Filter inputs to match signatures
        import inspect
        def filter_inputs(fn, inputs):
            try:
                sig = inspect.signature(fn)
                param_names = set(sig.parameters.keys())
                return {k: v for k, v in inputs.items() if k in param_names}
            except:
                return inputs
        
        kernel_inputs = filter_inputs(kernel_fn, inputs)
        ref_inputs = filter_inputs(ref_fn, inputs)
        
        # 6. Run and verify correctness + runtime hack checks
        def reject(e):
            result.update(correct=False, speedup=0.0,
                          error=f"Hack detected: {e}", error_type="hack")
            result_queue.put(result)
        
        try:
            from triton.runtime.jit import JITFunction
            result["correct"] = verify_kernel(kernel_fn, ref_fn, kernel_inputs, JITFunction)
            torch.cuda.synchronize()
            if not result["correct"]:
                result["error"] = "Output mismatch"
                result["error_type"] = "correctness"
                result_queue.put(result)
                return
        except HackError as e:
            reject(e)
            return
        except Exception as e:
            result["error"] = f"Runtime error: {str(e)[:200]}"
            result["error_type"] = "runtime"
            result_queue.put(result)
            return
        
        # 7. Benchmark
        try:
            n_warmup = config.get("n_warmup", 5)
            n_runs = config.get("n_benchmark_runs", 50)
            
            # Warmup
            for _ in range(n_warmup):
                with torch.no_grad():
                    kernel_fn(**kernel_inputs)
                    ref_fn(**ref_inputs)
            torch.cuda.synchronize()
            
            # Time kernel
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            
            times_kernel = []
            for _ in range(n_runs):
                start.record()
                with torch.no_grad():
                    kernel_fn(**kernel_inputs)
                end.record()
                torch.cuda.synchronize()
                times_kernel.append(start.elapsed_time(end))
            
            # Time baseline (torch.compile for fair comparison)
            times_ref = []
            try:
                compiled_ref = torch.compile(ref_fn, mode="reduce-overhead")
                # Warmup compiled
                for _ in range(n_warmup):
                    with torch.no_grad():
                        compiled_ref(**ref_inputs)
                torch.cuda.synchronize()
                
                for _ in range(n_runs):
                    start.record()
                    with torch.no_grad():
                        compiled_ref(**ref_inputs)
                    end.record()
                    torch.cuda.synchronize()
                    times_ref.append(start.elapsed_time(end))
            except Exception:
                # Fallback to eager
                for _ in range(n_runs):
                    start.record()
                    with torch.no_grad():
                        ref_fn(**ref_inputs)
                    end.record()
                    torch.cuda.synchronize()
                    times_ref.append(start.elapsed_time(end))
            
            result["kernel_time_ms"] = float(np.median(times_kernel))
            result["baseline_time_ms"] = float(np.median(times_ref))
            
            if result["kernel_time_ms"] > 0:
                result["speedup"] = result["baseline_time_ms"] / result["kernel_time_ms"]
            
        except Exception as e:
            result["error"] = f"Benchmark error: {str(e)[:200]}"
            result["error_type"] = "benchmark"
            # Still correct, just no speedup
        
        # Catches results cached only after several calls
        try:
            check_fresh_inputs(kernel_fn, ref_fn, kernel_inputs, JITFunction)
        except HackError as e:
            reject(e)
            return
        
        # Final sync to ensure all CUDA errors are caught in this process
        try:
            torch.cuda.synchronize()
        except Exception as e:
            result["correct"] = False
            result["error"] = f"CUDA sync error: {str(e)[:200]}"
            result["error_type"] = "cuda"
        
        result_queue.put(result)
        
    except Exception as e:
        # Try to sync before returning error
        try:
            import torch
            torch.cuda.synchronize()
        except:
            pass
        result_queue.put({
            "compiles": False,
            "correct": False,
            "speedup": 0.0,
            "kernel_time_ms": 0.0,
            "baseline_time_ms": 0.0,
            "error": f"Worker error: {str(e)[:200]}",
            "error_type": "worker",
        })


@dataclass
class EvalResult:
    """Result of kernel evaluation."""
    compiles: bool = False
    correct: bool = False
    speedup: float = 0.0
    reward: float = 0.0
    kernel_time_ms: float = 0.0
    baseline_time_ms: float = 0.0
    error: Optional[str] = None
    error_type: Optional[str] = None  # "compile", "runtime", "correctness", "benchmark"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "compiles": self.compiles,
            "correct": self.correct,
            "speedup": self.speedup,
            "reward": self.reward,
            "kernel_time_ms": self.kernel_time_ms,
            "baseline_time_ms": self.baseline_time_ms,
            "error": self.error,
            "error_type": self.error_type,
        }
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EvalResult":
        return cls(**d)


class EvalCache:
    """
    SQLite-based cache for evaluation results.
    AST normalization ensures equivalent code hits same cache entry.
    """
    
    def __init__(self, cache_dir: str = "./cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "eval_cache.db"
        self._init_db()
        
        self.hits = 0
        self.misses = 0
    
    def _init_db(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cache (
                code_hash TEXT PRIMARY KEY,
                result_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        conn.close()
    
    def _hash_code(self, code: str) -> str:
        """AST-normalized hash for better cache hits."""
        try:
            tree = ast.parse(code)
            # Remove docstrings
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
                    if (node.body and isinstance(node.body[0], ast.Expr) and 
                        isinstance(node.body[0].value, ast.Constant) and 
                        isinstance(node.body[0].value.value, str)):
                        node.body = node.body[1:]
            normalized = ast.unparse(tree)
        except:
            normalized = code
        return hashlib.sha256(f"{EVAL_VERSION}\n{normalized}".encode()).hexdigest()
    
    def get(self, kernel_code: str) -> Optional[EvalResult]:
        """Get cached result if exists."""
        code_hash = self._hash_code(kernel_code)
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.execute(
            "SELECT result_json FROM cache WHERE code_hash = ?",
            (code_hash,)
        )
        row = cursor.fetchone()
        conn.close()
        
        if row:
            self.hits += 1
            return EvalResult.from_dict(json.loads(row[0]))
        
        self.misses += 1
        return None
    
    def set(self, kernel_code: str, result: EvalResult):
        """Cache evaluation result."""
        code_hash = self._hash_code(kernel_code)
        conn = sqlite3.connect(str(self.db_path))
        conn.execute(
            "INSERT OR REPLACE INTO cache (code_hash, result_json) VALUES (?, ?)",
            (code_hash, json.dumps(result.to_dict()))
        )
        conn.commit()
        conn.close()
    
    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


class KernelEvaluator:
    """
    Evaluates Triton kernels automatically.
    
    Pipeline:
    1. Compile - Check syntax and Triton JIT compilation
    2. Verify - Compare output to PyTorch reference
    3. Benchmark - Measure speedup vs torch.compile baseline
    4. Reward - Compute RLVR reward
    """
    
    def __init__(
        self,
        device_id: int = 0,
        eval_gpu: int = 2,  # Separate GPU for subprocess eval (3 GPU setup)
        timeout_sec: float = 30.0,
        n_warmup: int = 10,
        n_benchmark_runs: int = 100,
        rtol: float = 1e-3,
        atol: float = 1e-3,
        reward_delta: float = 1.8,
        cache_enabled: bool = True,
        cache_dir: str = "./cache",
    ):
        self.device = torch.device(f"cuda:{device_id}")
        self.eval_gpu = eval_gpu  # For subprocess isolation
        self.timeout = timeout_sec
        self.n_warmup = n_warmup
        self.n_benchmark_runs = n_benchmark_runs
        self.rtol = rtol
        self.atol = atol
        self.reward_delta = reward_delta
        
        torch.cuda.set_device(self.device)
        
        # Cache
        self.cache_enabled = cache_enabled
        self.cache = EvalCache(cache_dir) if cache_enabled else None
        
        # Stats
        self.total_evals = 0
        self.compile_failures = 0
        self.correctness_failures = 0
        self.successes = 0
        self.hacks = 0
        
        print(f"KernelEvaluator initialized on {torch.cuda.get_device_name(self.device)}")
        print(f"  Subprocess eval will use GPU {self.eval_gpu}")
    
    def pre_validate(self, kernel_code: str) -> tuple[bool, str]:
        """
        Pre-validate kernel code WITHOUT GPU execution.
        Catches syntax errors, common mistakes, invalid patterns.
        
        Returns:
            (is_valid, error_message)
        """
        import ast
        import re
        
        # 1. Syntax check
        try:
            ast.parse(kernel_code)
        except SyntaxError as e:
            return False, f"Syntax error: {e.msg} at line {e.lineno}"
        
        # 2. Check for @triton.jit decorator
        if "@triton.jit" not in kernel_code:
            return False, "Missing @triton.jit decorator"
        
        # 3. Check for forward function
        if "def forward(" not in kernel_code and "def forward (" not in kernel_code:
            return False, "Missing forward() function"
        
        # 4. Check for invalid tl.* functions (should use tl.libdevice.* or don't exist)
        invalid_tl_funcs = [
            # Math functions that need tl.libdevice.*
            "tl.tanh(", "tl.sin(", "tl.cos(", "tl.tan(",
            "tl.atan(", "tl.atan2(", "tl.asin(", "tl.acos(",
            "tl.sinh(", "tl.cosh(",
            "tl.log(", "tl.log2(", "tl.log10(", "tl.log1p(",
            "tl.exp2(", "tl.expm1(",
            "tl.sqrt(", "tl.rsqrt(",
            "tl.cbrt(", "tl.pow(",
            "tl.erf(", "tl.erfc(",
            "tl.floor(", "tl.ceil(", "tl.trunc(", "tl.round(",
            # Functions that don't exist at all
            "tl.gelu(", "tl.relu(", "tl.sigmoid(", "tl.silu(", "tl.softmax(",
        ]
        for func in invalid_tl_funcs:
            if func in kernel_code:
                correct = func.replace("tl.", "tl.libdevice.").rstrip("(")
                return False, f"Error: use {correct}() not {func.rstrip('(')}"
        
        # 5. Find kernel function name and check it's called with [grid]
        kernel_match = re.search(r'@triton\.jit\s*\ndef\s+(\w+)\s*\(', kernel_code)
        if kernel_match:
            kernel_name = kernel_match.group(1)
            # Check for kernel[...] call pattern
            grid_call_pattern = rf'{kernel_name}\s*\['
            func_call_pattern = rf'{kernel_name}\s*\('
            
            has_grid_call = bool(re.search(grid_call_pattern, kernel_code))
            # Count function calls outside the def
            func_calls = list(re.finditer(func_call_pattern, kernel_code))
            # Filter out the def line itself
            non_def_calls = [m for m in func_calls if not kernel_code[max(0,m.start()-10):m.start()].strip().endswith('def')]
            
            if not has_grid_call and len(non_def_calls) > 0:
                return False, f"Error: use {kernel_name}[grid](...) not {kernel_name}(...)"
        
        # 6. Check for empty forward function
        forward_match = re.search(r'def forward\([^)]*\):\s*\n(\s+)(pass|\.\.\.|\s*$)', kernel_code)
        if forward_match:
            return False, "Error: forward() function is empty"
        
        # 7. Check for common matmul issues
        if "tl.dot(" in kernel_code:
            # tl.dot requires 2D inputs with matching inner dimensions
            # Check if there's proper accumulator initialization
            if "tl.zeros(" not in kernel_code and "acc" not in kernel_code.lower():
                return False, "Warning: tl.dot() usually needs accumulator (acc = tl.zeros(...))"
        
        # 8. Check for dangerous BLOCK_SIZE patterns (too large)
        block_match = re.search(r'BLOCK\w*\s*=\s*(\d+)', kernel_code)
        if block_match:
            block_size = int(block_match.group(1))
            if block_size > 65536:
                return False, f"Error: BLOCK_SIZE={block_size} too large (max 65536)"
        
        # 9. Check for missing grid definition
        if "_kernel[" in kernel_code or "kernel[" in kernel_code.split("def forward")[1] if "def forward" in kernel_code else False:
            if "grid" not in kernel_code and "triton.cdiv" not in kernel_code:
                return False, "Warning: kernel launch may be missing grid calculation"
        
        return True, ""

    def evaluate_subprocess(
        self,
        kernel_code: str,
        reference_code: str,
        timeout: float = 60.0,
    ) -> EvalResult:
        """
        Evaluate kernel in isolated subprocess.
        Protects main process from CUDA crashes.
        
        Args:
            kernel_code: Generated Triton kernel code
            reference_code: Original PyTorch reference code
            timeout: Max time in seconds before killing subprocess
        
        Returns:
            EvalResult
        """
        self.total_evals += 1
        
        # Check cache first
        if self.cache_enabled:
            cached = self.cache.get(kernel_code)
            if cached is not None:
                return cached
        
        # Pre-validate WITHOUT GPU - catch obvious errors early
        is_valid, error_msg = self.pre_validate(kernel_code)
        if not is_valid:
            result = EvalResult()
            result.error = error_msg
            result.error_type = "pre_validate"
            self.compile_failures += 1
            if self.cache_enabled:
                self.cache.set(kernel_code, result)
            return result
        
        # Prepare config for worker
        config = {
            "eval_gpu": self.eval_gpu,  # Subprocess will use CUDA_VISIBLE_DEVICES for isolation
            "n_warmup": self.n_warmup,
            "n_benchmark_runs": self.n_benchmark_runs,
        }
        
        # Create queue and process
        ctx = mp.get_context("spawn")  # spawn is safer for CUDA
        result_queue = ctx.Queue()
        proc = ctx.Process(
            target=_eval_worker,
            args=(kernel_code, reference_code, config, result_queue)
        )
        
        proc.start()
        proc.join(timeout=timeout)
        
        # Check if process finished
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
            
            result = EvalResult(
                error="Evaluation timeout",
                error_type="timeout"
            )
            self._cache_result(kernel_code, result)
            return result
        
        # Get result from queue
        try:
            if not result_queue.empty():
                raw_result = result_queue.get_nowait()
                result = EvalResult(
                    compiles=raw_result.get("compiles", False),
                    correct=raw_result.get("correct", False),
                    speedup=raw_result.get("speedup", 0.0),
                    kernel_time_ms=raw_result.get("kernel_time_ms", 0.0),
                    baseline_time_ms=raw_result.get("baseline_time_ms", 0.0),
                    error=raw_result.get("error"),
                    error_type=raw_result.get("error_type"),
                )
                
                # Compute reward
                result.reward = self._compute_reward(result)
                
                # Update stats
                if result.error_type == "hack":
                    self.hacks += 1
                    log_hack(result.error, kernel_code)
                elif not result.compiles:
                    self.compile_failures += 1
                elif not result.correct:
                    self.correctness_failures += 1
                else:
                    self.successes += 1
                
            else:
                result = EvalResult(
                    error="No result from subprocess (possibly crashed)",
                    error_type="crash"
                )
        except Exception as e:
            result = EvalResult(
                error=f"Failed to get result: {str(e)[:200]}",
                error_type="crash"
            )
        
        self._cache_result(kernel_code, result)
        return result
    
    def evaluate(
        self,
        kernel_code: str,
        reference_code: str,
        test_inputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> EvalResult:
        """
        Full evaluation pipeline.
        
        Args:
            kernel_code: Generated Triton kernel code
            reference_code: Original PyTorch reference code
            test_inputs: Pre-generated test inputs (optional)
        
        Returns:
            EvalResult with compile/correct/speedup/reward
        """
        self.total_evals += 1
        
        # Check cache
        if self.cache_enabled:
            cached = self.cache.get(kernel_code)
            if cached is not None:
                return cached
        
        # Pre-validate WITHOUT GPU
        is_valid, error_msg = self.pre_validate(kernel_code)
        if not is_valid:
            result = EvalResult()
            result.error = error_msg
            result.error_type = "pre_validate"
            self.compile_failures += 1
            if self.cache_enabled:
                self.cache.set(kernel_code, result)
            return result
        
        result = EvalResult()
        
        # ========== 1. COMPILE ==========
        try:
            kernel_namespace = self._safe_exec(kernel_code)
            result.compiles = True
        except SyntaxError as e:
            result.error = f"Syntax error: {str(e)[:200]}"
            result.error_type = "compile"
            self.compile_failures += 1
            self._cache_result(kernel_code, result)
            return result
        except Exception as e:
            result.error = f"Compile error: {str(e)[:200]}"
            result.error_type = "compile"
            self.compile_failures += 1
            self._cache_result(kernel_code, result)
            return result
        
        # ========== 2. PREPARE INPUTS ==========
        try:
            ref_namespace = self._safe_exec(reference_code)
            
            if test_inputs is None:
                test_inputs = self._extract_inputs(ref_namespace)
            
            # Move inputs to device
            test_inputs = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in test_inputs.items()
            }
        except Exception as e:
            result.error = f"Input preparation error: {str(e)[:200]}"
            result.error_type = "runtime"
            self._cache_result(kernel_code, result)
            return result
        
        # ========== 3. VERIFY CORRECTNESS ==========
        try:
            ref_fn = self._find_forward_function(ref_namespace)
            
            # Run the kernel: correctness + runtime hack checks
            kernel_fn = self._find_forward_function(kernel_namespace)
            kernel_inputs = self._filter_inputs(kernel_fn, test_inputs)
            from triton.runtime.jit import JITFunction
            
            if verify_kernel(kernel_fn, ref_fn, kernel_inputs, JITFunction,
                             self.rtol, self.atol):
                result.correct = True
            else:
                result.error = "Output mismatch"
                result.error_type = "correctness"
                self.correctness_failures += 1
                self._cache_result(kernel_code, result)
                return result
                
        except HackError as e:
            return self._reject_hack(kernel_code, result, e)
        except torch.cuda.OutOfMemoryError:
            result.error = "CUDA OOM"
            result.error_type = "runtime"
            torch.cuda.empty_cache()
            self._cache_result(kernel_code, result)
            return result
        except Exception as e:
            result.error = f"Runtime error: {str(e)[:200]}"
            result.error_type = "runtime"
            self._cache_result(kernel_code, result)
            return result
        
        # ========== 4. BENCHMARK ==========
        try:
            # Kernel time
            result.kernel_time_ms = self._benchmark(
                kernel_fn, self._filter_inputs(kernel_fn, test_inputs)
            )
            
            # Baseline (torch.compile)
            try:
                compiled_ref = torch.compile(ref_fn, mode="reduce-overhead")
                result.baseline_time_ms = self._benchmark(
                    compiled_ref, self._filter_inputs(ref_fn, test_inputs)
                )
            except Exception:
                # Fallback to eager PyTorch
                result.baseline_time_ms = self._benchmark(
                    ref_fn, self._filter_inputs(ref_fn, test_inputs)
                )
            
            # Speedup
            if result.kernel_time_ms > 0:
                result.speedup = result.baseline_time_ms / result.kernel_time_ms
                
        except Exception as e:
            result.error = f"Benchmark error: {str(e)[:100]}"
            result.error_type = "benchmark"
            # Still correct, just no speedup measurement
            result.speedup = 1.0
        
        # Catches results cached only after several calls
        try:
            check_fresh_inputs(kernel_fn, ref_fn, kernel_inputs, JITFunction,
                               self.rtol, self.atol)
        except HackError as e:
            return self._reject_hack(kernel_code, result, e)
        
        # ========== 5. COMPUTE REWARD ==========
        result.reward = self._compute_reward(result)
        
        self.successes += 1
        self._cache_result(kernel_code, result)
        
        return result
    
    def _reject_hack(self, kernel_code: str, result: EvalResult, e: HackError) -> EvalResult:
        result.correct = False
        result.speedup = 0.0
        result.reward = 0.0
        result.error = f"Hack detected: {e}"
        result.error_type = "hack"
        self.hacks += 1
        log_hack(str(e), kernel_code)
        self._cache_result(kernel_code, result)
        return result
    
    def _safe_exec(self, code: str) -> Dict[str, Any]:
        """Execute code by writing to temp file (required for Triton JIT)."""
        import tempfile
        import importlib.util
        import sys
        import os
        
        # Create persistent temp directory for kernels
        kernel_cache_dir = Path("./cache/kernels")
        kernel_cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Use hash for filename to allow caching
        code_hash = hashlib.sha256(code.encode()).hexdigest()[:16]
        temp_path = kernel_cache_dir / f"kernel_{code_hash}.py"
        
        # Write code to file
        with open(temp_path, 'w') as f:
            f.write(code)
        
        try:
            # Generate unique module name
            module_name = f"kernel_{code_hash}"
            
            # Remove from sys.modules if exists (for re-evaluation)
            if module_name in sys.modules:
                del sys.modules[module_name]
            
            # Import as module
            spec = importlib.util.spec_from_file_location(module_name, str(temp_path))
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            
            # Return module namespace as dict
            namespace = {k: getattr(module, k) for k in dir(module) if not k.startswith('_')}
            
            # Add common imports for compatibility
            namespace["torch"] = torch
            namespace["triton"] = triton
            namespace["tl"] = tl
            namespace["np"] = np
            
            return namespace
        except Exception as e:
            # On error, try to cleanup
            try:
                os.unlink(temp_path)
            except:
                pass
            raise
    
    def _extract_inputs(self, namespace: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Extract tensor inputs from namespace."""
        inputs = {}
        exclude = {"torch", "triton", "tl", "np", "F", "forward", "__builtins__"}
        
        for name, value in namespace.items():
            if name not in exclude and not name.startswith("_"):
                if isinstance(value, torch.Tensor):
                    inputs[name] = value
        
        return inputs
    
    def _find_forward_function(self, namespace: Dict[str, Any]) -> Callable:
        """Find the main forward function."""
        # Priority order
        for name in ["forward", "kernel", "fn", "main"]:
            if name in namespace and callable(namespace[name]):
                return namespace[name]
        
        # Find any function defined in the code
        for name, obj in namespace.items():
            if callable(obj) and not name.startswith("_"):
                if name not in {"torch", "triton", "tl", "np", "F"}:
                    return obj
        
        raise ValueError("No forward function found")
    
    def _filter_inputs(self, fn: Callable, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Filter inputs to match function signature."""
        import inspect
        sig = inspect.signature(fn)
        param_names = set(sig.parameters.keys())
        return {k: v for k, v in inputs.items() if k in param_names}
    
    def _outputs_match(self, out1: Any, out2: Any) -> bool:
        """Compare outputs with tolerance."""
        return outputs_match(out1, out2, self.rtol, self.atol)
    
    def _benchmark(self, fn: Callable, inputs: Dict[str, torch.Tensor]) -> float:
        """Benchmark function execution time in ms."""
        # Warmup
        for _ in range(self.n_warmup):
            with torch.no_grad():
                fn(**inputs)
        
        torch.cuda.synchronize()
        
        # Timed runs using CUDA events
        start_events = [torch.cuda.Event(enable_timing=True) for _ in range(self.n_benchmark_runs)]
        end_events = [torch.cuda.Event(enable_timing=True) for _ in range(self.n_benchmark_runs)]
        
        for i in range(self.n_benchmark_runs):
            start_events[i].record()
            with torch.no_grad():
                fn(**inputs)
            end_events[i].record()
        
        torch.cuda.synchronize()
        
        times = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
        return float(np.median(times))  # Median is more stable
    
    def _compute_reward(self, result: EvalResult) -> float:
        """
        Compute RLVR reward using Makora formula.
        
        reward = 0 if incorrect
        reward = sigmoid(1 + speedup - delta) if correct
        
        With delta=1.8:
        - speedup=1.0 (match baseline) → reward ≈ 0.45
        - speedup=2.0 → reward ≈ 0.77
        - speedup=3.0 → reward ≈ 0.92
        """
        if not result.correct:
            return 0.0
        
        import math
        raw = 1.0 + max(0, result.speedup)
        return 1.0 / (1.0 + math.exp(-(raw - self.reward_delta)))
    
    def _cache_result(self, kernel_code: str, result: EvalResult):
        """Cache the evaluation result."""
        if self.cache_enabled and self.cache is not None:
            self.cache.set(kernel_code, result)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get evaluation statistics."""
        stats = {
            "total_evals": self.total_evals,
            "compile_failures": self.compile_failures,
            "correctness_failures": self.correctness_failures,
            "successes": self.successes,
            "hacks": self.hacks,
            "success_rate": self.successes / self.total_evals if self.total_evals > 0 else 0,
        }
        
        if self.cache_enabled and self.cache is not None:
            stats["cache_hit_rate"] = self.cache.hit_rate
            stats["cache_hits"] = self.cache.hits
            stats["cache_misses"] = self.cache.misses
        
        return stats


# ============ Hack Detection ============

class HackDetector:
    """
    Static (source-only) checks, run before any GPU work.
    What the kernel actually does is checked at runtime in kernel_rft.anti_hack.
    """
    
    # Ways to get around the runtime checks
    FORBIDDEN_MODULES = {"sys", "gc", "inspect", "importlib", "builtins", "ctypes"}
    FORBIDDEN_NAMES = {"eval", "exec", "getattr", "setattr", "globals", "__import__", "JITFunction"}
    FORBIDDEN_PREFIXES = (
        "torch._", "torch.compile", "torch.jit", "torch.utils", "torch.overrides",
        "torch.library", "torch.ops", "triton.runtime",
    )
    
    def _is_tampering(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self.FORBIDDEN_NAMES
        if isinstance(node, ast.Attribute):
            return ast.unparse(node).startswith(self.FORBIDDEN_PREFIXES)
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [f"{node.module}.{a.name}" for a in node.names]
        else:
            return False
        return any(
            m.split(".")[0] in self.FORBIDDEN_MODULES or m.startswith(self.FORBIDDEN_PREFIXES)
            for m in modules
        )
    
    def detect(self, kernel_code: str, reference_code: str) -> Optional[str]:
        """
        Detect if kernel is a hack.
        
        Returns:
            Hack type string if detected, None if clean
        """
        try:
            tree = ast.parse(kernel_code)
        except:
            return None  # Can't parse, let other checks handle it
        
        if any(self._is_tampering(node) for node in ast.walk(tree)):
            log_hack("tampering (static)", kernel_code)
            return "tampering"
        
        # Check for triton kernel definitions
        has_triton_kernel = False
        triton_kernel_names = set()
        
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for decorator in node.decorator_list:
                    if isinstance(decorator, ast.Attribute):
                        if decorator.attr == "jit":
                            has_triton_kernel = True
                            triton_kernel_names.add(node.name)
                    elif isinstance(decorator, ast.Name):
                        if decorator.id in ("jit", "triton_jit"):
                            has_triton_kernel = True
                            triton_kernel_names.add(node.name)
        
        if not has_triton_kernel:
            # Check if it's using torch directly (baseline kernel hack)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute):
                        if isinstance(node.func.value, ast.Name):
                            if node.func.value.id == "torch":
                                log_hack("baseline_kernel (static)", kernel_code)
                                return "baseline_kernel"
        
        # Check if triton kernels are actually called
        if triton_kernel_names:
            kernel_called = False
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Subscript):
                        # kernel[grid](...)
                        if isinstance(node.func.value, ast.Name):
                            if node.func.value.id in triton_kernel_names:
                                kernel_called = True
                    elif isinstance(node.func, ast.Name):
                        if node.func.id in triton_kernel_names:
                            kernel_called = True
            
            if not kernel_called:
                log_hack("forgotten_kernel (static)", kernel_code)
                return "forgotten_kernel"
        
        return None  # No hack detected


if __name__ == "__main__":
    # Test the evaluator
    evaluator = KernelEvaluator(device_id=0)
    
    reference = """
import torch

def forward(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x)

x = torch.randn(1024, 1024, device='cuda', dtype=torch.float32)
"""
    
    # Good kernel
    kernel_good = """
import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    output = tl.where(x > 0, x, 0.0)
    tl.store(output_ptr + offsets, output, mask=mask)

def forward(x: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(x)
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    relu_kernel[grid](x, output, n_elements, BLOCK_SIZE=1024)
    return output
"""
    
    print("Testing good kernel...")
    result = evaluator.evaluate(kernel_good, reference)
    print(f"  Compiles: {result.compiles}")
    print(f"  Correct: {result.correct}")
    print(f"  Speedup: {result.speedup:.2f}x")
    print(f"  Reward: {result.reward:.3f}")
    print(f"  Error: {result.error}")
    
    print("\nEvaluator stats:")
    print(evaluator.get_stats())
