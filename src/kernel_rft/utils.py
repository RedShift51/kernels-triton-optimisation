"""
Utility functions for Kernel RFT.
"""

import torch
import time
import json
import random
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
from contextlib import contextmanager


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_gpu_memory_info() -> Dict[str, float]:
    """Get current GPU memory usage in GB."""
    if not torch.cuda.is_available():
        return {}
    
    return {
        "allocated": torch.cuda.memory_allocated() / 1e9,
        "reserved": torch.cuda.memory_reserved() / 1e9,
        "max_allocated": torch.cuda.max_memory_allocated() / 1e9,
        "total": torch.cuda.get_device_properties(0).total_memory / 1e9,
    }


def print_gpu_memory():
    """Print current GPU memory usage."""
    info = get_gpu_memory_info()
    if info:
        print(f"GPU Memory: {info['allocated']:.1f}GB allocated, "
              f"{info['reserved']:.1f}GB reserved, "
              f"{info['total']:.1f}GB total")


@contextmanager
def timer(name: str = "Operation"):
    """Context manager for timing operations."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    print(f"{name}: {elapsed:.2f}s")


def save_json(data: Any, path: str):
    """Save data to JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(path: str) -> Any:
    """Load data from JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def format_speedup(speedup: float) -> str:
    """Format speedup value for display."""
    if speedup >= 1.0:
        return f"{speedup:.2f}x faster"
    else:
        return f"{1/speedup:.2f}x slower"


def compute_geomean(values: List[float]) -> float:
    """Compute geometric mean of positive values."""
    if not values:
        return 0.0
    
    # Filter out non-positive values
    positive = [v for v in values if v > 0]
    if not positive:
        return 0.0
    
    return np.exp(np.mean(np.log(positive)))


class ProgressTracker:
    """Track and display training progress."""
    
    def __init__(self, total_rounds: int, total_problems: int):
        self.total_rounds = total_rounds
        self.total_problems = total_problems
        self.current_round = 0
        self.current_problem = 0
        self.start_time = time.time()
        self.round_start_time = None
        
        self.round_results: List[Dict] = []
    
    def start_round(self, round_idx: int):
        """Start a new round."""
        self.current_round = round_idx
        self.current_problem = 0
        self.round_start_time = time.time()
    
    def update_problem(self, problem_id: str, result: Dict):
        """Update progress for a problem."""
        self.current_problem += 1
        
        # Calculate ETA
        elapsed = time.time() - self.start_time
        total_done = (self.current_round * self.total_problems) + self.current_problem
        total_remaining = (self.total_rounds * self.total_problems) - total_done
        
        if total_done > 0:
            eta_seconds = (elapsed / total_done) * total_remaining
            eta_str = format_time(eta_seconds)
        else:
            eta_str = "calculating..."
        
        # Print progress
        status = "✓" if result.get("correct") else "✗"
        speedup = result.get("speedup", 0)
        
        print(f"  [{self.current_problem}/{self.total_problems}] "
              f"{status} {problem_id}: {speedup:.2f}x "
              f"(ETA: {eta_str})")
    
    def end_round(self, results: Dict):
        """End current round and save results."""
        round_time = time.time() - self.round_start_time
        results["duration_sec"] = round_time
        self.round_results.append(results)
        
        print(f"\nRound {self.current_round + 1} complete in {format_time(round_time)}")


def format_time(seconds: float) -> str:
    """Format seconds into human-readable string."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def clean_generated_code(code: str) -> str:
    """Clean up generated code."""
    # Remove markdown code blocks if present
    if "```python" in code:
        parts = code.split("```python")
        if len(parts) > 1:
            code = parts[1].split("```")[0]
    elif "```" in code:
        parts = code.split("```")
        if len(parts) > 1:
            code = parts[1]
            if code.startswith("python"):
                code = code[6:]
    
    # Strip whitespace
    code = code.strip()
    
    # Ensure imports are at the top
    lines = code.split("\n")
    imports = []
    other = []
    
    for line in lines:
        if line.strip().startswith(("import ", "from ")):
            imports.append(line)
        else:
            other.append(line)
    
    # Remove duplicate imports
    imports = list(dict.fromkeys(imports))
    
    return "\n".join(imports + other)


def validate_triton_code(code: str) -> tuple[bool, Optional[str]]:
    """
    Validate that code contains a proper Triton kernel.
    
    Returns:
        (is_valid, error_message)
    """
    # Check for basic structure
    if "@triton.jit" not in code and "@jit" not in code:
        return False, "No @triton.jit decorator found"
    
    if "def forward" not in code and "def kernel" not in code:
        return False, "No forward or kernel function found"
    
    if "tl." not in code:
        return False, "No triton.language operations found"
    
    # Try to parse
    try:
        import ast
        ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax error: {e}"
    
    return True, None


if __name__ == "__main__":
    # Test utilities
    print("Testing utilities...")
    
    set_seed(42)
    print(f"Random int: {random.randint(0, 100)}")
    
    print_gpu_memory()
    
    with timer("Test operation"):
        time.sleep(0.1)
    
    values = [1.5, 2.0, 0.8, 1.2]
    print(f"Geomean of {values}: {compute_geomean(values):.2f}")
    
    print(f"Speedup 2.5: {format_speedup(2.5)}")
    print(f"Speedup 0.5: {format_speedup(0.5)}")
    
    print("\n✓ All utilities working")
