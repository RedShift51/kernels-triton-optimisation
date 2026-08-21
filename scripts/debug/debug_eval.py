#!/usr/bin/env python3
"""
Debug script for testing kernel generation and evaluation.
Run this to diagnose issues with the pipeline.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from kernel_rft.evaluator import KernelEvaluator
from kernel_rft.dataset import PROBLEMS_L2, PROBLEMS_L3

TRITON_EXAMPLES = '''
# EXAMPLE - Vector Addition:
```python
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

def forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']),)
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
```

# EXAMPLE - ReLU (NOTE: there is NO tl.relu!):
```python
import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    out = tl.where(x > 0, x, 0.0)
    tl.store(out_ptr + offs, out, mask=mask)

def forward(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']),)
    relu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
```
'''

def main():
    # Config
    model_name = "Qwen/Qwen2.5-Coder-14B-Instruct"
    
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa"
    )
    print("Model loaded!")
    
    # Evaluator
    evaluator = KernelEvaluator()
    
    # Test problems
    problems = [PROBLEMS_L2[0], PROBLEMS_L2[2], PROBLEMS_L3[0]]  # vector_add, relu, softmax
    
    for problem in problems:
        print(f"\n{'='*60}")
        print(f"Problem: {problem.id} (Level {problem.difficulty})")
        print(f"{'='*60}")
        
        prompt = f"""You are an expert Triton kernel engineer.

RULES:
1. There is NO tl.relu() - use tl.where(x > 0, x, 0.0)
2. There is NO tl.sigmoid() - use 1.0 / (1.0 + tl.exp(-x))
3. BLOCK_SIZE must have type tl.constexpr
4. Function MUST be named `forward`
5. Output COMPLETE code only - NO placeholders like "# your code here"!

{TRITON_EXAMPLES}

Now convert this PyTorch to Triton. Output ONLY the complete code:

```python
{problem.reference}
```

```python
import torch
import triton
import triton.language as tl

"""
        
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            temperature=0.7,
            top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
        
        completion = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract code - find the LAST occurrence of triton imports
        code_markers = ["import torch\nimport triton", "import triton\nimport torch"]
        code_start = -1
        for marker in code_markers:
            pos = completion.rfind(marker)
            if pos > code_start:
                code_start = pos
        
        if code_start == -1:
            # Fallback: find after last ```python
            parts = completion.split("```python")
            if len(parts) > 1:
                code = parts[-1].split("```")[0].strip()
            else:
                code = completion[len(prompt):].strip()
        else:
            code = completion[code_start:].split("```")[0].strip()
        
        # Add imports if missing
        if not code.startswith("import"):
            code = "import torch\nimport triton\nimport triton.language as tl\n\n" + code
        
        print(f"\nExtracted code ({len(code)} chars):")
        print("-" * 40)
        print(code[:1200] + ("..." if len(code) > 1200 else ""))
        print("-" * 40)
        
        # Evaluate
        print(f"\nEvaluating...")
        result = evaluator.evaluate(code, problem.reference)
        
        print(f"\nResult:")
        print(f"  Compiles: {result.compiles}")
        print(f"  Correct:  {result.correct}")
        print(f"  Speedup:  {result.speedup:.2f}x")
        print(f"  Reward:   {result.reward:.3f}")
        if result.error:
            print(f"  Error:    {result.error[:300]}")
    
    print(f"\n{'='*60}")
    print("DEBUG COMPLETE")
    print(f"{'='*60}")
    print(f"\nEvaluator stats: {evaluator.get_stats()}")


if __name__ == "__main__":
    main()
