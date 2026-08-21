#!/usr/bin/env python3
"""
Debug script for Unsloth 80B.
Shows exactly what's being generated and why it fails.

Usage:
    python debug_unsloth.py
"""

import torch
from unsloth import FastLanguageModel
from kernel_rft.evaluator import KernelEvaluator, HackDetector

# ============================================================
# Simple test problem (L2)
# ============================================================

TEST_PROBLEM = {
    "id": "vector_add",
    "reference": """
import torch

def forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x + y

# Test
x = torch.randn(1024, device='cuda')
y = torch.randn(1024, device='cuda')
output = forward(x, y)
""",
}

# ============================================================
# Prompt
# ============================================================

SYSTEM_PROMPT = """You are an expert GPU kernel engineer specializing in Triton.

CRITICAL RULES:
1. NO tl.relu() - use: tl.where(x > 0, x, 0.0)
2. NO tl.sigmoid() - use: 1.0 / (1.0 + tl.exp(-x))
3. BLOCK_SIZE must have type tl.constexpr
4. Main function MUST be named exactly `forward`
5. Output COMPLETE code only - no placeholders!

EXAMPLE - Vector Addition:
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
"""


def build_prompt(reference: str) -> str:
    return f"""{SYSTEM_PROMPT}

Convert this PyTorch to an optimized Triton kernel:

```python
{reference}
```

Write COMPLETE Triton code:
```python
import torch
import triton
import triton.language as tl

"""


def extract_code(completion: str) -> str:
    """Extract Triton code from completion."""
    
    # Clean up the completion
    code = completion.strip()
    
    # Remove trailing ``` if present (model closes the code block)
    if code.endswith("```"):
        code = code[:-3].strip()
    
    # Remove any markdown code block markers
    if code.startswith("```python"):
        code = code[9:].strip()
    elif code.startswith("```"):
        code = code[3:].strip()
    
    # If completion contains multiple code blocks, find the one with triton
    if "```python" in code:
        parts = code.split("```python")
        for part in reversed(parts):
            if "@triton.jit" in part or "def forward" in part:
                code = part.split("```")[0].strip()
                break
    
    # Add imports if missing
    if not code.startswith("import"):
        code = "import torch\nimport triton\nimport triton.language as tl\n\n" + code
    
    return code


def main():
    print("=" * 60)
    print("DEBUG UNSLOTH 80B")
    print("=" * 60)
    
    # Load model
    print("\n[1] Loading model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="Qwen/Qwen3-Coder-Next",
        max_seq_length=4096,
        load_in_4bit=True,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    
    FastLanguageModel.for_inference(model)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    mem = torch.cuda.memory_allocated() / 1e9
    print(f"    Memory: {mem:.1f}GB")
    print("    ✓ Model loaded")
    
    # Build prompt
    print("\n[2] Building prompt...")
    prompt = build_prompt(TEST_PROBLEM["reference"])
    print(f"    Prompt length: {len(prompt)} chars")
    print("\n--- PROMPT START ---")
    print(prompt[:500])
    print("... (truncated)")
    print("--- PROMPT END ---")
    
    # Generate
    print("\n[3] Generating...")
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=4096,
    ).to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            temperature=0.7,
            top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    prompt_len = inputs["input_ids"].shape[1]
    completion = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
    
    print(f"    Completion length: {len(completion)} chars")
    print("\n--- RAW COMPLETION START ---")
    print(completion[:2000])
    if len(completion) > 2000:
        print("... (truncated)")
    print("--- RAW COMPLETION END ---")
    
    # Extract code
    print("\n[4] Extracting code...")
    kernel_code = extract_code(completion)
    print("\n--- EXTRACTED CODE START ---")
    print(kernel_code[:2000])
    if len(kernel_code) > 2000:
        print("... (truncated)")
    print("--- EXTRACTED CODE END ---")
    
    # Check for common issues
    print("\n[5] Checking for issues...")
    issues = []
    if "tl.relu" in kernel_code:
        issues.append("❌ Uses tl.relu() - should use tl.where()")
    if "tl.sigmoid" in kernel_code:
        issues.append("❌ Uses tl.sigmoid() - should use 1/(1+exp(-x))")
    if "def forward" not in kernel_code:
        issues.append("❌ Missing 'def forward' function")
    if "@triton.jit" not in kernel_code:
        issues.append("❌ Missing @triton.jit decorator")
    if "BLOCK_SIZE: tl.constexpr" not in kernel_code and "BLOCK_SIZE:tl.constexpr" not in kernel_code:
        issues.append("⚠️  BLOCK_SIZE might not have tl.constexpr type")
    if "# TODO" in kernel_code or "# your code" in kernel_code.lower():
        issues.append("❌ Contains placeholder comments")
    if "..." in kernel_code:
        issues.append("❌ Contains '...' placeholder")
    
    if issues:
        print("    Issues found:")
        for issue in issues:
            print(f"      {issue}")
    else:
        print("    ✓ No obvious issues")
    
    # Evaluate
    print("\n[6] Evaluating...")
    evaluator = KernelEvaluator()
    hack_detector = HackDetector()
    
    # Check for hacks
    hack = hack_detector.detect(kernel_code, TEST_PROBLEM["reference"])
    if hack:
        print(f"    ❌ Hack detected: {hack}")
    else:
        print("    ✓ No hack detected")
    
    # Run evaluation
    result = evaluator.evaluate(kernel_code, TEST_PROBLEM["reference"])
    
    print(f"\n    Compiles: {result.compiles}")
    print(f"    Correct:  {result.correct}")
    print(f"    Speedup:  {result.speedup:.2f}x")
    print(f"    Reward:   {result.reward:.3f}")
    
    if result.error:
        print(f"\n    ERROR: {result.error[:500]}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    if result.correct:
        print(f"✅ SUCCESS! Speedup: {result.speedup:.2f}x")
    elif result.compiles:
        print("⚠️  Compiles but incorrect output")
        print(f"   Error: {result.error[:200] if result.error else 'Unknown'}")
    else:
        print("❌ FAILED to compile")
        print(f"   Error: {result.error[:500] if result.error else 'Unknown'}")
    
    print("\n" + "=" * 60)
    print("NEXT STEPS")
    print("=" * 60)
    
    if not result.correct:
        print("""
1. Check the extracted code above
2. Common fixes:
   - Ensure 'def forward(...)' exists
   - Ensure '@triton.jit' decorator on kernel
   - Check BLOCK_SIZE has tl.constexpr type
   - No placeholder code (TODO, ...)
   
3. Try simpler problems:
   python scripts/train/train_unsloth.py --debug --min_difficulty 2 --max_difficulty 2
""")


if __name__ == "__main__":
    main()
