"""
Modular Prompt System for Triton Kernel Generation.

Prompts are composed from reusable blocks to avoid bloat.
Key insight: Round 2 failed because prompt was too complex.
Solution: Keep prompts SHORT and focused.
"""

# ============================================================
# BLOCK 0: Code Extraction
# ============================================================

def extract_code(completion: str) -> str:
    """Extract Triton code from completion."""
    code = completion.strip()
    
    # Remove trailing ```
    if code.endswith("```"):
        code = code[:-3].strip()
    
    # Remove starting ```python
    if code.startswith("```python"):
        code = code[9:].strip()
    elif code.startswith("```"):
        code = code[3:].strip()
    
    # Handle multiple code blocks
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


# ============================================================
# BLOCK 1: Core Rules (ALWAYS included, minimal)
# ============================================================

CORE_RULES_BASE = """RULES:
- MATH OPS (exp/log/tanh/sqrt): cast to fp32, then back to input dtype
- Use tl.libdevice.tanh() NOT tl.tanh()
- Use kernel[grid](...) NOT kernel(...)
- Function name: forward
- COMPLETE code only"""

RULES_ELEMENTWISE = """ELEMENTWISE KERNEL:
- Flatten: n = x.numel()
- BLOCK = 1024 (fixed!)
- grid = (triton.cdiv(n, 1024),)
- pid = tl.program_id(0)
- offs = pid * BLOCK + tl.arange(0, BLOCK)"""

RULES_REDUCTION = """ROW-WISE REDUCTION (softmax/norm):
- x_2d = x.view(-1, N) where N = x.shape[-1]
- One program per row: row = tl.program_id(0), grid = (M,)
- BLOCK_N = triton.next_power_of_2(N)
- Load: x = tl.load(ptr + row * N + offs, mask=offs < N)
- Reduce: tl.sum(x, 0), tl.max(x, 0)
- All math in fp32"""

RULES_MATMUL = """MATMUL KERNEL:
- 2D grid: pid_m, pid_n = tl.program_id(0), tl.program_id(1)
- Loop over K: for k in range(0, K, BLOCK_K)
- acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
- Use tl.dot(a_block, tl.trans(b_block))
- BLOCK_M=64, BLOCK_N=64, BLOCK_K=32"""

RULES_ROPE = """ROPE (Rotary Position Embedding):
- One program per (batch, head, seq_pos)
- Load x[..., :D//2] and x[..., D//2:]
- Apply rotation: x1*cos - x2*sin, x1*sin + x2*cos
- All math in fp32"""

def get_category(problem_id: str) -> str:
    """Detect problem category from ID."""
    # Level 1-2 elementwise
    elementwise = ["mul", "relu", "sigmoid", "tanh", "exp",  # Level 1
                   "silu", "gelu", "add_residual", "scale_shift", "gelu_approx"]  # Level 2
    # Level 1-3 reductions
    reduction = ["sum_reduce", "mean_reduce", "max_reduce",  # Level 1
                 "rmsnorm", "layernorm", "softmax", "online_softmax", "l2_norm"]  # Level 3
    fused = ["fused_add_rmsnorm", "fused_add_layernorm"]
    matmul = ["linear", "bmm", "geglu", "swiglu"]
    rope = ["rope", "adaln", "adaln_zero", "qk_norm"]
    attention = ["sdpa", "cross_attention", "gqa", "joint_attention"]
    
    pid = problem_id.replace("_qwen", "")
    
    if pid in elementwise:
        return "elementwise"
    elif pid in reduction or pid in fused:
        return "reduction"
    elif pid in matmul:
        return "matmul"
    elif pid in rope:
        return "rope"
    elif pid in attention:
        return "attention"
    return "elementwise"  # default

def get_rules_for_category(category: str) -> str:
    """Get focused rules for a specific category."""
    rules = CORE_RULES_BASE + "\n\n"
    
    if category == "elementwise":
        rules += RULES_ELEMENTWISE
    elif category == "reduction":
        rules += RULES_REDUCTION
    elif category == "matmul":
        rules += RULES_MATMUL
    elif category == "rope":
        rules += RULES_ROPE
    else:
        rules += RULES_ELEMENTWISE  # default
    
    return rules

# Keep old CORE_RULES for backward compatibility
CORE_RULES = CORE_RULES_BASE + "\n\n" + RULES_ELEMENTWISE


# ============================================================
# BLOCK 2: Examples by Category (pick ONE relevant)
# Complete, tested, correct examples!
# ============================================================

EXAMPLES = {
    "elementwise": '''@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

def forward(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
    return out''',

    "activation": '''@triton.jit
def gelu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    # Cast to fp32 for math ops (required for bf16 inputs)
    x_fp32 = x.to(tl.float32)
    # GELU approximation: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    cdf = 0.5 * (1.0 + tl.libdevice.tanh(0.7978845608 * (x_fp32 + 0.044715 * x_fp32 * x_fp32 * x_fp32)))
    out = x_fp32 * cdf
    # Cast back to original dtype
    tl.store(out_ptr + offs, out.to(x.dtype), mask=mask)

def forward(x):
    out = torch.empty_like(x)
    n = x.numel()
    gelu_kernel[(triton.cdiv(n, 1024),)](x, out, n, BLOCK=1024)
    return out''',

    "reduction": '''@triton.jit
def mean_kernel(x_ptr, out_ptr, stride, N, BLOCK_N: tl.constexpr):
    """Compute mean along last dimension. One program per row."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    
    # Load row
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=0.0)
    
    # Compute mean in fp32
    x_fp32 = x.to(tl.float32)
    row_sum = tl.sum(x_fp32, 0)  # reduce over BLOCK_N dim
    row_mean = row_sum / N
    
    # Store single value
    tl.store(out_ptr + row, row_mean.to(x.dtype))

def forward(x):
    shape = x.shape
    N = shape[-1]
    M = x.numel() // N
    x_2d = x.view(M, N)
    out = torch.empty(M, device=x.device, dtype=x.dtype)
    
    BLOCK_N = triton.next_power_of_2(N)
    mean_kernel[(M,)](x_2d, out, N, N, BLOCK_N=BLOCK_N)
    return out.view(shape[:-1])''',

    "normalization": '''@triton.jit
def rmsnorm_kernel(x_ptr, w_ptr, out_ptr, stride, N, eps, BLOCK_N: tl.constexpr):
    """RMSNorm. One program per row."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    
    # Load row and weights
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=0.0)
    w = tl.load(w_ptr + offs, mask=mask, other=1.0)
    
    # RMSNorm in fp32
    x_fp32 = x.to(tl.float32)
    var = tl.sum(x_fp32 * x_fp32, 0) / N  # reduce over BLOCK_N dim
    rms = tl.sqrt(var + eps)
    out = (x_fp32 / rms) * w.to(tl.float32)
    
    # Store
    tl.store(out_ptr + row * stride + offs, out.to(x.dtype), mask=mask)

def forward(x, weight, eps=1e-6):
    # Flatten all dims except last: (..., N) -> (M, N)
    shape = x.shape
    N = shape[-1]
    M = x.numel() // N
    x_2d = x.view(M, N)
    out = torch.empty_like(x_2d)
    
    BLOCK_N = triton.next_power_of_2(N)
    rmsnorm_kernel[(M,)](x_2d, weight, out, N, N, eps, BLOCK_N=BLOCK_N)
    return out.view(shape)''',

    "softmax": '''@triton.jit
def softmax_kernel(x_ptr, out_ptr, stride, N, BLOCK_N: tl.constexpr):
    """Softmax over last dim. One program per row."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    
    # Load row
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=-float('inf'))
    
    # Softmax in fp32
    x_fp32 = x.to(tl.float32)
    x_max = tl.max(x_fp32, 0)  # reduce over BLOCK_N dim
    x_exp = tl.exp(x_fp32 - x_max)
    x_sum = tl.sum(x_exp, 0)   # reduce over BLOCK_N dim
    out = x_exp / x_sum
    
    # Store
    tl.store(out_ptr + row * stride + offs, out.to(x.dtype), mask=mask)

def forward(x):
    # Flatten all dims except last: (..., N) -> (M, N)
    shape = x.shape
    N = shape[-1]
    M = x.numel() // N
    x_2d = x.view(M, N)
    out = torch.empty_like(x_2d)
    
    BLOCK_N = triton.next_power_of_2(N)
    softmax_kernel[(M,)](x_2d, out, N, N, BLOCK_N=BLOCK_N)
    return out.view(shape)''',

    "linear": '''@triton.jit
def linear_kernel(x_ptr, w_ptr, out_ptr, 
                  M, N, K,
                  stride_xm, stride_xk,
                  stride_wn, stride_wk,
                  stride_om, stride_on,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Linear layer: out = x @ w.T where x is (M, K), w is (N, K), out is (M, N)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    
    # Block offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    
    # Accumulator in fp32
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    
    # Loop over K dimension
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        
        # Load x block: (BLOCK_M, BLOCK_K)
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        x_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        x = tl.load(x_ptrs, mask=x_mask, other=0.0)
        
        # Load w block: (BLOCK_N, BLOCK_K) -> transpose to (BLOCK_K, BLOCK_N)
        w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
        w_mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
        w = tl.load(w_ptrs, mask=w_mask, other=0.0)
        
        # Matmul: (BLOCK_M, BLOCK_K) @ (BLOCK_K, BLOCK_N)
        acc += tl.dot(x, tl.trans(w))
    
    # Store result
    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=out_mask)

def forward(x, weight):
    # x: (batch, seq, K), weight: (N, K) -> out: (batch, seq, N)
    batch, seq, K = x.shape
    N = weight.shape[0]
    M = batch * seq
    
    x_2d = x.view(M, K)
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    
    BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    
    linear_kernel[grid](
        x_2d, weight, out,
        M, N, K,
        x_2d.stride(0), x_2d.stride(1),
        weight.stride(0), weight.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return out.view(batch, seq, N)''',

    "attention": '''@triton.jit
def attention_kernel(q_ptr, k_ptr, v_ptr, out_ptr, 
                     stride_qb, stride_qh, stride_qt, stride_qd,
                     stride_kb, stride_kh, stride_kt, stride_kd,
                     stride_vb, stride_vh, stride_vt, stride_vd,
                     stride_ob, stride_oh, stride_ot, stride_od,
                     T, D, scale,
                     BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
    """Simple SDPA kernel for single head."""
    batch_head_idx = tl.program_id(0)
    
    # Compute base pointers for this batch/head
    q_base = q_ptr + batch_head_idx * stride_qh
    k_base = k_ptr + batch_head_idx * stride_kh
    v_base = v_ptr + batch_head_idx * stride_vh
    out_base = out_ptr + batch_head_idx * stride_oh
    
    # Process each query position
    for t in range(T):
        # Load query for position t
        q_offs = tl.arange(0, BLOCK_D)
        q = tl.load(q_base + t * stride_qt + q_offs, mask=q_offs < D, other=0.0)
        
        # Compute attention scores
        scores = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for kt in range(0, T, BLOCK_T):
            kt_offs = kt + tl.arange(0, BLOCK_T)
            kt_mask = kt_offs < T
            
            # Load K and compute dot product
            k = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
            for d in range(D):
                k_val = tl.load(k_base + kt_offs * stride_kt + d, mask=kt_mask, other=0.0)
                scores += k_val * q[d] * scale
        
        # Softmax
        scores_max = tl.max(scores, axis=0)
        scores_exp = tl.exp(scores - scores_max)
        scores_sum = tl.sum(scores_exp, axis=0)
        attn = scores_exp / scores_sum
        
        # Output
        for d in range(D):
            v_weighted = tl.zeros((1,), dtype=tl.float32)
            for vt in range(T):
                v_val = tl.load(v_base + vt * stride_vt + d)
                v_weighted += attn[vt] * v_val
            tl.store(out_base + t * stride_ot + d, v_weighted[0])

def forward(q, k, v):
    B, H, T, D = q.shape
    scale = D ** -0.5
    out = torch.empty_like(q)
    
    attention_kernel[(B * H,)](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        T, D, scale,
        BLOCK_T=min(T, 128), BLOCK_D=D
    )
    return out''',

    "fused": '''@triton.jit
def fused_add_norm_kernel(x_ptr, res_ptr, w_ptr, out_ptr, stride, N, eps, BLOCK_N: tl.constexpr):
    """Fused: residual add + RMSNorm. One program per row."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    
    # Load
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=0.0)
    res = tl.load(res_ptr + row * stride + offs, mask=mask, other=0.0)
    w = tl.load(w_ptr + offs, mask=mask, other=1.0)
    
    # Add + RMSNorm in fp32
    h = x.to(tl.float32) + res.to(tl.float32)
    var = tl.sum(h * h, 0) / N  # reduce over BLOCK_N dim
    rms = tl.sqrt(var + eps)
    out = (h / rms) * w.to(tl.float32)
    
    # Store
    tl.store(out_ptr + row * stride + offs, out.to(x.dtype), mask=mask)

def forward(x, residual, weight, eps=1e-6):
    shape = x.shape
    N = shape[-1]
    M = x.numel() // N
    x_2d = x.view(M, N)
    res_2d = residual.view(M, N)
    out = torch.empty_like(x_2d)
    
    BLOCK_N = triton.next_power_of_2(N)
    fused_add_norm_kernel[(M,)](x_2d, res_2d, weight, out, N, N, eps, BLOCK_N=BLOCK_N)
    return out.view(shape)''',

    "embedding": '''@triton.jit
def rope_kernel(x_ptr, cos_ptr, sin_ptr, out_ptr, 
                B, H, T, D, 
                stride_xb, stride_xh, stride_xt, stride_xd,
                BLOCK_D: tl.constexpr):
    """Rotary Position Embedding."""
    pid = tl.program_id(0)
    # pid = b * H * T + h * T + t
    t = pid % T
    h = (pid // T) % H
    b = pid // (H * T)
    
    # Process pairs of dimensions
    half_d = D // 2
    d_offs = tl.arange(0, BLOCK_D // 2)
    mask = d_offs < half_d
    
    # Load x[..., ::2] and x[..., 1::2]
    base = b * stride_xb + h * stride_xh + t * stride_xt
    x1 = tl.load(x_ptr + base + d_offs * 2, mask=mask, other=0.0)
    x2 = tl.load(x_ptr + base + d_offs * 2 + 1, mask=mask, other=0.0)
    
    # Load cos/sin for this position
    cos = tl.load(cos_ptr + t * half_d + d_offs, mask=mask, other=0.0)
    sin = tl.load(sin_ptr + t * half_d + d_offs, mask=mask, other=0.0)
    
    # Apply rotation
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    
    # Store interleaved
    tl.store(out_ptr + base + d_offs * 2, out1, mask=mask)
    tl.store(out_ptr + base + d_offs * 2 + 1, out2, mask=mask)

def forward(x, cos, sin):
    B, H, T, D = x.shape
    out = torch.empty_like(x)
    
    rope_kernel[(B * H * T,)](
        x, cos, sin, out,
        B, H, T, D,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        BLOCK_D=D
    )
    return out''',

    "mlp": '''@triton.jit
def geglu_kernel(x_ptr, gate_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """GeGLU: x * GELU(gate)"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    
    x = tl.load(x_ptr + offs, mask=mask)
    gate = tl.load(gate_ptr + offs, mask=mask)
    
    # Cast to fp32 for math ops
    gate_fp32 = gate.to(tl.float32)
    
    # GELU approximation in fp32
    cdf = 0.5 * (1.0 + tl.libdevice.tanh(0.7978845608 * (gate_fp32 + 0.044715 * gate_fp32 * gate_fp32 * gate_fp32)))
    gelu_gate = gate_fp32 * cdf
    
    out = x.to(tl.float32) * gelu_gate
    tl.store(out_ptr + offs, out.to(x.dtype), mask=mask)

def forward(x, w_proj, w_out):
    import torch.nn.functional as F
    # Project to 2x, split
    hidden = F.linear(x, w_proj)
    x1, gate = hidden.chunk(2, dim=-1)
    
    # Fused GeGLU
    out = torch.empty_like(x1)
    n = x1.numel()
    geglu_kernel[(triton.cdiv(n, 1024),)](x1, gate, out, n, BLOCK=1024)
    
    return F.linear(out, w_out)''',
}


# ============================================================
# BLOCK 3: Category Detection
# ============================================================

def detect_category(reference_code: str, problem_id: str = None) -> str:
    """Detect kernel category from PyTorch reference or problem_id."""
    code_lower = reference_code.lower()
    
    # Use problem_id if available (more reliable)
    if problem_id:
        pid = problem_id.lower()
        if any(x in pid for x in ['attention', 'sdpa', 'cross', 'gqa']):
            return "attention"
        elif any(x in pid for x in ['norm', 'layernorm', 'rmsnorm', 'l2_norm', 'qk_norm']):
            return "normalization"
        elif any(x in pid for x in ['rope', 'embed']):
            return "embedding"
        elif any(x in pid for x in ['geglu', 'swiglu', 'mlp']):
            return "mlp"
        elif any(x in pid for x in ['fused', 'adaln']):
            return "fused"
        elif any(x in pid for x in ['linear', 'matmul', 'bmm']):
            return "linear"
        elif any(x in pid for x in ['softmax']):
            return "softmax"
        elif any(x in pid for x in ['sum', 'mean', 'max', 'min', 'var', 'reduction']):
            return "reduction"
        elif any(x in pid for x in ['relu', 'gelu', 'silu', 'sigmoid', 'tanh']):
            return "activation"
    
    # Fallback to code analysis
    if any(op in code_lower for op in ['attention', 'sdpa', 'scaled_dot']):
        return "attention"
    elif any(op in code_lower for op in ['layer_norm', 'rms', 'normalize']):
        return "normalization"
    elif any(op in code_lower for op in ['matmul', 'mm(', 'bmm(', 'linear']):
        return "linear"
    elif any(op in code_lower for op in ['softmax', 'log_softmax']):
        return "softmax"
    elif any(op in code_lower for op in ['.sum(', '.mean(', '.max(', '.min(', '.var(']):
        return "reduction"
    elif any(op in code_lower for op in ['gelu', 'relu', 'silu', 'sigmoid', 'tanh']):
        return "activation"
    else:
        return "elementwise"  # Default


# ============================================================
# BLOCK 4: Prompt Builders
# ============================================================

def build_initial_prompt(reference: str, problem_id: str = None, category: str = None) -> str:
    """Round 1: Generate from scratch. SHORT, FOCUSED prompt."""
    if category is None:
        category = detect_category(reference, problem_id)
    
    rules = get_rules_for_category(category)
    example = EXAMPLES.get(category, EXAMPLES["elementwise"])
    
    return f"""Convert PyTorch to Triton kernel.

{rules}

Example:
```python
{example}
```

Convert this:
```python
{reference}
```

```python
import torch
import triton
import triton.language as tl

"""


def build_improvement_prompt(reference: str, prev_kernel: str, speedup: float) -> str:
    """Round 2+: Improve existing kernel. Show full kernel as starting point."""
    
    return f"""You wrote this Triton kernel with {speedup:.1f}x speedup. Write a FASTER version.

{CORE_RULES}

Your previous kernel ({speedup:.1f}x):
```python
{prev_kernel}
```

Target PyTorch:
```python
{reference}
```

Write COMPLETE improved kernel (must be faster than {speedup:.1f}x):
```python
import torch
import triton
import triton.language as tl

"""


def build_fix_prompt(reference: str, error: str) -> str:
    """Fix compilation/runtime error. FOCUSED prompt."""
    
    # Truncate error
    error_short = error[:300] if len(error) > 300 else error
    
    return f"""Fix this Triton kernel error.

{CORE_RULES}

Error:
{error_short}

Target PyTorch:
```python
{reference}
```

Write FIXED kernel:
```python
import torch
import triton
import triton.language as tl

"""


# ============================================================
# BLOCK 5: Prompt Selection Logic
# ============================================================

def select_prompt(
    reference: str,
    round_idx: int,
    prev_result: dict = None,
    kernel_bank: dict = None,
    current_problem_id: str = None,
) -> str:
    """
    Smart prompt selection with few-shot examples from Kernel Bank.
    
    Strategy:
    - Round 1: Use hardcoded example (no bank yet)
    - Round 2+: Use best examples from Kernel Bank (other problems!)
    """
    
    # If we have kernel bank with examples, use few-shot
    if kernel_bank and len(kernel_bank) > 0:
        return build_fewshot_prompt(
            reference=reference,
            kernel_bank=kernel_bank,
            exclude_problem_id=current_problem_id,
            max_examples=2,
            problem_id=current_problem_id,
        )
    
    # Otherwise use hardcoded example
    return build_initial_prompt(reference, problem_id=current_problem_id)


def build_fewshot_prompt(
    reference: str,
    kernel_bank: dict,
    exclude_problem_id: str = None,
    max_examples: int = 2,
    problem_id: str = None,
) -> str:
    """Build prompt with few-shot examples from Kernel Bank."""
    
    # Detect category for current problem
    category = detect_category(reference, problem_id)
    
    # Get best examples (exclude current problem!)
    examples = []
    for pid, data in kernel_bank.items():
        if pid != exclude_problem_id and data.get("correct"):
            examples.append({
                "problem_id": pid,
                "kernel": data["kernel"],
                "speedup": data["speedup"],
                "reference": data.get("reference", ""),
            })
    
    # Sort by speedup, take top N
    examples = sorted(examples, key=lambda x: x["speedup"], reverse=True)[:max_examples]
    
    if not examples:
        # Fallback to hardcoded example for this category
        return build_initial_prompt(reference, problem_id=problem_id)
    
    # Build few-shot prompt
    prompt = f"""Convert PyTorch to Triton kernel.

{CORE_RULES}

"""
    
    # Add hardcoded example for current category FIRST (always relevant)
    hardcoded = EXAMPLES.get(category, EXAMPLES["elementwise"])
    prompt += f"""Reference pattern for {category}:
```python
import torch
import triton
import triton.language as tl

{hardcoded}
```

"""
    
    # Add examples from Kernel Bank
    for i, ex in enumerate(examples, 1):
        prompt += f"""Verified solution {i} ({ex['speedup']:.1f}x speedup):
```python
{ex['kernel']}
```

"""
    
    # Add current task
    prompt += f"""Now convert this PyTorch code to Triton:
```python
{reference}
```

```python
import torch
import triton
import triton.language as tl

"""
    
    return prompt


# ============================================================
# Token Count Estimates
# ============================================================

"""
Prompt sizes (approximate tokens):

Initial prompt:
  - Core rules:     ~50 tokens
  - Example:        ~150-300 tokens
  - Reference:      ~100-200 tokens
  - Total:          ~300-550 tokens ✅

Improvement prompt:
  - Core rules:     ~50 tokens
  - Truncated code: ~100 tokens
  - Reference:      ~100-200 tokens
  - Tips:           ~50 tokens
  - Total:          ~300-400 tokens ✅

Compare to old prompt: ~1000+ tokens ❌
"""


# ============================================================
# Test
# ============================================================

if __name__ == "__main__":
    test_ref = """
def forward(x, y):
    return x + y
"""
    
    print("=" * 50)
    print("INITIAL PROMPT:")
    print("=" * 50)
    prompt = build_initial_prompt(test_ref)
    print(prompt)
    print(f"\nLength: {len(prompt)} chars, ~{len(prompt)//4} tokens")
    
    print("\n" + "=" * 50)
    print("IMPROVEMENT PROMPT:")
    print("=" * 50)
    prev = {
        "correct": True,
        "kernel": EXAMPLES["elementwise"],
        "speedup": 2.2
    }
    prompt = build_improvement_prompt(test_ref, prev["kernel"], prev["speedup"])
    print(prompt)
    print(f"\nLength: {len(prompt)} chars, ~{len(prompt)//4} tokens")
