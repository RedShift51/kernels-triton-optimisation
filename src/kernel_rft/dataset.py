"""
Production Dataset for DiT Kernel Optimization.

TARGET MODELS:
==============
1. Flux.1 (12B params):
   hidden=3072, heads=24, head_dim=128
   intermediate=12288, layers=57
   MLP: GeGLU
   
2. Z-Image (6.15B params):
   hidden=3840, heads=32, head_dim=120
   intermediate=10240, layers=30
   MLP: SwiGLU
   
3. Qwen-Image (20B params):
   hidden=12288, heads=24, head_dim=512 (!)
   intermediate=49152, layers=60
   MLP: SwiGLU

H100 MEMORY CONSTRAINTS:
========================
- Qwen-Image tensors are HUGE (hidden=12288)
- Use smaller batch/seq for Qwen tasks
- Flux/Z-Image: batch=2, seq=1024
- Qwen-Image: batch=1, seq=512
"""

from dataclasses import dataclass
from typing import List


@dataclass
class Problem:
    id: str
    difficulty: int  # 2-5
    category: str
    description: str
    reference: str


# ============================================================
# MODEL CONFIGURATIONS
# ============================================================

# FLUX.1
FLUX_HIDDEN = 3072
FLUX_HEADS = 24
FLUX_HEAD_DIM = 128  # 3072 / 24
FLUX_INTERMEDIATE = 3072 * 4  # 12288

# Z-IMAGE
ZIMG_HIDDEN = 3840
ZIMG_HEADS = 32
ZIMG_HEAD_DIM = 120  # 3840 / 32
ZIMG_INTERMEDIATE = 10240

# QWEN-IMAGE (20B MMDiT)
QWEN_HIDDEN = 12288
QWEN_HEADS = 24
QWEN_HEAD_DIM = 512  # 12288 / 24 = 512 (!)
QWEN_INTERMEDIATE = 12288 * 4  # 49152


# ============================================================
# Level 1: Super Simple Ops (warmup fundamentals)
# ============================================================

LEVEL_1_PROBLEMS = [
    Problem(
        id="mul",
        difficulty=1,
        category="elementwise",
        description="Element-wise multiplication",
        reference=f"""
import torch

def forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x * y

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
y = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="relu",
        difficulty=1,
        category="activation",
        description="ReLU activation",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x)

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="sigmoid",
        difficulty=1,
        category="activation",
        description="Sigmoid activation",
        reference=f"""
import torch

def forward(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="tanh",
        difficulty=1,
        category="activation",
        description="Tanh activation",
        reference=f"""
import torch

def forward(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x)

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="exp",
        difficulty=1,
        category="elementwise",
        description="Exponential",
        reference=f"""
import torch

def forward(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(x)

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16) * 0.1  # small values
"""
    ),
    Problem(
        id="sum_reduce",
        difficulty=1,
        category="reduction",
        description="Sum reduction over last dim",
        reference=f"""
import torch

def forward(x: torch.Tensor) -> torch.Tensor:
    return x.sum(dim=-1)

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="mean_reduce",
        difficulty=1,
        category="reduction",
        description="Mean reduction over last dim",
        reference=f"""
import torch

def forward(x: torch.Tensor) -> torch.Tensor:
    return x.mean(dim=-1)

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="max_reduce",
        difficulty=1,
        category="reduction",
        description="Max reduction over last dim",
        reference=f"""
import torch

def forward(x: torch.Tensor) -> torch.Tensor:
    return x.max(dim=-1).values

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
]


# ============================================================
# Level 2: Basic Ops (warmup - DiT-relevant only)
# ============================================================

LEVEL_2_PROBLEMS = [
    Problem(
        id="silu",
        difficulty=2,
        category="activation",
        description="SiLU/Swish activation (SwiGLU gate)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)

# Flux size
x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="silu_qwen",
        difficulty=2,
        category="activation",
        description="SiLU for Qwen-Image (larger hidden)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)

# Qwen-Image size (smaller batch/seq due to memory)
x = torch.randn(1, 512, {QWEN_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="add_residual",
        difficulty=2,
        category="elementwise",
        description="Residual connection",
        reference=f"""
import torch

def forward(x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return x + residual

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
residual = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="scale_shift",
        difficulty=2,
        category="elementwise",
        description="Scale and shift (AdaLN core op)",
        reference=f"""
import torch

def forward(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    # x: (B, T, D), scale/shift: (B, D)
    return x * scale.unsqueeze(1) + shift.unsqueeze(1)

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
scale = torch.randn(2, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
shift = torch.randn(2, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="gelu_approx",
        difficulty=2,
        category="activation",
        description="GELU approximation (GeGLU gate)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate='tanh')

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
]


# ============================================================
# Level 3: Normalizations (core DiT ops)
# ============================================================

LEVEL_3_PROBLEMS = [
    Problem(
        id="rmsnorm",
        difficulty=3,
        category="normalization",
        description="RMS Normalization (Z-Image, Qwen)",
        reference=f"""
import torch

def forward(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return x * weight

# Z-Image dimensions
x = torch.randn(2, 1024, {ZIMG_HIDDEN}, device='cuda', dtype=torch.bfloat16)
weight = torch.randn({ZIMG_HIDDEN}, device='cuda', dtype=torch.bfloat16)
eps = 1e-6
"""
    ),
    Problem(
        id="rmsnorm_qwen",
        difficulty=3,
        category="normalization",
        description="RMS Normalization (Qwen-Image)",
        reference=f"""
import torch

def forward(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return x * weight

# Qwen-Image dimensions (smaller batch due to size)
x = torch.randn(1, 512, {QWEN_HIDDEN}, device='cuda', dtype=torch.bfloat16)
weight = torch.randn({QWEN_HIDDEN}, device='cuda', dtype=torch.bfloat16)
eps = 1e-6
"""
    ),
    Problem(
        id="layernorm",
        difficulty=3,
        category="normalization",
        description="Layer Normalization (Flux)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
weight = torch.randn({FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
bias = torch.randn({FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
eps = 1e-5
"""
    ),
    Problem(
        id="softmax",
        difficulty=3,
        category="activation",
        description="Softmax for attention (Flux)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor) -> torch.Tensor:
    return F.softmax(x, dim=-1)

# Attention scores: (batch, heads, seq, seq)
x = torch.randn(2, {FLUX_HEADS}, 512, 512, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="softmax_qwen",
        difficulty=3,
        category="activation",
        description="Softmax for attention (Qwen-Image)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor) -> torch.Tensor:
    return F.softmax(x, dim=-1)

# Qwen attention scores: smaller seq due to memory
x = torch.randn(1, {QWEN_HEADS}, 256, 256, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="online_softmax",
        difficulty=3,
        category="activation",
        description="Numerically stable online softmax (Flash style)",
        reference=f"""
import torch

def forward(x: torch.Tensor) -> torch.Tensor:
    x_max = x.max(dim=-1, keepdim=True).values
    x = x - x_max
    exp_x = torch.exp(x)
    return exp_x / exp_x.sum(dim=-1, keepdim=True)

x = torch.randn(2, {FLUX_HEADS}, 512, 512, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="l2_norm",
        difficulty=3,
        category="normalization",
        description="L2 normalization (QK-norm)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, p=2, dim=-1)

# Per-head normalization: (batch, heads, seq, head_dim)
x = torch.randn(2, {FLUX_HEADS}, 512, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="l2_norm_qwen",
        difficulty=3,
        category="normalization",
        description="L2 normalization (QK-norm for Qwen, head_dim=512)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, p=2, dim=-1)

# Qwen: (batch, heads, seq, head_dim=512)
x = torch.randn(1, {QWEN_HEADS}, 256, {QWEN_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="fused_add_rmsnorm",
        difficulty=3,
        category="fused",
        description="Fused residual add + RMSNorm",
        reference=f"""
import torch

def forward(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x + residual
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return x * weight

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
residual = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
weight = torch.randn({FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
eps = 1e-6
"""
    ),
    Problem(
        id="fused_add_layernorm",
        difficulty=3,
        category="fused",
        description="Fused residual add + LayerNorm (Flux)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x + residual
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
residual = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
weight = torch.randn({FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
bias = torch.randn({FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
eps = 1e-5
"""
    ),
]


# ============================================================
# Level 4: MLP & AdaLN (DiT core components)
# ============================================================

LEVEL_4_PROBLEMS = [
    Problem(
        id="linear",
        difficulty=4,
        category="linear",
        description="Linear projection (Flux)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return F.linear(x, weight, bias)

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
weight = torch.randn({FLUX_HIDDEN}, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
bias = torch.randn({FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="linear_qwen",
        difficulty=4,
        category="linear",
        description="Linear projection (Qwen-Image)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(x, weight)

# Qwen: smaller batch, no bias typical
x = torch.randn(1, 512, {QWEN_HIDDEN}, device='cuda', dtype=torch.bfloat16)
weight = torch.randn({QWEN_HIDDEN}, {QWEN_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="bmm",
        difficulty=4,
        category="linear",
        description="Batch matrix multiplication Q @ K^T (Flux)",
        reference=f"""
import torch

def forward(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return torch.bmm(q, k.transpose(-2, -1))

# Flux attention: (B*H, T, head_dim)
q = torch.randn({2 * FLUX_HEADS}, 512, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
k = torch.randn({2 * FLUX_HEADS}, 512, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="bmm_qwen",
        difficulty=4,
        category="linear",
        description="Batch matrix multiplication Q @ K^T (Qwen, head_dim=512)",
        reference=f"""
import torch

def forward(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return torch.bmm(q, k.transpose(-2, -1))

# Qwen attention: (B*H, T, head_dim=512) - large head_dim!
q = torch.randn({1 * QWEN_HEADS}, 256, {QWEN_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
k = torch.randn({1 * QWEN_HEADS}, 256, {QWEN_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="geglu",
        difficulty=4,
        category="mlp",
        description="GeGLU activation (Flux MLP)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, w_gate_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    # Fused gate+up projection, then split
    hidden = F.linear(x, w_gate_up)
    gate, up = hidden.chunk(2, dim=-1)
    hidden = F.gelu(gate, approximate='tanh') * up
    return F.linear(hidden, w_down)

# Flux MLP: hidden -> 2*intermediate -> hidden
x = torch.randn(2, 512, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
w_gate_up = torch.randn({FLUX_INTERMEDIATE * 2}, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
w_down = torch.randn({FLUX_HIDDEN}, {FLUX_INTERMEDIATE}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="swiglu",
        difficulty=4,
        category="mlp",
        description="SwiGLU activation (Z-Image/Qwen MLP)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    gate = F.silu(F.linear(x, w_gate))
    up = F.linear(x, w_up)
    return F.linear(gate * up, w_down)

# Z-Image MLP
x = torch.randn(2, 512, {ZIMG_HIDDEN}, device='cuda', dtype=torch.bfloat16)
w_gate = torch.randn({ZIMG_INTERMEDIATE}, {ZIMG_HIDDEN}, device='cuda', dtype=torch.bfloat16)
w_up = torch.randn({ZIMG_INTERMEDIATE}, {ZIMG_HIDDEN}, device='cuda', dtype=torch.bfloat16)
w_down = torch.randn({ZIMG_HIDDEN}, {ZIMG_INTERMEDIATE}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="rope",
        difficulty=4,
        category="embedding",
        description="Rotary Position Embedding (Flux/Z-Image)",
        reference=f"""
import torch

def forward(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D) - apply rotation to pairs
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos = cos.view(1, 1, cos.shape[0], cos.shape[1])
    sin = sin.view(1, 1, sin.shape[0], sin.shape[1])
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack([out1, out2], dim=-1).flatten(-2)

x = torch.randn(2, {FLUX_HEADS}, 512, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
cos = torch.randn(512, {FLUX_HEAD_DIM // 2}, device='cuda', dtype=torch.bfloat16)
sin = torch.randn(512, {FLUX_HEAD_DIM // 2}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="rope_qwen",
        difficulty=4,
        category="embedding",
        description="Rotary Position Embedding (Qwen, head_dim=512)",
        reference=f"""
import torch

def forward(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D=512)
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos = cos.view(1, 1, cos.shape[0], cos.shape[1])
    sin = sin.view(1, 1, sin.shape[0], sin.shape[1])
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack([out1, out2], dim=-1).flatten(-2)

# Qwen: head_dim=512!
x = torch.randn(1, {QWEN_HEADS}, 256, {QWEN_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
cos = torch.randn(256, {QWEN_HEAD_DIM // 2}, device='cuda', dtype=torch.bfloat16)
sin = torch.randn(256, {QWEN_HEAD_DIM // 2}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="adaln",
        difficulty=4,
        category="normalization",
        description="Adaptive LayerNorm (DiT conditioning)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    # x: (B, T, D), scale/shift: (B, D) from timestep MLP
    x = F.layer_norm(x, (x.shape[-1],))
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
scale = torch.randn(2, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
shift = torch.randn(2, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="adaln_zero",
        difficulty=4,
        category="normalization",
        description="AdaLN-Zero with gate (DiT final layer)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    x = F.layer_norm(x, (x.shape[-1],))
    x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    return x * gate.unsqueeze(1)

x = torch.randn(2, 1024, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
scale = torch.randn(2, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
shift = torch.randn(2, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
gate = torch.randn(2, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="qk_norm",
        difficulty=4,
        category="normalization",
        description="QK Normalization (stabilizes attention)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(q: torch.Tensor, k: torch.Tensor) -> tuple:
    q = F.normalize(q, p=2, dim=-1)
    k = F.normalize(k, p=2, dim=-1)
    return q, k

q = torch.randn(2, {FLUX_HEADS}, 512, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
k = torch.randn(2, {FLUX_HEADS}, 512, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
"""
    ),
]


# ============================================================
# Level 5: Attention (complete blocks)
# ============================================================

LEVEL_5_PROBLEMS = [
    Problem(
        id="sdpa",
        difficulty=5,
        category="attention",
        description="Scaled Dot-Product Attention (Flux)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scale = q.shape[-1] ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = F.softmax(attn, dim=-1)
    return torch.matmul(attn, v)

# Flux: (B, H, T, head_dim)
q = torch.randn(2, {FLUX_HEADS}, 256, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
k = torch.randn(2, {FLUX_HEADS}, 256, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
v = torch.randn(2, {FLUX_HEADS}, 256, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="sdpa_qwen",
        difficulty=5,
        category="attention",
        description="Scaled Dot-Product Attention (Qwen, head_dim=512)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scale = q.shape[-1] ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = F.softmax(attn, dim=-1)
    return torch.matmul(attn, v)

# Qwen: (B, H, T, head_dim=512)
q = torch.randn(1, {QWEN_HEADS}, 128, {QWEN_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
k = torch.randn(1, {QWEN_HEADS}, 128, {QWEN_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
v = torch.randn(1, {QWEN_HEADS}, 128, {QWEN_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="cross_attention",
        difficulty=5,
        category="attention",
        description="Cross Attention (text→image, Flux)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # q: image queries, k/v: text keys/values
    scale = q.shape[-1] ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = F.softmax(attn, dim=-1)
    return torch.matmul(attn, v)

# Image: 1024 tokens, Text: 256 tokens
q = torch.randn(2, {FLUX_HEADS}, 1024, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
k = torch.randn(2, {FLUX_HEADS}, 256, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
v = torch.randn(2, {FLUX_HEADS}, 256, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="gqa",
        difficulty=5,
        category="attention",
        description="Grouped Query Attention (Qwen2 style)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_kv_heads: int) -> torch.Tensor:
    # q: (B, num_heads, T, D), k/v: (B, num_kv_heads, T, D)
    # Repeat k/v to match q heads
    num_heads = q.shape[1]
    num_groups = num_heads // num_kv_heads
    k = k.repeat_interleave(num_groups, dim=1)
    v = v.repeat_interleave(num_groups, dim=1)
    
    scale = q.shape[-1] ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = F.softmax(attn, dim=-1)
    return torch.matmul(attn, v)

# 24 query heads, 8 kv heads (3x groups)
q = torch.randn(1, 24, 256, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
k = torch.randn(1, 8, 256, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
v = torch.randn(1, 8, 256, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
num_kv_heads = 8
"""
    ),
    Problem(
        id="fused_qkv_proj",
        difficulty=5,
        category="attention",
        description="Fused QKV projection (Flux)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, w_qkv: torch.Tensor) -> tuple:
    B, T, D = x.shape
    H = {FLUX_HEADS}
    head_dim = D // H
    
    qkv = F.linear(x, w_qkv).view(B, T, 3, H, head_dim)
    q, k, v = qkv.unbind(dim=2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    return q, k, v

x = torch.randn(2, 512, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
w_qkv = torch.randn({FLUX_HIDDEN * 3}, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="attention_out_proj",
        difficulty=5,
        category="attention",
        description="Attention output projection with reshape",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(attn_out: torch.Tensor, w_out: torch.Tensor) -> torch.Tensor:
    # attn_out: (B, H, T, head_dim) -> (B, T, D) -> project
    B, H, T, head_dim = attn_out.shape
    out = attn_out.transpose(1, 2).reshape(B, T, H * head_dim)
    return F.linear(out, w_out)

attn_out = torch.randn(2, {FLUX_HEADS}, 512, {FLUX_HEAD_DIM}, device='cuda', dtype=torch.bfloat16)
w_out = torch.randn({FLUX_HIDDEN}, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
    Problem(
        id="joint_attention",
        difficulty=5,
        category="attention",
        description="Joint Attention (image + text in one, Flux double-stream)",
        reference=f"""
import torch
import torch.nn.functional as F

def forward(x_img: torch.Tensor, x_txt: torch.Tensor, 
            w_q: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor) -> tuple:
    B = x_img.shape[0]
    H = {FLUX_HEADS}
    head_dim = {FLUX_HEAD_DIM}
    
    # Concat image + text
    x = torch.cat([x_img, x_txt], dim=1)  # (B, T_img+T_txt, D)
    
    # Project
    q = F.linear(x, w_q).view(B, -1, H, head_dim).transpose(1, 2)
    k = F.linear(x, w_k).view(B, -1, H, head_dim).transpose(1, 2)
    v = F.linear(x, w_v).view(B, -1, H, head_dim).transpose(1, 2)
    
    # Joint attention
    scale = head_dim ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = F.softmax(attn, dim=-1)
    out = torch.matmul(attn, v)
    
    out = out.transpose(1, 2).reshape(B, -1, H * head_dim)
    
    # Split back
    T_img = x_img.shape[1]
    return out[:, :T_img], out[:, T_img:]

# Image: 512 tokens, Text: 128 tokens
x_img = torch.randn(2, 512, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
x_txt = torch.randn(2, 128, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
w_q = torch.randn({FLUX_HIDDEN}, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
w_k = torch.randn({FLUX_HIDDEN}, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
w_v = torch.randn({FLUX_HIDDEN}, {FLUX_HIDDEN}, device='cuda', dtype=torch.bfloat16)
"""
    ),
]


# ============================================================
# Combine all problems
# ============================================================

ALL_PROBLEMS = LEVEL_1_PROBLEMS + LEVEL_2_PROBLEMS + LEVEL_3_PROBLEMS + LEVEL_4_PROBLEMS + LEVEL_5_PROBLEMS


def get_problems_by_difficulty(min_level: int = 1, max_level: int = 5) -> List[Problem]:
    """Get problems filtered by difficulty level."""
    return [p for p in ALL_PROBLEMS if min_level <= p.difficulty <= max_level]


def get_problems_by_category(category: str) -> List[Problem]:
    """Get problems filtered by category."""
    return [p for p in ALL_PROBLEMS if p.category == category]


def get_problems_by_model(model: str) -> List[Problem]:
    """Get problems for specific model."""
    model = model.lower()
    if model == "qwen":
        return [p for p in ALL_PROBLEMS if "qwen" in p.id.lower()]
    elif model == "flux":
        return [p for p in ALL_PROBLEMS if "qwen" not in p.id.lower() and "zimg" not in p.id.lower()]
    elif model == "zimg" or model == "z-image":
        return [p for p in ALL_PROBLEMS if "zimg" in p.id.lower() or "swiglu" in p.id.lower()]
    return ALL_PROBLEMS


# Print summary
if __name__ == "__main__":
    print("=" * 60)
    print("DiT Kernel Dataset")
    print("=" * 60)
    
    print(f"\nModel configurations:")
    print(f"  Flux:       hidden={FLUX_HIDDEN}, heads={FLUX_HEADS}, head_dim={FLUX_HEAD_DIM}")
    print(f"  Z-Image:    hidden={ZIMG_HIDDEN}, heads={ZIMG_HEADS}, head_dim={ZIMG_HEAD_DIM}")
    print(f"  Qwen-Image: hidden={QWEN_HIDDEN}, heads={QWEN_HEADS}, head_dim={QWEN_HEAD_DIM}")
    
    print(f"\nTotal problems: {len(ALL_PROBLEMS)}")
    for level in [2, 3, 4, 5]:
        problems = [p for p in ALL_PROBLEMS if p.difficulty == level]
        print(f"  Level {level}: {len(problems)}")
        for p in problems:
            qwen_tag = " [QWEN]" if "qwen" in p.id else ""
            print(f"    - {p.id}{qwen_tag}")
    
    print(f"\nQwen-specific problems:")
    qwen_problems = [p for p in ALL_PROBLEMS if "qwen" in p.id.lower()]
    for p in qwen_problems:
        print(f"  - {p.id}: {p.description}")
