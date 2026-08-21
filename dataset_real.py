"""
Auto-generated dataset from real ML repositories.

Sources: diffusers, transformers, manual high-quality problems
"""

from dataclasses import dataclass
from typing import List


@dataclass
class Problem:
    id: str
    name: str
    level: int
    reference: str


# ============================================================
# Problems
# ============================================================

ALL_PROBLEMS = [
    Problem(
        id="mmdit_joint_attention",
        name="MMDiT Joint Attention",
        level=5,
        reference="""def forward(self, x: torch.Tensor, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    \"\"\"
    MMDiT Joint Attention - processes image and text jointly.
    x: (B, N, D) image tokens
    context: (B, M, D) text tokens
    \"\"\"
    B, N, D = x.shape
    M = context.shape[1]
    
    # Concatenate for joint attention
    joint = torch.cat([x, context], dim=1)  # (B, N+M, D)
    
    # QKV projection
    qkv = self.to_qkv(joint)  # (B, N+M, 3*D)
    q, k, v = qkv.chunk(3, dim=-1)
    
    # Reshape for multi-head attention
    q = q.view(B, N+M, self.heads, self.head_dim).transpose(1, 2)
    k = k.view(B, N+M, self.heads, self.head_dim).transpose(1, 2)
    v = v.view(B, N+M, self.heads, self.head_dim).transpose(1, 2)
    
    # Scaled dot-product attention
    scale = self.head_dim ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = torch.softmax(attn, dim=-1)
    out = torch.matmul(attn, v)
    
    # Reshape back
    out = out.transpose(1, 2).reshape(B, N+M, D)
    out = self.to_out(out)
    
    # Split back
    x_out, context_out = out.split([N, M], dim=1)
    return x_out, context_out
""",
    ),

    Problem(
        id="rmsnorm",
        name="RMS Normalization",
        level=3,
        reference="""def forward(self, x: torch.Tensor) -> torch.Tensor:
    \"\"\"
    Root Mean Square Layer Normalization.
    x: (B, T, D)
    \"\"\"
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + self.eps)
    return x * self.weight
""",
    ),

    Problem(
        id="rope",
        name="Rotary Position Embedding",
        level=4,
        reference="""def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    \"\"\"
    Apply Rotary Position Embedding.
    x: (B, H, T, D)
    position_ids: (B, T)
    \"\"\"
    # Get sin/cos for positions
    freqs = self.freqs[position_ids]  # (B, T, D//2)
    cos = freqs.cos().unsqueeze(1)  # (B, 1, T, D//2)
    sin = freqs.sin().unsqueeze(1)  # (B, 1, T, D//2)
    
    # Split x into pairs
    x1, x2 = x[..., ::2], x[..., 1::2]
    
    # Apply rotation
    x_rotated = torch.cat([
        x1 * cos - x2 * sin,
        x1 * sin + x2 * cos,
    ], dim=-1)
    
    return x_rotated
""",
    ),

    Problem(
        id="swiglu",
        name="SwiGLU Activation",
        level=3,
        reference="""def forward(self, x: torch.Tensor) -> torch.Tensor:
    \"\"\"
    SwiGLU activation: SiLU(xW1) * (xW2)
    x: (B, T, D)
    \"\"\"
    gate = self.gate_proj(x)
    up = self.up_proj(x)
    return self.down_proj(torch.nn.functional.silu(gate) * up)
""",
    ),

    Problem(
        id="geglu",
        name="GeGLU Activation",
        level=3,
        reference="""def forward(self, x: torch.Tensor) -> torch.Tensor:
    \"\"\"
    GeGLU activation: GELU(xW1) * (xW2)
    x: (B, T, D)
    \"\"\"
    x, gate = self.proj(x).chunk(2, dim=-1)
    return x * torch.nn.functional.gelu(gate)
""",
    ),

    Problem(
        id="sdpa",
        name="Scaled Dot-Product Attention",
        level=4,
        reference="""def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    \"\"\"
    Scaled Dot-Product Attention.
    q, k, v: (B, H, T, D)
    mask: (B, 1, T, T) optional
    \"\"\"
    scale = q.shape[-1] ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    
    if mask is not None:
        attn = attn.masked_fill(mask == 0, float('-inf'))
    
    attn = torch.softmax(attn, dim=-1)
    out = torch.matmul(attn, v)
    return out
""",
    ),

    Problem(
        id="cross_attention",
        name="Cross Attention",
        level=5,
        reference="""def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    \"\"\"
    Cross Attention.
    x: (B, N, D) query input
    context: (B, M, D) key/value input
    \"\"\"
    B, N, D = x.shape
    M = context.shape[1]
    
    q = self.to_q(x).view(B, N, self.heads, self.head_dim).transpose(1, 2)
    k = self.to_k(context).view(B, M, self.heads, self.head_dim).transpose(1, 2)
    v = self.to_v(context).view(B, M, self.heads, self.head_dim).transpose(1, 2)
    
    scale = self.head_dim ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = torch.softmax(attn, dim=-1)
    out = torch.matmul(attn, v)
    
    out = out.transpose(1, 2).reshape(B, N, D)
    return self.to_out(out)
""",
    ),

    Problem(
        id="adalayernorm",
        name="Adaptive Layer Norm",
        level=4,
        reference="""def forward(self, x: torch.Tensor, timestep_emb: torch.Tensor) -> torch.Tensor:
    \"\"\"
    Adaptive Layer Normalization for diffusion models.
    x: (B, T, D)
    timestep_emb: (B, D)
    \"\"\"
    # Get scale and shift from timestep
    scale, shift = self.silu_linear(timestep_emb).chunk(2, dim=-1)
    scale = scale.unsqueeze(1)  # (B, 1, D)
    shift = shift.unsqueeze(1)  # (B, 1, D)
    
    # Layer norm
    x = torch.nn.functional.layer_norm(x, (x.shape[-1],))
    
    # Apply adaptive scale and shift
    return x * (1 + scale) + shift
""",
    ),

    Problem(
        id="fused_add_rmsnorm",
        name="Fused Add RMSNorm",
        level=3,
        reference="""def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    \"\"\"
    Fused residual add + RMS normalization.
    x: (B, T, D)
    residual: (B, T, D)
    \"\"\"
    x = x + residual
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + self.eps)
    return x * self.weight
""",
    ),

    Problem(
        id="gqa",
        name="Grouped Query Attention",
        level=5,
        reference="""def forward(self, x: torch.Tensor) -> torch.Tensor:
    \"\"\"
    Grouped Query Attention (GQA).
    x: (B, T, D)
    n_heads: number of query heads
    n_kv_heads: number of key/value heads (< n_heads)
    \"\"\"
    B, T, D = x.shape
    
    q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
    k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)
    v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim)
    
    # Repeat KV heads to match Q heads
    n_rep = self.n_heads // self.n_kv_heads
    k = k.repeat_interleave(n_rep, dim=2)
    v = v.repeat_interleave(n_rep, dim=2)
    
    # Transpose for attention
    q = q.transpose(1, 2)  # (B, H, T, D)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    
    # Attention
    scale = self.head_dim ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = torch.softmax(attn, dim=-1)
    out = torch.matmul(attn, v)
    
    out = out.transpose(1, 2).reshape(B, T, D)
    return self.o_proj(out)
""",
    ),

    Problem(
        id="fused_attention",
        name="Fused QKV Attention",
        level=5,
        reference="""def forward(self, x: torch.Tensor) -> torch.Tensor:
    \"\"\"
    Fused QKV projection + attention.
    x: (B, T, D)
    \"\"\"
    B, T, D = x.shape
    
    # Fused QKV projection
    qkv = self.qkv_proj(x).view(B, T, 3, self.n_heads, self.head_dim)
    q, k, v = qkv.unbind(dim=2)
    
    q = q.transpose(1, 2)  # (B, H, T, D)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    
    # Scaled dot-product attention
    scale = self.head_dim ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = torch.softmax(attn, dim=-1)
    out = torch.matmul(attn, v)
    
    out = out.transpose(1, 2).reshape(B, T, D)
    return self.out_proj(out)
""",
    ),

    Problem(
        id="online_softmax",
        name="Online Softmax",
        level=3,
        reference="""def forward(self, x: torch.Tensor) -> torch.Tensor:
    \"\"\"
    Numerically stable softmax using online algorithm.
    x: (B, T, D)
    \"\"\"
    # Subtract max for numerical stability
    x_max = x.max(dim=-1, keepdim=True).values
    x = x - x_max
    exp_x = torch.exp(x)
    return exp_x / exp_x.sum(dim=-1, keepdim=True)
""",
    ),

    Problem(
        id="pos_embed_2d",
        name="2D Position Embedding",
        level=3,
        reference="""def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    \"\"\"
    Add 2D positional embedding.
    x: (B, H*W, D)
    \"\"\"
    pos_h = self.pos_embed_h[:height]  # (H, D//2)
    pos_w = self.pos_embed_w[:width]   # (W, D//2)
    
    # Create 2D grid
    pos = torch.cat([
        pos_h.unsqueeze(1).expand(-1, width, -1),
        pos_w.unsqueeze(0).expand(height, -1, -1),
    ], dim=-1)  # (H, W, D)
    
    pos = pos.reshape(1, height * width, -1)  # (1, H*W, D)
    return x + pos
""",
    ),

]


def get_problems_by_difficulty(min_level: int = 2, max_level: int = 5) -> List[Problem]:
    return [p for p in ALL_PROBLEMS if min_level <= p.level <= max_level]


print(f"Loaded {len(ALL_PROBLEMS)} problems")