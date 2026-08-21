#!/usr/bin/env python3
"""
Scrape real PyTorch operations from popular ML repositories.

Sources:
- diffusers (MMDiT, SDXL, Flux attention)
- transformers (attention mechanisms)
- timm (vision ops)

Usage:
    # Clone repos first
    git clone https://github.com/huggingface/diffusers.git
    git clone https://github.com/huggingface/transformers.git

    # Run scraper (from repo root)
    python scripts/debug/scrape_problems.py --output src/kernel_rft/dataset_real.py
"""

import os
import re
import ast
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class ScrapedProblem:
    id: str
    name: str
    level: int
    reference: str
    source_file: str
    source_class: str


# ============================================================
# AST Parser for PyTorch forward functions
# ============================================================

class ForwardExtractor(ast.NodeVisitor):
    """Extract forward methods from PyTorch modules."""
    
    def __init__(self, source_code: str, filepath: str):
        self.source_code = source_code
        self.source_lines = source_code.split('\n')
        self.filepath = filepath
        self.problems = []
        
    def visit_ClassDef(self, node):
        """Visit class definitions looking for nn.Module subclasses."""
        
        # Check if it's a Module subclass
        is_module = any(
            (isinstance(base, ast.Attribute) and base.attr == 'Module') or
            (isinstance(base, ast.Name) and base.id in ['Module', 'nn.Module'])
            for base in node.bases
        )
        
        if not is_module:
            self.generic_visit(node)
            return
        
        # Find forward method
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name == 'forward':
                self._extract_forward(node.name, item)
        
        self.generic_visit(node)
    
    def _extract_forward(self, class_name: str, forward_node: ast.FunctionDef):
        """Extract forward method as a problem."""
        
        # Get source lines for forward method
        start_line = forward_node.lineno - 1
        end_line = forward_node.end_lineno
        
        forward_source = '\n'.join(self.source_lines[start_line:end_line])
        
        # Skip if too short or too long
        line_count = end_line - start_line
        if line_count < 3 or line_count > 50:
            return
        
        # Skip if contains unsupported ops
        unsupported = ['conv1d', 'conv2d', 'conv3d', 'lstm', 'gru', 'rnn', 
                       'embedding', 'dropout', 'batchnorm', 'groupnorm']
        forward_lower = forward_source.lower()
        if any(op in forward_lower for op in unsupported):
            return
        
        # Determine difficulty
        level = self._estimate_difficulty(forward_source)
        
        # Create problem
        problem = ScrapedProblem(
            id=f"{class_name.lower()}_{hash(forward_source) % 10000:04d}",
            name=class_name,
            level=level,
            reference=forward_source,
            source_file=self.filepath,
            source_class=class_name,
        )
        
        self.problems.append(problem)
    
    def _estimate_difficulty(self, code: str) -> int:
        """Estimate problem difficulty based on operations."""
        
        code_lower = code.lower()
        
        # L5: Complex attention, flash attention
        if 'attention' in code_lower and 'softmax' in code_lower:
            return 5
        
        # L4: Matrix ops, reductions with reshapes
        if any(op in code_lower for op in ['matmul', 'bmm', 'einsum', 'linear']):
            return 4
        
        # L3: Reductions, normalizations
        if any(op in code_lower for op in ['softmax', 'layernorm', 'sum', 'mean', 'norm']):
            return 3
        
        # L2: Simple elementwise
        return 2


def parse_python_file(filepath: Path) -> List[ScrapedProblem]:
    """Parse a Python file and extract forward methods."""
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            source = f.read()
        
        tree = ast.parse(source)
        extractor = ForwardExtractor(source, str(filepath))
        extractor.visit(tree)
        
        return extractor.problems
    
    except Exception as e:
        print(f"  Error parsing {filepath}: {e}")
        return []


# ============================================================
# Diffusers Scraper
# ============================================================

DIFFUSERS_TARGETS = [
    "src/diffusers/models/attention.py",
    "src/diffusers/models/attention_processor.py",
    "src/diffusers/models/embeddings.py",
    "src/diffusers/models/normalization.py",
    "src/diffusers/models/activations.py",
    "src/diffusers/models/transformers/transformer_2d.py",
    "src/diffusers/models/transformers/transformer_flux.py",
    "src/diffusers/models/transformers/transformer_sd3.py",
    "src/diffusers/models/unets/unet_2d_blocks.py",
]


def scrape_diffusers(diffusers_path: Path) -> List[ScrapedProblem]:
    """Scrape problems from diffusers repo."""
    
    problems = []
    
    for target in DIFFUSERS_TARGETS:
        filepath = diffusers_path / target
        if filepath.exists():
            print(f"  Parsing {target}...")
            problems.extend(parse_python_file(filepath))
        else:
            print(f"  Not found: {target}")
    
    return problems


# ============================================================
# Transformers Scraper
# ============================================================

TRANSFORMERS_TARGETS = [
    "src/transformers/models/llama/modeling_llama.py",
    "src/transformers/models/mistral/modeling_mistral.py",
    "src/transformers/models/qwen2/modeling_qwen2.py",
    "src/transformers/models/gemma/modeling_gemma.py",
]


def scrape_transformers(transformers_path: Path) -> List[ScrapedProblem]:
    """Scrape problems from transformers repo."""
    
    problems = []
    
    for target in TRANSFORMERS_TARGETS:
        filepath = transformers_path / target
        if filepath.exists():
            print(f"  Parsing {target}...")
            problems.extend(parse_python_file(filepath))
        else:
            print(f"  Not found: {target}")
    
    return problems


# ============================================================
# Manual High-Quality Problems (MMDiT, Flux, etc.)
# ============================================================

MANUAL_PROBLEMS = [
    # MMDiT Joint Attention
    ScrapedProblem(
        id="mmdit_joint_attention",
        name="MMDiT Joint Attention",
        level=5,
        reference='''def forward(self, x: torch.Tensor, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    MMDiT Joint Attention - processes image and text jointly.
    x: (B, N, D) image tokens
    context: (B, M, D) text tokens
    """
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
''',
        source_file="manual",
        source_class="JointAttention",
    ),
    
    # RMSNorm (from Llama)
    ScrapedProblem(
        id="rmsnorm",
        name="RMS Normalization",
        level=3,
        reference='''def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    Root Mean Square Layer Normalization.
    x: (B, T, D)
    """
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + self.eps)
    return x * self.weight
''',
        source_file="manual",
        source_class="RMSNorm",
    ),
    
    # Rotary Position Embedding
    ScrapedProblem(
        id="rope",
        name="Rotary Position Embedding",
        level=4,
        reference='''def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """
    Apply Rotary Position Embedding.
    x: (B, H, T, D)
    position_ids: (B, T)
    """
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
''',
        source_file="manual",
        source_class="RotaryEmbedding",
    ),
    
    # SwiGLU (from Llama MLP)
    ScrapedProblem(
        id="swiglu",
        name="SwiGLU Activation",
        level=3,
        reference='''def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    SwiGLU activation: SiLU(xW1) * (xW2)
    x: (B, T, D)
    """
    gate = self.gate_proj(x)
    up = self.up_proj(x)
    return self.down_proj(torch.nn.functional.silu(gate) * up)
''',
        source_file="manual",
        source_class="SwiGLU",
    ),
    
    # GeGLU (from some models)
    ScrapedProblem(
        id="geglu",
        name="GeGLU Activation",
        level=3,
        reference='''def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    GeGLU activation: GELU(xW1) * (xW2)
    x: (B, T, D)
    """
    x, gate = self.proj(x).chunk(2, dim=-1)
    return x * torch.nn.functional.gelu(gate)
''',
        source_file="manual",
        source_class="GeGLU",
    ),
    
    # Scaled Dot-Product Attention
    ScrapedProblem(
        id="sdpa",
        name="Scaled Dot-Product Attention",
        level=4,
        reference='''def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """
    Scaled Dot-Product Attention.
    q, k, v: (B, H, T, D)
    mask: (B, 1, T, T) optional
    """
    scale = q.shape[-1] ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    
    if mask is not None:
        attn = attn.masked_fill(mask == 0, float('-inf'))
    
    attn = torch.softmax(attn, dim=-1)
    out = torch.matmul(attn, v)
    return out
''',
        source_file="manual",
        source_class="ScaledDotProductAttention",
    ),
    
    # Cross Attention
    ScrapedProblem(
        id="cross_attention",
        name="Cross Attention",
        level=5,
        reference='''def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    """
    Cross Attention.
    x: (B, N, D) query input
    context: (B, M, D) key/value input
    """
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
''',
        source_file="manual",
        source_class="CrossAttention",
    ),
    
    # AdaLayerNorm (for diffusion)
    ScrapedProblem(
        id="adalayernorm",
        name="Adaptive Layer Norm",
        level=4,
        reference='''def forward(self, x: torch.Tensor, timestep_emb: torch.Tensor) -> torch.Tensor:
    """
    Adaptive Layer Normalization for diffusion models.
    x: (B, T, D)
    timestep_emb: (B, D)
    """
    # Get scale and shift from timestep
    scale, shift = self.silu_linear(timestep_emb).chunk(2, dim=-1)
    scale = scale.unsqueeze(1)  # (B, 1, D)
    shift = shift.unsqueeze(1)  # (B, 1, D)
    
    # Layer norm
    x = torch.nn.functional.layer_norm(x, (x.shape[-1],))
    
    # Apply adaptive scale and shift
    return x * (1 + scale) + shift
''',
        source_file="manual",
        source_class="AdaLayerNorm",
    ),
    
    # Fused Add + RMSNorm (common pattern)
    ScrapedProblem(
        id="fused_add_rmsnorm",
        name="Fused Add RMSNorm",
        level=3,
        reference='''def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """
    Fused residual add + RMS normalization.
    x: (B, T, D)
    residual: (B, T, D)
    """
    x = x + residual
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + self.eps)
    return x * self.weight
''',
        source_file="manual",
        source_class="FusedAddRMSNorm",
    ),
    
    # Grouped Query Attention (GQA)
    ScrapedProblem(
        id="gqa",
        name="Grouped Query Attention",
        level=5,
        reference='''def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    Grouped Query Attention (GQA).
    x: (B, T, D)
    n_heads: number of query heads
    n_kv_heads: number of key/value heads (< n_heads)
    """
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
''',
        source_file="manual",
        source_class="GroupedQueryAttention",
    ),

    # FlashAttention-style fused (without actual flash)
    ScrapedProblem(
        id="fused_attention",
        name="Fused QKV Attention",
        level=5,
        reference='''def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    Fused QKV projection + attention.
    x: (B, T, D)
    """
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
''',
        source_file="manual",
        source_class="FusedAttention",
    ),
    
    # Online Softmax (numerically stable)
    ScrapedProblem(
        id="online_softmax",
        name="Online Softmax",
        level=3,
        reference='''def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    Numerically stable softmax using online algorithm.
    x: (B, T, D)
    """
    # Subtract max for numerical stability
    x_max = x.max(dim=-1, keepdim=True).values
    x = x - x_max
    exp_x = torch.exp(x)
    return exp_x / exp_x.sum(dim=-1, keepdim=True)
''',
        source_file="manual",
        source_class="OnlineSoftmax",
    ),
    
    # 2D Position Embedding (for vision)
    ScrapedProblem(
        id="pos_embed_2d",
        name="2D Position Embedding",
        level=3,
        reference='''def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """
    Add 2D positional embedding.
    x: (B, H*W, D)
    """
    pos_h = self.pos_embed_h[:height]  # (H, D//2)
    pos_w = self.pos_embed_w[:width]   # (W, D//2)
    
    # Create 2D grid
    pos = torch.cat([
        pos_h.unsqueeze(1).expand(-1, width, -1),
        pos_w.unsqueeze(0).expand(height, -1, -1),
    ], dim=-1)  # (H, W, D)
    
    pos = pos.reshape(1, height * width, -1)  # (1, H*W, D)
    return x + pos
''',
        source_file="manual",
        source_class="PositionEmbedding2D",
    ),
]


# ============================================================
# Output Generator
# ============================================================

def generate_dataset_file(problems: List[ScrapedProblem], output_path: str):
    """Generate Python dataset file."""
    
    lines = [
        '"""',
        'Auto-generated dataset from real ML repositories.',
        '',
        'Sources: diffusers, transformers, manual high-quality problems',
        '"""',
        '',
        'from dataclasses import dataclass',
        'from typing import List',
        '',
        '',
        '@dataclass',
        'class Problem:',
        '    id: str',
        '    name: str',
        '    level: int',
        '    reference: str',
        '',
        '',
        '# ============================================================',
        '# Problems',
        '# ============================================================',
        '',
        'ALL_PROBLEMS = [',
    ]
    
    for p in problems:
        # Escape the reference code
        ref_escaped = p.reference.replace('\\', '\\\\').replace('"""', '\\"\\"\\"')
        
        lines.append(f'    Problem(')
        lines.append(f'        id="{p.id}",')
        lines.append(f'        name="{p.name}",')
        lines.append(f'        level={p.level},')
        lines.append(f'        reference="""{ref_escaped}""",')
        lines.append(f'    ),')
        lines.append('')
    
    lines.append(']')
    lines.append('')
    
    # Helper functions
    lines.extend([
        '',
        'def get_problems_by_difficulty(min_level: int = 2, max_level: int = 5) -> List[Problem]:',
        '    return [p for p in ALL_PROBLEMS if min_level <= p.level <= max_level]',
        '',
        '',
        f'print(f"Loaded {{len(ALL_PROBLEMS)}} problems")',
    ])
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    
    print(f"\nGenerated {output_path} with {len(problems)} problems")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--diffusers', type=str, default='./diffusers',
                       help='Path to diffusers repo')
    parser.add_argument('--transformers', type=str, default='./transformers', 
                       help='Path to transformers repo')
    parser.add_argument('--output', type=str, default='src/kernel_rft/dataset_real.py',
                       help='Output file')
    parser.add_argument('--manual-only', action='store_true',
                       help='Only use manual problems (no scraping)')
    args = parser.parse_args()
    
    all_problems = []
    
    # Add manual high-quality problems
    print("Adding manual problems...")
    all_problems.extend(MANUAL_PROBLEMS)
    print(f"  Added {len(MANUAL_PROBLEMS)} manual problems")
    
    if not args.manual_only:
        # Scrape diffusers
        diffusers_path = Path(args.diffusers)
        if diffusers_path.exists():
            print(f"\nScraping diffusers from {diffusers_path}...")
            diffusers_problems = scrape_diffusers(diffusers_path)
            all_problems.extend(diffusers_problems)
            print(f"  Found {len(diffusers_problems)} problems")
        else:
            print(f"\nDiffusers not found at {diffusers_path}")
            print("  Run: git clone https://github.com/huggingface/diffusers.git")
        
        # Scrape transformers
        transformers_path = Path(args.transformers)
        if transformers_path.exists():
            print(f"\nScraping transformers from {transformers_path}...")
            transformers_problems = scrape_transformers(transformers_path)
            all_problems.extend(transformers_problems)
            print(f"  Found {len(transformers_problems)} problems")
        else:
            print(f"\nTransformers not found at {transformers_path}")
            print("  Run: git clone https://github.com/huggingface/transformers.git")
    
    # Generate output
    print(f"\nTotal: {len(all_problems)} problems")
    generate_dataset_file(all_problems, args.output)


if __name__ == "__main__":
    main()
