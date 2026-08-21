"""
Model loading utilities for Qwen3-Coder.
Handles model loading, LoRA setup, and generation.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel
from typing import Optional, Dict, Any, List
from pathlib import Path
import json


class ModelManager:
    """
    Manages model loading, LoRA setup, and generation.
    Optimized for 1x H100 80GB.
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Coder-Next",
        torch_dtype: str = "bfloat16",
        device_map: str = "cuda",
        trust_remote_code: bool = True,
        attn_implementation: str = "flash_attention_2",
        lora_config: Optional[Dict[str, Any]] = None,
    ):
        self.model_name = model_name
        self.torch_dtype = getattr(torch, torch_dtype)
        self.device_map = device_map
        self.trust_remote_code = trust_remote_code
        self.attn_implementation = attn_implementation
        self.lora_config = lora_config
        
        self.model = None
        self.tokenizer = None
        self.is_loaded = False
    
    def load(self):
        """Load model and tokenizer."""
        print(f"Loading model: {self.model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=self.torch_dtype,  # Use 'dtype' instead of deprecated 'torch_dtype'
            device_map=self.device_map,
            trust_remote_code=self.trust_remote_code,
            attn_implementation=self.attn_implementation,
        )
        
        print(f"Model loaded. Memory: {torch.cuda.memory_allocated()/1e9:.2f}GB")
        
        # Apply LoRA if configured
        if self.lora_config is not None:
            self._apply_lora()
        
        self.is_loaded = True
        return self
    
    def _apply_lora(self):
        """Apply LoRA adapters."""
        print("Applying LoRA...")
        
        lora_cfg = LoraConfig(
            r=self.lora_config.get("r", 32),
            lora_alpha=self.lora_config.get("lora_alpha", 64),
            target_modules=self.lora_config.get("target_modules", [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ]),
            lora_dropout=self.lora_config.get("lora_dropout", 0.05),
            bias=self.lora_config.get("bias", "none"),
            task_type=self.lora_config.get("task_type", "CAUSAL_LM"),
        )
        
        self.model = get_peft_model(self.model, lora_cfg)
        self.model.print_trainable_parameters()
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 2048,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 40,
        num_return_sequences: int = 1,
        do_sample: bool = True,
    ) -> List[str]:
        """Generate completions for a prompt."""
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=8192,
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                num_return_sequences=num_return_sequences,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Decode and extract completions (remove prompt)
        prompt_len = inputs["input_ids"].shape[1]
        completions = []
        
        for output in outputs:
            completion = self.tokenizer.decode(
                output[prompt_len:],
                skip_special_tokens=True
            )
            completions.append(completion)
        
        return completions
    
    def generate_batch(
        self,
        prompts: List[str],
        **kwargs
    ) -> List[List[str]]:
        """Generate completions for multiple prompts."""
        all_completions = []
        
        for prompt in prompts:
            completions = self.generate(prompt, **kwargs)
            all_completions.append(completions)
        
        return all_completions
    
    def save_checkpoint(self, output_dir: str, round_idx: int):
        """Save model checkpoint."""
        save_path = Path(output_dir) / f"checkpoint-round-{round_idx}"
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save LoRA weights
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        
        print(f"Checkpoint saved to {save_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        print(f"Loading checkpoint from {checkpoint_path}")
        
        # Load base model
        self.load()
        
        # Load LoRA weights
        self.model = PeftModel.from_pretrained(
            self.model,
            checkpoint_path,
        )
        
        print("Checkpoint loaded.")
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current GPU memory usage in GB."""
        return {
            "allocated": torch.cuda.memory_allocated() / 1e9,
            "reserved": torch.cuda.memory_reserved() / 1e9,
            "max_allocated": torch.cuda.max_memory_allocated() / 1e9,
        }


class PromptBuilder:
    """Builds prompts for kernel generation."""
    
    TRITON_EXAMPLE = '''
# EXAMPLE - Vector Addition in Triton:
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

# EXAMPLE - ReLU in Triton:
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

    SYSTEM_PROMPT = f"""You are an expert GPU kernel engineer specializing in Triton kernels.

CRITICAL RULES:
1. There is NO tl.relu(). Use: tl.where(x > 0, x, 0.0)
2. There is NO tl.sigmoid(). Use: 1.0 / (1.0 + tl.exp(-x))
3. BLOCK_SIZE must be a kernel parameter with type tl.constexpr
4. The main function MUST be named exactly `forward`
5. Do NOT use tl.* functions outside @triton.jit kernels
6. Always output COMPLETE, RUNNABLE code - no placeholders!

{TRITON_EXAMPLE}"""

    INITIAL_TEMPLATE = """{system_prompt}

Now convert this PyTorch code to Triton. Output COMPLETE code only, no explanations:

```python
{reference}
```

```python
import torch
import triton
import triton.language as tl

"""

    IMPROVEMENT_TEMPLATE = """{system_prompt}

Improve this Triton kernel. Current speedup: {speedup:.2f}x

Original PyTorch:
```python
{reference}
```

Current Triton:
```python
{current_kernel}
```

Write improved COMPLETE code:
```python
import torch
import triton
import triton.language as tl

"""

    @classmethod
    def build_initial_prompt(cls, reference: str) -> str:
        """Build prompt for initial kernel generation."""
        return cls.INITIAL_TEMPLATE.format(
            system_prompt=cls.SYSTEM_PROMPT,
            reference=reference.strip()
        )
    
    @classmethod
    def build_improvement_prompt(
        cls, 
        reference: str,
        current_kernel: str,
        speedup: float
    ) -> str:
        """Build prompt for kernel improvement."""
        return cls.IMPROVEMENT_TEMPLATE.format(
            system_prompt=cls.SYSTEM_PROMPT,
            reference=reference.strip(),
            current_kernel=current_kernel.strip(),
            speedup=speedup
        )


def extract_code_from_completion(completion: str) -> str:
    """Extract Python code from model completion."""
    
    # Try to find code block
    if "```python" in completion:
        parts = completion.split("```python")
        if len(parts) > 1:
            code = parts[1].split("```")[0]
            return code.strip()
    
    if "```" in completion:
        parts = completion.split("```")
        if len(parts) > 1:
            code = parts[1]
            if code.startswith("python"):
                code = code[6:]
            return code.strip()
    
    # No code block, return as-is (assume it's all code)
    return completion.strip()


if __name__ == "__main__":
    # Test model loading
    print("Testing model manager...")
    
    manager = ModelManager(
        model_name="Qwen/Qwen2.5-Coder-7B-Instruct",  # Smaller model for testing
        lora_config={
            "r": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        }
    )
    
    manager.load()
    
    print("\nMemory usage:")
    for k, v in manager.get_memory_usage().items():
        print(f"  {k}: {v:.2f} GB")
    
    # Test generation
    prompt = PromptBuilder.build_initial_prompt("""
import torch

def forward(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x)
""")
    
    print("\nGenerating...")
    completions = manager.generate(prompt, max_new_tokens=512, num_return_sequences=1)
    
    print("\nCompletion:")
    print(completions[0][:500] + "...")
