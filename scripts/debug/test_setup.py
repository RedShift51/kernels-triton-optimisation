#!/usr/bin/env python3
"""
Verify that the environment is properly set up for Kernel RFT training.
"""

import sys
import os


def check_python_version():
    """Check Python version is 3.10+"""
    version = sys.version_info
    if version.major == 3 and version.minor >= 10:
        print(f"✓ Python version: {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"✗ Python version: {version.major}.{version.minor}.{version.micro} (need 3.10+)")
        return False


def check_cuda():
    """Check CUDA availability"""
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            cuda_version = torch.version.cuda
            print(f"✓ CUDA available: True")
            print(f"✓ GPU: {device_name}")
            print(f"✓ CUDA version: {cuda_version}")
            
            # Check memory
            total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"✓ GPU Memory: {total_mem:.1f} GB")
            
            return True
        else:
            print("✗ CUDA available: False")
            return False
    except ImportError:
        print("✗ PyTorch not installed")
        return False


def check_pytorch():
    """Check PyTorch version"""
    try:
        import torch
        print(f"✓ PyTorch version: {torch.__version__}")
        return True
    except ImportError:
        print("✗ PyTorch not installed")
        return False


def check_triton():
    """Check Triton installation"""
    try:
        import triton
        print(f"✓ Triton version: {triton.__version__}")
        return True
    except ImportError:
        print("✗ Triton not installed")
        return False


def check_transformers():
    """Check Transformers installation"""
    try:
        import transformers
        print(f"✓ Transformers version: {transformers.__version__}")
        return True
    except ImportError:
        print("✗ Transformers not installed")
        return False


def check_peft():
    """Check PEFT (LoRA) installation"""
    try:
        import peft
        print(f"✓ PEFT version: {peft.__version__}")
        return True
    except ImportError:
        print("✗ PEFT not installed")
        return False


def check_flash_attention():
    """Check Flash Attention installation"""
    try:
        import flash_attn
        print(f"✓ Flash Attention version: {flash_attn.__version__}")
        return True
    except ImportError:
        print("⚠ Flash Attention not installed (optional but recommended)")
        return True  # Not critical


def check_project_files():
    """Check that all project files exist"""
    required_files = [
        "scripts/train/main.py",
        "configs/config.yaml",
        "src/kernel_rft/model.py",
        "src/kernel_rft/evaluator.py",
        "src/kernel_rft/trainer.py",
        "src/kernel_rft/dataset.py",
        "requirements.txt",
    ]

    missing = []
    for f in required_files:
        if os.path.exists(f):
            pass
        else:
            missing.append(f)
    
    if not missing:
        print(f"✓ All project files present")
        return True
    else:
        print(f"✗ Missing files: {', '.join(missing)}")
        return False


def check_imports():
    """Check that all project modules can be imported (requires `pip install -e .`)"""
    try:
        from kernel_rft.model import ModelManager, PromptBuilder
        from kernel_rft.evaluator import KernelEvaluator, EvalResult
        from kernel_rft.trainer import IterativeRFTTrainer, TrainingConfig
        from kernel_rft.dataset import ALL_PROBLEMS, Problem
        print("✓ All project modules import successfully")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False


def test_simple_kernel():
    """Test that we can compile and run a simple Triton kernel"""
    try:
        import torch
        import triton
        import triton.language as tl
        
        @triton.jit
        def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            y = tl.load(y_ptr + offsets, mask=mask)
            output = x + y
            tl.store(output_ptr + offsets, output, mask=mask)
        
        # Test
        n = 1024
        x = torch.randn(n, device='cuda')
        y = torch.randn(n, device='cuda')
        output = torch.empty_like(x)
        
        grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']),)
        add_kernel[grid](x, y, output, n, BLOCK_SIZE=256)
        
        # Verify
        expected = x + y
        if torch.allclose(output, expected):
            print("✓ Triton kernel compilation and execution works")
            return True
        else:
            print("✗ Triton kernel output mismatch")
            return False
    except Exception as e:
        print(f"✗ Triton kernel test failed: {e}")
        return False


def estimate_memory_requirements():
    """Estimate if GPU has enough memory"""
    try:
        import torch
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        
        # Qwen3-Coder-Next: ~10GB for model, ~5GB for LoRA training
        required_mem = 20  # GB, conservative estimate
        
        if total_mem >= required_mem:
            print(f"✓ GPU memory sufficient ({total_mem:.0f}GB >= {required_mem}GB required)")
            return True
        else:
            print(f"⚠ GPU memory may be insufficient ({total_mem:.0f}GB < {required_mem}GB recommended)")
            print("  Consider using a smaller model or reducing batch size")
            return True  # Warning only
    except:
        return True


def main():
    print("=" * 60)
    print("KERNEL RFT - SETUP VERIFICATION")
    print("=" * 60)
    print()
    
    checks = [
        ("Python Version", check_python_version),
        ("CUDA", check_cuda),
        ("PyTorch", check_pytorch),
        ("Triton", check_triton),
        ("Transformers", check_transformers),
        ("PEFT (LoRA)", check_peft),
        ("Flash Attention", check_flash_attention),
        ("Project Files", check_project_files),
        ("Project Imports", check_imports),
        ("Triton Kernel Test", test_simple_kernel),
        ("Memory Requirements", estimate_memory_requirements),
    ]
    
    results = []
    for name, check_fn in checks:
        print(f"\n--- {name} ---")
        try:
            result = check_fn()
            results.append((name, result))
        except Exception as e:
            print(f"✗ Error: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    for name, result in results:
        status = "✓" if result else "✗"
        print(f"  {status} {name}")
    
    print()
    if passed == total:
        print(f"All checks passed ({passed}/{total})!")
        print("\nYou're ready to run:")
        print("  python scripts/train/main.py --debug  # Quick test")
        print("  python scripts/train/main.py          # Full training")
        return 0
    else:
        print(f"Some checks failed ({passed}/{total})")
        print("\nPlease fix the issues above before training.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
