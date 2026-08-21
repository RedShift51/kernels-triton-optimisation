#!/bin/bash
# Kernel RFT Phase 1 - Setup Script
# Tested on: Ubuntu 22.04/24.04, CUDA 12.1-12.8

set -e

echo "======================================"
echo "KERNEL RFT PHASE 1 - SETUP"
echo "======================================"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if running as root
if [ "$EUID" -eq 0 ]; then
    echo -e "${YELLOW}Warning: Running as root. Consider using a regular user.${NC}"
fi

# Check CUDA
echo ""
echo "Checking CUDA installation..."
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')
    echo -e "${GREEN}✓ CUDA found: version $CUDA_VERSION${NC}"
else
    echo -e "${RED}✗ CUDA not found. Please install CUDA 12.1-12.8${NC}"
    exit 1
fi

# Check nvidia-smi
echo ""
echo "Checking GPU..."
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
    GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -n1)
    echo -e "${GREEN}✓ GPU found: $GPU_NAME ($GPU_MEM)${NC}"
else
    echo -e "${RED}✗ nvidia-smi not found${NC}"
    exit 1
fi

# Create conda environment if conda is available
echo ""
echo "Setting up Python environment..."

if command -v conda &> /dev/null; then
    echo "Conda found. Creating environment..."
    
    # Check if environment exists
    if conda env list | grep -q "kernel-rft"; then
        echo -e "${YELLOW}Environment 'kernel-rft' already exists.${NC}"
        read -p "Recreate it? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            conda env remove -n kernel-rft -y
            conda create -n kernel-rft python=3.11 -y
        fi
    else
        conda create -n kernel-rft python=3.11 -y
    fi
    
    echo ""
    echo -e "${YELLOW}Activating environment...${NC}"
    echo "Run: conda activate kernel-rft"
    
    # Can't activate in script, but we can use conda run
    PYTHON_CMD="conda run -n kernel-rft python"
    PIP_CMD="conda run -n kernel-rft pip"
else
    echo "Conda not found. Using system Python..."
    PYTHON_CMD="python3"
    PIP_CMD="pip3"
    
    # Check Python version
    PY_VERSION=$($PYTHON_CMD --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
    if [[ "$PY_VERSION" < "3.10" ]]; then
        echo -e "${RED}✗ Python 3.10+ required (found $PY_VERSION)${NC}"
        exit 1
    fi
fi

# Install PyTorch
echo ""
echo "Installing PyTorch 2.9.1 with CUDA 12.8..."
$PIP_CMD install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128

# Install requirements
echo ""
echo "Installing requirements..."
$PIP_CMD install -r requirements.txt

# Install this repo as an editable package so `kernel_rft` is importable
# from scripts/train/ and scripts/debug/ regardless of cwd
echo ""
echo "Installing kernel_rft package (editable)..."
$PIP_CMD install -e .

# Install flash-attn (optional but recommended)
echo ""
echo "Installing Flash Attention..."
$PIP_CMD install flash-attn --no-build-isolation || {
    echo -e "${YELLOW}⚠ Flash Attention installation failed (optional)${NC}"
    echo "  You can try: pip install flash-attn --no-build-isolation"
}

# Verify installation
echo ""
echo "Verifying installation..."
$PYTHON_CMD scripts/debug/test_setup.py

echo ""
echo "======================================"
echo "SETUP COMPLETE"
echo "======================================"
echo ""
echo "Next steps:"
echo "  1. Activate environment: conda activate kernel-rft"
echo "  2. Run quick test: python scripts/train/main.py --debug"
echo "  3. Run full training: python scripts/train/main.py"
echo ""
