#!/bin/bash
# =============================================================================
# 01_setup_runpod.sh — Setup completo do ambiente RunPod
# =============================================================================

set -uo pipefail

echo "============================================"
echo "LLM Training Pipeline — Setup RunPod"
echo "============================================"

# --- System updates ---
echo "[1/6] Atualizando sistema..."
apt-get update -qq 2>/dev/null || true
apt-get install -y -qq htop tmux 2>/dev/null || true

# --- Python deps ---
echo "[2/6] Instalando dependencias Python..."
pip install --quiet --upgrade pip
pip install --quiet \
    "torch>=2.3.0" \
    "transformers>=4.44.0" \
    "datasets>=2.20.0" \
    "accelerate>=0.33.0" \
    "peft>=0.12.0" \
    "bitsandbytes>=0.43.0" \
    "sentencepiece>=0.2.0" \
    "tokenizers>=0.19.0" \
    "wandb>=0.17.0" \
    "trl>=0.9.0" \
    safetensors \
    pyyaml \
    tqdm \
    numpy \
    pandas

pip install --quiet flash-attn --no-build-isolation 2>/dev/null || echo "Flash Attention nao instalou (fallback pra SDPA)"

# --- Git LFS ---
echo "[3/6] Configurando Git LFS..."
git lfs install 2>/dev/null || echo "Git LFS nao disponivel (ok, nao e critico)"

# --- WandB setup ---
echo "[4/6] Configurando Weights & Biases..."
echo "Execute: wandb login <SEU_API_KEY>"

# --- Workspace ---
echo "[5/6] Criando workspace..."
mkdir -p /workspace/llm-pipeline/{data,checkpoints,tokenizer,logs,metrics,exports}

# --- Verificacao GPU ---
echo "[6/6] Verificando GPU..."
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA disponivel: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        mem = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f'  GPU {i}: {name} ({mem:.1f} GB)')
    print(f'Flash Attention: ', end='')
    try:
        from flash_attn import flash_attn_func
        print('Disponivel')
    except:
        print('Nao disponivel (fallback pra SDPA)')
"

echo ""
echo "============================================"
echo "Setup completo!"
echo "============================================"