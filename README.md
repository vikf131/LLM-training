# viktor-1.5B — Training a Large Language Model from Scratch

A complete, production-grade pipeline for pre-training a 1.5B parameter LLM from scratch, built as a hands-on deep learning project. This repository documents the full journey: from tokenizer training to distributed GPU training across multiple cloud configurations, including real metrics, hard-won lessons, and infrastructure decisions.

## Overview

| | |
|---|---|
| **Model** | LLaMA-style Transformer, 1.19B parameters |
| **Architecture** | 24 layers, 2048 hidden dim, 16 attention heads, GQA (4 KV heads), RoPE, SwiGLU, RMSNorm |
| **Dataset** | FineWeb-Edu 10B tokens (HuggingFace) |
| **Tokenizer** | Custom BPE, 32K vocab (SentencePiece) |
| **Framework** | PyTorch 2.4, DDP/FSDP, bfloat16 mixed precision |
| **Infrastructure** | RunPod — tested on 4×A100 SXM 80GB and 2×H200 SXM 141GB |
| **Status** | Training in progress — 3.16B / 10B tokens (31.6%) |

## Training Results

### Loss Curve (3.16B tokens)

```
Loss:  11.8 ████████████████████████████████████████████████ Step 10
        7.9 ██████████████████████████████████               Step 120
        5.6 ████████████████████████                         Step 590
        4.7 ████████████████████                             Step 3,814 (1B tokens)
        4.3 ██████████████████                               Step 12,050 (3.16B tokens)
```

### GPU Benchmarks (real data from this project)

| Configuration | Throughput | Tokens/step | Cost/hr | Notes |
|---|---|---|---|---|
| 1×A100 SXM 80GB | 17,300 tok/s | 65,536 | $1.49 | Baseline |
| 4×A100 SXM 80GB (FSDP) | 52,144 tok/s | 262,144 | $5.96 | Good scaling |
| 2×H200 SXM 141GB (DDP) | 58,100 tok/s | 262,144 | $7.00 | Best throughput |
| 2×H200 SXM 141GB (FSDP) | NaN | — | — | Numerical instability |

**Key finding:** 1×H200 ≈ 2×A100 in performance. DDP outperforms FSDP on H200 for models that fit in single-GPU memory.

## Project Structure

```
├── scripts/
│   ├── 01_setup_runpod.sh          # Environment setup (dependencies, GPU verification)
│   ├── 02_download_data.py         # Stream & tokenize dataset from HuggingFace
│   ├── 03_tokenizer_train.py       # Train custom BPE tokenizer (32K vocab)
│   ├── 04_pretrain.py              # Pre-training with DDP/FSDP + checkpoint resume
│   ├── 05_finetune.py              # LoRA fine-tuning (SFT)
│   ├── 06_evaluate.py              # Evaluation & text generation
│   └── 07_export_metrics.py        # Export metrics for dashboard
├── configs/
│   ├── model_config.yaml           # Model architecture (LLaMA 1.5B)
│   ├── pretrain_config.yaml        # Training hyperparameters
│   └── finetune_config.yaml        # LoRA fine-tuning config
└── docs/
    └── linkedin_guide.md           # Content strategy for LinkedIn posts
```

## Pipeline

### Phase 1: Tokenizer (CPU, ~15 min)
Train a custom BPE tokenizer on 500K samples from FineWeb-Edu. Vocab size 32K with special tokens for chat template.

```bash
python scripts/03_tokenizer_train.py
```

### Phase 2: Data Preparation (CPU, ~6 hours)
Stream dataset from HuggingFace, tokenize with custom tokenizer, save as .npy shards of 100M tokens each.

```bash
python scripts/02_download_data.py
```

**Cost optimization:** Run on a CPU pod ($0.06/hr) instead of GPU pod ($3+/hr). Same task, 50× cheaper.

### Phase 3: Pre-training (GPU, ~48 hours on 2×H200)
Distributed training with DDP, bfloat16 mixed precision, cosine LR schedule with warmup.

```bash
# Fresh start
torchrun --nproc_per_node=2 scripts/04_pretrain.py --config configs/pretrain_config.yaml

# Resume from checkpoint
torchrun --nproc_per_node=2 scripts/04_pretrain.py --config configs/pretrain_config.yaml --resume auto
```

### Phase 4: Fine-tuning (GPU, ~3 hours)
LoRA fine-tuning on OpenHermes 2.5 for instruction following.

```bash
python scripts/05_finetune.py --config configs/finetune_config.yaml
```

### Phase 5: Evaluation
Generate text samples and compute perplexity.

```bash
python scripts/06_evaluate.py --config configs/finetune_config.yaml
```

## Lessons Learned

These are real lessons from building this pipeline, not theoretical knowledge:

### Infrastructure & Cost
- **Match compute to workload.** Tokenizer training and data prep are CPU-bound. Running them on GPU pods wastes 50× the cost. Use CPU pods ($0.06/hr) for data work, GPU pods for training only.
- **Cloud RAM vs local RAM matters.** My 16GB PC would take hours in swap for 500K samples. RunPod's 129GB RAM did it in minutes. Sometimes paying $1 for cloud compute saves hours of local wait time.
- **Clean HuggingFace cache before S3 backup.** The `.cache` directory accumulates thousands of dataset snapshot files that block S3 sync operations.
- **Quote pip version specifiers.** `pip install torch>=2.3.0` without quotes creates junk files (`=2.3.0`) via shell redirection. Always use `"torch>=2.3.0"`.

### Training & Distributed Computing
- **Never change GPU count between checkpoint and resume with FSDP.** The state dict is sharded differently for different world sizes. Incompatible shapes cause load failures. If you must change GPU count, extract raw model weights first.
- **Never reset optimizer state without reducing learning rate.** AdamW momentum/velocity states smooth out gradients. Resetting them while keeping peak LR causes immediate gradient explosion (Loss: NaN).
- **FSDP vs DDP depends on model size and hardware.** FSDP caused numerical instability (NaN) on H200 GPUs for this 1.5B model. DDP resolved it completely. Use DDP when the model fits in single-GPU memory; reserve FSDP for 70B+ models.
- **torch.compile + FSDP requires `use_orig_params=True`.** Without it, Dynamo raises an AssertionError. Easiest fix: disable torch.compile for FSDP training.

### Hardware Insights
- **1×H200 ≈ 2×A100 in throughput.** H200's superior memory bandwidth (4.8 TB/s vs 2.0 TB/s) compensates for having half the GPUs.
- **Fewer GPUs with DDP > more GPUs with FSDP** for models that fit in memory. Less inter-GPU communication overhead, simpler debugging, more stable training.
- **GPU power draw oscillates during training.** Forward pass, backward pass, gradient sync, and optimizer step each draw different amounts of power (110W–420W on A100). This is normal.

## Hyperparameters

| Parameter | Value |
|---|---|
| Learning rate | 2×10⁻⁴ (reduced from 3×10⁻⁴ for stability) |
| Min learning rate | 3×10⁻⁵ |
| LR schedule | Cosine with linear warmup |
| Warmup tokens | 500M |
| Batch size (per GPU) | 8 |
| Gradient accumulation | 8 |
| Sequence length | 2,048 |
| Weight decay | 0.1 |
| Adam β₁, β₂ | 0.9, 0.95 |
| Gradient clipping | 0.5 |
| Precision | bfloat16 |
| Optimizer | AdamW |

## Cost Breakdown

| Phase | Configuration | Hours | Cost |
|---|---|---|---|
| Tokenizer training | CPU pod | 0.5h | $0.03 |
| Data download + tokenization | CPU pod | 6h | $0.36 |
| Pre-training (A100 run) | 4×A100 SXM | 5.3h | $31.80 |
| Pre-training (H200 run) | 2×H200 SXM | ~17h | ~$119 |
| **Total so far** | | | **~$151** |

## Roadmap

- [x] Custom BPE tokenizer (32K vocab)
- [x] Data pipeline (10B tokens, 101 shards)
- [x] Pre-training infrastructure (DDP, checkpoint resume, multi-GPU)
- [x] WandB integration for real-time monitoring
- [ ] Complete 10B token pre-training
- [ ] LoRA fine-tuning on instruction data
- [ ] GGUF export for local inference (LM Studio)
- [ ] 3B model training for scaling law comparison
- [ ] Reasoning model variant (chain-of-thought fine-tuning)

## Requirements

- Python 3.11+
- PyTorch 2.3+
- CUDA 12.1+
- GPU with 80GB+ VRAM (A100/H100/H200)

## License

MIT

## Author

Viktor Jacobik — Cloud/DevOps/Infrastructure Engineer

Training an LLM from scratch to understand AI infrastructure from the ground up.
