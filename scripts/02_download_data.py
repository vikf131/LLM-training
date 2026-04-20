"""
02_download_data.py — Download e preparação do dataset
=====================================================
Usa FineWeb-Edu (HuggingFace) — dataset curado de alta qualidade.
Faz streaming pra não estourar disco, salva em shards tokenizados.
"""

import os
import json
import argparse
from pathlib import Path
from tqdm import tqdm

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

# =============================================================================
# Config
# =============================================================================
DEFAULT_DATASET = "HuggingFaceFW/fineweb-edu"
DEFAULT_SUBSET = "sample-10BT"  # 10B tokens — bom pra budget baixo
DEFAULT_OUTPUT = "/workspace/llm-pipeline/data"
DEFAULT_TOKENIZER = "/workspace/llm-pipeline/tokenizer/tokenizer.json"
SHARD_SIZE = 100_000_000  # ~100M tokens por shard


def download_and_tokenize(
    dataset_name: str,
    subset: str,
    output_dir: str,
    tokenizer_path: str,
    max_tokens: int = None,
    seq_length: int = 2048,
):
    """Download dataset via streaming e tokeniza em shards .npy."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # --- Carregar tokenizer ---
    if os.path.exists(tokenizer_path):
        print(f"📦 Carregando tokenizer de {tokenizer_path}")
        tokenizer = Tokenizer.from_file(tokenizer_path)
    else:
        print("⚠️  Tokenizer não encontrado. Rode 03_tokenizer_train.py primeiro.")
        print("   Usando fallback: GPT-2 tokenizer")
        from transformers import AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained("gpt2")
        tokenizer = None
        encode_fn = lambda text: hf_tok.encode(text)
    
    if tokenizer:
        encode_fn = lambda text: tokenizer.encode(text).ids

    # --- Stream dataset ---
    print(f"📥 Baixando {dataset_name}/{subset} (streaming)...")
    ds = load_dataset(dataset_name, subset, split="train", streaming=True)

    all_tokens = []
    shard_idx = 0
    total_tokens = 0
    
    pbar = tqdm(desc="Tokenizando", unit=" tokens")

    for sample in ds:
        text = sample.get("text", "")
        if not text.strip():
            continue
        
        tokens = encode_fn(text)
        all_tokens.extend(tokens)
        total_tokens += len(tokens)
        pbar.update(len(tokens))

        # Salvar shard quando atingir tamanho
        while len(all_tokens) >= SHARD_SIZE:
            shard_data = np.array(all_tokens[:SHARD_SIZE], dtype=np.uint16)
            shard_file = output_path / f"shard_{shard_idx:04d}.npy"
            np.save(shard_file, shard_data)
            print(f"\n💾 Shard {shard_idx} salvo: {shard_file} ({SHARD_SIZE:,} tokens)")
            all_tokens = all_tokens[SHARD_SIZE:]
            shard_idx += 1

        # Check max tokens
        if max_tokens and total_tokens >= max_tokens:
            print(f"\n🎯 Atingiu limite de {max_tokens:,} tokens")
            break

    # Salvar último shard
    if all_tokens:
        shard_data = np.array(all_tokens, dtype=np.uint16)
        shard_file = output_path / f"shard_{shard_idx:04d}.npy"
        np.save(shard_file, shard_data)
        print(f"💾 Shard final {shard_idx}: {len(all_tokens):,} tokens")

    pbar.close()

    # --- Salvar metadata ---
    metadata = {
        "dataset": dataset_name,
        "subset": subset,
        "total_tokens": total_tokens,
        "num_shards": shard_idx + 1,
        "shard_size": SHARD_SIZE,
        "seq_length": seq_length,
        "dtype": "uint16",
    }
    
    meta_file = output_path / "metadata.json"
    with open(meta_file, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n✅ Dataset preparado!")
    print(f"   Total: {total_tokens:,} tokens em {shard_idx + 1} shards")
    print(f"   Metadata: {meta_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download e tokeniza dataset")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--subset", default=DEFAULT_SUBSET)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Limite de tokens (None = sem limite)")
    parser.add_argument("--seq-length", type=int, default=2048)
    
    args = parser.parse_args()
    
    download_and_tokenize(
        dataset_name=args.dataset,
        subset=args.subset,
        output_dir=args.output,
        tokenizer_path=args.tokenizer,
        max_tokens=args.max_tokens,
        seq_length=args.seq_length,
    )
