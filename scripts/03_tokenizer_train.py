"""
03_tokenizer_train.py — Treinar tokenizer BPE customizado
==========================================================
Treina um tokenizer SentencePiece/BPE no subset do dataset.
Vocab size: 32K (bom equilíbrio entre cobertura e eficiência).
"""

import os
import argparse
from pathlib import Path
from datasets import load_dataset
from tokenizers import (
    Tokenizer,
    models,
    trainers,
    pre_tokenizers,
    decoders,
    processors,
)


def train_tokenizer(
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    subset: str = "sample-10BT",
    vocab_size: int = 32_000,
    output_dir: str = "/workspace/llm-pipeline/tokenizer",
    num_samples: int = 500_000,
):
    """Treina BPE tokenizer em subset do dataset."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"📦 Carregando {num_samples:,} samples de {dataset_name}/{subset}...")
    ds = load_dataset(dataset_name, subset, split="train", streaming=True)

    # Coletar textos pra treinar o tokenizer
    texts = []
    for i, sample in enumerate(ds):
        if i >= num_samples:
            break
        text = sample.get("text", "")
        if text.strip():
            texts.append(text)
    
    print(f"   Coletados {len(texts):,} textos")

    # --- Configurar tokenizer BPE ---
    print(f"🔧 Treinando BPE tokenizer (vocab_size={vocab_size:,})...")
    
    tokenizer = Tokenizer(models.BPE())
    
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    # Special tokens
    special_tokens = [
        "<|endoftext|>",
        "<|padding|>",
        "<|begin_of_text|>",
        "<|end_of_turn|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
    ]

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        min_frequency=2,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    # --- Treinar ---
    def batch_iterator(batch_size=1000):
        for i in range(0, len(texts), batch_size):
            yield texts[i : i + batch_size]

    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)

    # --- Salvar ---
    tokenizer_file = output_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_file))

    # --- Testar ---
    print(f"\n✅ Tokenizer salvo em {tokenizer_file}")
    print(f"   Vocab size: {tokenizer.get_vocab_size():,}")
    
    test_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is transforming the world.",
        "def hello_world():\n    print('Hello, World!')",
        "O aprendizado de máquina está transformando o mundo.",
    ]
    
    print(f"\n📝 Teste de tokenização:")
    for text in test_texts:
        encoded = tokenizer.encode(text)
        tokens = encoded.tokens
        print(f"   Input:  {text}")
        print(f"   Tokens: {len(tokens)} → {tokens[:10]}{'...' if len(tokens) > 10 else ''}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--subset", default="sample-10BT")
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--output", default="/workspace/llm-pipeline/tokenizer")
    parser.add_argument("--num-samples", type=int, default=500_000)
    
    args = parser.parse_args()
    train_tokenizer(
        dataset_name=args.dataset,
        subset=args.subset,
        vocab_size=args.vocab_size,
        output_dir=args.output,
        num_samples=args.num_samples,
    )
