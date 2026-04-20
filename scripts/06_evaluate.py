"""
06_evaluate.py — Avaliação do modelo treinado
===============================================
Gera métricas de avaliação, exemplos de geração,
e compara base vs fine-tuned.
"""

import os
import json
import argparse
from pathlib import Path
from datetime import datetime

import yaml
import torch
from transformers import (
    LlamaForCausalLM,
    LlamaConfig,
    PreTrainedTokenizerFast,
    AutoTokenizer,
)
from peft import PeftModel


def load_tokenizer(tokenizer_path):
    """Carrega tokenizer."""
    if os.path.exists(tokenizer_path):
        return PreTrainedTokenizerFast(
            tokenizer_file=tokenizer_path,
            eos_token="<|endoftext|>",
            pad_token="<|padding|>",
            bos_token="<|begin_of_text|>",
        )
    else:
        tok = AutoTokenizer.from_pretrained("gpt2")
        tok.pad_token = tok.eos_token
        return tok


def generate_text(model, tokenizer, prompt, max_new_tokens=256, temperature=0.7, top_p=0.9):
    """Gera texto a partir de um prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated


def evaluate_perplexity(model, tokenizer, texts, max_length=512):
    """Calcula perplexity em conjunto de textos."""
    total_loss = 0
    total_tokens = 0
    
    model.eval()
    
    for text in texts:
        inputs = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item() * inputs["input_ids"].shape[1]
            total_tokens += inputs["input_ids"].shape[1]
    
    avg_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    
    return {"avg_loss": round(avg_loss, 4), "perplexity": round(perplexity, 2)}


def main(config_path: str):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    ft_cfg = config["finetuning"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- Tokenizer ---
    tokenizer = load_tokenizer(ft_cfg["tokenizer_path"])
    
    # --- Carregar modelo fine-tuned ---
    print("📦 Carregando modelo fine-tuned...")
    output_dir = ft_cfg["output_dir"]
    
    # Carregar base + LoRA
    model_config_path = Path("configs/model_config.yaml")
    with open(model_config_path) as f:
        model_cfg = yaml.safe_load(f)["model"]
    
    llama_config = LlamaConfig(
        hidden_size=model_cfg["hidden_size"],
        intermediate_size=model_cfg["intermediate_size"],
        num_hidden_layers=model_cfg["num_hidden_layers"],
        num_attention_heads=model_cfg["num_attention_heads"],
        num_key_value_heads=model_cfg["num_key_value_heads"],
        max_position_embeddings=model_cfg["max_position_embeddings"],
        vocab_size=model_cfg["vocab_size"],
    )
    
    base_model = LlamaForCausalLM(llama_config)
    
    # Carregar weights do pre-training
    ckpt_dir = Path(ft_cfg["base_model_path"])
    ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"))
    if ckpts:
        checkpoint = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
        base_model.load_state_dict(checkpoint["model_state_dict"])
    
    # Aplicar LoRA
    model = PeftModel.from_pretrained(base_model, output_dir)
    model = model.merge_and_unload()
    model = model.to(device)
    model.eval()
    
    print("✅ Modelo carregado")
    
    # --- Testes de geração ---
    test_prompts = [
        # Completion (pre-training capability)
        "The theory of relativity states that",
        "In computer science, a binary tree is",
        "def fibonacci(n):\n",
        
        # Instruction following (fine-tuning capability)
        "<|user|>Explain quantum computing in simple terms.<|end_of_turn|>\n<|assistant|>",
        "<|user|>Write a Python function to reverse a linked list.<|end_of_turn|>\n<|assistant|>",
        "<|user|>What are the benefits of containerization with Docker?<|end_of_turn|>\n<|assistant|>",
    ]
    
    print("\n" + "=" * 60)
    print("📝 Testes de Geração")
    print("=" * 60)
    
    generations = []
    for prompt in test_prompts:
        print(f"\n--- Prompt: {prompt[:60]}...")
        output = generate_text(model, tokenizer, prompt, max_new_tokens=200)
        print(f"--- Output: {output[:300]}...")
        generations.append({
            "prompt": prompt,
            "output": output[:500],
            "timestamp": datetime.now().isoformat(),
        })
    
    # --- Perplexity ---
    print("\n" + "=" * 60)
    print("📊 Avaliação de Perplexity")
    print("=" * 60)
    
    eval_texts = [
        "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
        "The Python programming language was created by Guido van Rossum and first released in 1991.",
        "Kubernetes is an open-source container orchestration platform designed to automate deployment.",
        "Climate change refers to long-term shifts in global temperatures and weather patterns.",
        "The human genome contains approximately 3 billion base pairs of DNA.",
    ]
    
    ppl_results = evaluate_perplexity(model, tokenizer, eval_texts)
    print(f"   Average loss: {ppl_results['avg_loss']}")
    print(f"   Perplexity:   {ppl_results['perplexity']}")
    
    # --- Salvar resultados ---
    eval_results = {
        "timestamp": datetime.now().isoformat(),
        "model": "viktor-1.5b-finetuned",
        "perplexity": ppl_results,
        "generations": generations,
        "config": {
            "lora_rank": ft_cfg["lora"]["r"],
            "dataset": ft_cfg["dataset"],
            "max_samples": ft_cfg.get("max_samples"),
        },
    }
    
    results_file = Path(ft_cfg["log_dir"]) / "eval_results.json"
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, "w") as f:
        json.dump(eval_results, f, indent=2)
    
    print(f"\n✅ Resultados salvos em {results_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/finetune_config.yaml")
    args = parser.parse_args()
    main(args.config)
