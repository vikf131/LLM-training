"""
05_finetune.py — Fine-tuning com LoRA/QLoRA
=============================================
Aplica SFT (Supervised Fine-Tuning) no modelo pré-treinado
usando LoRA pra eficiência de memória.
"""

import os
import json
import argparse
from pathlib import Path
from datetime import datetime

import yaml
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    LlamaForCausalLM,
    LlamaConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


def load_base_model(config):
    """Carrega modelo do checkpoint de pre-training."""
    ft_cfg = config["finetuning"]
    ckpt_dir = Path(ft_cfg["base_model_path"])
    
    # Encontrar último checkpoint
    ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"Nenhum checkpoint em {ckpt_dir}")
    
    latest_ckpt = ckpts[-1]
    print(f"📦 Carregando checkpoint: {latest_ckpt}")
    
    # Carregar model config
    model_config_path = Path("configs/model_config.yaml")
    with open(model_config_path) as f:
        model_cfg = yaml.safe_load(f)["model"]
    
    # Reconstruir modelo
    llama_config = LlamaConfig(
        hidden_size=model_cfg["hidden_size"],
        intermediate_size=model_cfg["intermediate_size"],
        num_hidden_layers=model_cfg["num_hidden_layers"],
        num_attention_heads=model_cfg["num_attention_heads"],
        num_key_value_heads=model_cfg["num_key_value_heads"],
        max_position_embeddings=model_cfg["max_position_embeddings"],
        vocab_size=model_cfg["vocab_size"],
        rms_norm_eps=model_cfg["rms_norm_eps"],
        rope_theta=model_cfg["rope_theta"],
    )
    
    model = LlamaForCausalLM(llama_config)
    
    # Carregar weights
    checkpoint = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    print(f"✅ Modelo carregado (step {checkpoint['step']}, "
          f"{checkpoint['tokens_processed']:,} tokens)")
    
    return model


def prepare_dataset(config):
    """Prepara dataset de instrução pra SFT."""
    ft_cfg = config["finetuning"]
    
    print(f"📥 Carregando dataset {ft_cfg['dataset']}...")
    ds = load_dataset(ft_cfg["dataset"], split="train")
    
    # Limitar samples
    max_samples = ft_cfg.get("max_samples", len(ds))
    if max_samples < len(ds):
        ds = ds.shuffle(seed=42).select(range(max_samples))
    
    print(f"   {len(ds):,} samples carregados")
    
    # Formatar pra chat
    chat_template = ft_cfg["chat_template"]
    
    def format_sample(sample):
        conversations = sample.get("conversations", [])
        
        text_parts = []
        system_msg = ""
        
        for msg in conversations:
            role = msg.get("from", msg.get("role", ""))
            content = msg.get("value", msg.get("content", ""))
            
            if role in ("system",):
                system_msg = content
            elif role in ("human", "user"):
                if system_msg:
                    text_parts.append(f"<|system|>{system_msg}<|end_of_turn|>")
                    system_msg = ""
                text_parts.append(f"<|user|>{content}<|end_of_turn|>")
            elif role in ("gpt", "assistant"):
                text_parts.append(f"<|assistant|>{content}<|end_of_turn|>")
        
        return {"text": "\n".join(text_parts)}
    
    ds = ds.map(format_sample, remove_columns=ds.column_names)
    
    return ds


def main(config_path: str):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    ft_cfg = config["finetuning"]
    
    # --- Modelo ---
    model = load_base_model(config)
    
    # --- LoRA ---
    print("🔧 Aplicando LoRA...")
    lora_cfg = ft_cfg["lora"]
    
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
        bias=lora_cfg["bias"],
        task_type=TaskType.CAUSAL_LM,
    )
    
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    # --- Tokenizer ---
    # Usar tokenizer treinado ou fallback
    tokenizer_path = ft_cfg["tokenizer_path"]
    if os.path.exists(tokenizer_path):
        from transformers import PreTrainedTokenizerFast
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=tokenizer_path,
            eos_token="<|endoftext|>",
            pad_token="<|padding|>",
            bos_token="<|begin_of_text|>",
        )
    else:
        print("⚠️  Usando GPT-2 tokenizer como fallback")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token
    
    # --- Dataset ---
    dataset = prepare_dataset(config)
    
    # --- Training args ---
    output_dir = ft_cfg["output_dir"]
    
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=ft_cfg["num_epochs"],
        per_device_train_batch_size=ft_cfg["batch_size"],
        gradient_accumulation_steps=ft_cfg["gradient_accumulation_steps"],
        learning_rate=ft_cfg["learning_rate"],
        weight_decay=ft_cfg["weight_decay"],
        warmup_ratio=ft_cfg["warmup_ratio"],
        lr_scheduler_type=ft_cfg["lr_scheduler"],
        bf16=True,
        logging_steps=ft_cfg["logging_steps"],
        save_strategy=ft_cfg["save_strategy"],
        save_steps=ft_cfg["save_steps"],
        save_total_limit=ft_cfg["save_total_limit"],
        max_seq_length=ft_cfg["max_length"],
        report_to="wandb" if HAS_WANDB and ft_cfg.get("wandb", {}).get("enabled") else "none",
        run_name=ft_cfg.get("wandb", {}).get("name", "sft-run"),
        gradient_checkpointing=True,
        optim="adamw_torch",
    )
    
    # --- WandB ---
    if HAS_WANDB and ft_cfg.get("wandb", {}).get("enabled"):
        wandb.init(
            project=ft_cfg["wandb"]["project"],
            name=ft_cfg["wandb"]["name"],
            tags=ft_cfg["wandb"]["tags"],
        )
    
    # --- Trainer ---
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    
    # --- Train ---
    print("🚀 Iniciando fine-tuning...")
    train_result = trainer.train()
    
    # --- Save ---
    print("💾 Salvando modelo fine-tuned...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Salvar métricas
    metrics = train_result.metrics
    metrics["total_tokens_pretrained"] = "from_checkpoint"
    
    metrics_file = Path(ft_cfg["log_dir"]) / "finetune_metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✅ Fine-tuning completo!")
    print(f"   Modelo salvo em: {output_dir}")
    print(f"   Métricas em: {metrics_file}")
    print(f"   Train loss: {metrics.get('train_loss', 'N/A')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/finetune_config.yaml")
    args = parser.parse_args()
    main(args.config)
