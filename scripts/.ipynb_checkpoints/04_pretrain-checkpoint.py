"""
04_pretrain.py — Pre-training LLM 1.5B do zero (v3 com resume)
"""

import os
import sys
import json
import math
import time
import argparse
from pathlib import Path
from datetime import datetime
from contextlib import nullcontext

import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision

from transformers import LlamaConfig, LlamaForCausalLM

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


class ShardedTokenDataset(Dataset):
    def __init__(self, data_dir, seq_length=2048):
        self.seq_length = seq_length
        self.data_dir = Path(data_dir)
        self.shard_files = sorted(self.data_dir.glob("shard_*.npy"))
        assert len(self.shard_files) > 0, f"Nenhum shard encontrado em {data_dir}"
        self.shard_sizes = []
        self.total_tokens = 0
        for f in self.shard_files:
            size = np.load(f, mmap_mode="r").shape[0]
            self.shard_sizes.append(size)
            self.total_tokens += size
        self.total_samples = self.total_tokens // (seq_length + 1)
        self.current_shard_idx = -1
        self.current_shard = None
        print(f"Dataset: {len(self.shard_files)} shards, {self.total_tokens:,} tokens, {self.total_samples:,} samples")

    def __len__(self):
        return self.total_samples

    def _load_shard(self, idx):
        if idx != self.current_shard_idx:
            self.current_shard = np.load(self.shard_files[idx]).astype(np.int64)
            self.current_shard_idx = idx

    def __getitem__(self, idx):
        tokens_per_sample = self.seq_length + 1
        global_token_idx = idx * tokens_per_sample
        cumulative = 0
        for shard_idx, size in enumerate(self.shard_sizes):
            if cumulative + size > global_token_idx:
                local_idx = global_token_idx - cumulative
                self._load_shard(shard_idx)
                chunk = self.current_shard[local_idx : local_idx + tokens_per_sample]
                if len(chunk) < tokens_per_sample and shard_idx + 1 < len(self.shard_files):
                    next_shard = np.load(self.shard_files[shard_idx + 1]).astype(np.int64)
                    remaining = tokens_per_sample - len(chunk)
                    chunk = np.concatenate([chunk, next_shard[:remaining]])
                x = torch.from_numpy(chunk[:-1].copy())
                y = torch.from_numpy(chunk[1:].copy())
                return x, y
            cumulative += size
        raise IndexError(f"Index {idx} fora do range")


class Trainer:
    def __init__(self, config_path, resume_path=None):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        model_config_path = Path(config_path).parent / "model_config.yaml"
        with open(model_config_path) as f:
            self.model_config = yaml.safe_load(f)
        self.train_cfg = self.config["training"]
        self.model_cfg = self.model_config["model"]
        self.is_distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
        if self.is_distributed:
            init_process_group(backend="nccl")
            self.rank = int(os.environ["LOCAL_RANK"])
            self.world_size = int(os.environ["WORLD_SIZE"])
            torch.cuda.set_device(self.rank)
        else:
            self.rank = 0
            self.world_size = 1
        self.device = torch.device(f"cuda:{self.rank}")
        self.is_master = self.rank == 0
        self.resume_path = resume_path
        if self.resume_path == "auto":
            ckpt_dir = Path(self.train_cfg.get("checkpoint_dir", "checkpoints"))
            ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"))
            if ckpts:
                self.resume_path = str(ckpts[-1])
                self.log(f"Auto-detected checkpoint: {self.resume_path}")
            else:
                self.resume_path = None
                self.log("Nenhum checkpoint encontrado, comecando do zero")
        self.metrics_log = []
        self.step = 0
        self.tokens_processed = 0

    def log(self, msg):
        if self.is_master:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

    def build_model(self):
        self.log("Construindo modelo...")
        config = LlamaConfig(
            hidden_size=self.model_cfg["hidden_size"],
            intermediate_size=self.model_cfg["intermediate_size"],
            num_hidden_layers=self.model_cfg["num_hidden_layers"],
            num_attention_heads=self.model_cfg["num_attention_heads"],
            num_key_value_heads=self.model_cfg["num_key_value_heads"],
            max_position_embeddings=self.model_cfg["max_position_embeddings"],
            vocab_size=self.model_cfg["vocab_size"],
            rms_norm_eps=self.model_cfg["rms_norm_eps"],
            rope_theta=self.model_cfg["rope_theta"],
            attention_dropout=self.model_cfg["attention_dropout"],
            tie_word_embeddings=self.model_cfg["tie_word_embeddings"],
            use_cache=False,
        )
        model = LlamaForCausalLM(config)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.log(f"   Total params: {total_params:,} ({total_params/1e9:.2f}B)")
        self.log(f"   Trainable:    {trainable_params:,}")
        return model

    def setup_training(self):
        model = self.build_model()
        model = model.to(self.device)
        if self.train_cfg.get("compile_model", False):
            self.log("Compilando modelo com torch.compile...")
            model = torch.compile(model)
        if self.is_distributed:
            self.log("Configurando FSDP...")
            mp_policy = MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                buffer_dtype=torch.bfloat16,
            )
            self.model = FSDP(model, mixed_precision=mp_policy)
        else:
            self.model = model
        self.log("Carregando dataset...")
        self.dataset = ShardedTokenDataset(
            data_dir=self.train_cfg["data_dir"],
            seq_length=self.train_cfg["seq_length"],
        )
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.train_cfg["batch_size"],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True,
        )
        self.log("Configurando optimizer...")
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.train_cfg["learning_rate"],
            betas=(self.train_cfg["beta1"], self.train_cfg["beta2"]),
            eps=self.train_cfg["eps"],
            weight_decay=self.train_cfg["weight_decay"],
        )
        tokens_per_step = (
            self.train_cfg["batch_size"]
            * self.train_cfg["gradient_accumulation_steps"]
            * self.train_cfg["seq_length"]
            * self.world_size
        )
        self.total_steps = self.train_cfg["total_tokens"] // tokens_per_step
        self.warmup_steps = self.train_cfg["warmup_tokens"] // tokens_per_step
        self.tokens_per_step = tokens_per_step
        self.log(f"   Total steps: {self.total_steps:,}")
        self.log(f"   Warmup steps: {self.warmup_steps:,}")
        self.log(f"   Tokens/step: {tokens_per_step:,}")
        self.start_step = 0
        if self.resume_path:
            self.log(f"Carregando checkpoint: {self.resume_path}")
            checkpoint = torch.load(self.resume_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.start_step = checkpoint["step"] + 1
            self.tokens_processed = checkpoint["tokens_processed"]
            self.log(f"   Resumindo do step {self.start_step}, {self.tokens_processed:,} tokens")
        if self.is_master and HAS_WANDB and self.train_cfg.get("wandb", {}).get("enabled"):
            wandb.init(
                project=self.train_cfg["wandb"]["project"],
                name=self.train_cfg["wandb"]["name"],
                tags=self.train_cfg["wandb"]["tags"],
                config={**self.train_cfg, **self.model_cfg},
            )

    def get_lr(self, step):
        if step < self.warmup_steps:
            return self.train_cfg["learning_rate"] * step / self.warmup_steps
        if step >= self.total_steps:
            return self.train_cfg["min_learning_rate"]
        decay_ratio = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return self.train_cfg["min_learning_rate"] + coeff * (
            self.train_cfg["learning_rate"] - self.train_cfg["min_learning_rate"]
        )

    def save_checkpoint(self):
        if not self.is_master:
            return
        ckpt_dir = Path(self.train_cfg["checkpoint_dir"])
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"ckpt_step{self.step}_tokens{self.tokens_processed}.pt"
        state = {
            "step": self.step,
            "tokens_processed": self.tokens_processed,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        torch.save(state, ckpt_path)
        self.log(f"Checkpoint salvo: {ckpt_path}")
        ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"))
        limit = self.train_cfg.get("save_total_limit", 5)
        while len(ckpts) > limit:
            ckpts[0].unlink()
            ckpts = ckpts[1:]

    def save_metrics(self):
        if not self.is_master:
            return
        log_dir = Path(self.train_cfg["log_dir"])
        log_dir.mkdir(parents=True, exist_ok=True)
        metrics_file = log_dir / "training_metrics.json"
        with open(metrics_file, "w") as f:
            json.dump(self.metrics_log, f, indent=2)

    def train(self):
        self.setup_training()
        self.log("=" * 60)
        self.log("Iniciando pre-training!")
        self.log("=" * 60)
        grad_accum = self.train_cfg["gradient_accumulation_steps"]
        dtype = torch.bfloat16
        ctx = torch.amp.autocast(device_type="cuda", dtype=dtype)
        data_iter = iter(self.dataloader)
        start_time = time.time()
        running_loss = 0.0
        for step in range(self.start_step, self.total_steps):
            self.step = step
            lr = self.get_lr(step)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr
            self.optimizer.zero_grad()
            loss_accum = 0.0
            for micro_step in range(grad_accum):
                try:
                    x, y = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.dataloader)
                    x, y = next(data_iter)
                x = x.to(self.device)
                y = y.to(self.device)
                with ctx:
                    outputs = self.model(input_ids=x, labels=y)
                    loss = outputs.loss / grad_accum
                loss.backward()
                loss_accum += loss.item()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.train_cfg["max_grad_norm"]
            )
            self.optimizer.step()
            self.tokens_processed += self.tokens_per_step
            running_loss += loss_accum
            if step % self.train_cfg["log_every_steps"] == 0 and step > 0:
                elapsed = time.time() - start_time
                tokens_since_resume = (step - self.start_step) * self.tokens_per_step
                tokens_per_sec = tokens_since_resume / elapsed if elapsed > 0 else 0
                avg_loss = running_loss / self.train_cfg["log_every_steps"]
                perplexity = math.exp(min(avg_loss, 20))
                metrics = {
                    "step": step,
                    "tokens": self.tokens_processed,
                    "loss": round(avg_loss, 4),
                    "perplexity": round(perplexity, 2),
                    "lr": lr,
                    "tokens_per_sec": round(tokens_per_sec, 0),
                    "elapsed_hours": round(elapsed / 3600, 2),
                    "gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    "timestamp": datetime.now().isoformat(),
                }
                self.metrics_log.append(metrics)
                self.log(
                    f"Step {step:>6d}/{self.total_steps} | "
                    f"Loss: {avg_loss:.4f} | PPL: {perplexity:.1f} | "
                    f"LR: {lr:.2e} | "
                    f"Tokens: {self.tokens_processed/1e9:.2f}B | "
                    f"Speed: {tokens_per_sec:,.0f} tok/s | "
                    f"GPU: {metrics['gpu_memory_gb']:.1f}GB"
                )
                if self.is_master and HAS_WANDB and self.train_cfg.get("wandb", {}).get("enabled"):
                    wandb.log(metrics)
                running_loss = 0.0
            save_every = self.train_cfg["save_every_tokens"] // self.tokens_per_step
            if step > 0 and step % save_every == 0:
                self.save_checkpoint()
                self.save_metrics()
        self.log("=" * 60)
        self.log("Pre-training completo!")
        self.log(f"   Total tokens: {self.tokens_processed:,}")
        self.log(f"   Tempo total: {(time.time() - start_time) / 3600:.1f}h")
        self.log("=" * 60)
        self.save_checkpoint()
        self.save_metrics()
        if self.is_distributed:
            destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pretrain_config.yaml")
    parser.add_argument("--resume", default=None, help="Checkpoint path ou auto")
    args = parser.parse_args()
    trainer = Trainer(args.config, resume_path=args.resume)
    trainer.train()