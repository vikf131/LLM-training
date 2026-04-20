"""
07_export_metrics.py — Exportar métricas pro dashboard
=======================================================
Consolida todas as métricas (pre-training, fine-tuning, eval)
em um JSON estruturado pra alimentar o dashboard React.
"""

import json
import argparse
from pathlib import Path
from datetime import datetime


def export_metrics(log_dir: str, output_file: str):
    """Consolida métricas de todas as fases."""
    log_path = Path(log_dir)
    
    dashboard_data = {
        "exported_at": datetime.now().isoformat(),
        "model": "viktor-1.5b",
        "phases": {},
    }
    
    # --- Pre-training metrics ---
    pretrain_file = log_path / "training_metrics.json"
    if pretrain_file.exists():
        with open(pretrain_file) as f:
            pretrain_metrics = json.load(f)
        
        dashboard_data["phases"]["pretrain"] = {
            "total_steps": len(pretrain_metrics),
            "total_tokens": pretrain_metrics[-1]["tokens"] if pretrain_metrics else 0,
            "final_loss": pretrain_metrics[-1]["loss"] if pretrain_metrics else None,
            "final_perplexity": pretrain_metrics[-1]["perplexity"] if pretrain_metrics else None,
            "training_hours": pretrain_metrics[-1].get("elapsed_hours", 0) if pretrain_metrics else 0,
            "peak_gpu_memory_gb": max(m.get("gpu_memory_gb", 0) for m in pretrain_metrics) if pretrain_metrics else 0,
            "timeline": [
                {
                    "step": m["step"],
                    "tokens_billions": round(m["tokens"] / 1e9, 3),
                    "loss": m["loss"],
                    "perplexity": m["perplexity"],
                    "lr": m["lr"],
                    "tokens_per_sec": m["tokens_per_sec"],
                    "gpu_memory_gb": m.get("gpu_memory_gb", 0),
                }
                for m in pretrain_metrics
            ],
        }
        print(f"✅ Pre-training: {len(pretrain_metrics)} data points")
    else:
        print("⚠️  Pre-training metrics não encontradas")
    
    # --- Fine-tuning metrics ---
    finetune_file = log_path / "finetune_metrics.json"
    if finetune_file.exists():
        with open(finetune_file) as f:
            finetune_metrics = json.load(f)
        
        dashboard_data["phases"]["finetune"] = {
            "train_loss": finetune_metrics.get("train_loss"),
            "train_runtime": finetune_metrics.get("train_runtime"),
            "train_samples_per_second": finetune_metrics.get("train_samples_per_second"),
            "total_flos": finetune_metrics.get("total_flos"),
        }
        print(f"✅ Fine-tuning metrics carregadas")
    else:
        print("⚠️  Fine-tuning metrics não encontradas")
    
    # --- Eval results ---
    eval_file = log_path / "eval_results.json"
    if eval_file.exists():
        with open(eval_file) as f:
            eval_results = json.load(f)
        
        dashboard_data["phases"]["evaluation"] = {
            "perplexity": eval_results.get("perplexity"),
            "num_generations": len(eval_results.get("generations", [])),
            "sample_generations": eval_results.get("generations", [])[:3],
            "config": eval_results.get("config"),
        }
        print(f"✅ Eval results carregados")
    else:
        print("⚠️  Eval results não encontrados")
    
    # --- Cost estimation ---
    pretrain_hours = dashboard_data["phases"].get("pretrain", {}).get("training_hours", 0)
    finetune_runtime = dashboard_data["phases"].get("finetune", {}).get("train_runtime", 0)
    finetune_hours = finetune_runtime / 3600 if finetune_runtime else 0
    
    # A100 Community Cloud pricing
    gpu_cost_per_hour = 0.89
    total_hours = pretrain_hours + finetune_hours + 3  # +3h overhead
    
    dashboard_data["cost_estimate"] = {
        "gpu_type": "A100 80GB (Community Cloud)",
        "cost_per_hour": gpu_cost_per_hour,
        "pretrain_hours": round(pretrain_hours, 1),
        "finetune_hours": round(finetune_hours, 1),
        "overhead_hours": 3,
        "total_hours": round(total_hours, 1),
        "total_cost_usd": round(total_hours * gpu_cost_per_hour, 2),
    }
    
    # --- Salvar ---
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(dashboard_data, f, indent=2)
    
    print(f"\n📊 Dashboard data exportado: {output_path}")
    print(f"   Custo estimado: ${dashboard_data['cost_estimate']['total_cost_usd']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", default="/workspace/llm-pipeline/logs")
    parser.add_argument("--output", default="/workspace/llm-pipeline/exports/dashboard_data.json")
    args = parser.parse_args()
    
    export_metrics(args.log_dir, args.output)
