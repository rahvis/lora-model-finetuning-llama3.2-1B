#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from resume_finetune_common import (
    flatten_mapping,
    load_project_env,
    normalize_hf_env,
    now_iso,
    verify_hf_model_access,
)

TRAIN_RE = (
    r"Iter (?P<iteration>\d+): Train loss (?P<train_loss>\d+\.\d+), "
    r"Learning Rate (?P<learning_rate>[0-9.eE+-]+), "
    r"It/sec (?P<it_per_sec>\d+\.\d+), "
    r"Tokens/sec (?P<tokens_per_sec>\d+\.\d+), "
    r"Trained Tokens (?P<trained_tokens>\d+), "
    r"Peak mem (?P<peak_mem_gb>\d+\.\d+) GB"
)
VAL_RE = r"Iter (?P<iteration>\d+): Val loss (?P<val_loss>\d+\.\d+), Val took (?P<val_time_s>\d+\.\d+)s"
TEST_RE = r"Test loss (?P<test_loss>\d+\.\d+), Test ppl (?P<test_ppl>\d+\.\d+)\."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MLX LoRA training with MLflow tracking.")
    parser.add_argument("--prepared-data", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, default=Path("configs/mlx_resume_lora.yaml"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--run-root", type=Path, default=Path("artifacts/finetune"))
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accumulation-steps", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--steps-per-report", type=int, default=None)
    parser.add_argument("--steps-per-eval", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--val-batches", type=int, default=None)
    parser.add_argument("--test-batches", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--fuse-after-train", action="store_true")
    parser.add_argument("--export-gguf", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_cli(command_name: str) -> list[str]:
    direct = shutil.which(f"mlx_lm.{command_name}")
    if direct:
        return [direct]
    if shutil.which("mlx_lm"):
        return ["mlx_lm", command_name]
    return [sys.executable, "-m", "mlx_lm", command_name]


def count_jsonl_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def load_manifest(prepared_data: Path) -> dict[str, Any]:
    manifest_path = prepared_data / "manifest.json"
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def build_resolved_config(args: argparse.Namespace, run_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required. Install scripts/requirements-mlx-training.txt first.") from exc

    if not args.base_config.exists():
        raise SystemExit(f"Base config not found: {args.base_config}")
    with args.base_config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    batch_size = args.batch_size if args.batch_size is not None else config.get("batch_size", 1)
    train_rows = manifest.get("split_counts", {}).get("train")
    if train_rows is None:
        train_rows = count_jsonl_rows(args.prepared_data / "train.jsonl")
    steps_per_epoch = max(1, math.ceil(train_rows / batch_size))

    if args.iters is not None:
        iters = args.iters
    elif config.get("iters") is not None:
        iters = config["iters"]
    elif args.epochs is not None:
        iters = steps_per_epoch * args.epochs
    else:
        iters = steps_per_epoch

    config["model"] = args.model or config.get("model", "mlx-community/Llama-3.2-1B-Instruct-bf16")
    config["train"] = True
    config["test"] = True
    config["data"] = str(args.prepared_data)
    config["adapter_path"] = str(run_dir / "adapters")
    config["iters"] = iters
    config["batch_size"] = batch_size

    optional_overrides = {
        "seed": args.seed,
        "num_layers": args.num_layers,
        "val_batches": args.val_batches,
        "test_batches": args.test_batches,
        "learning_rate": args.learning_rate,
        "steps_per_report": args.steps_per_report,
        "steps_per_eval": args.steps_per_eval,
        "grad_accumulation_steps": args.grad_accumulation_steps,
        "save_every": args.save_every,
        "max_seq_length": args.max_seq_length,
        "grad_checkpoint": args.grad_checkpoint,
    }
    for key, value in optional_overrides.items():
        if value is not None:
            config[key] = value
    return config


def parse_metric_line(line: str) -> tuple[str, dict[str, float], int] | None:
    import re

    train_match = re.search(TRAIN_RE, line)
    if train_match:
        payload = {key: float(value) for key, value in train_match.groupdict().items()}
        step = int(payload.pop("iteration"))
        return "train", payload, step

    val_match = re.search(VAL_RE, line)
    if val_match:
        payload = {key: float(value) for key, value in val_match.groupdict().items()}
        step = int(payload.pop("iteration"))
        return "val", payload, step

    test_match = re.search(TEST_RE, line)
    if test_match:
        payload = {key: float(value) for key, value in test_match.groupdict().items()}
        return "test", payload, 0
    return None


def plot_metrics(metric_rows: list[tuple[str, dict[str, float], int]], plot_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    train_steps = [step for stage, _metrics, step in metric_rows if stage == "train"]
    train_losses = [metrics["train_loss"] for stage, metrics, _step in metric_rows if stage == "train"]
    val_steps = [step for stage, _metrics, step in metric_rows if stage == "val"]
    val_losses = [metrics["val_loss"] for stage, metrics, _step in metric_rows if stage == "val"]
    if train_steps and train_losses:
        plt.figure()
        plt.plot(train_steps, train_losses, label="train_loss")
        if val_steps and val_losses:
            plt.plot(val_steps, val_losses, label="val_loss")
        plt.xlabel("iteration")
        plt.ylabel("loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_dir / "loss_curves.png")
        plt.close()


def main() -> None:
    args = parse_args()
    load_project_env()
    normalize_hf_env(os.environ)
    try:
        import mlflow
        import yaml
    except ImportError as exc:
        raise SystemExit(
            "Missing training dependency. Install scripts/requirements-mlx-training.txt first."
        ) from exc

    if not (args.prepared_data / "train.jsonl").exists():
        raise SystemExit(f"Missing train split under {args.prepared_data}")

    if args.experiment_name is None:
        args.experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "llama31_resume_sft_local")
    if args.tracking_uri is None:
        args.tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

    run_name = args.run_name or f"resume_lora_{now_iso()}"
    run_dir = args.run_root / run_name
    for subdir in ("adapters", "metrics", "plots", "logs", "eval"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(args.prepared_data)
    config = build_resolved_config(args, run_dir, manifest)
    resolved_model = str(config["model"])

    has_access, access_error = verify_hf_model_access(resolved_model)
    if not has_access:
        raise SystemExit(
            "Cannot access the requested Hugging Face model.\n"
            f"Model: {resolved_model}\n"
            "This usually means one of two things:\n"
            "1. your token is not being provided as `HF_TOKEN`, or\n"
            "2. the repo is gated and your Hugging Face account has not been approved for it.\n"
            "Fixes:\n"
            "- set `HF_TOKEN=...` in `.env` or keep `HUGGINGFACE_API_KEY=...` and rerun this script\n"
            "- if the repo is gated, request access on its Hugging Face page\n"
            "- or use the default public model `mlx-community/Llama-3.2-1B-Instruct-bf16`\n"
            f"Original error: {access_error}"
        )
    resolved_config_path = run_dir / "config.yaml"
    with resolved_config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    command = resolve_cli("lora") + ["--config", str(resolved_config_path), "--mask-prompt"]
    if args.dry_run:
        print("Dry run only. Resolved command:")
        print(" ".join(command))
        print(f"Resolved config written to {resolved_config_path}")
        return

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    metric_rows: list[tuple[str, dict[str, float], int]] = []

    with mlflow.start_run(run_name=run_name) as run:
        flat_params: dict[str, Any] = {}
        flatten_mapping("", config, flat_params)
        flat_params["prepared_data"] = str(args.prepared_data)
        flat_params["manifest_present"] = bool(manifest)
        for key, value in flat_params.items():
            mlflow.log_param(key, value)
        if manifest:
            manifest_path = args.prepared_data / "manifest.json"
            mlflow.log_artifact(str(manifest_path), artifact_path="prepared_data")

        log_path = run_dir / "logs" / "train.log"
        with log_path.open("w", encoding="utf-8") as log_handle:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=os.environ.copy(),
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="")
                log_handle.write(line)
                parsed = parse_metric_line(line)
                if parsed:
                    stage, metrics, step = parsed
                    metric_rows.append(parsed)
                    mlflow.log_metrics(metrics, step=step)
                    if "val_loss" in metrics:
                        mlflow.log_metric("val_ppl", math.exp(metrics["val_loss"]), step=step)
            process.wait()

        if process.returncode != 0:
            mlflow.set_tag("status", "failed")
            mlflow.log_artifact(str(log_path), artifact_path="logs")
            raise SystemExit(f"Training failed. See {log_path}")

        metrics_path = run_dir / "metrics" / "training_metrics.json"
        with metrics_path.open("w", encoding="utf-8") as handle:
            json.dump(metric_rows, handle, indent=2)
        plot_metrics(metric_rows, run_dir / "plots")
        mlflow.log_artifact(str(resolved_config_path), artifact_path="config")
        mlflow.log_artifact(str(log_path), artifact_path="logs")
        mlflow.log_artifact(str(metrics_path), artifact_path="metrics")
        if (run_dir / "plots" / "loss_curves.png").exists():
            mlflow.log_artifact(str(run_dir / "plots" / "loss_curves.png"), artifact_path="plots")

        adapter_dir = run_dir / "adapters"
        if adapter_dir.exists():
            mlflow.log_artifacts(str(adapter_dir), artifact_path="adapters")

        if args.fuse_after_train:
            fused_dir = run_dir / "fused_model"
            fuse_command = resolve_cli("fuse") + [
                "--model",
                resolved_model,
                "--adapter-path",
                str(adapter_dir),
                "--save-path",
                str(fused_dir),
            ]
            if args.export_gguf:
                fuse_command.append("--export-gguf")
            subprocess.run(fuse_command, check=True)
            mlflow.log_artifacts(str(fused_dir), artifact_path="fused_model")

        summary = {
            "run_name": run_name,
            "prepared_data": str(args.prepared_data),
            "output_dir": str(run_dir),
            "tracking_uri": args.tracking_uri,
            "token_length_stats": manifest.get("token_length_stats", {}),
            "mlflow_run_id": run.info.run_id,
        }
        summary_path = run_dir / "metrics" / "run_summary.json"
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        mlflow.log_artifact(str(summary_path), artifact_path="metrics")
        mlflow.set_tag("status", "finished")
        print(f"Run complete. Outputs saved under {run_dir}")


if __name__ == "__main__":
    main()
