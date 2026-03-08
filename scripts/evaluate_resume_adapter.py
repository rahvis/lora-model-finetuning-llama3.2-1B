#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from resume_finetune_common import (
    category_label,
    extract_contact_fields,
    extract_skill_set,
    infer_task_family,
    load_project_env,
    macro_f1,
    now_iso,
    rouge_l_f1,
    set_prf,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an MLX LoRA adapter on held-out resume prompts.")
    parser.add_argument("--prepared-data", type=Path, required=True)
    parser.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-bf16")
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--experiment-name", default=os.getenv("MLFLOW_EXPERIMENT_NAME", "llama31_resume_sft_local"))
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "file:mlruns"))
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def resolve_cli(command_name: str) -> list[str]:
    direct = shutil.which(f"mlx_lm.{command_name}")
    if direct:
        return [direct]
    if shutil.which("mlx_lm"):
        return ["mlx_lm", command_name]
    return [sys.executable, "-m", "mlx_lm", command_name]


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def stratified_sample(rows: list[dict[str, Any]], sample_size: int, seed: int) -> list[dict[str, Any]]:
    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        user_message = next(
            (message["content"] for message in row["messages"] if message["role"] == "user"),
            "",
        )
        families[infer_task_family(user_message)].append(row)

    rng = random.Random(seed)
    sample: list[dict[str, Any]] = []
    for family_rows in families.values():
        rng.shuffle(family_rows)
    family_order = sorted(families)
    while len(sample) < min(sample_size, len(rows)):
        added = False
        for family in family_order:
            if families[family]:
                sample.append(families[family].pop())
                added = True
                if len(sample) >= sample_size:
                    break
        if not added:
            break
    return sample


def generate_response(
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    adapter_path: Path | None = None,
) -> str:
    command = resolve_cli("generate") + [
        "--model",
        model,
        "--system-prompt",
        system_prompt,
        "--prompt",
        user_prompt,
        "--max-tokens",
        str(max_tokens),
        "--temp",
        str(temperature),
    ]
    if adapter_path is not None:
        command.extend(["--adapter-path", str(adapter_path)])
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def summarise_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    per_family: dict[str, dict[str, Any]] = {}
    overall_adapter_rouge: list[float] = []
    overall_base_rouge: list[float] = []

    for family in sorted({record["family"] for record in records}):
        family_records = [record for record in records if record["family"] == family]
        if family == "category_classification":
            ref_labels = [category_label(record["reference"]) for record in family_records]
            adapter_labels = [category_label(record["adapter_prediction"]) for record in family_records]
            family_metrics = {
                "adapter": macro_f1(ref_labels, adapter_labels),
            }
            if family_records[0]["base_prediction"] is not None:
                base_labels = [category_label(record["base_prediction"]) for record in family_records]
                family_metrics["base"] = macro_f1(ref_labels, base_labels)
        elif family == "contact_extraction":
            adapter_scores = []
            base_scores = []
            for record in family_records:
                ref_fields = extract_contact_fields(record["reference"])
                pred_fields = extract_contact_fields(record["adapter_prediction"])
                adapter_scores.append(
                    set_prf(set().union(*ref_fields.values()), set().union(*pred_fields.values()))
                )
                if record["base_prediction"] is not None:
                    base_fields = extract_contact_fields(record["base_prediction"])
                    base_scores.append(
                        set_prf(set().union(*ref_fields.values()), set().union(*base_fields.values()))
                    )
            family_metrics = {
                "adapter": {
                    key: round(sum(score[key] for score in adapter_scores) / len(adapter_scores), 4)
                    for key in adapter_scores[0]
                }
            }
            if base_scores:
                family_metrics["base"] = {
                    key: round(sum(score[key] for score in base_scores) / len(base_scores), 4)
                    for key in base_scores[0]
                }
        elif family == "key_skills":
            adapter_scores = []
            base_scores = []
            for record in family_records:
                ref_skills = extract_skill_set(record["reference"])
                adapter_skills = extract_skill_set(record["adapter_prediction"])
                adapter_scores.append(set_prf(ref_skills, adapter_skills))
                if record["base_prediction"] is not None:
                    base_skills = extract_skill_set(record["base_prediction"])
                    base_scores.append(set_prf(ref_skills, base_skills))
            family_metrics = {
                "adapter": {
                    key: round(sum(score[key] for score in adapter_scores) / len(adapter_scores), 4)
                    for key in adapter_scores[0]
                }
            }
            if base_scores:
                family_metrics["base"] = {
                    key: round(sum(score[key] for score in base_scores) / len(base_scores), 4)
                    for key in base_scores[0]
                }
        else:
            adapter_rouge = [
                rouge_l_f1(record["reference"], record["adapter_prediction"]) for record in family_records
            ]
            overall_adapter_rouge.extend(adapter_rouge)
            family_metrics = {
                "adapter": {"rouge_l_f1": round(sum(adapter_rouge) / len(adapter_rouge), 4)}
            }
            if family_records[0]["base_prediction"] is not None:
                base_rouge = [
                    rouge_l_f1(record["reference"], record["base_prediction"]) for record in family_records
                ]
                overall_base_rouge.extend(base_rouge)
                family_metrics["base"] = {
                    "rouge_l_f1": round(sum(base_rouge) / len(base_rouge), 4)
                }
        per_family[family] = family_metrics

    aggregate = {
        "sample_count": len(records),
        "family_count": len(per_family),
    }
    if overall_adapter_rouge:
        aggregate["adapter_avg_rouge_l_f1"] = round(
            sum(overall_adapter_rouge) / len(overall_adapter_rouge), 4
        )
    if overall_base_rouge:
        aggregate["base_avg_rouge_l_f1"] = round(
            sum(overall_base_rouge) / len(overall_base_rouge), 4
        )
    return {"aggregate_metrics": aggregate, "per_family_metrics": per_family}


def main() -> None:
    args = parse_args()
    load_project_env()
    try:
        import mlflow
    except ImportError as exc:
        raise SystemExit(
            "mlflow is required for evaluation logging. Install scripts/requirements-mlx-training.txt first."
        ) from exc

    test_path = args.prepared_data / "test.jsonl"
    if not test_path.exists():
        raise SystemExit(f"Missing test split under {args.prepared_data}")
    rows = read_rows(test_path)
    sample = stratified_sample(rows, args.sample_size, args.seed)
    if not sample:
        raise SystemExit("No rows available for evaluation.")

    output_dir = args.output_dir or args.adapter_path.parent / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"

    records: list[dict[str, Any]] = []
    for index, row in enumerate(sample, start=1):
        system_prompt = next(
            (message["content"] for message in row["messages"] if message["role"] == "system"),
            "",
        )
        user_prompt = next(
            (message["content"] for message in row["messages"] if message["role"] == "user"),
            "",
        )
        reference = row["messages"][-1]["content"]
        family = infer_task_family(user_prompt)
        adapter_prediction = generate_response(
            model=args.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            adapter_path=args.adapter_path,
        )
        base_prediction = None
        if not args.skip_base:
            base_prediction = generate_response(
                model=args.model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                adapter_path=None,
            )

        records.append(
            {
                "index": index,
                "family": family,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "reference": reference,
                "adapter_prediction": adapter_prediction,
                "base_prediction": base_prediction,
            }
        )
        print(f"Evaluated {index}/{len(sample)} | family={family}")

    with predictions_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = summarise_metrics(records)
    summary["created_at"] = now_iso()
    summary["model"] = args.model
    summary["adapter_path"] = str(args.adapter_path)
    summary["sample_size"] = len(records)
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    markdown_path = output_dir / "side_by_side.md"
    with markdown_path.open("w", encoding="utf-8") as handle:
        handle.write("# Side-by-side resume evaluation\n\n")
        for record in records[:20]:
            handle.write(f"## Example {record['index']} - {record['family']}\n\n")
            handle.write(f"**User prompt**\n\n{record['user_prompt'][:1200]}\n\n")
            handle.write(f"**Reference**\n\n{record['reference'][:1200]}\n\n")
            handle.write(f"**Adapter**\n\n{record['adapter_prediction'][:1200]}\n\n")
            if record["base_prediction"] is not None:
                handle.write(f"**Base**\n\n{record['base_prediction'][:1200]}\n\n")

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    run_name = args.run_name or f"resume_eval_{now_iso()}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("prepared_data", str(args.prepared_data))
        mlflow.log_param("adapter_path", str(args.adapter_path))
        mlflow.log_param("model", args.model)
        mlflow.log_param("sample_size", len(records))
        for key, value in summary["aggregate_metrics"].items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(key, value)
        mlflow.log_artifact(str(summary_path), artifact_path="eval")
        mlflow.log_artifact(str(predictions_path), artifact_path="eval")
        mlflow.log_artifact(str(markdown_path), artifact_path="eval")

    print(f"Evaluation summary written to {summary_path}")
    print(json.dumps(summary["aggregate_metrics"], indent=2))


if __name__ == "__main__":
    main()
