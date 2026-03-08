#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from resume_finetune_common import (
    band_keys,
    hamming_distance,
    infer_task_family,
    load_project_env,
    now_iso,
    pii_hits,
    sha256_file,
    sha256_text,
    simhash64,
    token_length_stats,
    write_jsonl,
)

DEFAULT_TOKENIZER_MODEL = "mlx-community/Llama-3.2-1B-Instruct-bf16"
FALLBACK_TOKENIZER_MODEL = "mlx-community/Llama-3.2-1B-Instruct-bf16"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a stratified chat SFT dataset for local MLX fine-tuning."
    )
    parser.add_argument("--input", type=Path, default=Path("data/training_data.jsonl"))
    parser.add_argument("--output-root", type=Path, default=Path("prepared"))
    parser.add_argument("--dataset-version", default="resume_chat_v1")
    parser.add_argument(
        "--tokenizer-model",
        default=DEFAULT_TOKENIZER_MODEL,
        help="Tokenizer repo or local tokenizer path.",
    )
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--train-ratio", type=float, default=0.90)
    parser.add_argument("--valid-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--near-duplicate-distance", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def load_tokenizer(model_name: str, local_files_only: bool):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required for token counting. Install scripts/requirements-mlx-training.txt first."
        ) from exc

    from resume_finetune_common import get_hf_token

    token = get_hf_token(required=False)
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            token=token,
            local_files_only=local_files_only,
        )
        return tokenizer, model_name
    except Exception as exc:
        message = str(exc)
        is_gated_repo = "gated repo" in message.lower() or "authorized list" in message.lower()
        if local_files_only or not is_gated_repo or model_name == FALLBACK_TOKENIZER_MODEL:
            raise

        print(
            "Requested tokenizer is gated on Hugging Face. "
            f"Falling back to the public tokenizer repo `{FALLBACK_TOKENIZER_MODEL}` "
            "for sequence-length estimation."
        )
        tokenizer = AutoTokenizer.from_pretrained(
            FALLBACK_TOKENIZER_MODEL,
            token=token,
            local_files_only=False,
        )
        return tokenizer, FALLBACK_TOKENIZER_MODEL


def normalized_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            raise ValueError("Each message must have string role/content fields.")
        cleaned.append({"role": role.strip(), "content": content.strip()})
    return cleaned


def token_count_for_messages(tokenizer, messages: list[dict[str, str]]) -> int:
    tokens = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )
    if hasattr(tokens, "encodings") and tokens.encodings:
        return len(tokens.encodings[0].ids)
    if isinstance(tokens, dict) and "input_ids" in tokens:
        return len(tokens["input_ids"])
    return len(tokens)


def split_family_rows(
    family_rows: list[dict[str, Any]],
    rng: random.Random,
    train_ratio: float,
    valid_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    items = family_rows[:]
    rng.shuffle(items)
    total = len(items)
    train_count = int(total * train_ratio)
    valid_count = int(total * valid_ratio)
    if total >= 3:
        train_count = max(train_count, 1)
        valid_count = max(valid_count, 1)
    if train_count + valid_count > total:
        valid_count = max(0, total - train_count)
    test_count = total - train_count - valid_count
    if total >= 3 and test_count == 0:
        if train_count > valid_count:
            train_count -= 1
        else:
            valid_count -= 1
        test_count = 1
    return (
        items[:train_count],
        items[train_count : train_count + valid_count],
        items[train_count + valid_count :],
    )


def main() -> None:
    args = parse_args()
    load_project_env()

    if args.train_ratio + args.valid_ratio >= 1.0:
        raise SystemExit("train_ratio + valid_ratio must be less than 1.0.")

    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")

    output_dir = args.output_root / args.dataset_version
    if output_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output directory already exists: {output_dir}. Use --overwrite to replace it.")
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, tokenizer_source = load_tokenizer(args.tokenizer_model, args.local_files_only)
    rng = random.Random(args.seed)

    kept_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_exact: set[str] = set()
    band_index: dict[tuple[int, int], list[tuple[int, str]]] = defaultdict(list)
    pii_counter: Counter = Counter()
    token_lengths: list[int] = []
    family_counter: Counter = Counter()
    drop_counter: Counter = Counter()
    drop_audit: list[dict[str, Any]] = []

    total_rows = 0
    with args.input.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if args.max_rows and total_rows >= args.max_rows:
                break
            total_rows += 1
            try:
                row = json.loads(line)
                messages = row.get("messages")
                if not isinstance(messages, list) or len(messages) < 2:
                    raise ValueError("messages must be a list with at least two entries")
                cleaned_messages = normalized_messages(messages)
                if cleaned_messages[-1]["role"] != "assistant":
                    raise ValueError("final message must be assistant")
                user_message = next(
                    (message["content"] for message in cleaned_messages if message["role"] == "user"),
                    "",
                )
                family = infer_task_family(user_message)
                canonical_text = "\n".join(
                    f"{message['role']}::{message['content']}" for message in cleaned_messages
                )
                exact_hash = sha256_text(canonical_text)
                if exact_hash in seen_exact:
                    drop_counter["exact_duplicate"] += 1
                    continue

                near_hash = simhash64(canonical_text)
                duplicate_found = False
                for key in band_keys(near_hash):
                    for candidate_hash, _candidate_id in band_index.get(key, []):
                        if hamming_distance(near_hash, candidate_hash) <= args.near_duplicate_distance:
                            duplicate_found = True
                            break
                    if duplicate_found:
                        break
                if duplicate_found:
                    drop_counter["near_duplicate"] += 1
                    continue

                token_count = token_count_for_messages(tokenizer, cleaned_messages)
                if token_count > args.max_seq_length:
                    drop_counter["too_long"] += 1
                    if len(drop_audit) < 250:
                        drop_audit.append(
                            {
                                "source_line": line_number,
                                "reason": "too_long",
                                "token_count": token_count,
                                "task_family": family,
                            }
                        )
                    continue

                pii_counter.update(pii_hits(canonical_text))
                token_lengths.append(token_count)
                family_counter[family] += 1
                kept_row = {"messages": cleaned_messages}
                kept_by_family[family].append(kept_row)
                seen_exact.add(exact_hash)
                for key in band_keys(near_hash):
                    band_index[key].append((near_hash, exact_hash))
            except Exception as exc:
                drop_counter["invalid"] += 1
                if len(drop_audit) < 250:
                    drop_audit.append(
                        {"source_line": line_number, "reason": "invalid", "error": str(exc)}
                    )

            if total_rows % 1000 == 0:
                print(
                    f"Processed {total_rows} rows | kept={sum(family_counter.values())} "
                    f"dropped={sum(drop_counter.values())}"
                )

    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    split_family_counts = {
        "train": Counter(),
        "valid": Counter(),
        "test": Counter(),
    }
    for family, rows in sorted(kept_by_family.items()):
        train_part, valid_part, test_part = split_family_rows(
            rows,
            rng=rng,
            train_ratio=args.train_ratio,
            valid_ratio=args.valid_ratio,
        )
        train_rows.extend(train_part)
        valid_rows.extend(valid_part)
        test_rows.extend(test_part)
        split_family_counts["train"][family] += len(train_part)
        split_family_counts["valid"][family] += len(valid_part)
        split_family_counts["test"][family] += len(test_part)

    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)
    rng.shuffle(test_rows)

    train_count = write_jsonl(output_dir / "train.jsonl", train_rows)
    valid_count = write_jsonl(output_dir / "valid.jsonl", valid_rows)
    test_count = write_jsonl(output_dir / "test.jsonl", test_rows)
    write_jsonl(output_dir / "drop_audit.jsonl", drop_audit)

    manifest = {
        "created_at": now_iso(),
        "source_path": str(args.input),
        "source_sha256": sha256_file(args.input),
        "source_row_count": total_rows,
        "kept_row_count": sum(family_counter.values()),
        "max_seq_length": args.max_seq_length,
        "tokenizer_model_requested": args.tokenizer_model,
        "tokenizer_model_used": tokenizer_source,
        "split_counts": {"train": train_count, "valid": valid_count, "test": test_count},
        "task_family_counts": dict(family_counter),
        "split_task_family_counts": {
            split: dict(counter) for split, counter in split_family_counts.items()
        },
        "drop_counts": dict(drop_counter),
        "token_length_stats": token_length_stats(token_lengths),
        "pii_hit_counts": dict(pii_counter),
        "seed": args.seed,
        "near_duplicate_distance": args.near_duplicate_distance,
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    print(f"Prepared dataset written to {output_dir}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
