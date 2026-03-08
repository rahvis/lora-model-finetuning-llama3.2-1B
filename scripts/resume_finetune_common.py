from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_RE = re.compile(
    r"(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){2}\d{4}(?:\s*(?:x|ext\.?)\s*\d+)?",
    re.IGNORECASE,
)
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+\b", re.IGNORECASE)
LINKEDIN_RE = re.compile(r"\b(?:https?://)?(?:www\.)?linkedin\.com/\S+\b", re.IGNORECASE)
GITHUB_RE = re.compile(r"\b(?:https?://)?(?:www\.)?github\.com/\S+\b", re.IGNORECASE)
ADDRESS_HINT_RE = re.compile(
    r"\b\d{1,6}\s+[A-Za-z0-9.\- ]+\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Court|Ct|Way)\b",
    re.IGNORECASE,
)

HF_TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGINGFACE_API_KEY")
HF_USERNAME_ENV_VARS = ("HF_USERNAME", "HUGGINGFACE_USER_NAME", "HUGGINGFACE_USERNAME")

TASK_PREFIXES = (
    ("summarization", ("please summarize the following resume",)),
    ("category_classification", ("what job category does this resume best fit",)),
    ("strengths", ("what are the strongest points in this resume",)),
    ("critique", ("critique this resume and suggest improvements",)),
    ("structure_analysis", ("analyze the structure and layout of this resume",)),
    ("main_sections", ("what are the main sections in this resume",)),
    ("contact_extraction", ("extract the contact information from this resume",)),
    ("key_skills", ("what are the key skills and qualifications in this",)),
    ("rewrite_improve", ("rewrite and improve this resume for a",)),
)


def load_project_env() -> None:
    import os

    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None

    root = Path(__file__).resolve().parents[1]
    env_path = root / ".env"
    if load_dotenv is not None and env_path.exists():
        load_dotenv(env_path)
    normalize_hf_env(os.environ)


def get_active_hf_cli_token() -> str | None:
    try:
        from huggingface_hub.constants import HF_TOKEN_PATH
    except ImportError:
        return None

    token_path = Path(HF_TOKEN_PATH)
    if not token_path.exists():
        return None

    token = token_path.read_text(encoding="utf-8").strip()
    return token or None


def normalize_hf_env(env: dict[str, str]) -> None:
    # Prefer the currently active `hf auth login` token over stale values in `.env`.
    token = get_active_hf_cli_token()
    if token is None:
        for key in HF_TOKEN_ENV_VARS:
            value = env.get(key)
            if value:
                token = value
                break
    if token:
        env["HF_TOKEN"] = token
        env["HUGGINGFACE_TOKEN"] = token
        env["HUGGINGFACE_HUB_TOKEN"] = token

    username = None
    for key in HF_USERNAME_ENV_VARS:
        value = env.get(key)
        if value:
            username = value
            break
    if username:
        env.setdefault("HF_USERNAME", username)
        env.setdefault("HUGGINGFACE_USERNAME", username)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def normalize_text(text: str) -> str:
    text = normalize_whitespace(text).lower()
    text = re.sub(r"[^a-z0-9\s:/._-]", " ", text)
    return normalize_whitespace(text)


def infer_task_family(user_content: str) -> str:
    prefix = normalize_text(user_content[:240])
    for family, prefixes in TASK_PREFIXES:
        for candidate in prefixes:
            if prefix.startswith(candidate):
                return family
    return "other"


def pii_hits(text: str) -> Counter:
    hits = Counter()
    hits["email"] += len(EMAIL_RE.findall(text))
    hits["phone"] += len(PHONE_RE.findall(text))
    hits["url"] += len(URL_RE.findall(text))
    hits["linkedin"] += len(LINKEDIN_RE.findall(text))
    hits["github"] += len(GITHUB_RE.findall(text))
    hits["street_address_hint"] += len(ADDRESS_HINT_RE.findall(text))
    return hits


def simhash64(text: str) -> int:
    tokens = re.findall(r"[a-z0-9]+", normalize_text(text))
    if not tokens:
        return 0
    weights = [0] * 64
    for token in tokens:
        token_hash = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
        for bit in range(64):
            weights[bit] += 1 if token_hash & (1 << bit) else -1
    result = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            result |= 1 << bit
    return result


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def band_keys(simhash_value: int, bits_per_band: int = 16) -> list[tuple[int, int]]:
    keys: list[tuple[int, int]] = []
    mask = (1 << bits_per_band) - 1
    for band in range(64 // bits_per_band):
        keys.append((band, (simhash_value >> (band * bits_per_band)) & mask))
    return keys


def flatten_mapping(prefix: str, value: Any, target: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            flatten_mapping(child_prefix, child, target)
        return
    target[prefix] = value


def percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered)) - 1)))
    return ordered[index]


def token_length_stats(lengths: list[int]) -> dict[str, float | int]:
    if not lengths:
        return {"count": 0, "min": 0, "mean": 0.0, "p95": 0, "p99": 0, "max": 0}
    return {
        "count": len(lengths),
        "min": min(lengths),
        "mean": round(sum(lengths) / len(lengths), 2),
        "p95": percentile(lengths, 95),
        "p99": percentile(lengths, 99),
        "max": max(lengths),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def get_hf_token(required: bool = False) -> str | None:
    import os

    normalize_hf_env(os.environ)
    token = os.getenv("HF_TOKEN") or get_active_hf_cli_token()
    if token:
        return token
    for key in HF_TOKEN_ENV_VARS:
        value = os.getenv(key)
        if value:
            return value
    if required:
        raise RuntimeError(
            "Missing Hugging Face token. Set HF_TOKEN, HUGGINGFACE_TOKEN, or HUGGINGFACE_API_KEY."
        )
    return None


def get_hf_username(required: bool = False) -> str | None:
    import os

    normalize_hf_env(os.environ)
    for key in HF_USERNAME_ENV_VARS:
        value = os.getenv(key)
        if value:
            return value
    if required:
        raise RuntimeError(
            "Missing Hugging Face username. Set HF_USERNAME, HUGGINGFACE_USER_NAME, or HUGGINGFACE_USERNAME."
        )
    return None


def category_label(text: str) -> str:
    normalized = normalize_whitespace(text)
    match = re.search(r"best fits the\s+(.+?)\s+category", normalized, flags=re.IGNORECASE)
    if match:
        return normalize_text(match.group(1))
    first_line = normalized.splitlines()[0]
    first_line = re.sub(r"^this resume best fits\s+", "", first_line, flags=re.IGNORECASE)
    first_line = re.sub(r"\s+category\.?$", "", first_line, flags=re.IGNORECASE)
    return normalize_text(first_line)


def extract_contact_fields(text: str) -> dict[str, set[str]]:
    normalized = normalize_whitespace(text)
    return {
        "email": {item.lower() for item in EMAIL_RE.findall(normalized)},
        "phone": {normalize_whitespace(item) for item in PHONE_RE.findall(normalized)},
        "url": {item.lower() for item in URL_RE.findall(normalized)},
        "linkedin": {item.lower() for item in LINKEDIN_RE.findall(normalized)},
        "github": {item.lower() for item in GITHUB_RE.findall(normalized)},
    }


def extract_skill_set(text: str) -> set[str]:
    raw = text.replace(" and ", ", ")
    chunks = re.split(r"[\n,;|]+", raw)
    skills: set[str] = set()
    for chunk in chunks:
        cleaned = normalize_text(chunk)
        cleaned = re.sub(
            r"^(key skills|skills|qualifications|strongest points|the candidate has|includes)\s*",
            "",
            cleaned,
        )
        if not cleaned:
            continue
        if len(cleaned.split()) > 6:
            continue
        skills.add(cleaned)
    return skills


def set_prf(reference: set[str], prediction: set[str]) -> dict[str, float]:
    if not reference and not prediction:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact_match": 1.0}
    if not reference or not prediction:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "exact_match": 0.0}
    tp = len(reference & prediction)
    precision = tp / len(prediction) if prediction else 0.0
    recall = tp / len(reference) if reference else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact_match": 1.0 if reference == prediction else 0.0,
    }


def macro_f1(reference_labels: list[str], predicted_labels: list[str]) -> dict[str, float]:
    labels = sorted(set(reference_labels) | set(predicted_labels))
    if not labels:
        return {"accuracy": 0.0, "macro_f1": 0.0}
    per_label_scores: list[float] = []
    correct = 0
    for label in labels:
        tp = fp = fn = 0
        for gold, pred in zip(reference_labels, predicted_labels):
            if gold == pred and gold == label:
                tp += 1
            elif pred == label and gold != label:
                fp += 1
            elif gold == label and pred != label:
                fn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        per_label_scores.append(f1)
    for gold, pred in zip(reference_labels, predicted_labels):
        if gold == pred:
            correct += 1
    return {
        "accuracy": round(correct / len(reference_labels), 4),
        "macro_f1": round(sum(per_label_scores) / len(per_label_scores), 4),
    }


def rouge_l_f1(reference: str, prediction: str) -> float:
    ref_tokens = normalize_whitespace(reference).split()
    pred_tokens = normalize_whitespace(prediction).split()
    if not ref_tokens and not pred_tokens:
        return 1.0
    if not ref_tokens or not pred_tokens:
        return 0.0

    previous = [0] * (len(pred_tokens) + 1)
    for ref_token in ref_tokens:
        current = [0]
        for index, pred_token in enumerate(pred_tokens, start=1):
            if ref_token == pred_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(current[-1], previous[index]))
        previous = current

    lcs = previous[-1]
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return round((2 * precision * recall) / (precision + recall), 4)


def build_model_card(
    *,
    repo_id: str,
    base_model: str,
    artifact_kind: str,
    prepared_manifest: dict[str, Any] | None = None,
    eval_summary: dict[str, Any] | None = None,
    privacy_note: str = "Contains resume-derived supervision. Keep private unless privacy review is complete.",
) -> str:
    dataset_section = "Prepared dataset manifest not supplied."
    if prepared_manifest:
        dataset_section = (
            f"- Source rows: {prepared_manifest.get('source_row_count', 'unknown')}\n"
            f"- Kept rows: {prepared_manifest.get('kept_row_count', 'unknown')}\n"
            f"- Max sequence length: {prepared_manifest.get('max_seq_length', 'unknown')}\n"
            f"- Split counts: {json.dumps(prepared_manifest.get('split_counts', {}), ensure_ascii=False)}"
        )

    eval_section = "Evaluation summary not supplied."
    if eval_summary:
        metrics = eval_summary.get("aggregate_metrics", {})
        eval_section = json.dumps(metrics, indent=2, ensure_ascii=False)

    return f"""---
library_name: mlx-lm
base_model: {base_model}
license: llama3.1
tags:
  - llama
  - lora
  - mlx
  - resume-assistant
model-index:
  - name: {repo_id}
    results: []
---

# {repo_id}

## Model Details

- Artifact kind: `{artifact_kind}`
- Base model: `{base_model}`
- Training method: `LoRA SFT with prompt masking`
- Intended runtime: `MLX / MLX-LM`, with optional post-training Ollama import

## Intended Use

This model is intended for resume-assistant style tasks such as summarization,
critique, category classification, skills extraction, and rewrite assistance.

## Dataset Provenance

{dataset_section}

## Evaluation Summary

```json
{eval_section}
```

## Limitations

- This model is fine-tuned on resume-oriented prompts and can overfit to that style.
- It should not be treated as a factual source for employment decisions.
- Contact details and work history can appear in training data; do not publish publicly without review.

## Privacy

{privacy_note}
"""


def verify_hf_model_access(model_name: str) -> tuple[bool, str | None]:
    from pathlib import Path as _Path

    if _Path(model_name).exists():
        return True, None

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return True, None

    token = get_hf_token(required=False)
    try:
        hf_hub_download(
            repo_id=model_name,
            filename="config.json",
            token=token,
            local_files_only=False,
        )
        return True, None
    except Exception as exc:
        return False, str(exc)
