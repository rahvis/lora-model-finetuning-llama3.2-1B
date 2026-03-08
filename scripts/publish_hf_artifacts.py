#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from resume_finetune_common import (
    build_model_card,
    get_hf_token,
    get_hf_username,
    load_project_env,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish MLX fine-tuning artifacts to Hugging Face.")
    parser.add_argument("--artifact-path", type=Path, required=True)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--artifact-kind", choices=("adapter", "merged"), default="adapter")
    parser.add_argument("--base-model", default="mlx-community/Llama-3.2-1B-Instruct-bf16")
    parser.add_argument("--prepared-manifest", type=Path, default=None)
    parser.add_argument("--eval-summary", type=Path, default=None)
    parser.add_argument("--notes", default="")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def default_repo_id(artifact_kind: str) -> str:
    username = get_hf_username(required=True)
    suffix = "resume-assistant-lora-v1" if artifact_kind == "adapter" else "resume-assistant-v1"
    return f"{username}/llama-3.2-1b-{suffix}"


def load_json_if_exists(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def copy_artifact_tree(source: Path, destination: Path) -> None:
    if source.is_file():
        shutil.copy2(source, destination / source.name)
        return
    for item in source.iterdir():
        target = destination / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def format_token_permission_summary(api: Any, token: str) -> str:
    try:
        whoami = api.whoami(token=token)
    except Exception:
        return "Unable to inspect token permissions."

    auth = whoami.get("auth", {})
    access_token = auth.get("accessToken", {})
    display_name = access_token.get("displayName", "unknown")
    role = access_token.get("role", "unknown")
    fine_grained = access_token.get("fineGrained", {})
    global_permissions = fine_grained.get("global", [])
    scoped_permissions = fine_grained.get("scoped", [])

    scoped_summary = []
    for item in scoped_permissions:
        entity = item.get("entity", {})
        permissions = item.get("permissions", [])
        scoped_summary.append(f"{entity.get('type', 'unknown')}:{entity.get('name', 'unknown')}={permissions}")

    return (
        f"Token '{display_name}' role={role}, "
        f"global_permissions={global_permissions}, "
        f"scoped_permissions={scoped_summary or '[]'}"
    )


def main() -> None:
    args = parse_args()
    load_project_env()
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required for publishing. Install scripts/requirements-mlx-training.txt first."
        ) from exc

    if not args.artifact_path.exists():
        raise SystemExit(f"Artifact path not found: {args.artifact_path}")

    repo_id = args.repo_id or default_repo_id(args.artifact_kind)
    token = get_hf_token(required=True)
    prepared_manifest = load_json_if_exists(args.prepared_manifest)
    eval_summary = load_json_if_exists(args.eval_summary)

    with tempfile.TemporaryDirectory(prefix="hf_publish_") as temp_dir:
        staging_dir = Path(temp_dir)
        copy_artifact_tree(args.artifact_path, staging_dir)

        readme = build_model_card(
            repo_id=repo_id,
            base_model=args.base_model,
            artifact_kind=args.artifact_kind,
            prepared_manifest=prepared_manifest,
            eval_summary=eval_summary,
            privacy_note=args.notes
            or "Keep this repository private unless privacy and licensing review are complete.",
        )
        (staging_dir / "README.md").write_text(readme, encoding="utf-8")
        if args.prepared_manifest and args.prepared_manifest.exists():
            shutil.copy2(args.prepared_manifest, staging_dir / "prepared_manifest.json")
        if args.eval_summary and args.eval_summary.exists():
            shutil.copy2(args.eval_summary, staging_dir / "eval_summary.json")

        if args.dry_run:
            print(f"Dry run only. Staged files for {repo_id} under {staging_dir}")
            for item in sorted(staging_dir.rglob("*")):
                print(item.relative_to(staging_dir))
            return

        api = HfApi(token=token)
        try:
            api.create_repo(repo_id=repo_id, repo_type="model", private=not args.public, exist_ok=True)
        except HfHubHTTPError as exc:
            permission_summary = format_token_permission_summary(api, token)
            raise SystemExit(
                "Failed to create the Hugging Face repo.\n"
                f"Repo: {repo_id}\n"
                f"{permission_summary}\n"
                "This token does not have enough permissions to create a model repo under this namespace.\n"
                "Create a new Hugging Face token with write access to your user namespace, then update `.env` and log in again.\n"
                "If the repo already exists and your token has write access to it, rerun with `--repo-id <existing-repo>`.\n"
                f"Original error: {exc}"
            ) from exc
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(staging_dir),
            commit_message=f"Upload {args.artifact_kind} artifact",
        )
        print(f"Published to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
