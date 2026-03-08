# Release Runbook: Dataset -> Fine-Tune -> Hugging Face -> Space

This document consolidates the end-to-end release path that was set up in this repo for a local Apple Silicon fine-tuning workflow, artifact packaging, Hugging Face publishing, and public Space-based inference.

It documents the working path, the exact commands used, the files produced, and the operational details that mattered during setup.

## 1. Goal and final deliverables

The release flow in this repo produces four concrete outputs:

1. A prepared chat fine-tuning dataset under `prepared/resume_chat_v1_1024/`
2. A local MLX LoRA training run under `artifacts/finetune/<run_name>/`
3. A published Hugging Face model artifact:
   - adapter repo: `vishwr/llama-3.2-1b-resume-assistant-lora-v1`
   - standalone fused model repo: recommended separately for public inference
4. A public Hugging Face Space using the app under `space/`

The canonical base model used in the working path is:

- `mlx-community/Llama-3.2-1B-Instruct-bf16`

The canonical prepared dataset used for the low-memory training path is:

- `prepared/resume_chat_v1_1024`

## 2. Environment and prerequisites

This repo was set up and tested on:

- macOS on Apple Silicon
- local Python virtual environment: `.venv`
- PostgreSQL-backed MLflow
- Hugging Face CLI auth via `hf auth login`

### 2.1 Required environment variables

Do not hardcode secrets into docs. The scripts expect these variables to exist in `.env`:

```bash
HF_TOKEN=...
HUGGINGFACE_USER_NAME=...
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_BACKEND_STORE_URI=postgresql+psycopg://USER:PASSWORD@HOST:5432/mlflow
MLFLOW_ARTIFACT_ROOT=file:///ABSOLUTE/PATH/TO/mlartifacts
MLFLOW_EXPERIMENT_NAME=llama31_resume_sft_local
```

Notes:

- The repo scripts were updated to prefer the active Hugging Face CLI token from `hf auth login` over stale values in `.env`.
- A fine-grained Hugging Face token without repo write/create permissions failed during publish. The working path requires a token that can create and upload model repos under the `vishwr` namespace.

### 2.2 Activate the environment

```bash
source .venv/bin/activate
```

### 2.3 Hugging Face CLI login

The CLI installed by Homebrew is `hf`. If `huggingface-cli` is not available, `hf` is the supported command.

```bash
hf auth login
hf auth whoami
```

Verify before moving on:

- `hf auth whoami` returns your Hugging Face user
- the active token has model repo write/create rights for `vishwr`

## 3. Dataset preparation

The raw dataset lives at:

- `data/training_data.jsonl`

The accepted low-memory prep target is:

- `prepared/resume_chat_v1_1024`

### 3.1 Preparation command

```bash
.venv/bin/python scripts/prepare_resume_dataset.py \
  --input data/training_data.jsonl \
  --output-root prepared \
  --dataset-version resume_chat_v1_1024 \
  --max-seq-length 1024 \
  --overwrite
```

### 3.2 What this step does

This script:

- validates chat-format JSONL rows
- tokenizes using `mlx-community/Llama-3.2-1B-Instruct-bf16`
- removes exact duplicates
- removes near-duplicates
- drops rows that exceed the max sequence length
- writes train/valid/test splits and a manifest

### 3.3 Output files

After prep, these files should exist:

- `prepared/resume_chat_v1_1024/train.jsonl`
- `prepared/resume_chat_v1_1024/valid.jsonl`
- `prepared/resume_chat_v1_1024/test.jsonl`
- `prepared/resume_chat_v1_1024/manifest.json`
- `prepared/resume_chat_v1_1024/drop_audit.jsonl`

### 3.4 Observed manifest stats from this repo

From `prepared/resume_chat_v1_1024/manifest.json`:

- source rows: `2988`
- kept rows: `1384`
- split counts:
  - train: `1242`
  - valid: `66`
  - test: `76`
- max sequence length: `1024`
- token stats:
  - min: `95`
  - mean: `708.1`
  - p95: `948`
  - p99: `1015`
  - max: `1023`
- drop counts:
  - too long: `1166`
  - near duplicate: `433`
  - exact duplicate: `5`

Verify before moving on:

- `manifest.json` exists
- `train.jsonl`, `valid.jsonl`, and `test.jsonl` exist
- `tokenizer_model_used` in the manifest is `mlx-community/Llama-3.2-1B-Instruct-bf16`

## 4. MLflow + PostgreSQL setup

The MLflow workflow in this repo is configured to use PostgreSQL, not `file:mlruns`.

Reason:

- newer MLflow dataset APIs are not supported by `FileStore`
- `mlflow ui --backend-store-uri file:mlruns` was rejected in this workflow

### 4.1 Start the server

```bash
source .venv/bin/activate
bash scripts/start_mlflow_server.sh
```

What this script does:

- loads `.env`
- initializes or upgrades the MLflow SQL schema via `scripts/init_mlflow_db.py`
- starts `mlflow server` on `http://127.0.0.1:5000`

### 4.2 What to verify

- open `http://127.0.0.1:5000`
- confirm the experiment name matches `MLFLOW_EXPERIMENT_NAME`
- confirm no `FileStore` dataset error appears

### 4.3 Artifact locations

Training run artifacts are written in two places:

- local run folder: `artifacts/finetune/<run_name>/`
- MLflow artifact store: the location pointed to by `MLFLOW_ARTIFACT_ROOT`

## 5. Training configuration

The low-memory training config used in this repo is stored in:

- `configs/mlx_resume_lora.yaml`

### 5.1 Key config values

The accepted low-memory values are:

```yaml
model: "mlx-community/Llama-3.2-1B-Instruct-bf16"
num_layers: 4
batch_size: 1
iters: 2
val_batches: 4
learning_rate: 1.0e-4
steps_per_report: 1
steps_per_eval: 1
grad_accumulation_steps: 4
save_every: 2
test_batches: 4
max_seq_length: 1024
grad_checkpoint: true
lora rank: 8
lora scale: 16.0
```

### 5.2 Important operational warning

CLI arguments override the config.

That matters because passing values like these can reintroduce OOM:

- `--max-seq-length 2048`
- `--grad-accumulation-steps 16`

If you want the low-memory recipe, do not override those values on the command line unless you mean to change them.

## 6. Fine-tuning execution

### 6.1 Accepted smoke/pilot command

The working local smoke/pilot command is:

```bash
.venv/bin/python scripts/run_mlx_lora_with_mlflow.py \
  --prepared-data prepared/resume_chat_v1_1024 \
  --base-config configs/mlx_resume_lora.yaml \
  --iters 20
```

This command:

- loads `.env`
- resolves the low-memory config
- starts a tracked MLflow run
- trains a LoRA adapter with MLX
- writes logs, metrics, adapters, and optional fused artifacts under `artifacts/finetune/<run_name>/`

### 6.2 Files produced by a run

Each run creates a folder like:

- `artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/`

Within that run folder, the key files are:

- `config.yaml` - the resolved config used for the run
- `logs/train.log` - full training log
- `metrics/training_metrics.json` - parsed training/validation metrics
- `metrics/run_summary.json` - run metadata
- `plots/loss_curves.png` - generated loss plot
- `adapters/adapters.safetensors` - latest adapter weights
- `adapters/adapter_config.json` - adapter config
- `adapters/00000xx_adapters.safetensors` - checkpoint snapshots

### 6.3 What to verify after training

Check:

- the run folder exists
- `adapters/adapters.safetensors` exists
- `metrics/training_metrics.json` exists
- `logs/train.log` exists
- MLflow shows the run in the configured experiment

## 7. Evaluation artifacts

The repo also contains an evaluation step and outputs under the run folder:

- `eval/predictions.jsonl`
- `eval/summary.json`
- `eval/side_by_side.md`

Example evaluation command:

```bash
.venv/bin/python scripts/evaluate_resume_adapter.py \
  --prepared-data prepared/resume_chat_v1_1024 \
  --model mlx-community/Llama-3.2-1B-Instruct-bf16 \
  --adapter-path artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/adapters \
  --sample-size 100
```

Verify before moving on:

- `eval/summary.json` exists
- `eval/predictions.jsonl` exists
- `eval/side_by_side.md` exists

## 8. Adapter vs fused standalone model

This repo uses two artifact shapes:

### 8.1 Adapter artifact

Adapter output lives under:

- `artifacts/finetune/<run_name>/adapters/`

What it contains:

- LoRA weights only
- adapter config
- periodic adapter checkpoints

Use this when:

- you want the smallest artifact
- you want to keep base model and task adapter separate

### 8.2 Fused standalone model

Fused model output lives under:

- `artifacts/finetune/<run_name>/fused_model/`

What it contains:

- merged base + adapter weights
- tokenizer files
- config files
- a standalone model folder that can be loaded directly

Use this when:

- you want a single self-contained model repo
- you want easy Hugging Face Transformers or Space deployment

### 8.3 Fusing the model

If you want the fused model as part of the training flow:

```bash
.venv/bin/python scripts/run_mlx_lora_with_mlflow.py \
  --prepared-data prepared/resume_chat_v1_1024 \
  --base-config configs/mlx_resume_lora.yaml \
  --iters 20 \
  --fuse-after-train
```

If you want to fuse manually after training:

```bash
.venv/bin/python -m mlx_lm fuse \
  --model mlx-community/Llama-3.2-1B-Instruct-bf16 \
  --adapter-path artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/adapters \
  --save-path artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/fused_model
```

Verify before moving on:

- `fused_model/config.json` exists
- `fused_model/model.safetensors` exists
- `fused_model/tokenizer.json` exists

## 9. Hugging Face model publishing

### 9.1 Auth requirement that mattered in practice

`hf auth login` was necessary, but not sufficient by itself.

The active token also needed:

- model repo create permission
- model repo write/upload permission
- access to the `vishwr` user namespace

Tokens without those permissions failed during `create_repo`.

### 9.2 Publish the adapter repo

The adapter publish command is:

```bash
.venv/bin/python scripts/publish_hf_artifacts.py \
  --artifact-path artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/adapters \
  --artifact-kind adapter \
  --prepared-manifest prepared/resume_chat_v1_1024/manifest.json \
  --eval-summary artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/eval/summary.json
```

Target repo:

- `vishwr/llama-3.2-1b-resume-assistant-lora-v1`

### 9.3 Publish the fused standalone repo

For public inference with `transformers` or a Space, publish the fused model too:

```bash
.venv/bin/python scripts/publish_hf_artifacts.py \
  --artifact-path artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/fused_model \
  --artifact-kind merged \
  --prepared-manifest prepared/resume_chat_v1_1024/manifest.json \
  --eval-summary artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/eval/summary.json
```

Expected target repo:

- `vishwr/llama-3.2-1b-resume-assistant-v1`

Verify before moving on:

- model repo exists on Hugging Face
- README/model card is present
- files are visible in the repo

## 10. Public inference deployment with a Hugging Face Space

The repo already includes a Space app under:

- `space/app.py`
- `space/README.md`
- `space/requirements.txt`

The current app loads the model ID from `MODEL_ID` and defaults to:

- `vishwr/llama-3.2-1b-resume-assistant-v1`

That means the Space should point at the fused standalone model repo, not the adapter-only repo.

### 10.1 Create the Space repo

```bash
hf repo create vishwr/resume-assistant-demo \
  --type space \
  --space-sdk gradio \
  --no-private
```

### 10.2 Upload the Space files

```bash
hf upload vishwr/resume-assistant-demo \
  space \
  . \
  --repo-type space
```

### 10.3 Configure the Space model

In the Space settings, set:

- `MODEL_ID=vishwr/llama-3.2-1b-resume-assistant-v1`

Verify before moving on:

- Space builds successfully
- the Gradio UI loads
- generating from the UI pulls the public fused model repo

## 11. Local and public inference verification

### 11.1 Local fused-model inference

Use the fused model locally with:

```bash
.venv/bin/python -m mlx_lm generate \
  --model artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/fused_model \
  --prompt "Summarize this resume in 5 concise bullets.\n\nResume:\nName: Alex Johnson\nLocation: Austin, TX\nProfessional Summary: Customer support specialist with 3 years of experience handling email, chat, and phone support.\nExperience: Resolved customer issues, documented cases in CRM, improved response quality, trained 2 new hires.\nSkills: Customer Service, CRM, Communication, Problem Solving, Ticketing Systems\n\nReturn only 5 bullet points." \
  --max-tokens 200 \
  --verbose false
```

### 11.2 Public Space verification

After the Space is deployed:

- open `https://huggingface.co/spaces/vishwr/resume-assistant-demo`
- paste a short resume sample
- verify a response is generated through the public UI

## 12. Known caveats

This document is anchored to the accepted operational path, but these caveats still matter:

- Earlier gated-model attempts using Meta-hosted repos were abandoned because gated access blocked automation.
- Earlier 8B attempts were too heavy for the low-memory local path and were superseded by the 1B MLX path.
- Passing high-memory CLI overrides like `--max-seq-length 2048` can reintroduce OOM even if the config file is safe.
- Adapter-only repos are fine for release, but public `transformers`-based inference is cleaner with a fused standalone repo.
- Active Hugging Face auth matters more than stale `.env` tokens; the scripts were updated to prefer the active CLI token.
- The stored example run in `artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/` is a smoke/pilot artifact trail, not a claim of production-quality model performance.

## 13. Quick command checklist

### Dataset

```bash
.venv/bin/python scripts/prepare_resume_dataset.py \
  --input data/training_data.jsonl \
  --output-root prepared \
  --dataset-version resume_chat_v1_1024 \
  --max-seq-length 1024 \
  --overwrite
```

### MLflow

```bash
source .venv/bin/activate
bash scripts/start_mlflow_server.sh
```

### Fine-tune

```bash
.venv/bin/python scripts/run_mlx_lora_with_mlflow.py \
  --prepared-data prepared/resume_chat_v1_1024 \
  --base-config configs/mlx_resume_lora.yaml \
  --iters 20
```

### Evaluate

```bash
.venv/bin/python scripts/evaluate_resume_adapter.py \
  --prepared-data prepared/resume_chat_v1_1024 \
  --model mlx-community/Llama-3.2-1B-Instruct-bf16 \
  --adapter-path artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/adapters \
  --sample-size 100
```

### Publish adapter

```bash
.venv/bin/python scripts/publish_hf_artifacts.py \
  --artifact-path artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/adapters \
  --artifact-kind adapter \
  --prepared-manifest prepared/resume_chat_v1_1024/manifest.json \
  --eval-summary artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/eval/summary.json
```

### Publish fused model

```bash
.venv/bin/python scripts/publish_hf_artifacts.py \
  --artifact-path artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/fused_model \
  --artifact-kind merged \
  --prepared-manifest prepared/resume_chat_v1_1024/manifest.json \
  --eval-summary artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/eval/summary.json
```

### Create and upload Space

```bash
hf repo create vishwr/resume-assistant-demo --type space --space-sdk gradio --no-private
hf upload vishwr/resume-assistant-demo space . --repo-type space
```
