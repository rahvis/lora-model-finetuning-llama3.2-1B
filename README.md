# Resume Assistant Fine-Tuning Repro Repo

This repository packages the end-to-end workflow used to:

- prepare a resume-assistant chat dataset
- fine-tune `mlx-community/Llama-3.2-1B-Instruct-bf16` locally on Apple Silicon with MLX LoRA
- track runs with PostgreSQL-backed MLflow
- evaluate adapter outputs
- publish model artifacts to Hugging Face
- deploy a public Hugging Face Space for inference

This repo is structured as a tutorial-style reproducibility project. It includes the scripts, configs, documentation, raw input data, prepared splits, and one concrete training run artifact trail.

One exception is the raw fused weight file `artifacts/.../fused_model/model.safetensors`. GitHub rejects single LFS objects larger than 2 GB, so the repo keeps the fused-model metadata and documents that the standalone fused weights should be distributed through Hugging Face instead of GitHub.

## What is included

- `scripts/` - dataset prep, training, evaluation, publishing, MLflow bootstrap
- `configs/` - low-memory MLX LoRA training config
- `space/` - Gradio app for Hugging Face Spaces
- `data/` - raw JSONL datasets included from the source workspace
- `prepared/` - prepared dataset split `resume_chat_v1_1024`
- `artifacts/` - one concrete run, including adapters, eval outputs, and fused-model metadata
- `docs/` - runbook, plan, troubleshooting, and local workflow notes

## Repository layout

```text
.
├── README.md
├── LICENSE
├── .env.example
├── .gitattributes
├── .gitignore
├── configs/
├── data/
├── prepared/
├── artifacts/
├── scripts/
├── space/
└── docs/
```

## Base model and target artifacts

Canonical base model used in this repo:

- `mlx-community/Llama-3.2-1B-Instruct-bf16`

Prepared dataset used for the low-memory path:

- `prepared/resume_chat_v1_1024`

Target Hugging Face model repos referenced by this workflow:

- adapter: `vishwr/llama-3.2-1b-resume-assistant-lora-v1`
- fused standalone model: `vishwr/llama-3.2-1b-resume-assistant-v1`

## Large files and Git LFS

This repo includes full data and model outputs. Those assets are configured for Git LFS.

Before cloning or pushing:

```bash
git lfs install
```

After cloning:

```bash
git lfs pull
```

Large tracked areas:

- `data/**`
- `prepared/**`
- `artifacts/**`

Without Git LFS, the repository will not behave correctly on GitHub.

## Security and secrets

Do not commit:

- `.env`
- tokens
- local database URIs with credentials
- `.venv/`
- `mlruns/`
- `mlflow.db`

Use `.env.example` as the template.

Important:

- the included datasets and model artifacts may contain resume-style personal information
- review privacy and sharing implications before making the repo public
- this repo is technically reproducible, but public publication of raw data should be a conscious decision

## Quickstart

### 1. Environment setup

```bash
cp .env.example .env
source .venv/bin/activate
```

Set the required values in `.env`:

```bash
HF_TOKEN=...
HUGGINGFACE_USER_NAME=...
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_BACKEND_STORE_URI=postgresql+psycopg://USER:PASSWORD@HOST:5432/mlflow
MLFLOW_ARTIFACT_ROOT=file:///ABSOLUTE/PATH/TO/mlartifacts
MLFLOW_EXPERIMENT_NAME=llama31_resume_sft_local
```

Log in to Hugging Face:

```bash
hf auth login
hf auth whoami
```

The active token must have repo create/write permissions for your user namespace.

### 2. Dataset preparation

```bash
.venv/bin/python scripts/prepare_resume_dataset.py \
  --input data/training_data.jsonl \
  --output-root prepared \
  --dataset-version resume_chat_v1_1024 \
  --max-seq-length 1024 \
  --overwrite
```

Expected outputs:

- `prepared/resume_chat_v1_1024/train.jsonl`
- `prepared/resume_chat_v1_1024/valid.jsonl`
- `prepared/resume_chat_v1_1024/test.jsonl`
- `prepared/resume_chat_v1_1024/manifest.json`
- `prepared/resume_chat_v1_1024/drop_audit.jsonl`

Observed manifest stats from the included runbook:

- source rows: `2988`
- kept rows: `1384`
- train/valid/test: `1242 / 66 / 76`
- token mean: `708.1`
- token max: `1023`

### 3. Start MLflow

```bash
bash scripts/start_mlflow_server.sh
```

Open:

- `http://127.0.0.1:5000`

Do not use `mlflow ui --backend-store-uri file:mlruns` in this workflow.

### 4. Run the local fine-tune

```bash
.venv/bin/python scripts/run_mlx_lora_with_mlflow.py \
  --prepared-data prepared/resume_chat_v1_1024 \
  --base-config configs/mlx_resume_lora.yaml \
  --iters 20
```

This repo uses a low-memory config optimized for the local Apple Silicon path:

- `num_layers: 4`
- `max_seq_length: 1024`
- `grad_accumulation_steps: 4`
- `grad_checkpoint: true`
- LoRA rank `8`

Important:

- CLI overrides can reintroduce OOM if you pass larger sequence length or accumulation values.

### 5. Evaluate the adapter

```bash
.venv/bin/python scripts/evaluate_resume_adapter.py \
  --prepared-data prepared/resume_chat_v1_1024 \
  --model mlx-community/Llama-3.2-1B-Instruct-bf16 \
  --adapter-path artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/adapters \
  --sample-size 100
```

Expected eval outputs under the run folder:

- `eval/predictions.jsonl`
- `eval/summary.json`
- `eval/side_by_side.md`

### 6. Publish to Hugging Face

Publish adapter:

```bash
.venv/bin/python scripts/publish_hf_artifacts.py \
  --artifact-path artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/adapters \
  --artifact-kind adapter \
  --prepared-manifest prepared/resume_chat_v1_1024/manifest.json \
  --eval-summary artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/eval/summary.json
```

Publish fused model separately through Hugging Face rather than GitHub if you need a standalone deployable model.

### 7. Deploy the Hugging Face Space

Create the Space:

```bash
hf repo create vishwr/resume-assistant-demo --type space --space-sdk gradio --no-private
```

Upload the `space/` app:

```bash
hf upload vishwr/resume-assistant-demo space . --repo-type space
```

Set the Space environment variable:

```bash
MODEL_ID=vishwr/llama-3.2-1b-resume-assistant-v1
```

The Space code lives in `space/app.py`.

## Included artifacts

This repo includes a concrete run at:

- `artifacts/finetune/resume_lora_2026-03-08T10:47:43.973039+00:00/`

That run includes:

- adapter checkpoints
- eval outputs
- logs and metrics
- fused-model metadata and tokenizer files

Treat it as a reproducibility artifact trail, not as a claim of final production model quality.

## Known limitations

- the included smoke/pilot run is not a claim of stable production quality
- earlier 8B and gated-model paths were superseded by the 1B public MLX path
- raw datasets and run artifacts make the repo large; Git LFS is required
- the raw fused standalone weight file is intentionally omitted here because GitHub rejects single LFS objects larger than 2 GB
- privacy review is required before publishing the raw dataset publicly
- adapter-only repos are fine for release, but public inference is simpler with the fused standalone model repo

## Documentation map

- `docs/runbook.md` - full release runbook
- `docs/finetuning-plan.md` - broader fine-tuning design plan
- `docs/local-mlx-workflow.md` - local workflow notes
- `docs/troubleshooting.md` - concrete issues encountered and fixes

## Suggested push flow

```bash
git add .
git status
git commit -m "Initial reproducibility repo"
git remote add origin <your-github-repo-url>
git push -u origin main
```

If pushing to GitHub, confirm Git LFS is enabled on the destination repo first.
