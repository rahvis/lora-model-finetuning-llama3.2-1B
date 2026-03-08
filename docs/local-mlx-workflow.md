# Local Resume Fine-Tuning Workflow

This repo now includes the local Apple Silicon path for:

1. preparing `data/training_data.jsonl`
2. training a LoRA adapter with `mlx_lm.lora`
3. tracking runs in MLflow
4. evaluating the adapter against the base model
5. publishing artifacts to Hugging Face

## 1. Create the training environment

```bash
bash scripts/bootstrap_training_env.sh
source .venv312/bin/activate
```

The scripts expect `.env` to provide at least:

```bash
HF_TOKEN=...
HUGGINGFACE_USER_NAME=...
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_BACKEND_STORE_URI=postgresql+psycopg://USER:PASSWORD@HOST:5432/mlflow
MLFLOW_ARTIFACT_ROOT=file:///ABSOLUTE/PATH/TO/mlartifacts
MLFLOW_EXPERIMENT_NAME=llama31_resume_sft_local
```

If you only have `HUGGINGFACE_API_KEY`, the Python runners now alias it to
`HF_TOKEN` automatically before invoking `mlx_lm`.

## 2. Prepare the dataset

```bash
python scripts/prepare_resume_dataset.py \
  --input data/training_data.jsonl \
  --output-root prepared \
  --dataset-version resume_chat_v1 \
  --max-seq-length 2048
```

The workflow now defaults to the public MLX-ready model
`mlx-community/Llama-3.2-1B-Instruct-bf16`, so dataset prep and training do not
depend on Meta gated-model access.

Outputs:

- `prepared/resume_chat_v1/train.jsonl`
- `prepared/resume_chat_v1/valid.jsonl`
- `prepared/resume_chat_v1/test.jsonl`
- `prepared/resume_chat_v1/manifest.json`
- `prepared/resume_chat_v1/drop_audit.jsonl`

## 3. Start MLflow with PostgreSQL backend

```bash
source .venv312/bin/activate
bash scripts/start_mlflow_server.sh
```

Open `http://127.0.0.1:5000`.

Do not use `mlflow ui --backend-store-uri file:mlruns` for this workflow. Newer MLflow dataset APIs are not supported by `FileStore`, which is the error you hit.

The startup script runs `python scripts/init_mlflow_db.py` before starting the server. That path creates the initial schema for a brand new PostgreSQL database and upgrades an existing one. Set `MLFLOW_RUN_DB_UPGRADE=0` only if you want to manage schema initialization separately.

## 4. Run training

```bash
python scripts/run_mlx_lora_with_mlflow.py \
  --prepared-data prepared/resume_chat_v1 \
  --base-config configs/mlx_resume_lora.yaml \
  --model mlx-community/Llama-3.2-1B-Instruct-bf16 \
  --epochs 2 \
  --batch-size 1 \
  --grad-accumulation-steps 16 \
  --max-seq-length 2048
```

Outputs land under `artifacts/finetune/<run_name>/`.

If the run fails immediately on a repo access error, your token is either
missing/invalid for `mlx_lm`, or you changed `--model` to a gated repo.

If memory is too tight on the 16 GB M4 Air, retry in this order:

1. reduce `--max-seq-length` to `1536`
2. reduce `--max-seq-length` to `1024`
3. edit `configs/mlx_resume_lora.yaml` and lower LoRA rank to `8`

## 5. Evaluate adapter vs base

```bash
python scripts/evaluate_resume_adapter.py \
  --prepared-data prepared/resume_chat_v1 \
  --model mlx-community/Llama-3.2-1B-Instruct-bf16 \
  --adapter-path artifacts/finetune/<run_name>/adapters \
  --sample-size 200
```

Key files:

- `artifacts/finetune/<run_name>/eval/predictions.jsonl`
- `artifacts/finetune/<run_name>/eval/summary.json`
- `artifacts/finetune/<run_name>/eval/side_by_side.md`

## 6. Publish adapter to Hugging Face

```bash
python scripts/publish_hf_artifacts.py \
  --artifact-path artifacts/finetune/<run_name>/adapters \
  --artifact-kind adapter \
  --prepared-manifest prepared/resume_chat_v1/manifest.json \
  --eval-summary artifacts/finetune/<run_name>/eval/summary.json
```

Use `--public` only after privacy and licensing review.

## 7. Optional: benchmark a fused model

After you create a fused model with:

```bash
python scripts/run_mlx_lora_with_mlflow.py \
  --prepared-data prepared/resume_chat_v1 \
  --fuse-after-train
```

run standard tasks:

```bash
bash scripts/run_lm_eval_harness.sh artifacts/finetune/<run_name>/fused_model
```
