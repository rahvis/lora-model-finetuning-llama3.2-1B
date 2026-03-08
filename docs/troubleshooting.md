# Troubleshooting

This document captures the concrete issues encountered while building and releasing this workflow.

## 1. MLflow `FileStore` dataset error

Symptom:

- `create_dataset is not supported with FileStore`

Cause:

- `mlflow ui --backend-store-uri file:mlruns` does not support the dataset logging path used here.

Fix:

- use PostgreSQL-backed MLflow
- start MLflow with:

```bash
bash scripts/start_mlflow_server.sh
```

## 2. Gated Hugging Face model access

Symptom:

- `401/403` errors against `meta-llama/...`

Cause:

- gated model access was not available to the active account/token

Fix:

- the workflow was switched to the public model `mlx-community/Llama-3.2-1B-Instruct-bf16`

## 3. Out-of-memory on Apple Silicon

Symptom:

- Metal runtime OOM during training

Primary causes encountered:

- `--max-seq-length 2048`
- `--grad-accumulation-steps 16`
- more trainable layers than the M4 low-memory path tolerated

Fixes used in this repo:

- `max_seq_length: 1024`
- `grad_accumulation_steps: 4`
- `num_layers: 4`
- `grad_checkpoint: true`
- LoRA rank reduced to `8`

Important:

- CLI arguments override the config file. Passing high-memory CLI values can undo the safe config.

## 4. `nan` losses and broken fused model outputs

Symptom:

- train/val/test loss became `nan`
- fused model generated junk output such as repeated punctuation

Cause:

- unstable smoke/pilot run artifact

What to do:

- do not treat the included smoke/pilot fused artifact as production quality
- use it as a reproducibility example only
- rerun training with stable finite losses before publishing a final public model

## 5. Hugging Face publish 403 errors

Symptom:

- repo creation failed with `403 Forbidden`

Cause:

- the active token had no repo create/write permissions under the `vishwr` namespace

Fix:

- use `hf auth login`
- ensure the active token has model repo create/write access
- verify with:

```bash
hf auth whoami
hf repo create vishwr/test-model --type model --private
```

## 6. Space should use the fused standalone model

Symptom:

- public inference setup is awkward or fails when pointed at an adapter-only repo

Fix:

- point the Space at the fused standalone repo, not the adapter repo
- set:

```bash
MODEL_ID=vishwr/llama-3.2-1b-resume-assistant-v1
```

## 7. GitHub LFS 2 GB hard limit

Symptom:

- GitHub rejects a single LFS object larger than 2 GB

Cause:

- `artifacts/.../fused_model/model.safetensors` was about 2.3 GB

Fix used in this repo:

- remove the raw fused weight file from the GitHub repo
- keep fused-model metadata and tokenizer files here
- distribute the standalone fused weights through Hugging Face instead of GitHub
