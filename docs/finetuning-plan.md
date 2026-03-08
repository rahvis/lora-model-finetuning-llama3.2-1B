# End-to-End Llama 3.1 8B Fine-Tuning Blueprint for macOS M4

## 1. Objective

This document is the full runbook for fine-tuning a Llama 3.1 8B model on Apple Silicon, evaluating it properly, and serving it locally with Ollama.

It is written to answer 3 questions clearly:

1. What is possible on a MacBook M4?
2. What is the recommended path for a first serious local fine-tune?
3. What does a more enterprise-grade fine-tuning lifecycle look like beyond a basic local experiment?

The default recommendation in this plan is:

- Do not fine-tune Ollama's downloaded GGUF directly.
- Fine-tune a Hugging Face / MLX-compatible `Meta-Llama-3.1-8B-Instruct` base with LoRA.
- Keep the output as an adapter first.
- Evaluate the adapter thoroughly.
- Only then import the adapter or a merged model into Ollama.

## 2. Current Reality in This Repo

### 2.1 Dataset facts

The current dataset under [data/training_data.jsonl](/Users/rahulvishwakarma/Documents/GitHub/llama3.1-8B/data/training_data.jsonl) has the following confirmed properties:

- Rows: `22,855`
- File size: `144 MB`
- Format: every sampled row uses `messages = [system, user, assistant]`
- Structural validity: sampled rows parse correctly as chat fine-tuning JSONL

The first 1,000 sampled rows show:

- Average `user.content` length: about `4,551.8` characters
- Average `assistant.content` length: about `1,014.6` characters
- Maximum sampled `user.content` length: `47,760` characters
- Maximum sampled `assistant.content` length: `16,257` characters

### 2.2 Semantic fit

This dataset is structurally usable for supervised fine-tuning, but semantically it is a resume-assistant dataset, not a frontline/local-jobs dataset.

That means:

- If the target behavior is resume summarization, critique, extraction, categorization, or resume coaching, this dataset is directionally suitable after cleaning and splitting.
- If the target behavior is WorkOnward-style frontline/local-jobs extraction or generation, this dataset is misaligned and should not be the main fine-tuning corpus.

### 2.3 Local environment snapshot

Current local facts in this repo:

- Ollama has `llama3.1:8b` installed locally.
- The current repo venv is Python `3.14.0`.
- The current repo venv does not have a fine-tuning stack installed:
  - `mlx-lm`
  - `mlx`
  - `torch`
  - `torchtune`
  - `peft`
  - `mlflow`
  - `tensorboard`
  - `wandb`
- The currently visible workspace snapshot exposes `data/` and `notes.md`.
- If a previously used `scripts/` tree is absent when implementation starts, recreate it deliberately instead of assuming it exists.

This matters because setup is not optional. The training toolchain must be installed explicitly before any fine-tuning work begins.

## 3. What Is Possible vs What Is Recommended on an M4 Mac

### 3.1 Possible on a MacBook M4

You can realistically do all of the following on Apple Silicon:

- Dataset cleaning, filtering, deduplication, and token-length analysis
- Baseline inference with Ollama
- LoRA-based supervised fine-tuning of Llama-class 7B/8B models with MLX-compatible tooling
- Adapter-only checkpointing
- Offline evaluation on a held-out validation/test split
- Basic benchmark runs on a subset of standard tasks
- Importing adapters or merged weights into Ollama for local inference

### 3.2 Not the default recommendation on a MacBook M4

These are possible in some contexts, but not the recommended first path here:

- Full fine-tuning of all model weights for an 8B model
- Large-scale QLoRA/CUDA-style pipelines intended for Nvidia ecosystems
- Preference optimization as the first step
- Training directly against Ollama's quantized runtime artifact

### 3.3 Recommended local path

For a first serious local fine-tuning run on M4:

- Base model: `Meta-Llama-3.1-8B-Instruct` or equivalent MLX/HF-compatible instruct weights
- Training method: `SFT + LoRA`
- Loss masking: apply loss only to assistant tokens
- Framework of record: `MLX / MLX-LM`
- Serving target: `Ollama` after evaluation, not during training

## 4. Approach Comparison

### 4.1 No fine-tuning

Use case:

- Prompt engineering
- Retrieval augmentation
- Schema-constrained generation

Pros:

- Cheapest and fastest
- Zero training risk
- Easiest rollback

Cons:

- Limited task adaptation
- Less style consistency
- Harder to get reliable structured output on specialized tasks

When to choose:

- Small dataset
- Weak task alignment
- Need quick validation before training

### 4.2 SFT + LoRA on Apple Silicon via MLX

Pros:

- Native Apple Silicon path
- Practical for 8B models on local hardware
- Small adapter artifacts
- Lower storage and retraining cost
- Good fit for iterative experimentation

Cons:

- Slower than mature CUDA setups
- Less ecosystem coverage than Hugging Face + Nvidia
- Still requires careful memory and sequence-length tuning

Recommendation:

- This is the default local path for your M4

### 4.3 SFT + LoRA or QLoRA on Nvidia via torchtune / PEFT

Pros:

- Strongest training ecosystem
- More recipes, examples, and community support
- Better throughput and larger-scale experimentation

Cons:

- Not local-first on macOS
- Requires a different hardware path
- More environment complexity if you are committed to local Apple Silicon

Recommendation:

- Use this if local throughput becomes the bottleneck or if you need larger experiments

### 4.4 Full fine-tuning

Pros:

- Maximum adaptation freedom
- Can change the model more deeply than LoRA

Cons:

- Highest memory, storage, and runtime cost
- Highest overfitting risk
- Poor default choice for local 8B work on a Mac

Recommendation:

- Not recommended as v1

### 4.5 Continued pretraining plus SFT

Pros:

- Useful for very large domain corpora
- Helps if domain language is fundamentally different from base model distribution

Cons:

- High complexity
- Requires much larger corpus and longer training
- Not justified by the current dataset

Recommendation:

- Not a first-step approach here

### 4.6 Post-SFT preference tuning: DPO / RLHF / RLAIF

Pros:

- Can improve behavior, ranking, style alignment, and refusal behavior
- Useful after SFT when multiple valid outputs exist

Cons:

- Requires preference data or strong reward design
- Adds major pipeline complexity
- Easy to misuse if the SFT foundation is weak

Recommendation:

- Consider only after SFT is stable and properly evaluated

## 5. Hard Recommendation

### 5.1 If the real target is the current resume-assistant dataset

Do this:

- Fine-tune `Meta-Llama-3.1-8B-Instruct`
- Use `SFT + LoRA`
- Save adapter checkpoints first
- Evaluate against held-out resume tasks
- Merge only if deployment needs a single standalone artifact

### 5.2 If the real target is WorkOnward / frontline-local-jobs behavior

Do not do this:

- Do not train on `data/training_data.jsonl` as the main corpus

Do this instead:

- Replace the main training set with an aligned frontline/local-jobs dataset
- Keep the resume dataset completely separate
- Fine-tune only after task alignment is clear

## 6. Training Design Choices

### 6.1 Base model choice

Use:

- `Meta-Llama-3.1-8B-Instruct`

Reason:

- Your dataset is chat-style and assistant-oriented
- Instruct models require less behavioral correction than base models
- Adapter fine-tuning on top of instruct weights is usually the best starting point for SFT

### 6.2 Why not fine-tune Ollama's local GGUF directly

Because:

- Ollama is primarily an inference and packaging runtime
- The local Ollama model is a deployment artifact, not the best training artifact
- Training workflows are designed around full-precision or adapter-compatible HF/MLX weights
- Ollama explicitly supports importing Safetensors adapters and models after training

### 6.3 Recommended local framework

Use:

- `mlx-lm`

Why:

- It is Apple Silicon focused
- It supports generation and fine-tuning on Apple hardware
- It is a more natural fit than trying to force a CUDA-first stack on a Mac

### 6.4 Recommended hyperparameters for the first pass

Start with:

- Max sequence length: `2048`
- Micro-batch size: `1`
- Gradient accumulation: `16`
- Epochs: `2`
- Learning rate: `1e-4`
- Warmup ratio: `0.03`
- LoRA rank: `16`
- LoRA alpha: `32`
- LoRA dropout: `0.05`
- Target modules:
  - `q_proj`
  - `k_proj`
  - `v_proj`
  - `o_proj`
  - `gate_proj`
  - `up_proj`
  - `down_proj`
- Checkpoint cadence:
  - save on fixed eval intervals
  - keep best by validation loss
  - also keep best by task metric

Move to `4096` context only if:

- token-length analysis justifies it
- memory headroom is confirmed
- throughput remains acceptable

### 6.5 Loss policy

Use masked SFT:

- Compute loss only on assistant tokens
- Do not backpropagate on system/user prompt tokens

Why:

- This trains the model to predict the answer, not to memorize prompts
- It reduces noisy gradient contribution from prompt prefixes

## 7. Dataset Preparation Policy

### 7.1 Required preprocessing

Every run must:

- Validate every line as JSONL
- Validate every row as chat format
- Remove corrupted rows
- Remove exact duplicates
- Remove near-duplicates where appropriate
- Create deterministic train/validation/test splits
- Deduplicate before splitting to avoid leakage

### 7.2 Tokenization and length analysis

Before training:

- Tokenize the cleaned dataset with the exact tokenizer used by the chosen base model
- Compute:
  - min token length
  - max token length
  - mean token length
  - p50, p90, p95, p99
  - proportion above 2k, 4k, 8k

Decision rule:

- If extreme long examples are rare, drop them or chunk them
- Do not silently truncate the whole corpus and pretend nothing happened

### 7.3 Split policy

Recommended split:

- Train: `90%`
- Validation: `5%`
- Test: `5%`

Requirements:

- fixed random seed
- saved split manifest
- stable row IDs or hashes

### 7.4 Dataset manifest

Store a manifest alongside the cleaned dataset with:

- source file name
- cleaned file name
- row counts before and after cleaning
- duplicate removal counts
- token-length distribution
- split counts
- hashing method
- dataset hash
- preprocessing version

## 8. Training Workflow

### Phase 0. Environment setup

Create a training environment separate from the current repo venv if needed.

Minimum packages to evaluate:

- `mlx-lm`
- optionally `mlflow`
- optionally `tensorboard`
- plotting utilities

Because the current venv is Python `3.14.0` and has no training stack installed, confirm package compatibility at setup time rather than assuming it.

### Phase 1. Baseline

Before any fine-tuning:

- Run baseline prompts against the unfine-tuned instruct model
- Save outputs
- Score them with the same evaluation harness you will use after training

This is mandatory. Without a baseline, you cannot prove improvement.

### Phase 2. Small dry-run

Use `100-500` cleaned examples first.

Goal:

- confirm training loop works
- verify prompt masking
- verify checkpoint writing
- verify evaluation scripts
- verify no obvious formatting regressions

### Phase 3. First full LoRA run

Run the first full adapter-only SFT job on the full cleaned dataset with the hyperparameters above.

Track:

- train loss
- validation loss
- perplexity
- learning rate
- gradient norm
- wall time
- tokens/sec
- examples/sec
- memory usage

### Phase 4. Checkpoint evaluation

At each eval point:

- score validation loss
- run task metrics
- compare outputs side by side against baseline
- keep the best adapter by domain outcome, not loss alone

### Phase 5. Final evaluation

After selecting the winning checkpoint:

- run the held-out test set
- run task-specific evaluations
- run standard benchmark regressions
- produce a short evaluation report

### Phase 6. Deployment packaging

If the adapter passes:

- keep adapter-only artifact as primary training output
- optionally create merged Safetensors
- optionally create GGUF
- optionally import into Ollama

### Phase 7. Post-training acceptance gate

Accept only if:

- validation loss improved or stayed healthy
- task metrics improved materially
- output format quality stayed stable
- hallucination rate did not worsen materially
- general benchmark regression is acceptable

Reject and retrain if:

- loss improves but task metrics regress
- format validity drops
- hallucination increases
- domain quality becomes brittle or repetitive

## 9. How Loss Is Calculated

### 9.1 Training loss

Use token-level cross-entropy on assistant tokens only.

Formula:

- `loss = -(1/N) * sum(log p(target_token_i | previous_tokens))`

Where:

- `N` is the number of assistant tokens included in the loss mask
- prompt tokens are excluded from `N`

### 9.2 Validation loss

Same calculation as training loss, but on the validation split and without weight updates.

### 9.3 Perplexity

Compute:

- `perplexity = exp(loss)`

Interpretation:

- lower is better
- use only as a secondary metric
- good perplexity does not guarantee task usefulness

## 10. Plots and Tracking

### 10.1 Minimum local tracking

You must record:

- run config in JSON/YAML
- metrics per step in CSV/JSON
- saved plots in PNG

### 10.2 Recommended local tracking

Use:

- TensorBoard for scalars and curves

Track:

- train loss vs step
- validation loss vs step
- perplexity vs epoch
- learning rate vs step
- gradient norm vs step
- throughput vs step
- memory usage vs step

### 10.3 Stronger experiment tracking

Use one of:

- MLflow
- Weights & Biases

Why:

- config versioning
- artifact lineage
- checkpoint comparisons
- richer run comparisons
- model registry options

### 10.4 Required visualizations

Produce:

- training loss curve
- validation loss curve
- perplexity curve
- learning-rate schedule
- gradient norm curve
- throughput curve
- JSON validity rate by checkpoint
- field-level F1 / exact match by checkpoint
- NER precision / recall / F1 by checkpoint
- side-by-side output comparison: base vs fine-tuned

## 11. Evaluation Framework

### 11.1 Domain evaluation

For structured tasks, calculate:

- exact JSON parse rate
- schema conformance rate
- field-level exact match
- field-level F1
- NER precision
- NER recall
- NER F1
- hallucination / unsupported-claim rate
- response completeness
- human quality rubric:
  - correctness
  - usefulness
  - consistency
  - tone
  - groundedness

### 11.2 General regression evaluation

Run a benchmark subset to detect capability drift:

- HellaSwag
- ARC Easy
- ARC Challenge
- Winogrande
- MMLU or selected MMLU domains
- TruthfulQA where relevant

Use:

- `lm-evaluation-harness` for standard benchmarks

### 11.3 Human evaluation

For any production-bound model, add manual review.

Sample review set:

- `100-300` held-out prompts

Review criteria:

- format adherence
- groundedness
- hallucination rate
- consistency
- domain usefulness

## 12. Model Artifacts and Where They Are Saved

### 12.1 Adapter-only checkpoint

What it is:

- LoRA adapter weights only

Why it matters:

- smallest artifact
- easiest to version
- easiest to compare
- easiest rollback

Recommended save path:

- `artifacts/finetune/<run_id>/adapter/`

### 12.2 Training checkpoints

What they are:

- intermediate adapter states and trainer states

Recommended save path:

- `artifacts/finetune/<run_id>/checkpoints/`

### 12.3 Metrics and plots

Recommended save path:

- `artifacts/finetune/<run_id>/metrics/`

### 12.4 Merged Safetensors model

What it is:

- base model plus adapter fused into one HF-style model artifact

Recommended save path:

- `artifacts/finetune/<run_id>/merged-safetensors/`

### 12.5 GGUF export

What it is:

- runtime-oriented artifact for llama.cpp/Ollama-style environments

Recommended save path:

- `artifacts/finetune/<run_id>/gguf/`

### 12.6 Ollama-created model

When you import to Ollama, the model will be stored on macOS under:

- `~/.ollama/models`

Alternate location:

- any location set via `OLLAMA_MODELS`

### 12.7 Other ways to save the fine-tuned model

Possible storage patterns:

- adapter-only local folder
- merged local folder
- GGUF local folder
- Ollama local model store
- MLflow artifact store
- object storage archive
- model registry

## 13. Serving Choices: Standalone vs Merge

### 13.1 Adapter-only serving

Pattern:

- keep base model separate
- apply adapter at inference

Pros:

- smallest storage footprint
- fast iteration
- easier rollback
- multiple adapters can share one base

Cons:

- base and adapter must stay compatible
- some runtimes are less convenient than merged deployment
- packaging can be more complex

### 13.2 Merged model serving

Pattern:

- fuse the adapter into base weights

Pros:

- single model artifact
- easiest for simple deployment
- simplest handoff to runtimes expecting one model

Cons:

- much larger artifact
- every adapter revision requires re-merge
- harder A/B management

### 13.3 Model merging of multiple adapters

Pattern:

- combine multiple adapters or merge multiple fine-tuned branches

Pros:

- can combine capabilities in research settings

Cons:

- quality can degrade unpredictably
- debugging is harder
- not recommended for first productionized run

Recommendation:

- Start adapter-only
- Merge only after acceptance
- Avoid multi-adapter merge in v1

## 14. Importing into Ollama

### 14.1 Adapter import

Use a `Modelfile` like:

```text
FROM <base model name>
ADAPTER /path/to/safetensors/adapter/directory
```

Then:

```bash
ollama create my-model
ollama run my-model
```

Important rule:

- The base model in `FROM` must match the base model used to create the adapter.

### 14.2 Merged model import

If you have merged Safetensors weights:

```text
FROM /path/to/safetensors/directory
```

Then:

```bash
ollama create my-model
```

### 14.3 GGUF import

If you export a GGUF model:

```text
FROM /path/to/file.gguf
```

If you export a GGUF adapter:

```text
FROM <base model name>
ADAPTER /path/to/file.gguf
```

### 14.4 Quantization after merge

If you need a more deployable local artifact:

- merge first
- quantize only after the merged model is accepted

Reason:

- quantization changes quality
- evaluation should happen before and after quantization if that artifact will be deployed

## 15. Enterprise-Grade Fine-Tuning Lifecycle

Enterprise teams usually add the following layers around training:

### 15.1 Governance and data readiness

- problem framing and KPI definition
- model-license review
- dataset license review
- privacy and PII review
- redaction policy
- retention policy
- data versioning
- leakage checks
- deduplication
- annotation guidelines

### 15.2 Baseline strategy

- prompt-only baseline
- retrieval baseline if relevant
- zero-shot benchmark before training

### 15.3 Training governance

- design review for LoRA vs QLoRA vs full fine-tune vs DPO
- environment capture
- exact config capture
- fixed seeds
- reproducible runbook

### 15.4 Experiment management

- run tracking
- checkpoint lineage
- artifact versioning
- model registry
- approval workflow

### 15.5 Evaluation and safety

- offline metrics
- human review
- red-teaming
- safety review
- regression suite

### 15.6 Deployment and operations

- canary rollout
- rollback path
- monitoring for latency, cost, format validity, hallucinations, and user satisfaction

## 16. Interviewer-Focused Q&A Appendix

### 16.1 Key definitions

- `SFT`: Supervised Fine-Tuning using prompt-response pairs
- `LoRA`: Low-Rank Adaptation; train small adapter matrices instead of all model weights
- `QLoRA`: quantization-aware adapter fine-tuning, usually associated with CUDA workflows
- `Full fine-tune`: update all model weights
- `DPO`: Direct Preference Optimization, uses preference pairs after SFT
- `Adapter`: small trainable delta on top of a base model
- `Merge`: fuse adapter weights into the base model
- `Quantization`: compress model weights to lower precision for cheaper inference
- `Cross-entropy loss`: token prediction loss used during language-model training
- `Perplexity`: exponential of loss; lower is better
- `Overfitting`: model memorizes training patterns but generalizes poorly
- `Catastrophic forgetting`: model loses prior capabilities while adapting to a narrow domain
- `Validation leakage`: overlap or contamination between train and validation/test data
- `Registry`: system of record for model versions and status
- `Canary`: limited deployment before full rollout
- `Rollback`: reverting to a previous known-good version

### 16.2 Prepared answers

Why this approach on an M4 Mac?

- Because LoRA on MLX is the most practical Apple Silicon path for an 8B model. It fits the local-hardware constraint better than full fine-tuning or a CUDA-first pipeline.

Why not train with Ollama directly?

- Because Ollama is the inference and packaging layer. Training is better done on adapter-compatible HF/MLX weights, then imported into Ollama afterward.

Why adapter first, merge later?

- Because adapter-first is smaller, cheaper, easier to version, easier to compare, and easier to roll back. Merge is a deployment convenience, not the best first artifact.

Why might the current dataset be wrong for the target task?

- Because structure alone is not enough. The current dataset is resume-assistant data. If the product task is frontline/local-job extraction or generation, the model would be optimized for the wrong behavior.

What is the main local training risk?

- Sequence length and memory pressure. The current dataset contains very long examples, so token-length analysis and chunk/drop strategy are mandatory.

## 17. Phase-by-Phase Checklist

### Phase 1. Dataset audit and alignment decision

- Confirm target task
- Confirm whether `data/training_data.jsonl` matches that task
- Build cleaned dataset and manifest

### Phase 2. Local dry-run on 100-500 rows

- Verify training loop
- Verify logging
- Verify checkpoint output
- Verify eval harness

### Phase 3. First LoRA training pass

- Run adapter-only SFT
- Track metrics
- Save checkpoints

### Phase 4. Checkpoint evaluation and error analysis

- Compare checkpoints
- Select best by domain outcome
- Review regressions

### Phase 5. Adapter import to Ollama

- Build Modelfile
- Import adapter
- Run smoke inference

### Phase 6. Merged-model export if needed

- Merge
- Optionally quantize
- Re-evaluate the merged or quantized artifact

### Phase 7. Final report and interview prep

- Summarize metrics
- Summarize tradeoffs
- Summarize deployment choice
- Summarize failure modes and mitigations

## 18. Best Practices

- Always keep a baseline before training
- Never train without validation and test splits
- Track config, seed, code version, and dataset hash on every run
- Preserve raw, cleaned, and filtered datasets separately
- Never merge before adapter acceptance
- Always run structured-output validation if the target task is structured output
- Run general regression checks after domain fine-tuning
- Prefer small dry-runs before full runs
- Make dataset alignment a first-class decision, not an afterthought

## 19. Final Recommendation

For this repo, the correct next decision is:

- If you want a resume assistant, proceed with LoRA SFT on `Meta-Llama-3.1-8B-Instruct` using a cleaned split of `data/training_data.jsonl`.
- If you want WorkOnward/frontline-local-jobs behavior, stop and replace the training dataset first.

Do not start by merging models.

Do not start by quantizing.

Do not start by importing a fine-tune into Ollama.

Start with:

- aligned data
- adapter-only SFT
- proper evaluation

## 20. References

- Ollama import and adapter support: <https://docs.ollama.com/import>
- Ollama Modelfile reference: <https://docs.ollama.com/modelfile>
- Ollama macOS storage locations: <https://docs.ollama.com/macos>
- Ollama FAQ: <https://docs.ollama.com/faq>
- MLX-LM project: <https://github.com/ml-explore/mlx-lm>
- MLX-LM PyPI package: <https://pypi.org/project/mlx-lm/>
- torchtune Llama 3 tutorial: <https://docs.pytorch.org/torchtune/0.1/tutorials/llama3.html>
- torchtune LoRA single-device recipe: <https://docs.pytorch.org/torchtune/0.3/recipes/lora_finetune_single_device.html>
- PEFT LoRA docs: <https://huggingface.co/docs/peft/main/package_reference/lora>
- MLflow tracking docs: <https://mlflow.org/docs/latest/ml/tracking/>
- PyTorch TensorBoard docs: <https://docs.pytorch.org/docs/stable/tensorboard.html>
- lm-evaluation-harness: <https://github.com/EleutherAI/lm-evaluation-harness>
