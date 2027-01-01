# Two-Tier Agent — Experiment 1

This repository operationalises the locked **Two-Tier Agent: Persistent Executive + On-Demand Specialist** research programme. Its current scope is **Experiment 1 — executive adapter capacity**: test whether a 0.8B executive can acquire useful, mechanically verifiable routing capability through LoRA.

The repository adopts a hybrid structure inspired by [operational-method-ecology](https://github.com/incus-skills/operational-method-ecology): definitions, current investigative position, numbered investigations, and provenance traces are first-class alongside source, configuration, tests, and workflows. It is an experiment ecology, not a general-purpose agent framework.

## Entry surfaces

- [Experiment 1 contract](definitions/experiment-1-contract.md)
- [Current position](investigation/current-position.md)
- [01 — Executive adapter capacity](investigations/01-executive-adapter-capacity.md)
- [Initial intent trace](traces/initial-experiment-intent.md)
- [Day One checklist](docs/day-one.md)
- [PEFT to llama.cpp conversion](docs/adapter-conversion.md)
- [Full-hybrid LoRA profile](configs/experiment.yaml)
- [Attention-only LoRA comparator](configs/router_lora_attention_only.yaml)

## Layout

- `definitions/`: stable experimental definitions and acceptance criteria
- `investigation/`: current position and continuation state
- `investigations/`: numbered investigation records
- `traces/`: provenance and decision history
- `configs/`, `data/`: versioned configuration and schemas
- `src/`, `scripts/`, `tests/`: harness, operator entry points, CPU-safe tests
- `.github/workflows/`: pull-request CI and manual GPU workflow

## Quick start

Python 3.11+:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
```

The evaluator uses an OpenAI-compatible local endpoint, allowing the same harness to exercise a llama.cpp server without coupling task contracts to a model runtime. Train LoRA with Transformers + PEFT (safetensors), then convert the adapter separately for llama.cpp GGUF inference.

## Compute and CI

Pull-request CI is CPU-only and does not download weights. GPU runs are manually dispatched to a self-hosted runner labelled `self-hosted, linux, x64, gpu`. The runner needs an NVIDIA driver, CUDA-enabled PyTorch, and sufficient VRAM. Do not commit weights, credentials, private datasets, or large run outputs. Preserve artifacts with configuration, seed, model revision, dataset identity, predictions, and telemetry.

The selected checkpoint is `Qwen/Qwen3.5-0.8B` (post-trained); `Qwen/Qwen3.5-0.8B-Base` is a distinct pre-trained alternative. The training harness loads the checkpoint with Transformers' `AutoModelForMultimodalLM` auto class, as shown in the official model card. It injects LoRA only into the language-backbone projections and MLPs; the preflight rejects any trainable vision parameters. Qwen3.5 requires Transformers v5+. Both placement profiles are pinned to model revision `2fc06364715b967f1860aea9cf38778875588b17`; this can be changed only as an explicit model-version update. Prepare the training JSONL and configure a CUDA-capable self-hosted runner. The default `configs/experiment.yaml` is the full-hybrid 12-module profile; `configs/router_lora_attention_only.yaml` is the attention-only comparator. The GPU workflow accepts a config path so both profiles can be run against the same dataset and seed. Run `python scripts/preflight_lora.py --config configs/experiment.yaml` on CPU first; it checks exact module-instance counts, trainable parameter bounds, vision exclusion, and reports exact matched module paths plus the loaded-model parameter denominator. The manually dispatched `Qwen3.5 LoRA Preflight` workflow runs the same check on the self-hosted runner and preserves its JSON output as an artifact. The GPU training preflight repeats these checks and additionally requires BF16 support before the optimizer starts. The manual GPU workflow runs `scripts/train_router.py`, saves the PEFT adapter as safetensors, and uploads the run artifact. For a local run: `python scripts/train_router.py --train data/router-train.jsonl --output artifacts/router-r16`. The workflow is a training job; base-versus-adapter held-out evaluation is a separate controlled inference run using the evaluation CLI and an OpenAI-compatible endpoint.

Keep training, calibration, and held-out sets disjoint. Initial 50–100-task sets are an initial signal, not definitive evidence. Train **router only** first. Do not train the other four adapters unless router demonstrates reproducible held-out improvement over base after reasonable search. Repository bootstrap is not an empirical result.