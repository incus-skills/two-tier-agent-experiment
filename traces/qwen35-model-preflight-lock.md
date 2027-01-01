# Qwen3.5 Model and Preflight Lock

Date: 2027-01-01

## Model source verification

The selected post-trained checkpoint is `Qwen/Qwen3.5-0.8B`. The Hugging Face model API reported repository revision:

`2fc06364715b967f1860aea9cf38778875588b17`

The same API identifies:
- architecture: `Qwen3_5ForConditionalGeneration`
- Transformers auto class: `AutoModelForMultimodalLM`
- pipeline: `image-text-to-text`
- stored safetensors parameter count: 873,438,784

The official model card describes a 24-layer hybrid with 18 Gated DeltaNet layers and 6 full-attention layers. The experiment uses the text language backbone only; the vision tower must remain frozen.

Sources:
- https://huggingface.co/Qwen/Qwen3.5-0.8B
- https://huggingface.co/api/models/Qwen/Qwen3.5-0.8B
- https://huggingface.co/docs/transformers/v5.15.0/model_doc/qwen3_5

## Repository changes

- Pinned both full-hybrid and attention-only configs to the same immutable model revision.
- Changed both training and preflight loaders to `AutoModelForMultimodalLM`.
- Raised the PEFT minimum to 0.20.0 alongside Transformers v5+.
- Added a manual Qwen3.5 preflight workflow on the self-hosted runner.
- Preflight output now includes exact matched module paths, observed module counts, trainable parameter count, total loaded parameter count, and trainable percentage against that explicit denominator.
- Added regression tests for the immutable revision and multimodal auto class.

## Not yet established

The repository changes do not substitute for executing the model preflight. Exact target paths, target counts after PEFT injection, trainable parameter total, vision exclusion, and BF16 training viability remain unverified until the workflow completes. No GPU training or held-out result is claimed.


## CI failure and remediation

The initial CI runs on commits `f441d5e` and `31aead9` failed at `ruff check .`, before pytest could execute. The diagnostics were limited to import formatting in `scripts/train_router.py`, `src/executive_experiment/training.py`, and `tests/test_model_configs.py` (import ordering/spacing and one overlong import line). These were corrected without changing experiment semantics.

Verified green run:
- CI run: https://github.com/incus-skills/two-tier-agent-experiment/actions/runs/53196559245
- Commit: `653a1e412bd8069650623f0a6c8d6d799efc0e46`
- Ruff: passed
- pytest: 9 passed
- Dataset validation step: passed (no versioned datasets present yet)

The manual `Qwen3.5 LoRA Preflight` workflow has not been dispatched; there is no corresponding workflow-dispatch run in Actions. Consequently, the actual model load, target paths/counts, PEFT injection, trainable parameter count, and vision exclusion are still empirical unknowns. The self-hosted runner must have the `self-hosted`, `linux`, `x64`, and `gpu` labels and access to the pinned Hugging Face checkpoint.
