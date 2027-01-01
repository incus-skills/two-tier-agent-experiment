# Experiment 1 — Executive Adapter Capacity

## Question

Can the 0.8B persistent executive acquire useful task-selection capability through LoRA within a finite parameter and compute budget, without requiring the 9B specialist?

## Scope lock

This investigation covers executive adapter capacity only. It does not implement the specialist runtime, full agent loop, system-wide learned routing policy, heterogeneous providers, Rust execution layer, or distillation.

The intended adapter bank is `router`, `classifier`, `planner`, `summarizer`, and `chat`. **Only `router` is trained first.**

## Model identity

- Selected Hugging Face checkpoint: `Qwen/Qwen3.5-0.8B` (post-trained).
- Corresponding pre-trained checkpoint: `Qwen/Qwen3.5-0.8B-Base`; retained as a distinct alternative, not silently interchangeable.
- Pin the resolved Hugging Face commit SHA in the run configuration before training.
- Qwen3.5-0.8B is a 24-layer hybrid: 18 Gated DeltaNet linear-attention layers and 6 full-attention layers, with an MLP in every layer.
- Qwen3.5 support requires Transformers v5 or later. The training extra pins `transformers>=5.0`.

The official model card documents the 24-layer, 3:1 hybrid layout and 262,144-token native context. The router experiment deliberately uses a 1,024-token training sequence limit.

## Day One hardware

- One NVIDIA GPU with at least 12 GB VRAM (RTX 3060 12 GB is the minimum reference).
- 0.8B model in Q4_K_M GGUF for llama.cpp inference validation.
- One LoRA adapter active at a time initially.
- No 9B model required.

Training and deployment formats are distinct: train with Hugging Face Transformers + PEFT, yielding a safetensors adapter; convert that adapter for llama.cpp GGUF inference separately.

## Conditions

1. Base: 0.8B without adapter.
2. Router: 0.8B with router LoRA.
3. Further adapters only after the router gate passes.
4. Switching: swap adapters between tasks and measure overhead.
5. Composition: compare individual adapters with a merged/summed configuration; do not assume composition is equivalent to switching.

Use approximately 50–100 tasks for initial signal, with a fixed versioned task set and genuinely held-out split.

## Router task

Given a task request and a catalogue of approximately 91 tools/capabilities, select the appropriate tool or top-k tools in a constrained machine-readable response. Version the task definition and catalogue with the dataset.

## LoRA placement and initial search

The full-hybrid candidate targets all 12 language-backbone projection/MLP module types:

- Full attention (6 instances each): `q_proj`, `k_proj`, `v_proj`, `o_proj`.
- Gated DeltaNet (18 instances each): `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`.
- MLP (24 instances each): `gate_proj`, `up_proj`, `down_proj`.

The expected trainable parameter band for this profile is 9.5M–12M (approximately 10.8M at rank 16). Against the stated 896.28M total-parameter count, 10.82M is approximately 1.21%; the paper's quoted percentage uses a different denominator or accounting convention, which must be stated explicitly when reporting percentages. Training must fail before the first optimizer step if the actual module-instance counts or trainable-parameter count fall outside the configured band, or if any vision parameter is trainable. BF16 is required; do not silently fall back to FP16 or QLoRA.

**Placement is a hypothesis, not a settled fact.** The component-placement study [Where Should LoRA Go?](https://arxiv.org/abs/2604.22127) reports that attention-only adaptation outperformed full-model adaptation in its evaluated domains. That result does not establish the best placement for tool routing, but it directly contradicts the assumption that adapting all hybrid components must be superior. Preserve an attention-only comparison as a controlled placement ablation before treating full-hybrid as the preferred router configuration.

Learning rates: `1e-4`, `5e-5`, `1e-5`; LoRA ranks: `8`, `16`, `32`; initial target rank `16`. Start around 200 optimizer steps / one epoch, but record actual steps and examples seen rather than treating epoch and step count as interchangeable. The initial GPU profile uses per-device batch size 1 and gradient accumulation 8 to remain conservative on the 12 GB reference GPU.

## Acceptance gate

The router adapter must show reproducible improvement over the unadapted base on held-out tasks, using identical task instances and evaluation conditions. Report mechanical success and failure categories, not training loss alone.

**Stop:** if router cannot demonstrate held-out improvement after a reasonable search, stop before training other adapters and investigate the premise or task formulation.
