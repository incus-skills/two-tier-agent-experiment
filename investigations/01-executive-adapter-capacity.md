# 01 — Executive Adapter Capacity

## Purpose

Establish the first empirical gate: whether the 0.8B executive can learn constrained routing behaviour that improves on its base capability.

## Sequence

1. **Baseline inference:** load the chosen 0.8B model; verify coherent output; record model revision, quantization, runtime, and generation settings.
2. **Baseline evaluation:** run the fixed router task set without an adapter.
3. **Dataset preparation:** keep training, calibration, and held-out sets disjoint; preserve manifests and checksums.
4. **LoRA training:** train only router using PEFT. Start at rank 16 and approximately 200 steps; enforce module coverage and BF16 preflight checks before training.
5. **Placement comparison:** compare the full-hybrid profile with an attention-only profile on the same fixed training/evaluation protocol. The literature reports an attention-only advantage in other domains; routing-specific performance remains unknown.
6. **Deployment conversion:** convert PEFT safetensors to llama.cpp GGUF LoRA. Validate module-name compatibility and output before full evaluation.
7. **Held-out evaluation:** compare base and adapted models; report mechanical success, parse failures, wrong selections, and latency.
8. **Decision:** proceed to the next adapter only if reproducible held-out improvement is demonstrated.

## Measures

Primary: mechanically validated routing success. Supporting: exact/top-k accuracy, invalid response rate, per-category errors, tokens, latency, peak VRAM, VRAM-time, and adapter switching overhead.

Sample GPU memory at 10 Hz (100 ms), recording timestamp and used VRAM. Include loading, inference, and adapter transitions when they belong to the measured condition. Approximate `VRAM-time (GB·s) = 0.1 × sum(VRAM_GB samples)`. Document other GPU processes and whether baseline allocation is subtracted.

## Controls

- Same task instances and prompt templates for base and adapter.
- Fixed decoding parameters and explicit seeds.
- Separate training, calibration, and held-out sets.
- Preserve raw predictions and validator outputs.
- Report per-difficulty results when strata are used.
- Treat 50–100 tasks as initial signal, not definitive evidence.

## Conversion diagnostic

PEFT target module names may not map directly to llama.cpp's GGUF tensor layout. A failed conversion is not evidence of failed learning. Check base identity, PEFT target modules, converter support, tensor names/shapes, and prompt/tokenization parity before diagnosing training.
