# Experiment 1 — Executive Adapter Capacity

## Question

Can the 0.8B persistent executive acquire useful task-selection capability through LoRA within a finite parameter and compute budget, without requiring the 9B specialist?

## Scope lock

This investigation covers executive adapter capacity only. It does not implement the specialist runtime, full agent loop, system-wide learned routing policy, heterogeneous providers, Rust execution layer, or distillation.

The intended adapter bank is `router`, `classifier`, `planner`, `summarizer`, and `chat`. **Only `router` is trained first.**

## Day One hardware

- One NVIDIA GPU with at least 12 GB VRAM (RTX 3060 12 GB is the minimum reference).
- 0.8B base model in Q4_K_M GGUF for llama.cpp inference validation.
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

## Initial search

Learning rates: `1e-4`, `5e-5`, `1e-5`. LoRA ranks: `8`, `16`, `32`; initial target rank `16`. Start around 200 optimizer steps / one epoch, but record actual steps and examples seen rather than treating epoch and step count as interchangeable.

## Acceptance gate

The router adapter must show reproducible improvement over the unadapted base on held-out tasks, using identical task instances and evaluation conditions. Report mechanical success and failure categories, not training loss alone.

**Stop:** if router cannot demonstrate held-out improvement after a reasonable search, stop before training other adapters and investigate the premise or task formulation.