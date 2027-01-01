from __future__ import annotations

from collections.abc import Mapping
from typing import Any


VISION_MARKERS = ("vision", "visual")


def validate_qwen35_lora_coverage(
    model: Any,
    target_modules: list[str],
    expected_module_counts: Mapping[str, int],
    parameter_bounds: Mapping[str, int],
) -> int:
    """Fail closed if Qwen3.5 hybrid LoRA targets are missing or vision is adapted."""
    module_names = [name for name, _ in model.named_modules()]
    actual_counts = {
        target: sum(name.rsplit(".", 1)[-1] == target for name in module_names)
        for target in target_modules
    }
    mismatches = {
        name: (expected, actual_counts.get(name, 0))
        for name, expected in expected_module_counts.items()
        if actual_counts.get(name, 0) != expected
    }
    if mismatches:
        details = ", ".join(
            f"{name}: expected {expected}, found {actual}"
            for name, (expected, actual) in sorted(mismatches.items())
        )
        raise RuntimeError(f"Qwen3.5 LoRA target coverage mismatch: {details}")

    trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    vision_parameters = [
        name
        for name, _ in trainable
        if any(marker in name.lower() for marker in VISION_MARKERS)
    ]
    if vision_parameters:
        raise RuntimeError(
            "Vision parameters are trainable; text-only router must exclude them: "
            + ", ".join(vision_parameters[:10])
        )

    trainable_count = sum(parameter.numel() for _, parameter in trainable)
    lower = int(parameter_bounds["lower_bound"])
    upper = int(parameter_bounds["upper_bound"])
    if not lower <= trainable_count <= upper:
        raise RuntimeError(
            f"Unexpected trainable parameter count {trainable_count:,}; "
            f"expected {lower:,}–{upper:,}. Check PEFT target matching and model revision."
        )
    return trainable_count
