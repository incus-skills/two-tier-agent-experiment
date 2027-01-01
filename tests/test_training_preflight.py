from __future__ import annotations

import pytest

from executive_experiment.training import validate_qwen35_lora_coverage


class FakeParameter:
    def __init__(self, count: int, requires_grad: bool = True) -> None:
        self.count = count
        self.requires_grad = requires_grad

    def numel(self) -> int:
        return self.count


class FakeModel:
    def __init__(self, modules: list[str], parameters: list[tuple[str, FakeParameter]]):
        self._modules = modules
        self._parameters = parameters

    def named_modules(self):
        return [(name, object()) for name in self._modules]

    def named_parameters(self):
        return self._parameters


def test_qwen35_full_hybrid_coverage_passes() -> None:
    counts = {
        "q_proj": 6, "k_proj": 6, "v_proj": 6, "o_proj": 6,
        "in_proj_qkv": 18, "in_proj_z": 18, "in_proj_a": 18,
        "in_proj_b": 18, "out_proj": 18,
        "gate_proj": 24, "up_proj": 24, "down_proj": 24,
    }
    modules = [
        f"model.layers.{i}.{name}"
        for name, count in counts.items()
        for i in range(count)
    ]
    model = FakeModel(
        modules,
        [("base_model.model.layers.0.q_proj.lora_A", FakeParameter(10_800_000))],
    )
    result = validate_qwen35_lora_coverage(
        model, list(counts), counts, {"lower_bound": 9_500_000, "upper_bound": 12_000_000}
    )
    assert result == 10_800_000


def test_missing_gated_deltanet_modules_fail_closed() -> None:
    expected = {"in_proj_qkv": 18}
    model = FakeModel(["model.layers.0.in_proj_qkv"], [])
    with pytest.raises(RuntimeError, match="coverage mismatch"):
        validate_qwen35_lora_coverage(
            model, ["in_proj_qkv"], expected,
            {"lower_bound": 1, "upper_bound": 100}
        )


def test_trainable_vision_parameter_is_rejected() -> None:
    model = FakeModel(
        ["model.layers.0.q_proj"],
        [("base_model.visual.q_proj.lora_A", FakeParameter(10))],
    )
    with pytest.raises(RuntimeError, match="Vision parameters"):
        validate_qwen35_lora_coverage(
            model, ["q_proj"], {"q_proj": 1},
            {"lower_bound": 1, "upper_bound": 100}
        )


def test_parameter_count_outside_expected_band_is_rejected() -> None:
    model = FakeModel(
        ["model.layers.0.q_proj"],
        [("base_model.model.q_proj.lora_A", FakeParameter(100))],
    )
    with pytest.raises(RuntimeError, match="Unexpected trainable parameter count"):
        validate_qwen35_lora_coverage(
            model, ["q_proj"], {"q_proj": 1},
            {"lower_bound": 1000, "upper_bound": 2000}
        )
