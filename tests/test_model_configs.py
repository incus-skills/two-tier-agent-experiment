from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_full_hybrid_profile_covers_all_qwen35_components() -> None:
    config = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
    lora = config["lora"]
    assert lora["rank"] == lora["alpha"] == 16
    assert len(lora["target_modules"]) == 12
    assert lora["expected_module_counts"] == {
        "q_proj": 6,
        "k_proj": 6,
        "v_proj": 6,
        "o_proj": 6,
        "in_proj_qkv": 18,
        "in_proj_z": 18,
        "in_proj_a": 18,
        "in_proj_b": 18,
        "out_proj": 18,
        "gate_proj": 24,
        "up_proj": 24,
        "down_proj": 24,
    }


def test_attention_only_profile_is_a_controlled_comparator() -> None:
    full = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
    attention = yaml.safe_load(
        (ROOT / "configs/router_lora_attention_only.yaml").read_text()
    )
    assert attention["model"]["hf_model_id"] == full["model"]["hf_model_id"]
    assert attention["model"]["hf_revision"] == full["model"]["hf_revision"]
    assert attention["experiment"]["seed"] == full["experiment"]["seed"]
    assert attention["training"] == full["training"]
    assert attention["router"] == full["router"]
    assert attention["lora"]["target_modules"] == [
        "q_proj", "k_proj", "v_proj", "o_proj"
    ]
    assert attention["lora"]["expected_trainable_parameters"] == {
        "lower_bound": 900000,
        "upper_bound": 1300000,
    }



def test_model_revision_is_pinned_and_multimodal_loader_is_used() -> None:
    full = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
    revision = full["model"]["hf_revision"]
    assert len(revision) == 40
    assert all(character in "0123456789abcdef" for character in revision)
    preflight = (ROOT / "scripts/preflight_lora.py").read_text()
    trainer = (ROOT / "scripts/train_router.py").read_text()
    assert "AutoModelForMultimodalLM" in preflight
    assert "AutoModelForMultimodalLM" in trainer
    assert "AutoModelForImageTextToText" not in preflight + trainer
