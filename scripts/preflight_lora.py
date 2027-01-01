from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForMultimodalLM

from executive_experiment.training import validate_qwen35_lora_coverage


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Load Qwen3.5 on CPU and verify LoRA targets before a GPU run."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_config = config["model"]
    lora_config = config["lora"]
    model_id = model_config["hf_model_id"]
    revision = model_config.get("hf_revision") or None

    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    peft_config = LoraConfig(
        r=int(lora_config["rank"]),
        lora_alpha=int(lora_config["alpha"]),
        lora_dropout=float(lora_config["dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(lora_config["target_modules"]),
    )
    model = get_peft_model(model, peft_config)
    trainable_count = validate_qwen35_lora_coverage(
        model,
        list(lora_config["target_modules"]),
        lora_config["expected_module_counts"],
        lora_config["expected_trainable_parameters"],
    )
    model.print_trainable_parameters()

    module_names = [name for name, _ in model.named_modules()]
    actual_counts = {
        target: sum(name.rsplit(".", 1)[-1] == target for name in module_names)
        for target in lora_config["target_modules"]
    }
    matching_module_paths = {
        target: [name for name in module_names if name.rsplit(".", 1)[-1] == target]
        for target in lora_config["target_modules"]
    }
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        json.dumps(
            {
                "model_id": model_id,
                "resolved_revision": getattr(model.config, "_commit_hash", None),
                "target_profile": lora_config.get("target_profile"),
                "module_instance_counts": actual_counts,
                "trainable_parameters": trainable_count,
                "total_parameters": total_parameters,
                "trainable_percent_of_total": round(100 * trainable_count / total_parameters, 4),
                "matching_module_paths": matching_module_paths,
                "vision_parameters_trainable": False,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
