from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForMultimodalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from executive_experiment.training import validate_qwen35_lora_coverage


class RouterDataset(torch.utils.data.Dataset):
    def __init__(self, path: Path, tokenizer: Any, max_length: int) -> None:
        self.rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        prompt = (
            "Choose the tool IDs for this task. Return only JSON with a tool_ids array.\n"
            f"Task: {row['prompt']}\nAnswer:"
        )
        answer = json.dumps(row["expected"], separators=(",", ":"))
        full_text = prompt + " " + answer + self.tokenizer.eos_token
        encoded = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        labels = encoded["input_ids"].squeeze(0).clone()
        prompt_tokens = self.tokenizer(
            prompt, truncation=True, max_length=self.max_length
        )["input_ids"]
        labels[: len(prompt_tokens)] = -100
        labels[encoded["attention_mask"].squeeze(0) == 0] = -100
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": labels,
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--train", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/router-adapter"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_config = config["model"]
    lora_config = config["lora"]
    training_config = config.get("training", {})
    model_id = model_config.get("hf_model_id")
    if not model_id:
        raise SystemExit("Set model.hf_model_id in the experiment config before training.")
    if not lora_config.get("target_modules"):
        raise SystemExit("Set lora.target_modules for the selected model architecture.")
    if not model_config.get("hf_revision"):
        raise SystemExit(
            "Pin model.hf_revision to a resolved Hugging Face commit SHA before training."
        )
    if not torch.cuda.is_available():
        raise SystemExit("Router training requires a CUDA-enabled GPU.")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit(
            "This experiment is BF16-only; use a BF16-capable GPU rather than silently "
            "falling back to FP16."
        )

    seed = args.seed if args.seed is not None else int(config["experiment"]["seed"])
    set_seed(seed)
    train_path = args.train or Path(config["router"]["train_path"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=model_config["hf_revision"]
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        revision=model_config["hf_revision"],
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.config.use_cache = False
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

    dataset = RouterDataset(
        train_path, tokenizer, int(training_config.get("max_length", 1024))
    )
    if not dataset:
        raise SystemExit("Training dataset is empty.")

    args.output.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        max_steps=args.steps or int(lora_config["max_steps"]),
        learning_rate=float(lora_config["learning_rate"]),
        per_device_train_batch_size=int(training_config.get("batch_size", 1)),
        gradient_accumulation_steps=int(
            training_config.get("gradient_accumulation_steps", 8)
        ),
        lr_scheduler_type=training_config.get("scheduler", "cosine"),
        warmup_ratio=float(training_config.get("warmup_ratio", 0.1)),
        logging_steps=5,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        report_to="none",
        bf16=True,
        gradient_checkpointing=bool(training_config.get("gradient_checkpointing", True)),
        optim="adamw_torch",
        seed=seed,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=dataset)
    result = trainer.train()
    model.save_pretrained(args.output / "adapter", safe_serialization=True)
    tokenizer.save_pretrained(args.output / "tokenizer")
    summary = {
        "model_id": model_id,
        "model_revision": model_config["hf_revision"],
        "seed": seed,
        "train_examples": len(dataset),
        "global_step": result.global_step,
        "training_loss": result.training_loss,
        "trainable_parameters": trainable_count,
        "lora": lora_config,
    }
    (args.output / "training-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
