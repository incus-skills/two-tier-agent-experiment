from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any
import torch
import yaml
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

class RouterDataset(torch.utils.data.Dataset):
    def __init__(self, path: Path, tokenizer: Any, max_length: int) -> None:
        self.rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self) -> int:
        return len(self.rows)
    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        prompt = "Choose the tool IDs for this task. Return only JSON with a tool_ids array.\nTask: " + row["prompt"] + "\nAnswer:"
        answer = json.dumps(row["expected"], separators=(",", ":"))
        full = prompt + " " + answer + self.tokenizer.eos_token
        encoded = self.tokenizer(full, truncation=True, max_length=self.max_length, padding="max_length", return_tensors="pt")
        labels = encoded["input_ids"].squeeze(0).clone()
        prompt_tokens = self.tokenizer(prompt, truncation=True, max_length=self.max_length)["input_ids"]
        labels[:len(prompt_tokens)] = -100
        labels[encoded["attention_mask"].squeeze(0) == 0] = -100
        return {"input_ids": encoded["input_ids"].squeeze(0), "attention_mask": encoded["attention_mask"].squeeze(0), "labels": labels}

def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/experiment.yaml"))
    parser.add_argument("--train",type=Path)
    parser.add_argument("--output",type=Path,default=Path("artifacts/router-adapter"))
    parser.add_argument("--steps",type=int)
    args=parser.parse_args()
    cfg=yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg=cfg["model"]; lora=cfg["lora"]
    model_id=model_cfg.get("hf_model_id")
    if not model_id:
        raise SystemExit("Set model.hf_model_id in the experiment config before training.")
    if not lora.get("target_modules"):
        raise SystemExit("Set lora.target_modules for the selected model architecture before training.")
    train_path=args.train or Path(cfg["router"]["train_path"])
    tokenizer=AutoTokenizer.from_pretrained(model_id,revision=model_cfg.get("hf_revision") or None)
    if tokenizer.pad_token is None:
        tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(
        model_id,revision=model_cfg.get("hf_revision") or None,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto")
    model.config.use_cache=False
    peft_cfg=LoraConfig(
        r=int(lora["rank"]),lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),bias="none",
        task_type="CAUSAL_LM",target_modules=list(lora["target_modules"]))
    model=get_peft_model(model,peft_cfg)
    model.print_trainable_parameters()
    dataset=RouterDataset(train_path,tokenizer,int(cfg.get("training",{}).get("max_length",1024)))
    if not len(dataset):
        raise SystemExit("Training dataset is empty.")
    args.output.mkdir(parents=True,exist_ok=True)
    training_args=TrainingArguments(
        output_dir=str(args.output/"checkpoints"),
        max_steps=args.steps or int(lora["max_steps"]),
        learning_rate=float(lora["learning_rate"]),
        per_device_train_batch_size=int(cfg.get("training",{}).get("batch_size",1)),
        gradient_accumulation_steps=int(cfg.get("training",{}).get("gradient_accumulation_steps",8)),
        logging_steps=5,save_strategy="steps",save_steps=50,
        save_total_limit=2,report_to="none",fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),gradient_checkpointing=True,
        optim="adamw_torch")
    trainer=Trainer(model=model,args=training_args,train_dataset=dataset)
    result=trainer.train()
    model.save_pretrained(args.output/"adapter",safe_serialization=True)
    tokenizer.save_pretrained(args.output/"tokenizer")
    (args.output/"training-summary.json").write_text(json.dumps({
        "model_id":model_id,"model_revision":model_cfg.get("hf_revision"),
        "train_examples":len(dataset),"global_step":result.global_step,
        "training_loss":result.training_loss,"lora":lora
    },indent=2),encoding="utf-8")
    return 0
if __name__=="__main__":
    raise SystemExit(main())
