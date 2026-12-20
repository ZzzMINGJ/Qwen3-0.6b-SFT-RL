import argparse
import os
import torch

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="./models/Qwen3-0.6B-Base")
parser.add_argument("--train_file", type=str, default="./data/train.jsonl")
parser.add_argument("--eval_file", type=str, default="./data/eval.jsonl")
parser.add_argument("--output_dir", type=str, default="./output/qwen3-0.6b-sft")
parser.add_argument("--epochs", type=int, default=2)
parser.add_argument("--batch_size", type=int, default=2)
args = parser.parse_args()

is_local = os.path.isdir(args.model)

train_dataset = load_dataset("json", data_files=args.train_file, split="train")
eval_dataset = load_dataset("json", data_files=args.eval_file, split="train")

tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=is_local)

config = SFTConfig(
    output_dir=args.output_dir,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch_size,
    gradient_accumulation_steps=8,
    learning_rate=2e-5,
    fp16=True,
    gradient_checkpointing=True,
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch",
    max_length=512,
)

trainer = SFTTrainer(
    model=AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        local_files_only=is_local,
    ),
    args=config,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,
)

print("Train samples:", len(train_dataset))
print("Eval samples:", len(eval_dataset))
print("Trainer initialized successfully!")

train_result = trainer.train()
print(train_result.metrics)

trainer.save_model(args.output_dir)
tokenizer.save_pretrained(args.output_dir)
