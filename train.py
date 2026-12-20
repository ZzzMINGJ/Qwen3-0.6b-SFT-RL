import argparse
import os
import torch

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--train_file", type=str, default="./data/train.jsonl")
    parser.add_argument("--eval_file", type=str, default="./data/eval.jsonl")
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="./output/qwen3-0.6b-sft")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=512)
    return parser.parse_args()


args = parse_args()
is_local = os.path.isdir(args.model_name_or_path)

if args.dataset_name:
    train_dataset = load_dataset(args.dataset_name, split="train")
    eval_dataset = None
else:
    train_dataset = load_dataset("json", data_files=args.train_file, split="train")
    eval_dataset = load_dataset("json", data_files=args.eval_file, split="train") if args.eval_file else None

if args.max_train_samples:
    train_dataset = train_dataset.select(range(min(args.max_train_samples, len(train_dataset))))

use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
use_fp16 = torch.cuda.is_available() and not use_bf16
model_dtype = torch.bfloat16 if use_bf16 else torch.float32

tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, local_files_only=is_local)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

config = SFTConfig(
    output_dir=args.output_dir,
    num_train_epochs=args.num_train_epochs,
    per_device_train_batch_size=args.per_device_train_batch_size,
    gradient_accumulation_steps=args.gradient_accumulation_steps,
    learning_rate=args.learning_rate,
    bf16=use_bf16,
    fp16=use_fp16,
    gradient_checkpointing=True,
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch" if eval_dataset is not None else "no",
    max_length=args.max_length,
)

trainer = SFTTrainer(
    model=AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=model_dtype,
        local_files_only=is_local,
    ),
    args=config,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,
)

print("Train samples:", len(train_dataset))
if eval_dataset is not None:
    print("Eval samples:", len(eval_dataset))
print("Trainer initialized successfully!")

train_result = trainer.train()
print(train_result.metrics)

trainer.save_model(args.output_dir)
tokenizer.save_pretrained(args.output_dir)
