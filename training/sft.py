import argparse
import sys
from pathlib import Path
import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.model_utils import build_lora_config, load_chat_tokenizer, load_policy_model


def main():
    parser = argparse.ArgumentParser(description="Qwen3 ChatML + LoRA SFT 训练脚本")
    parser.add_argument("--model", type=str, default="./models/Qwen3-0.6B-Base")
    parser.add_argument("--train_file", type=str, default="./data/train.jsonl")
    parser.add_argument("--eval_file", type=str, default="./data/eval.jsonl")
    parser.add_argument("--output_dir", type=str, default="./output/qwen3-0.6b-sft-lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()

    train_dataset = load_dataset("json", data_files=args.train_file, split="train")
    eval_dataset = load_dataset("json", data_files=args.eval_file, split="train") if args.eval_file else None

    tokenizer = load_chat_tokenizer(args.model)
    model = load_policy_model(args.model, dtype=torch.float32)

    config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        warmup_steps=0.05,
        lr_scheduler_type="cosine",
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        assistant_only_loss=True,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if eval_dataset is not None else "no",
        load_best_model_at_end=eval_dataset is not None,
        metric_for_best_model="eval_loss",
        save_total_limit=2,
        max_length=512,
    )

    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=build_lora_config(),
    )

    print("Train samples:", len(train_dataset))
    if eval_dataset is not None:
        print("Eval samples:", len(eval_dataset))
    trainer.model.print_trainable_parameters()

    train_result = trainer.train()
    print(train_result.metrics)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
