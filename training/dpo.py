import argparse
import sys
from pathlib import Path
import torch
from datasets import load_dataset
from trl import DPOConfig, DPOTrainer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.model_utils import build_lora_config, load_chat_tokenizer, load_policy_model


def main():
    parser = argparse.ArgumentParser(description="Qwen3 DPO（直接偏好优化）+ LoRA 训练脚本")
    parser.add_argument("--base_model", type=str, default="./models/Qwen3-0.6B-Base")
    parser.add_argument("--sft_model", type=str, default=None, help="SFT 权重路径（支持全量或 LoRA，会自动合并为 pi_ref）")
    parser.add_argument("--train_file", type=str, default="./data/dpo_train.jsonl")
    parser.add_argument("--eval_file", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./output/qwen3-0.6b-dpo-lora")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--beta", type=float, default=0.1, help="KL 散度约束系数（越大越贴近 SFT 参考模型）")
    args = parser.parse_args()

    train_dataset = load_dataset("json", data_files=args.train_file, split="train")
    eval_dataset = load_dataset("json", data_files=args.eval_file, split="train") if args.eval_file else None

    tokenizer = load_chat_tokenizer(args.sft_model or args.base_model)
    model = load_policy_model(args.base_model, args.sft_model, dtype=torch.float32)

    config = DPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        warmup_steps=0.1,
        lr_scheduler_type="cosine",
        beta=args.beta,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if eval_dataset is not None else "no",
        save_total_limit=2,
        max_length=512,
    )

    # 传入 peft_config 且 ref_model=None：TRL 会自动关闭新 LoRA 计算参考模型 pi_ref，省一半显存
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=build_lora_config(),
    )

    print("DPO Train samples:", len(train_dataset))
    if eval_dataset is not None:
        print("DPO Eval samples:", len(eval_dataset))
    trainer.model.print_trainable_parameters()

    train_result = trainer.train()
    print(train_result.metrics)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
