import argparse
import re
import sys
from pathlib import Path
import torch
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.model_utils import build_lora_config, load_chat_tokenizer, load_policy_model


def get_completion_text(completion) -> str:
    if isinstance(completion, list) and completion:
        return completion[0].get("content", "")
    return str(completion)


def extract_xml_answer(text: str) -> str:
    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL)
    if not match:
        return ""
    ans = match.group(1).strip()
    nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", ans)
    return nums[-1].replace(",", "") if nums else ans


def format_reward(completions, **kwargs) -> list[float]:
    """
    规则奖励 1（渐进式格式奖励，最高 0.5 分）：
    - 包含 <think>...</think>：+0.2
    - 包含 <answer>...</answer>：+0.2
    - 严格满足 <think>...</think><answer>...</answer> 无多余前后缀：+0.1
    """
    strict_pattern = re.compile(r"^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$", flags=re.DOTALL)
    rewards = []
    for c in completions:
        text = get_completion_text(c)
        score = 0.0
        if re.search(r"<think>.*?</think>", text, flags=re.DOTALL):
            score += 0.2
        if re.search(r"<answer>.*?</answer>", text, flags=re.DOTALL):
            score += 0.2
        if strict_pattern.match(text):
            score += 0.1
        rewards.append(round(score, 2))
    return rewards


def accuracy_reward(completions, answer, **kwargs) -> list[float]:
    """规则奖励 2：提取 <answer> 中的最终答案与标准 answer 比对（正确得 1.0 分）。"""
    rewards = []
    for c, gold in zip(completions, answer):
        pred = extract_xml_answer(get_completion_text(c))
        gold_str = str(gold).strip().replace(",", "")
        rewards.append(1.0 if pred == gold_str else 0.0)
    return rewards


def main():
    parser = argparse.ArgumentParser(description="Qwen3 GRPO（群体相对策略优化）+ LoRA 训练脚本")
    parser.add_argument("--base_model", type=str, default="./models/Qwen3-0.6B-Base")
    parser.add_argument("--sft_model", type=str, default=None, help="SFT 权重路径（支持全量或 LoRA，会自动合并为 pi_ref）")
    parser.add_argument("--train_file", type=str, default="./data/grpo_train.jsonl")
    parser.add_argument("--output_dir", type=str, default="./output/qwen3-0.6b-grpo-lora")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_generations", type=int, default=4, help="每道题组内采样条数（Colab T4 建议 4 或 8）")
    parser.add_argument("--max_completion_length", type=int, default=384)
    parser.add_argument("--beta", type=float, default=0.04, help="KL 散度约束系数")
    args = parser.parse_args()

    train_dataset = load_dataset("json", data_files=args.train_file, split="train")

    tokenizer = load_chat_tokenizer(args.sft_model or args.base_model)
    tokenizer.padding_side = "left"
    model = load_policy_model(args.base_model, args.sft_model, dtype=torch.float32)

    # 同步停止符到 generation_config，防止 generate() 忽略 <|im_end|> 一直续写到截断上限
    eos_ids = list({
        tok_id for tok_id in [
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
            tokenizer.pad_token_id,
        ]
        if tok_id is not None
    })
    model.generation_config.eos_token_id = eos_ids
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    config = GRPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        generation_kwargs={"eos_token_id": eos_ids},
        learning_rate=2e-5,
        warmup_steps=0.05,
        lr_scheduler_type="cosine",
        beta=args.beta,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[format_reward, accuracy_reward],
        args=config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=build_lora_config(),
    )

    print("GRPO Train samples:", len(train_dataset))
    trainer.model.print_trainable_parameters()

    train_result = trainer.train()
    print(train_result.metrics)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
