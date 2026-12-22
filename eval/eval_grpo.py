import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.grpo import extract_xml_answer
from utils.model_utils import GRPO_SYSTEM_PROMPT, is_local_dir, is_lora_adapter, load_chat_tokenizer
from utils.prepare_data import extract_gsm8k_answer


def load_test_samples(dataset_name: str, subset: str | None, num_samples: int) -> list[dict]:
    """安全加载未见过的测试题，避免与 prepare_data.py 的前 N 条训练样本重叠。"""
    ds = None
    try:
        ds = load_dataset(dataset_name, subset, split="test") if subset else load_dataset(dataset_name, split="test")
    except Exception:
        full_ds = load_dataset(dataset_name, subset, split="train") if subset else load_dataset(dataset_name, split="train")
        if "split" in full_ds.column_names and "test" in set(full_ds["split"]):
            ds = full_ds.filter(lambda x: x["split"] == "test")
        else:
            # prepare_data.py 取的是 shuffle(seed=42) 的前 max_samples 条，这里从末尾取，保证零重叠
            shuffled = full_ds.shuffle(seed=42)
            start = max(0, len(shuffled) - num_samples)
            ds = shuffled.select(range(start, len(shuffled)))

    if len(ds) > num_samples:
        ds = ds.shuffle(seed=123).select(range(num_samples))

    samples = []
    for item in ds:
        question = (item.get("question_zh") or item.get("question") or "").strip()
        raw_ans = str(item.get("answer_only") or item.get("answer") or "").strip()
        gold = extract_gsm8k_answer(raw_ans)
        if question and gold:
            samples.append({"question": question, "answer": gold})
    return samples


def score_response(text: str, gold: str) -> dict:
    strict_pat = re.compile(r"^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$", flags=re.DOTALL)
    has_think = bool(re.search(r"<think>.*?</think>", text, flags=re.DOTALL))
    has_answer = bool(re.search(r"<answer>.*?</answer>", text, flags=re.DOTALL))
    strict_format = bool(strict_pat.match(text))

    format_score = round((0.2 if has_think else 0.0) + (0.2 if has_answer else 0.0) + (0.1 if strict_format else 0.0), 2)
    pred = extract_xml_answer(text)
    correct = pred == str(gold).strip().replace(",", "")
    return {
        "pred": pred,
        "correct": correct,
        "format_score": format_score,
        "strict_format": strict_format,
    }


def evaluate_model(model, tokenizer, samples: list[dict], batch_size: int, max_new_tokens: int, desc: str) -> tuple[dict, list[dict]]:
    model.eval()
    tokenizer.padding_side = "left"

    eos_ids = list({
        tok_id for tok_id in [
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
            tokenizer.pad_token_id,
        ]
        if tok_id is not None
    })

    prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": GRPO_SYSTEM_PROMPT},
                {"role": "user", "content": s["question"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for s in samples
    ]

    details = []
    for i in tqdm(range(0, len(prompts), batch_size), desc=desc):
        batch_prompts = prompts[i : i + batch_size]
        batch_samples = samples[i : i + batch_size]

        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
            )

        for j, sample in enumerate(batch_samples):
            gen_ids = outputs[j][input_len:]
            # 计算实际生成长度（去掉末尾 padding / 统计是否撞满上限）
            non_pad = [t for t in gen_ids.tolist() if t != tokenizer.pad_token_id]
            gen_len = len(non_pad)
            clipped = gen_len >= max_new_tokens and (not non_pad or non_pad[-1] not in eos_ids)

            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            metrics = score_response(text, sample["answer"])
            details.append({
                "question": sample["question"],
                "gold": sample["answer"],
                "response": text,
                "gen_len": gen_len,
                "clipped": clipped,
                **metrics,
            })

    n = len(details)
    summary = {
        "num_samples": n,
        "accuracy": sum(d["correct"] for d in details) / n,
        "correct_count": sum(d["correct"] for d in details),
        "format_score": sum(d["format_score"] for d in details) / n,
        "strict_format_rate": sum(d["strict_format"] for d in details) / n,
        "mean_length": sum(d["gen_len"] for d in details) / n,
        "clipped_rate": sum(d["clipped"] for d in details) / n,
    }
    return summary, details


def attach_adapters(base_model, paths: list[str]):
    model = base_model
    for idx, path in enumerate(paths):
        is_last = idx == len(paths) - 1
        if is_lora_adapter(path):
            model = PeftModel.from_pretrained(model, path)
            if not is_last:
                model = model.merge_and_unload()
        else:
            model = AutoModelForCausalLM.from_pretrained(
                path,
                dtype="auto",
                device_map="auto",
                local_files_only=is_local_dir(path),
            )
    return model


def print_comparison(before: dict, after: dict):
    print("\n" + "=" * 68)
    print(f"{'指标':<24} | {'GRPO 前 (Base)':>14} | {'GRPO 后':>14} | {'变化':>10}")
    print("-" * 68)
    rows = [
        ("准确率 (Accuracy)", before["accuracy"] * 100, after["accuracy"] * 100, "%"),
        ("严格格式合规率", before["strict_format_rate"] * 100, after["strict_format_rate"] * 100, "%"),
        ("格式平均分 (满分 0.5)", before["format_score"], after["format_score"], ""),
        ("截断率 (Clipped)", before["clipped_rate"] * 100, after["clipped_rate"] * 100, "%"),
        ("平均生成长度 (tokens)", before["mean_length"], after["mean_length"], ""),
    ]
    for name, b, a, unit in rows:
        diff = a - b
        sign = "+" if diff >= 0 else ""
        print(f"{name:<22} | {b:>13.2f}{unit} | {a:>13.2f}{unit} | {sign}{diff:>8.2f}{unit}")
    print("=" * 68)
    print(f"答对题数: GRPO 前 {before['correct_count']}/{before['num_samples']}  ->  GRPO 后 {after['correct_count']}/{after['num_samples']}")


def print_cases(before_details: list[dict], after_details: list[dict], max_cases: int = 3):
    # 优先挑出“GRPO 前错/截断 -> GRPO 后答对”的典型案例
    improved = [
        i for i in range(len(before_details))
        if (not before_details[i]["correct"] or before_details[i]["clipped"]) and after_details[i]["correct"]
    ]
    indices = improved[:max_cases]
    if len(indices) < max_cases:
        for i in range(len(before_details)):
            if i not in indices:
                indices.append(i)
            if len(indices) >= max_cases:
                break

    print(f"\n========== 典型案例对比（共展示 {len(indices)} 题）==========")
    for rank, idx in enumerate(indices, 1):
        b, a = before_details[idx], after_details[idx]
        print(f"\n--- 案例 {rank} | 标准答案: {b['gold']} ---")
        print(f"题目: {b['question']}")
        print(f"[GRPO 前] 对={b['correct']} 长度={b['gen_len']} 截断={b['clipped']} 预测={b['pred']}")
        print(b["response"][:400] + ("..." if len(b["response"]) > 400 else ""))
        print(f"[GRPO 后] 对={a['correct']} 长度={a['gen_len']} 截断={a['clipped']} 预测={a['pred']}")
        print(a["response"][:400] + ("..." if len(a["response"]) > 400 else ""))


def main():
    parser = argparse.ArgumentParser(description="定量对比 GRPO 训练前后在未见过数学测试题上的效果")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--grpo_model",
        type=str,
        nargs="+",
        required=True,
        help="GRPO 权重路径（若基于 SFT LoRA 训练，可依次传 SFT_LoRA GRPO_LoRA）",
    )
    parser.add_argument("--dataset", type=str, default="meta-math/GSM8K_zh")
    parser.add_argument("--subset", type=str, default=None)
    parser.add_argument("--num_samples", type=int, default=50, help="评测题目数量（Colab T4 建议 50~100）")
    parser.add_argument("--batch_size", type=int, default=8, help="批量推理大小（显存不够可调小到 4）")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--save_json", type=str, default="./output/eval_grpo_results.json")
    args = parser.parse_args()

    subset = args.subset if args.subset is not None else ("main" if args.dataset == "openai/gsm8k" else None)
    samples = load_test_samples(args.dataset, subset, args.num_samples)
    print(f"已加载 {len(samples)} 道未见过的测试题（数据集: {args.dataset}）")

    tokenizer = load_chat_tokenizer(args.grpo_model[-1])
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype="auto",
        device_map="auto",
        local_files_only=is_local_dir(args.base_model),
    )

    before_summary, before_details = evaluate_model(
        base_model, tokenizer, samples, args.batch_size, args.max_new_tokens, desc="评测 GRPO 前"
    )

    grpo_model = attach_adapters(base_model, args.grpo_model)
    after_summary, after_details = evaluate_model(
        grpo_model, tokenizer, samples, args.batch_size, args.max_new_tokens, desc="评测 GRPO 后"
    )

    print_comparison(before_summary, after_summary)
    print_cases(before_details, after_details, max_cases=3)

    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "before_summary": before_summary,
                    "after_summary": after_summary,
                    "before_details": before_details,
                    "after_details": after_details,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"\n详细逐题评测结果已保存至: {args.save_json}")


if __name__ == "__main__":
    main()
