import argparse
import json
import os
import re
import sys
from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.model_utils import GRPO_SYSTEM_PROMPT


def write_jsonl(path: str, records: list[dict]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def prepare_sft(dataset_name: str, output_dir: str, max_samples: int | None, eval_size: int):
    ds = load_dataset(dataset_name, split="train").shuffle(seed=42)
    if max_samples:
        ds = ds.select(range(min(max_samples + eval_size, len(ds))))

    records = []
    for item in ds:
        instruction = (item.get("instruction") or "").strip()
        inp = (item.get("input") or "").strip()
        output = (item.get("output") or "").strip()
        prompt = f"{instruction}\n{inp}" if inp else instruction
        if prompt and output:
            records.append({
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": output},
                ]
            })

    train_data, eval_data = records[:-eval_size], records[-eval_size:]
    train_path = os.path.join(output_dir, "sft_train.jsonl")
    eval_path = os.path.join(output_dir, "sft_eval.jsonl")
    write_jsonl(train_path, train_data)
    write_jsonl(eval_path, eval_data)
    print(f"[SFT] 写入完成: {train_path} ({len(train_data)} 条), {eval_path} ({len(eval_data)} 条)")


def prepare_dpo(dataset_name: str, subset: str | None, output_dir: str, max_samples: int | None, eval_size: int):
    ds = load_dataset(dataset_name, subset, split="train") if subset else load_dataset(dataset_name, split="train")
    ds = ds.shuffle(seed=42)
    if max_samples:
        ds = ds.select(range(min(max_samples + eval_size, len(ds))))

    records = []
    for item in ds:
        # 兼容 llamafactory/DPO-En-Zh-20k (conversations + chosen/rejected dict)
        if "conversations" in item and isinstance(item.get("chosen"), dict):
            prompt_msgs = []
            for turn in item["conversations"]:
                role = "user" if turn.get("from") in ("human", "user") else (
                    "system" if turn.get("from") == "system" else "assistant"
                )
                content = (turn.get("value") or "").strip()
                if content:
                    prompt_msgs.append({"role": role, "content": content})
            chosen_txt = (item["chosen"].get("value") or "").strip()
            rejected_txt = (item["rejected"].get("value") or "").strip()
            if prompt_msgs and chosen_txt and rejected_txt:
                records.append({
                    "prompt": prompt_msgs,
                    "chosen": [{"role": "assistant", "content": chosen_txt}],
                    "rejected": [{"role": "assistant", "content": rejected_txt}],
                })
        # 兼容常见 prompt / chosen / rejected 格式
        elif "prompt" in item and "chosen" in item and "rejected" in item:
            p, c, r = item["prompt"], item["chosen"], item["rejected"]
            prompt_msgs = p if isinstance(p, list) else [{"role": "user", "content": str(p).strip()}]
            chosen_msgs = c if isinstance(c, list) else [{"role": "assistant", "content": str(c).strip()}]
            rejected_msgs = r if isinstance(r, list) else [{"role": "assistant", "content": str(r).strip()}]
            if prompt_msgs and chosen_msgs and rejected_msgs:
                records.append({"prompt": prompt_msgs, "chosen": chosen_msgs, "rejected": rejected_msgs})

    train_data, eval_data = records[:-eval_size], records[-eval_size:]
    train_path = os.path.join(output_dir, "dpo_train_full.jsonl")
    eval_path = os.path.join(output_dir, "dpo_eval_full.jsonl")
    write_jsonl(train_path, train_data)
    write_jsonl(eval_path, eval_data)
    print(f"[DPO] 写入完成: {train_path} ({len(train_data)} 条), {eval_path} ({len(eval_data)} 条)")


def extract_gsm8k_answer(text: str) -> str:
    if "####" in text:
        text = text.split("####")[-1]
    nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else text.strip()


def prepare_grpo(dataset_name: str, subset: str | None, output_dir: str, max_samples: int | None):
    ds = load_dataset(dataset_name, subset, split="train") if subset else load_dataset(dataset_name, split="train")
    ds = ds.shuffle(seed=42)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    records = []
    for item in ds:
        question = (item.get("question_zh") or item.get("question") or "").strip()
        raw_ans = str(item.get("answer_only") or item.get("answer") or "").strip()
        answer = extract_gsm8k_answer(raw_ans)
        if question and answer:
            records.append({
                "prompt": [
                    {"role": "system", "content": GRPO_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                "answer": answer,
            })

    out_path = os.path.join(output_dir, "grpo_train_full.jsonl")
    write_jsonl(out_path, records)
    print(f"[GRPO] 写入完成: {out_path} ({len(records)} 条)")


def main():
    parser = argparse.ArgumentParser(description="一键下载并转换公开数据集为 SFT / DPO / GRPO 标准 JSONL")
    parser.add_argument("--task", type=str, required=True, choices=["sft", "dpo", "grpo"])
    parser.add_argument("--dataset", type=str, default=None, help="自定义 HF 数据集名称（不传则使用各任务默认推荐集）")
    parser.add_argument("--subset", type=str, default=None, help="HF 数据集子集/config 名（如 gsm8k 的 main）")
    parser.add_argument("--output_dir", type=str, default="./data")
    parser.add_argument("--max_samples", type=int, default=5000, help="采样条数（传 0 表示全量）")
    parser.add_argument("--eval_size", type=int, default=200)
    args = parser.parse_args()

    max_samples = None if args.max_samples == 0 else args.max_samples

    if args.task == "sft":
        prepare_sft(args.dataset or "shibing624/alpaca-zh", args.output_dir, max_samples, args.eval_size)
    elif args.task == "dpo":
        ds_name = args.dataset or "llamafactory/DPO-En-Zh-20k"
        subset = args.subset if args.subset is not None else ("zh" if ds_name == "llamafactory/DPO-En-Zh-20k" else None)
        prepare_dpo(ds_name, subset, args.output_dir, max_samples, args.eval_size)
    elif args.task == "grpo":
        default_ds = "meta-math/GSM8K_zh"
        ds_name = args.dataset or default_ds
        subset = args.subset if args.subset is not None else ("main" if ds_name == "openai/gsm8k" else None)
        prepare_grpo(ds_name, subset, args.output_dir, max_samples)


if __name__ == "__main__":
    main()
