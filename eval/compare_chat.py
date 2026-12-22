import argparse
import os
import sys
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.model_utils import GRPO_SYSTEM_PROMPT, is_local_dir, is_lora_adapter


def load_tuned_model(base_model, base_model_path: str, adapter_or_model_paths: list[str]):
    """支持加载单个权重（SFT 全量/LoRA）或级联权重（先合并 SFT LoRA，再挂 DPO/GRPO LoRA）。"""
    if len(adapter_or_model_paths) == 1:
        path = adapter_or_model_paths[0]
        if is_lora_adapter(path):
            return PeftModel.from_pretrained(base_model, path)
        return AutoModelForCausalLM.from_pretrained(
            path,
            dtype="auto",
            device_map="auto",
            local_files_only=is_local_dir(path),
        )

    # 多个路径：如 [sft_lora_path, dpo_or_grpo_lora_path]
    model = base_model
    for idx, path in enumerate(adapter_or_model_paths):
        is_last = idx == len(adapter_or_model_paths) - 1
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


def main():
    parser = argparse.ArgumentParser(description="对比 Base 模型与后训练模型（SFT / DPO / GRPO）的输出效果")
    parser.add_argument("--base_model", type=str, default="./models/Qwen3-0.6B-Base")
    parser.add_argument(
        "--tuned_model",
        type=str,
        nargs="+",
        default=["./output/qwen3-0.6b-lora"],
        help="传 1 个路径测 SFT；传 2 个路径（如 SFT_LoRA DPO_LoRA）自动先合并 SFT 再挂 RL LoRA",
    )
    parser.add_argument("--prompt", type=str, default="什么是目标检测？")
    parser.add_argument("--grpo_mode", action="store_true", help="开启 GRPO 推理系统提示词（<think>/<answer>）")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    # 1. 加载 Base 模型并生成基线回答
    base_tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=is_local_dir(args.base_model))
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype="auto",
        device_map="auto",
        local_files_only=is_local_dir(args.base_model),
    )
    base_model.eval()

    base_inputs = base_tokenizer(args.prompt, return_tensors="pt").to(base_model.device)
    with torch.no_grad():
        base_out = base_model.generate(**base_inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    base_resp = base_tokenizer.decode(base_out[0][base_inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    print("========== Base 模型回答 ==========")
    print(base_resp)

    # 2. 加载后训练模型（取最后一个目录里的 tokenizer，含 ChatML 模板与 <|im_end|>）
    last_path = args.tuned_model[-1]
    tuned_tokenizer = AutoTokenizer.from_pretrained(last_path, local_files_only=is_local_dir(last_path))
    tuned_model = load_tuned_model(base_model, args.base_model, args.tuned_model)
    tuned_model.eval()

    messages = []
    if args.grpo_mode:
        messages.append({"role": "system", "content": GRPO_SYSTEM_PROMPT})
    messages.append({"role": "user", "content": args.prompt})

    chat_prompt = tuned_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    tuned_inputs = tuned_tokenizer(chat_prompt, return_tensors="pt").to(tuned_model.device)

    eos_ids = list({
        tok_id for tok_id in [
            tuned_tokenizer.eos_token_id,
            tuned_tokenizer.convert_tokens_to_ids("<|im_end|>"),
            base_tokenizer.eos_token_id,
        ]
        if tok_id is not None
    })
    with torch.no_grad():
        tuned_out = tuned_model.generate(
            **tuned_inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            eos_token_id=eos_ids,
        )
    tuned_resp = tuned_tokenizer.decode(tuned_out[0][tuned_inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    print("\n========== 后训练模型回答 ==========")
    print(tuned_resp)


if __name__ == "__main__":
    main()
