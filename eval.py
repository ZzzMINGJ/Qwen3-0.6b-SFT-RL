import argparse
import os
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("--model_path", type=str, default="./models/Qwen3-0.6B-Base")
parser.add_argument("--sft_model_path", type=str, default="./output/qwen3-0.6b-lora")
args = parser.parse_args()

base_is_local = os.path.isdir(args.model_path)
sft_is_local = os.path.isdir(args.sft_model_path)

# 1. 加载 Base Tokenizer 和模型
base_tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=base_is_local)
model = AutoModelForCausalLM.from_pretrained(
    args.model_path,
    dtype="auto",
    device_map="auto",
    local_files_only=base_is_local,
)
model.eval()

# 2. Base 模型推理（纯基座未学过对话模板，直接输入原始问题）
prompt = "什么是目标检测？"
inputs = base_tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
    )

new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
print("Base 模型回答：")
print(base_tokenizer.decode(new_tokens, skip_special_tokens=True))

# 3. 加载 SFT Tokenizer（包含训练时保存的 ChatML 模板与 <|im_end|>）
sft_tokenizer = AutoTokenizer.from_pretrained(args.sft_model_path, local_files_only=sft_is_local)

# 自动兼容 LoRA 权重与全量微调权重
if os.path.exists(os.path.join(args.sft_model_path, "adapter_config.json")):
    sft_model = PeftModel.from_pretrained(model, args.sft_model_path)
else:
    sft_model = AutoModelForCausalLM.from_pretrained(
        args.sft_model_path,
        dtype="auto",
        device_map="auto",
        local_files_only=sft_is_local,
    )
sft_model.eval()

# 4. SFT 模型推理（使用与训练一致的 ChatML 模板）
chat_prompt = sft_tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    tokenize=False,
    add_generation_prompt=True,
)
sft_inputs = sft_tokenizer(chat_prompt, return_tensors="pt").to(sft_model.device)

eos_ids = list({sft_tokenizer.eos_token_id, base_tokenizer.eos_token_id})
with torch.no_grad():
    sft_outputs = sft_model.generate(
        **sft_inputs,
        max_new_tokens=128,
        do_sample=False,
        eos_token_id=eos_ids,
    )

new_tokens = sft_outputs[0][sft_inputs["input_ids"].shape[-1]:]
print("\nSFT (LoRA) 模型回答：")
print(sft_tokenizer.decode(new_tokens, skip_special_tokens=True))
