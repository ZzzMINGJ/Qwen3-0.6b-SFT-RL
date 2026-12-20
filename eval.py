import argparse
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("--model_path", type=str, default="./models/Qwen3-0.6B-Base")
parser.add_argument("--sft_model_path", type=str, default="./output/qwen3-0.6b-sft")
args = parser.parse_args()

base_is_local = os.path.isdir(args.model_path)
sft_is_local = os.path.isdir(args.sft_model_path)

# 1. 加载 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=base_is_local)

# 2. 加载模型
model = AutoModelForCausalLM.from_pretrained(
    args.model_path,
    torch_dtype="auto",
    device_map="auto",
    local_files_only=base_is_local,
)

model.eval()

# 3. 准备输入
prompt = "什么是目标检测？"

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# 4. 生成
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=True,
    )

# 5. 只解码新生成的部分
new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
response = tokenizer.decode(new_tokens, skip_special_tokens=True)

print("模型回答：")
print(response)

sft_model = AutoModelForCausalLM.from_pretrained(
    args.sft_model_path,
    torch_dtype="auto",
    device_map="auto",
    local_files_only=sft_is_local,
)

sft_model.eval()

sft_inputs = tokenizer(prompt, return_tensors="pt").to(sft_model.device)

with torch.no_grad():
    sft_outputs = sft_model.generate(
        **sft_inputs,
        max_new_tokens=128,
        do_sample=True,
    )

new_tokens = sft_outputs[0][sft_inputs["input_ids"].shape[-1]:]
sft_response = tokenizer.decode(new_tokens, skip_special_tokens=True)

print("SFT 模型回答：")
print(sft_response)
