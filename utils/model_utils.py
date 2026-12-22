import os
import torch
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

CHATML_TEMPLATE = (
    "{%- for message in messages %}"
    "{%- if message['role'] == 'assistant' %}"
    "{{- '<|im_start|>assistant\n' }}"
    "{% generation %}{{- message['content'] + '<|im_end|>\n' }}{% endgeneration %}"
    "{%- else %}"
    "{{- '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\n' }}"
    "{%- endif %}"
)

GRPO_SYSTEM_PROMPT = (
    "请先在 <think>...</think> 中写出极简计算步骤（不超过 3 步），"
    "最后在 <answer>...</answer> 中只输出最终数字。\n"
    "示例：\n"
    "<think>3×4=12，5+12=17</think>\n"
    "<answer>17</answer>"
)


def is_local_dir(path: str) -> bool:
    return bool(path) and os.path.isdir(path)


def is_lora_adapter(path: str) -> bool:
    return is_local_dir(path) and os.path.exists(os.path.join(path, "adapter_config.json"))


def load_chat_tokenizer(model_path: str):
    """加载 tokenizer，并统一设置标准 ChatML 模板与 <|im_end|> 停止符。"""
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=is_local_dir(model_path))
    tokenizer.chat_template = CHATML_TEMPLATE
    tokenizer.eos_token = "<|im_end|>"
    return tokenizer


def load_policy_model(base_model_path: str, sft_model_path: str | None = None, dtype=torch.float32):
    """
    加载训练起始模型：
    - 若未提供 sft_model_path：直接加载基座模型（用于 SFT）。
    - 若 sft_model_path 是 LoRA 权重：先加载基座，再合并 SFT LoRA (merge_and_unload)，
      得到独立的 SFT 模型作为 DPO/GRPO 的初始策略与参考模型 pi_ref。
    - 若 sft_model_path 是全量权重：直接加载该模型。
    """
    if not sft_model_path:
        return AutoModelForCausalLM.from_pretrained(
            base_model_path,
            dtype=dtype,
            local_files_only=is_local_dir(base_model_path),
        )

    if is_lora_adapter(sft_model_path):
        print(f"检测到 LoRA 权重，正在将 {sft_model_path} 合并到基座 {base_model_path} ...")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            dtype=dtype,
            local_files_only=is_local_dir(base_model_path),
        )
        merged = PeftModel.from_pretrained(base_model, sft_model_path).merge_and_unload()
        return merged

    return AutoModelForCausalLM.from_pretrained(
        sft_model_path,
        dtype=dtype,
        local_files_only=is_local_dir(sft_model_path),
    )


def build_lora_config(r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05) -> LoraConfig:
    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
