"""Qwen3.8 27B NF4 loader and finite-action token scoring."""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Mapping

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM


def load_model(model_path: Path, adapter: Path | None = None, *, train: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    full_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    config = full_config.text_config
    config.quantization_config = dict(full_config.quantization_config)
    config.quantization_config["llm_int8_enable_fp32_cpu_offload"] = True
    config.quantization_config["bnb_4bit_compute_dtype"] = "bfloat16"
    config.architectures = ["Qwen3_5ForCausalLM"]
    index_path = model_path / "model.safetensors.index.json"
    if index_path.exists():
        names = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        with safe_open(model_path / "model.safetensors", framework="pt",
                       device="cpu") as file:
            names = list(file.keys())
    mapping = {name: name.replace("model.language_model.", "model.", 1)
               for name in names if name.startswith("model.language_model.")}
    model = Qwen3_5ForCausalLM.from_pretrained(
        model_path, config=config, key_mapping=mapping,
        device_map={"model.embed_tokens": "cpu", "model.layers": 0,
                    "model.norm": 0, "model.rotary_emb": 0,
                    "lm_head": "cpu"}, dtype=torch.bfloat16,
        low_cpu_mem_usage=True, local_files_only=True)
    # The prequantized checkpoint keeps the offloaded lm_head in FP16 even
    # when DeltaNet computation is BF16. Cast its tiny input before the hook
    # dispatches it to CPU; autograd still flows back to BF16 hidden states.
    model.lm_head.register_forward_pre_hook(
        lambda module, inputs: (inputs[0].to(module.weight.dtype),))
    model.config.use_cache = False
    if train:
        # PEFT's generic helper upcasts every frozen FP16 tensor to FP32.
        # This checkpoint has 7.1 GiB of such GPU tensors, so that upcast
        # alone exceeds the RTX 4090. Freeze the base and checkpoint without it.
        for name, parameter in model.named_parameters():
            parameter.requires_grad = False
            if "norm" in name and parameter.device.type == "cuda" and \
                    parameter.dtype == torch.bfloat16:
                parameter.data = parameter.data.float()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        if adapter:
            device_map = model.hf_device_map
            model.hf_device_map = None
            base_model = model
            model = PeftModel.from_pretrained(base_model, adapter,
                                              is_trainable=True)
            base_model.hf_device_map = device_map
        else:
            model = get_peft_model(model, LoraConfig(
                r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
                target_modules=["q_proj", "v_proj"],
                layers_to_transform=[47, 51, 55, 59, 63],
                layers_pattern="layers", task_type="CAUSAL_LM"))
        model.train()
    else:
        if adapter:
            device_map = model.hf_device_map
            model.hf_device_map = None
            base_model = model
            model = PeftModel.from_pretrained(base_model, adapter,
                                              is_trainable=False)
            base_model.hf_device_map = device_map
        model.eval()
    digit_ids = [tokenizer.encode(str(i), add_special_tokens=False)[0]
                 for i in range(1, 10)]
    if any(len(tokenizer.encode(str(i), add_special_tokens=False)) != 1
           for i in range(1, 10)):
        raise RuntimeError("Expected all action digits to use one token")
    return tokenizer, model, digit_ids


def prompt_ids(tokenizer, text: str) -> torch.Tensor:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False)
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    return torch.tensor([ids], dtype=torch.long, device="cuda")


def candidate_logits(model, input_ids: torch.Tensor,
                     digit_ids: list[int]) -> torch.Tensor:
    return model(input_ids=input_ids, logits_to_keep=1).logits[0, -1, digit_ids].float().to("cuda")


def candidate_logits_fast(model, input_ids: torch.Tensor,
                          digit_ids: list[int]) -> torch.Tensor:
    """Compute the exact candidate rows of the CPU output head only.

    The full vocabulary head is on CPU for the 24 GB GPU. At evaluation time
    the benchmark needs nine action digits, so computing every vocabulary row
    wastes most of the time. The language model and active LoRA are unchanged.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=input_ids).last_hidden_state[0, -1]
    head = base.lm_head
    weight = (head._hf_hook.weights_map["weight"]
              if head.weight.device.type == "meta" else head.weight)
    indices = torch.tensor(digit_ids, dtype=torch.long, device=weight.device)
    weights = weight.index_select(0, indices)
    scores = torch.nn.functional.linear(hidden.to(weights.device, weights.dtype),
                                        weights)
    if head.bias is not None:
        bias = (head._hf_hook.weights_map["bias"]
                if head.bias.device.type == "meta" else head.bias)
        scores = scores + bias.index_select(0, indices)
    return scores.float().to("cuda")
