"""Action scores from trainable Qwen3.8 27B NF4 weights and optional LoRA."""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

import torch
from torch.nn import functional as F

from action_prompt import numbered_action_prompt
from qwen38_qlora_core import candidate_logits_fast, load_model, prompt_ids


class Qwen38Policy:
    def __init__(self, model_path, adapter=None):
        self.model_id = str(model_path)
        self.adapter = str(adapter) if adapter else None
        self.tokenizer, self.model, self.digit_ids = load_model(
            model_path, adapter, train=False)
        self.cache = {}
        self.requests = 0
        self.cache_hits = 0
        self.prompt_tokens = 0

    @torch.inference_mode()
    def logits(self, state: str, observation: str,
               actions: tuple[str, ...]) -> dict[str, float]:
        key = (state, observation, actions)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        ids = prompt_ids(self.tokenizer, numbered_action_prompt(observation, actions))
        scores = F.log_softmax(candidate_logits_fast(self.model, ids,
                                                     self.digit_ids[:len(actions)]), dim=0)
        result = {action: float(scores[i]) for i, action in enumerate(actions)}
        self.cache[key] = result
        self.requests += 1
        self.prompt_tokens += ids.numel()
        return result

    def stats(self) -> dict:
        return {"model_id": self.model_id, "adapter": self.adapter,
                "requests": self.requests, "cache_hits": self.cache_hits,
                "prompt_tokens": self.prompt_tokens}
