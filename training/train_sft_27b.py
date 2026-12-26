"""Real one-token tool-action SFT with Qwen3.8 27B NF4 + LoRA."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

import torch
from torch.nn import functional as F

from qwen38_qlora_core import candidate_logits, load_model, prompt_ids


def train(model_path: Path, data_path: Path, output: Path, *,
          epochs: int = 1, lr: float = 2e-4, accumulation: int = 4,
          max_examples: int | None = None, seed: int = 17,
          checkpoint_every: int = 16,
          init_adapter: Path | None = None) -> dict:
    data = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines()]
    if not data or any(not row["source_task_id"].startswith("train-") or
                       row["completion"] not in "123456789" for row in data):
        raise ValueError("Expected train-only single-digit examples")
    if max_examples is not None:
        data = data[:max_examples]
    if not data:
        raise ValueError("No SFT examples")
    if checkpoint_every < 1 or checkpoint_every % accumulation:
        raise ValueError("Checkpoint interval must be a multiple of accumulation")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint"
    progress_path = output / "progress.json"
    data_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()
    parent_sha256 = (hashlib.sha256((init_adapter / "adapter_model.safetensors")
                                     .read_bytes()).hexdigest()
                     if init_adapter else None)
    progress = (json.loads(progress_path.read_text(encoding="utf-8"))
                if progress_path.exists() else None)
    expected = {"data_sha256": data_sha256, "examples": len(data),
                "epochs": epochs, "lr": lr, "accumulation": accumulation,
                "seed": seed,
                "init_adapter": str(init_adapter) if init_adapter else None,
                "init_adapter_sha256": parent_sha256}
    if progress and any(progress.get(key) != value for key, value in expected.items()):
        raise ValueError("Resume settings differ from checkpoint")
    torch.manual_seed(seed)
    tokenizer, model, digit_ids = load_model(
        model_path, checkpoint if progress else init_adapter, train=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=lr)
    if progress:
        optimizer.load_state_dict(torch.load(output / "optimizer.pt",
                                             map_location="cpu", weights_only=True))
    start = time.monotonic()
    losses = progress["losses"] if progress else []
    updates = progress["updates"] if progress else 0
    first_epoch = progress["next_epoch"] if progress else 0
    first_position = progress["next_position"] if progress else 0
    for epoch in range(first_epoch, epochs):
        order = list(range(len(data)))
        random.Random(seed + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        begin = first_position if epoch == first_epoch else 0
        for position in range(begin, len(order)):
            index = order[position]
            row = data[index]
            ids = prompt_ids(tokenizer, row["prompt"])
            scores = candidate_logits(model, ids, digit_ids)
            target = torch.tensor([int(row["completion"]) - 1], device="cuda")
            loss = F.cross_entropy(scores[None, :], target)
            (loss / accumulation).backward()
            losses.append(float(loss.detach().cpu()))
            if (position + 1) % accumulation == 0 or position + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                print(f"SFT epoch {epoch+1} update {updates}: "
                      f"loss={losses[-1]:.4f}", flush=True)
                if ((position + 1) % checkpoint_every == 0 or
                        position + 1 == len(order)):
                    model.save_pretrained(checkpoint, safe_serialization=True)
                    torch.save(optimizer.state_dict(), output / "optimizer.pt")
                    state = {**expected, "next_epoch": epoch if position + 1 < len(order)
                             else epoch + 1,
                             "next_position": position + 1 if position + 1 < len(order)
                             else 0,
                             "updates": updates, "losses": losses}
                    progress_path.write_text(json.dumps(state, indent=2) + "\n",
                                             encoding="utf-8")
    model.save_pretrained(output, safe_serialization=True)
    result = {"stage": "SFT", "base_model": str(model_path),
              "init_adapter": str(init_adapter) if init_adapter else None,
              "init_adapter_sha256": parent_sha256,
              "data_sha256": data_sha256,
              "examples": len(data), "epochs": epochs, "updates": updates, "seed": seed,
              "first_loss": losses[0], "last_loss": losses[-1],
              "mean_last_10_loss": sum(losses[-10:]) / min(10, len(losses)),
              "seconds": time.monotonic() - start,
              "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
              "trainable_parameters": sum(p.numel() for p in model.parameters()
                                          if p.requires_grad)}
    (output / "train_metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=16)
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    print(json.dumps(train(args.model, args.data, args.output,
                           epochs=args.epochs, lr=args.lr,
                           accumulation=args.accumulation,
                           max_examples=args.max_examples,
                           checkpoint_every=args.checkpoint_every,
                           init_adapter=args.init_adapter, seed=args.seed), indent=2))
