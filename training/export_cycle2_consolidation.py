"""Distill second-rule JitRL-only wins and replay prior train examples."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from action_prompt import numbered_action_prompt
from dynamic_benchmark import ACTIONS


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(
        encoding="utf-8").splitlines()]


def export(baseline: Path, teacher: Path, replay_data: Path,
           output: Path, *, replay_limit: int = 100,
           reconcile_oversample: int = 3,
           train_phase: str = "cycle2_adapt",
           reinforce_action: str = "report_stock") -> dict:
    if replay_limit < 0 or reconcile_oversample < 1:
        raise ValueError("Invalid replay or oversampling size")
    left = rows(baseline / "episodes.jsonl")
    right = rows(teacher / "episodes.jsonl")
    a = read(baseline / "run_config.json")
    b = read(teacher / "run_config.json")
    if len(left) != len(right) or not left or \
            [row["task_id"] for row in left] != \
            [row["task_id"] for row in right]:
        raise ValueError("Second-cycle schedules differ")
    for key in ("manifest_sha256", "phases", "model", "adapter", "seed"):
        if a[key] != b[key]:
            raise ValueError(f"Second-cycle paired {key} differs")
    if a["agent"] != "baseline" or b["agent"] != "jitrl" or \
            a["phases"] != [train_phase] or not a["adapter"]:
        raise ValueError("Expected two first-LoRA cycle2 adapt arms")
    novel = {t["task_id"] for s, t in zip(left, right)
             if t["success"] and not s["success"]}
    if not novel:
        raise ValueError("No JitRL-only new-rule wins to consolidate")
    new_examples: dict[tuple[str, str], dict] = {}
    excluded = {"negative": 0, "repeated_inventory": 0,
                "repeated_schema": 0}
    for row in right:
        if row["task_id"] not in novel:
            continue
        if row["phase"] != train_phase or \
                not row["task_id"].startswith("train-"):
            raise ValueError("Nontraining new-rule task entered export")
        for decision, event in zip(row["decisions"], row["audit"]):
            if decision["action"] != event["action"] or \
                    decision["reward"] != event["reward"]:
                raise ValueError("Second-cycle action audit mismatch")
            action = decision["action"]
            before, after = event["before"], event["after"]
            if decision["reward"] < 0:
                excluded["negative"] += 1
                continue
            if action in {"inventory_v1", "inventory_v2"} and \
                    before.get("known_stock") is not None and \
                    before.get("known_stock") == after.get("known_stock"):
                excluded["repeated_inventory"] += 1
                continue
            if action == "inspect_schema" and \
                    before.get("known_api") is not None and \
                    before.get("known_api") == after.get("known_api"):
                excluded["repeated_schema"] += 1
                continue
            prompt = numbered_action_prompt(json.dumps(before, ensure_ascii=False,
                                                       sort_keys=True), ACTIONS)
            key = (prompt, action)
            new_examples.setdefault(key, {
                "prompt": prompt, "completion": str(ACTIONS.index(action) + 1),
                "source_task_id": row["task_id"],
                "source_kind": ("cycle2_jitrl_only" if train_phase == "cycle2_adapt"
                                else train_phase + "_jitrl_only")})
    if not any(row["completion"] == str(ACTIONS.index(reinforce_action) + 1)
               for row in new_examples.values()):
        raise ValueError("No successful new-rule reconciliation action found")
    new_rows = list(new_examples.values())
    reconcile = [row for row in new_rows
                 if row["completion"] == str(ACTIONS.index(reinforce_action) + 1)]
    new_rows.extend(reconcile * (reconcile_oversample - 1))

    old_unique = {}
    for row in rows(replay_data):
        if not row["source_task_id"].startswith("train-"):
            raise ValueError("Nontraining task in old replay")
        old_unique.setdefault((row["prompt"], row["completion"]), row)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in old_unique.values():
        groups[row["completion"]].append(row)
    for group in groups.values():
        group.sort(key=lambda row: hashlib.sha256(
            row["prompt"].encode()).hexdigest())
    replay = []
    while len(replay) < replay_limit and any(groups.values()):
        for action in sorted(groups):
            if groups[action] and len(replay) < replay_limit:
                old = groups[action].pop(0)
                replay.append({**old, "source_kind": "cycle1_train_replay"})
    output.parent.mkdir(parents=True, exist_ok=True)
    result_rows = new_rows + replay
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                              for row in result_rows), encoding="utf-8")
    result = {"manifest_sha256": a["manifest_sha256"],
              "parent_adapter": a["adapter"],
              "jitrl_only_wins": len(novel),
              "jitrl_only_task_ids": sorted(novel),
              "new_unique_examples": len(new_examples),
              "new_examples_after_oversampling": len(new_rows),
              "replay_examples": len(replay),
              "examples": len(result_rows),
              "reconcile_oversample": reconcile_oversample,
              "excluded": excluded,
              "data_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
              "dev_final_rows_used": 0, "train_phase": train_phase,
              "reinforce_action": reinforce_action}
    stats_name = "cycle2_data_stats.json" if train_phase == "cycle2_adapt" else train_phase + "_data_stats.json"
    (output.parent / stats_name).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--replay-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-limit", type=int, default=100)
    parser.add_argument("--reconcile-oversample", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(export(args.baseline, args.teacher, args.replay_data,
                            args.output, replay_limit=args.replay_limit,
                            reconcile_oversample=args.reconcile_oversample),
                     ensure_ascii=False, indent=2))
