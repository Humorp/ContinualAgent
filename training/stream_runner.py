"""Prequential evaluation over persistent service regimes and JitRL memory."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from continual_stream import ServiceStream, load
from dynamic_benchmark import ACTIONS
from jitrl import Memory, choose


def run(manifest: Path, output: Path, phases: tuple[str, ...], policy=None, *,
        agent: str = "baseline", memory_seed: Path | None = None,
        beta: float = 2.0, seed: int = 7,
        learn_phases: tuple[str, ...] | None = None,
        exploration_mode: str = "none") -> dict:
    if agent not in {"baseline", "jitrl", "exploration"}:
        raise ValueError("Invalid agent")
    if exploration_mode not in {"none", "stagnation"}:
        raise ValueError("Invalid exploration mode")
    if agent == "exploration" and memory_seed is not None:
        raise ValueError("Exploration-only control must not receive memory")
    payload = load(manifest)
    selected = [row for row in payload["entries"] if row["phase"] in phases]
    if not selected:
        raise ValueError("No selected stream tasks")
    learn_phases = learn_phases if learn_phases is not None else phases
    output.mkdir(parents=True, exist_ok=True)
    memory_path = output / "memory.jsonl"
    if memory_seed and not memory_path.exists():
        shutil.copyfile(memory_seed, memory_path)
    memory = Memory(memory_path)
    episode_offset = (max((item.episode for item in Memory(memory_seed).items),
                          default=0) if memory_seed else 0)
    config = {"manifest_sha256": payload["sha256"], "phases": phases,
              "learn_phases": learn_phases,
              "agent": agent, "beta": beta, "seed": seed,
              "model": getattr(policy, "model_id", None),
              "adapter": getattr(policy, "adapter", None),
              "memory_seed": str(memory_seed) if memory_seed else None}
    if exploration_mode != "none":
        config["exploration_mode"] = exploration_mode
    config_path = output / "run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != \
                json.loads(json.dumps(config)):
            raise ValueError("Resume configuration differs")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n",
                               encoding="utf-8")
    journal = output / "episodes.jsonl"
    rows = ([json.loads(line) for line in journal.read_text(
        encoding="utf-8").splitlines()] if journal.exists() else [])
    if len(rows) > len(selected) or any(
        row["task_id"] != entry["task_id"] for row, entry in zip(rows, selected)
    ):
        raise ValueError("Resume schedule differs")
    service = ServiceStream()
    for index, entry in enumerate(selected):
        env = service.start(entry)
        if index < len(rows):
            episode_number = episode_offset + index + 1
            if agent == "jitrl" and entry["phase"] in learn_phases and \
                    not any(item.episode == episode_number
                                              for item in memory.items):
                memory.add_episode([(d["state"], d["action"], d["reward"])
                                    for d in rows[index]["decisions"]],
                                   episode_number, gamma=0.5)
            continue
        decisions = []
        recent: dict[tuple[str, str], int] = defaultdict(int)
        rng = random.Random(seed + index)
        stall_anchor = None
        stall_tried: set[str] = set()
        while not env.done:
            observation = json.dumps(env.view(), ensure_ascii=False, sort_keys=True)
            actual_state = env.abstract_state()
            state = stall_anchor or actual_state
            start = time.perf_counter()
            scores = (policy.logits(state, observation, ACTIONS) if policy else
                      {action: 0.0 for action in ACTIONS})
            policy_ms = (time.perf_counter() - start) * 1000
            decision = choose(state, scores, memory, rng, k=30,
                              threshold=1.0, beta=beta, exploration_rate=0.3,
                              exploration_alpha=1.0, mode="greedy",
                              use_memory=agent == "jitrl", valid_actions=ACTIONS)
            action = decision.action
            guard = False
            exploration_override = False
            if agent in {"jitrl", "exploration"} and exploration_mode == "stagnation" and \
                    stall_anchor is not None:
                if action != "finish" and action not in stall_tried:
                    # A newly trained policy may already know the repair.
                    # Try its fresh proposal once before overriding it.
                    stall_tried.add(action)
                else:
                    neighbors = (memory.retrieve(stall_anchor, k=100, threshold=1.0)
                                 if agent == "jitrl" else [])
                    observed = defaultdict(list)
                    for item in neighbors:
                        if item.action not in stall_tried and \
                                item.action != "finish" and item.return_ > 0:
                            observed[item.action].append(item.return_)
                    if observed:
                        action = max(observed,
                                     key=lambda name: sum(observed[name]) / len(observed[name]))
                    else:
                        untried = [name for name in ACTIONS
                                   if name not in stall_tried and name != "finish"]
                        action = rng.choice(untried or [name for name in ACTIONS
                                                         if name != "finish"])
                    stall_tried.add(action)
                    exploration_override = True
            if agent in {"jitrl", "exploration"} and not exploration_override and \
                    recent[(state, action)] >= 2:
                adjusted = {name: value - 3 * recent[(state, name)]
                            for name, value in decision.adjusted_logits.items()}
                action = max(adjusted, key=adjusted.get)
                guard = True
            recent[(state, action)] += 1
            before = env.view()
            _, reward, _, _ = env.step(action)
            if (agent in {"jitrl", "exploration"} and exploration_mode == "stagnation" and
                    action == "finish" and not env.done and reward < 0):
                stall_anchor = env.abstract_state()
                stall_tried = {"finish"}
            elif stall_anchor is not None and (
                env.view()["reported_stock"] != before["reported_stock"] or
                env.view()["order_id"] != before["order_id"] or
                env.view()["approval_obtained"] != before["approval_obtained"]
            ):
                stall_anchor = None
                stall_tried.clear()
            decisions.append({"state": state, "action": action,
                              "actual_state": actual_state,
                              "reward": reward, "neighbors": decision.neighbors,
                              "V": decision.value, "Q": decision.q_values,
                              "A": decision.advantages,
                              "base_logits": decision.base_logits,
                              "adjusted_logits": decision.adjusted_logits,
                              "loop_guard": guard,
                              "exploration_override": exploration_override,
                              "policy_ms": policy_ms})
        row = {"task_id": entry["task_id"], "phase": entry["phase"],
               "regime": entry["regime"], "scenario": env.spec.scenario,
               "memory_episode": episode_offset + index + 1,
               "success": env.success, "tool_calls": env.steps,
               "total_reward": sum(d["reward"] for d in decisions),
               "decisions": decisions, "audit": env.audit()["events"]}
        with journal.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)
        if agent == "jitrl" and entry["phase"] in learn_phases:
            memory.add_episode([(d["state"], d["action"], d["reward"])
                                for d in decisions], episode_offset + index + 1,
                               gamma=0.5)
        (output / "progress.json").write_text(
            json.dumps({"completed": len(rows), "total": len(selected),
                        "last_task": entry["task_id"]}, indent=2),
            encoding="utf-8")
    summary = {"manifest_sha256": payload["sha256"], "agent": agent,
               "model": config["model"], "adapter": config["adapter"],
               "phases": {}, "transitions": service.transitions,
               "memory_entries": len(memory.items),
               "loop_guards": sum(d["loop_guard"] for row in rows
                                  for d in row["decisions"])}
    for phase in phases:
        subset = [row for row in rows if row["phase"] == phase]
        summary["phases"][phase] = {
            "successes": sum(row["success"] for row in subset),
            "tasks": len(subset),
            "mean_tool_calls": sum(row["tool_calls"] for row in subset) / len(subset),
            "success_sequence": [row["success"] for row in subset],
            "first_success_attempt": next((i + 1 for i, row in enumerate(subset)
                                           if row["success"]), None)}
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--phases", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agent", choices=("baseline", "jitrl", "exploration"), required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--memory-seed", type=Path)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--learn-phases")
    parser.add_argument("--exploration-mode", choices=("none", "stagnation"),
                        default="none")
    args = parser.parse_args()
    policy = None
    if args.model:
        from qwen38_27b_policy import Qwen38Policy
        policy = Qwen38Policy(args.model, args.adapter)
    result = run(args.manifest, args.output, tuple(args.phases.split(",")),
                 policy, agent=args.agent, memory_seed=args.memory_seed,
                 beta=args.beta, seed=args.seed,
                 exploration_mode=args.exploration_mode,
                 learn_phases=(tuple(filter(None, args.learn_phases.split(",")))
                               if args.learn_phases is not None else None))
    print(json.dumps(result["phases"], ensure_ascii=False, indent=2))
