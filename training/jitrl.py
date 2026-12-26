"""Paper-style JitRL core: memory, retrieval, value estimates, policy update."""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Experience:
    state: str
    action: str
    reward: float
    return_: float
    episode: int


def discounted_returns(rewards: list[float], gamma: float) -> list[float]:
    """G_t = r_t + gamma * G_(t+1), computed backwards."""
    result = [0.0] * len(rewards)
    running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        running = rewards[i] + gamma * running
        result[i] = running
    return result


def tokens(state: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", state.lower()))


def jaccard(a: str, b: str) -> float:
    left, right = tokens(a), tokens(b)
    union = left | right
    return len(left & right) / len(union) if union else 0.0


class Memory:
    def __init__(self, path: Path):
        self.path = path
        self.items: list[Experience] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    data = json.loads(line)
                    data["return_"] = data.pop("return")
                    self.items.append(Experience(**data))

    def add_episode(
        self, trajectory: list[tuple[str, str, float]], episode: int, gamma: float
    ) -> None:
        returns = discounted_returns([step[2] for step in trajectory], gamma)
        new_items = [
            Experience(state, action, reward, returns[i], episode)
            for i, (state, action, reward) in enumerate(trajectory)
        ]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            for item in new_items:
                data = asdict(item)
                data["return"] = data.pop("return_")
                file.write(json.dumps(data, ensure_ascii=False) + "\n")
        self.items.extend(new_items)

    def retrieve(self, state: str, k: int, threshold: float) -> list[Experience]:
        scored = [
            (jaccard(state, item.state), index, item)
            for index, item in enumerate(self.items)
        ]
        scored = [row for row in scored if row[0] >= threshold]
        scored.sort(key=lambda row: (-row[0], -row[1]))
        return [item for _, _, item in scored[:k]]


@dataclass
class Decision:
    action: str
    neighbors: int
    value: float
    q_values: dict[str, float]
    advantages: dict[str, float]
    base_logits: dict[str, float]
    adjusted_logits: dict[str, float]
    probabilities: dict[str, float]


def softmax(logits: dict[str, float]) -> dict[str, float]:
    peak = max(logits.values())
    exp_values = {action: math.exp(value - peak) for action, value in logits.items()}
    total = sum(exp_values.values())
    return {action: value / total for action, value in exp_values.items()}


def choose(
    state: str,
    base_logits: dict[str, float],
    memory: Memory,
    rng: random.Random,
    *,
    k: int = 10,
    threshold: float = 0.5,
    beta: float = 2.0,
    exploration_rate: float = 1.0,
    exploration_alpha: float = 1.0,
    mode: str = "greedy",
    use_memory: bool = True,
    valid_actions: tuple[str, ...] | None = None,
) -> Decision:
    if not base_logits:
        raise ValueError("At least one candidate action is required")
    neighbors = memory.retrieve(state, k, threshold) if use_memory else []
    # Algorithm 1 adds retrieved actions missing from the base candidate list.
    logits = dict(base_logits)
    for item in neighbors:
        if valid_actions is None or item.action in valid_actions:
            logits.setdefault(item.action, 0.0)

    value = sum(item.return_ for item in neighbors) / len(neighbors) if neighbors else 0.0
    q_values: dict[str, float] = {}
    for action in logits:
        observed = [item.return_ for item in neighbors if item.action == action]
        if observed:
            q_values[action] = sum(observed) / len(observed)
        elif neighbors and rng.random() < exploration_rate:
            q_values[action] = value + exploration_alpha / len(neighbors)
        else:
            q_values[action] = 0.0

    advantages = {action: q - value for action, q in q_values.items()}
    scale = max((abs(a) for a in advantages.values()), default=0.0)
    normalized = {
        action: (advantage / scale if scale else 0.0)
        for action, advantage in advantages.items()
    }
    adjusted = {
        action: logit + beta * normalized[action]
        for action, logit in logits.items()
    }
    probabilities = softmax(adjusted)
    if mode == "greedy":
        action = max(probabilities, key=probabilities.get)
    elif mode == "sample":
        action = rng.choices(list(probabilities), weights=list(probabilities.values()))[0]
    else:
        raise ValueError("mode must be greedy or sample")
    return Decision(action, len(neighbors), value, q_values, advantages,
                    logits, adjusted, probabilities)
