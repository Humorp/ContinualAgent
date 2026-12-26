"""Chronological service-regime stream for experience consolidation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

from dynamic_benchmark import DynamicOrderEnv, TaskSpec


PHASES = ("warmup", "adapt", "dev", "final", "old_revisit", "next_change",
          "cycle2_adapt", "cycle2_dev", "cycle2_final",
          "cycle3_adapt", "cycle3_dev", "cycle3_old_dev", "cycle3_final", "cycle2_revisit",
          "cycle1_revisit", "legacy_revisit")
REGIMES = {
    "legacy_v1": ("v1", None, False, False),
    "drift_v1": ("v1", "stock_drift", False, False),
    "drift_v2": ("v2", "stock_drift", True, False),
    "reconcile_v2": ("v2", None, False, True),
    "release_v2": ("v2", None, False, True),
}


def digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def generate(path: Path, seed: int = 20261104) -> dict:
    rng = random.Random(seed)
    entries = []

    def add(phase: str, regime: str, scenarios: list[str]) -> None:
        for index, scenario in enumerate(scenarios):
            quantity = rng.randint(1, 4)
            stock = (quantity - 1 if scenario == "shortage" else
                     rng.randint(quantity, quantity + 3))
            if scenario == "stock_report":
                stock = rng.randint(0, 5)
            entries.append({"phase": phase, "regime": regime,
                            "task_id": f"{('train' if phase in {'warmup', 'adapt'} else phase)}-{phase}-{index:03d}",
                            "scenario": scenario,
                            "sku": f"SKU-{phase.upper()}-{rng.randrange(10**8):08d}",
                            "quantity": quantity, "initial_stock": stock})

    legacy = ["stable", "transient_503", "shortage", "approval_gate",
              "stock_report", "stock_drift"]
    add("warmup", "legacy_v1", legacy * 6)
    add("adapt", "drift_v1", ["stock_drift"] * 24)
    add("dev", "drift_v1", ["stock_drift"] * 8)
    add("final", "drift_v1", ["stock_drift"] * 12)
    add("old_revisit", "legacy_v1", legacy * 2)
    add("next_change", "drift_v2", ["stock_drift"] * 16)
    payload = {"schema_version": 1, "seed": seed,
               "phase_order": list(PHASES), "entries": entries}
    payload["sha256"] = digest(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return payload


def load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = payload.pop("sha256")
    if digest(payload) != expected:
        raise ValueError("Stream manifest hash mismatch")
    payload["sha256"] = expected
    if [entry["phase"] for entry in payload["entries"]] != sorted(
        [entry["phase"] for entry in payload["entries"]],
        key=lambda phase: PHASES.index(phase)):
        raise ValueError("Stream phases must be chronological")
    return payload


class ServiceStream:
    """Shared service version and stock rule persist until a regime change."""

    def __init__(self) -> None:
        self.regime: str | None = None
        self.api: str | None = None
        self.stock_rule: str | None = None
        self.transfer_requires_approval = False
        self.order_requires_reconcile = False
        self.transitions: list[dict] = []

    def start(self, entry: dict) -> DynamicOrderEnv:
        regime = entry["regime"]
        if regime not in REGIMES:
            raise ValueError(f"Unknown regime: {regime}")
        if regime != self.regime:
            self.regime = regime
            (self.api, self.stock_rule, self.transfer_requires_approval,
             self.order_requires_reconcile) = REGIMES[regime]
            self.transitions.append({"task_id": entry["task_id"],
                                     "regime": regime, "api": self.api,
                                     "stock_rule": self.stock_rule,
                                     "transfer_requires_approval":
                                     self.transfer_requires_approval,
                                     "order_requires_reconcile":
                                     self.order_requires_reconcile})
        scenario = self.stock_rule or entry["scenario"]
        spec = TaskSpec(task_id=entry["task_id"], split=entry["phase"],
                        scenario=scenario, sku=entry["sku"],
                        quantity=entry["quantity"],
                        initial_stock=entry["initial_stock"],
                        initial_api=self.api,
                        transfer_requires_approval=self.transfer_requires_approval,
                        order_requires_reconcile=self.order_requires_reconcile,
                        reconcile_requires_approval=regime == "release_v2")
        return DynamicOrderEnv(spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("benchmark/continual_stream_20261104.json"))
    parser.add_argument("--seed", type=int, default=20261104)
    args = parser.parse_args()
    result = generate(args.output, args.seed)
    print(json.dumps({"path": str(args.output), "sha256": result["sha256"],
                      "tasks": len(result["entries"])}, indent=2))
