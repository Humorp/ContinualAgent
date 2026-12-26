"""Sealed chronological tasks for a second, genuinely new service rule."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from continual_stream import digest


PHASES = ("cycle2_adapt", "cycle2_dev", "cycle2_final",
          "cycle1_revisit", "legacy_revisit")


def generate(path: Path, seed: int = 2026110502) -> dict:
    rng = random.Random(seed)
    entries: list[dict] = []

    def add(phase: str, regime: str, scenarios: list[str]) -> None:
        for index, scenario in enumerate(scenarios):
            quantity = rng.randint(1, 4)
            stock = (quantity - 1 if scenario == "shortage" else
                     rng.randint(quantity, quantity + 3))
            if scenario == "stock_report":
                stock = rng.randint(0, 5)
            entries.append({
                "phase": phase, "regime": regime,
                "task_id": (f"train-cycle2-{index:03d}" if phase == "cycle2_adapt"
                            else f"{phase}-{index:03d}"),
                "scenario": scenario,
                "sku": f"SKU-C2-{phase.upper()}-{rng.randrange(10**9):09d}",
                "quantity": quantity, "initial_stock": stock})

    add("cycle2_adapt", "reconcile_v2", ["stable"] * 24)
    add("cycle2_dev", "reconcile_v2", ["stable"] * 8)
    add("cycle2_final", "reconcile_v2", ["stable"] * 12)
    add("cycle1_revisit", "drift_v2", ["stock_drift"] * 12)
    old = ["stable", "transient_503", "shortage", "approval_gate",
           "stock_report", "stock_drift"]
    add("legacy_revisit", "legacy_v1", old * 2)
    payload = {"schema_version": 2, "seed": seed,
               "phase_order": list(PHASES), "entries": entries}
    payload["sha256"] = digest(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026110502)
    args = parser.parse_args()
    result = generate(args.output, args.seed)
    print(json.dumps({"sha256": result["sha256"],
                      "tasks": len(result["entries"])}))
