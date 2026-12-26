"""Run a tiny live adaptation stream with a fixed script in place of a neural policy."""
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

from protocol import ROOT, SEEDS, lines, load, replay, score
from challenge import blind

sys.path.insert(0, str(ROOT / "training"))
from stream_runner import run


class Script:
    model_id = "scripted-blind"

    def logits(self, state, observation, actions):
        preferred = blind(json.loads(observation))
        return {a: float(a == preferred) for a in actions}


def main():
    print("Scripted CPU demo. No model weights or archived scores are used.")
    manifest = ROOT / "data" / f"{SEEDS[0]}.json"
    tasks = {e["task_id"]: e for e in load(manifest)["entries"]}
    with TemporaryDirectory() as folder:
        for arm in ("baseline", "exploration", "jitrl"):
            out = Path(folder) / arm
            run(manifest, out, ("cycle2_adapt",),
                Script(), agent=arm, seed=17,
                exploration_mode="none" if arm == "baseline" else "stagnation")
            rows = lines(out / "episodes.jsonl")
            decisions = [d for row in rows for d in row["decisions"]]
            exact = sum(score(replay(tasks[r["task_id"]], [d["action"] for d in r["decisions"]]))["exact"]
                        for r in rows)
            print(f"{arm:12} completed {sum(r['success'] for r in rows)}/{len(rows)}, "
                  f"stock-exact {exact}/{len(rows)}, calls {len(decisions)}, steps with neighbors "
                  f"{sum(d['neighbors'] > 0 for d in decisions)}")
            if arm == "jitrl":
                for d in decisions:
                    before = max(d["base_logits"], key=d["base_logits"].get)
                    after = max(d["adjusted_logits"], key=d["adjusted_logits"].get)
                    if before != after and not d["loop_guard"] and not d["exploration_override"]:
                        print(f"First score change affecting selection: {before} -> {after} "
                              f"with {d['neighbors']} neighbors, V={d['V']:.3f}, "
                              f"Q({after})={d['Q'][after]:.3f}")
                        break


if __name__ == "__main__":
    main()
