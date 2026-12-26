"""A deterministic two-action check of the episodic correction."""
import random
import tempfile
import unittest
from pathlib import Path

from training.jitrl import Memory, choose, discounted_returns


class MemoryTests(unittest.TestCase):
    def test_reward_to_go(self):
        self.assertEqual(discounted_returns([0, -1, 4], 0.5), [0.5, 1.0, 4.0])

    def test_retrieval_and_ablation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.jsonl"
            state = "order pending reconciliation"
            memory = Memory(path)
            memory.add_episode([(state, "finish", -1)], episode=1, gamma=0.5)
            memory.add_episode([(state, "report_stock", 0), ("reported", "finish", 2)],
                               episode=2, gamma=0.5)
            memory = Memory(path)
            scores = {"finish": 1.0, "report_stock": 0.0}

            def decision(s, enabled):
                return choose(s, scores, memory, random.Random(42), threshold=1.0,
                              exploration_rate=0, use_memory=enabled)

            result = decision(state, True)
            self.assertEqual(result.neighbors, 2)
            self.assertEqual(result.value, 0.0)
            self.assertEqual(result.advantages, {"finish": -1, "report_stock": 1})
            self.assertEqual(result.action, "report_stock")
            self.assertEqual(decision(state, False).action, "finish")
            self.assertEqual(decision("unrelated state", True).adjusted_logits, scores)
