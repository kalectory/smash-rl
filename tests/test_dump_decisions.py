"""--dump-decisions: one JSON line per decision with the chosen action and all probabilities, and nothing else changes."""
import json
import tempfile
import unittest
from pathlib import Path

import tests.helpers  # noqa: F401
from actions import ActionTable
from fakes import FakeConsole, FakeController
from play import GameConfig, main, play_game
from policy import NeutralPolicy, RandomPolicy

TIMING = {"wall_time_s", "game_wall_time_s", "policy_wall_time_s", "frames_per_second", "mean_decision_latency_ms", "p50_decision_latency_ms",
          "p95_decision_latency_ms", "started_at"}


def fake_game(out, name, extra=()):
    code = main(["--fake", "--policy", "random", "--seed", "3", "--out-dir", str(out), "--game-id", name, *extra])
    return code, json.loads((Path(out) / "results" / f"{name}.json").read_text())


class DumpDecisionsTest(unittest.TestCase):
    def test_each_decision_is_written_with_its_probabilities(self):
        names = ActionTable().names
        with tempfile.TemporaryDirectory() as tmp:
            dump, states = Path(tmp) / "decisions.jsonl", Path(tmp) / "states.jsonl"
            code, result = fake_game(tmp, "dumped", ["--dump-decisions", str(dump), "--dump-states", str(states)])
            self.assertEqual(code, 0)
            rows = [json.loads(line) for line in dump.read_text().splitlines()]
            shown = [json.loads(line) for line in states.read_text().splitlines()]
        self.assertEqual(len(rows), result["decisions"])
        self.assertEqual([r["frame"] for r in rows], [s["frame"] for s in shown])
        self.assertEqual([r["action"] for r in rows], [s["action"] for s in shown])
        for row in rows:
            self.assertEqual(list(row), ["frame", "action", "probabilities"])
            self.assertEqual(list(row["probabilities"]), names)
            self.assertAlmostEqual(sum(row["probabilities"].values()), 1.0, places=6)

    def test_the_result_is_the_same_without_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, plain = fake_game(tmp, "plain")
            _, dumped = fake_game(tmp, "dumped", ["--dump-decisions", str(Path(tmp) / "d.jsonl")])
        strip = lambda r: {k: v for k, v in r.items() if k not in TIMING and k != "game_id"}
        self.assertEqual(strip(plain), strip(dumped))

    def test_a_policy_without_probabilities_writes_null(self):
        console = FakeConsole(input_offset=1, cpu_level=GameConfig().cpu_level)
        bot, cpu = console.add(FakeController(1)), console.add(FakeController(2))
        seen = []
        result = play_game(console, bot, cpu, NeutralPolicy(), GameConfig(), on_probabilities=lambda frame, name, p: seen.append((frame, name, p)))
        self.assertEqual(len(seen), result["decisions"])
        self.assertTrue(all(name == "neutral" and p is None for _, name, p in seen))

    def test_the_hook_sees_the_sampled_action(self):
        console = FakeConsole(input_offset=1, cpu_level=GameConfig().cpu_level)
        bot, cpu = console.add(FakeController(1)), console.add(FakeController(2))
        seen, chosen = [], []
        play_game(console, bot, cpu, RandomPolicy(seed=5), GameConfig(), on_decision=lambda frame, state, name: chosen.append(name),
                  on_probabilities=lambda frame, name, p: seen.append(name))
        self.assertEqual(seen, chosen)


if __name__ == "__main__":
    unittest.main()
