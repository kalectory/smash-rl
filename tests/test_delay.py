"""The delay queue: each action is the controller input exactly `delay` frames after the state it was chosen from."""
import unittest

from tests.helpers import ActionTable, GameConfig, consumed_names, consumed_reads, cycle, expected_reads, run_fake
from policy import ReplayPolicy
from play import GameError
from state import run_lengths


class DelayTest(unittest.TestCase):
    def setUp(self):
        self.names = ActionTable().names

    def check(self, cfg, frames=400, sequence=None):
        policy = ReplayPolicy(sequence or cycle(self.names, 2000))
        result, console, _, decisions = run_fake(policy, cfg, in_game_frames=frames)
        got, last = consumed_reads(console), max(console.consumed)
        want = expected_reads(decisions, cfg, min(console.consumed), last)
        self.assertGreater(len([d for d in decisions if d.frame + cfg.delay <= last]), 100 // cfg.decide_every)
        for frame, reads in want.items():
            self.assertEqual({k: float(v) for k, v in got[frame].items()}, {k: float(v) for k, v in reads.items()}, f"frame {frame}")
        return result, console, decisions, consumed_names(console)

    def test_action_applied_exactly_nine_frames_after_its_state(self):
        result, console, decisions, names = self.check(GameConfig())
        self.assertEqual(result["delay"], 9)
        self.assertEqual(result["input_check"]["mismatched"], 0)
        self.assertGreater(result["input_check"]["checked"], 300)
        changed = sum(1 for a, b in zip(decisions, decisions[1:]) if a.name != b.name)
        self.assertGreater(changed, 250)
        same = sum(names[d.frame + 9] == d.name for d in decisions if d.frame + 9 in names)
        self.assertGreater(same, 0.9 * (len(decisions) - 9))

    def test_a_shifted_sequence_would_not_pass(self):
        cfg = GameConfig()
        result, console, _, decisions = run_fake(ReplayPolicy(cycle(self.names, 2000)), cfg, in_game_frames=300)
        got, last = consumed_reads(console), max(console.consumed)
        for wrong in (8, 10):
            want = expected_reads(decisions, GameConfig(delay=wrong, allow_delay_mismatch=True), min(console.consumed), last)
            differ = sum({k: float(v) for k, v in got[f].items()} != {k: float(v) for k, v in want[f].items()} for f in want)
            self.assertGreater(differ, 150)

    def test_neutral_until_the_first_decision_lands(self):
        _, console, decisions, names = self.check(GameConfig())
        first = decisions[0].frame
        self.assertEqual(first, 0)
        self.assertTrue(all(names[f] == "neutral" for f in range(-123, first + 9)))
        self.assertNotEqual(names[first + 9], "neutral")

    def test_pending_inputs_are_the_dataset_names_of_the_eight_queued_inputs(self):
        sequence = (["left"] * 3 + ["shield"] * 6 + ["jump_left"] * 4 + ["neutral"] * 5 + ["shield_right"] * 6 + ["attack_down"] * 3 + ["light_shield"] * 4
                    + ["grab"] * 2 + ["up"] * 2 + ["special_up"] * 7 + ["shield"] * 3 + ["special_up"] * 2 + ["right"] * 4) * 10
        for chosen in (None, sequence):
            result, console, decisions, names = self.check(GameConfig(), sequence=chosen)
            last = max(names)
            for frame, state, _ in decisions:
                pending = state["history"]["self_inputs_pending"]
                self.assertEqual(sum(n for _, n in pending), 8)
                if frame + 8 <= last:
                    self.assertEqual(pending, run_lengths([names[frame + k] for k in range(1, 9)]), f"frame {frame}")
        self.assertGreater(result["out_of_shield_frames"], 8)
        self.assertGreater(result["inputs_named_differently"], 30)
        self.assertEqual(result["input_check"]["mismatched"], 0)

    def test_input_log_of_own_choices_shows_the_chosen_names(self):
        sequence = (["shield"] * 4 + ["jump_left"] * 3 + ["special_up"] * 6 + ["neutral"] * 2) * 30
        cfg = GameConfig(input_log="choices")
        result, console, decisions, names = self.check(cfg, sequence=sequence)
        by_frame = {d.frame: d.name for d in decisions}
        for frame, state, _ in decisions[40:]:
            history = state["history"]
            self.assertEqual(history["self_inputs_pending"], run_lengths([by_frame[frame - 9 + k] for k in range(1, 9)]))
            self.assertEqual(history["self_inputs"], run_lengths([by_frame[frame - 9 + k] for k in range(-21, 1)]))
        self.assertEqual((result["input_log"], result["input_check"]["mismatched"]), ("choices", 0))

    def test_consumed_input_log_is_22_frames_ending_at_the_state(self):
        _, console, decisions, names = self.check(GameConfig())
        for frame, state, _ in decisions[30:]:
            log = state["history"]["self_inputs"]
            self.assertEqual(sum(n for _, n in log), 22)
            self.assertEqual(log, run_lengths([names[frame - 21 + k] for k in range(22)]))

    def test_decide_every_k_repeats_the_action_in_between(self):
        for k in (2, 3, 5):
            cfg = GameConfig(decide_every=k)
            result, console, decisions, _ = self.check(cfg)
            frames = [d.frame for d in decisions]
            self.assertTrue(all(b - a == k for a, b in zip(frames, frames[1:])))
            self.assertEqual(result["decisions"], len(decisions))

    def test_other_delays_and_input_offsets_keep_the_same_contract(self):
        for delay, offset in ((1, 1), (4, 1), (9, 2), (12, 3)):
            cfg = GameConfig(delay=delay, input_offset=offset, allow_delay_mismatch=True)
            result, _, decisions, _ = self.check(cfg)
            self.assertEqual(result["input_check"]["mismatched"], 0)
            self.assertTrue(all(sum(n for _, n in d.state["history"]["self_inputs_pending"]) == delay - 1 for d in decisions))

    def test_wrong_input_offset_is_detected(self):
        policy = ReplayPolicy(cycle(self.names, 2000))
        result, console, _, _ = run_fake(policy, GameConfig(), console=None, in_game_frames=300)
        self.assertEqual(result["input_check"]["mismatched"], 0)
        from fakes import FakeConsole
        late = FakeConsole(in_game_frames=300, input_offset=2, cpu_level=1)
        result, _, _, _ = run_fake(ReplayPolicy(cycle(self.names, 2000)), GameConfig(strict_inputs=False), console=late)
        self.assertGreater(result["input_check"]["mismatched"], 100)
        self.assertTrue(GameConfig().strict_inputs)
        with self.assertRaises(GameError):
            run_fake(ReplayPolicy(cycle(self.names, 2000)), GameConfig(), console=FakeConsole(in_game_frames=300, input_offset=2, cpu_level=1))

    def test_delay_must_equal_the_training_delay(self):
        with self.assertRaises(GameError):
            run_fake(ReplayPolicy([]), GameConfig(delay=8))


if __name__ == "__main__":
    unittest.main()
