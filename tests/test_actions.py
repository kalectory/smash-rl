"""Action table: what each name sends, hold versus press, the out-of-shield additions, and the dataset's naming of what was sent."""
import random
import unittest

import melee

from tests.helpers import ActionTable, FakeController, Quantizer, melee_reads
from actions import ControllerApplier, Held, expected_pre, same_inputs
import spec as spec_module

B = melee.enums.Button


def centered(axes):
    return all(abs(value - 0.5) < 0.01 for value in axes)


class ActionTest(unittest.TestCase):
    def setUp(self):
        self.table = ActionTable()
        self.pad = FakeController(1)
        self.applier = ControllerApplier(self.pad, self.table)
        self.spec = spec_module.load()

    def named(self, sequence, air=False):
        """Send a sequence through a fresh pad and return the dataset's name for each frame."""
        pad = FakeController(1)
        applier, quantizer, out = ControllerApplier(pad, self.table), Quantizer(self.spec), []
        for name in sequence:
            applier.apply(name, air)
            pad.flush()
            out.append(self.spec.actions[quantizer.push(**melee_reads(pad.prev), airborne=air, air=air)[0]])
        return out

    def test_twenty_actions_from_the_dataset(self):
        self.assertEqual(len(self.table.names), 20)
        self.assertEqual(self.table.neutral, "neutral")
        self.assertEqual(self.table.inputs("shield").buttons, frozenset({"L"}))
        self.assertEqual(self.table.inputs("light_shield").buttons, frozenset())
        self.assertEqual(self.table.inputs("light_shield").trigger, 1.0)
        self.assertEqual(self.table.shields, {"shield", "shield_left", "shield_right", "shield_down", "light_shield"})
        self.assertEqual(self.table.meaning("grab"), ("Z, main stick carry", "grab, or Z aerial in the air"))

    def test_decode_follows_the_dataset_table(self):
        sends = {"neutral": ((), "neutral", "neutral"), "left": ((), "left", "neutral"), "jump_right": (("X",), "right", "neutral"),
                 "attack_neutral": (("A",), "neutral", "neutral"), "attack_up": ((), "neutral", "up"), "attack_left": ((), "neutral", "left"),
                 "special_up": (("B",), "up", "neutral"), "shield_down": (("L",), "down", "neutral"), "grab": (("Z",), "neutral", "neutral")}
        from actions import STICK_VECTORS, to_unit
        for name, (buttons, main, c) in sends.items():
            got = self.table.inputs(name)
            self.assertEqual((got.buttons, got.main, got.c), (frozenset(buttons), to_unit(STICK_VECTORS[main]), to_unit(STICK_VECTORS[c])), name)

    def test_directional_attack_and_grab_keep_the_carried_main_stick(self):
        self.applier.apply("right")
        self.applier.apply("attack_down")
        now = self.pad.current
        self.assertFalse(now.button[B.BUTTON_A])
        self.assertGreater(now.main_stick[0], 0.8)
        self.assertTrue(centered(now.c_stick[:1]) and now.c_stick[1] < 0.2)
        self.applier.apply("grab")
        self.assertTrue(self.pad.current.button[B.BUTTON_Z])
        self.assertGreater(self.pad.current.main_stick[0], 0.8)
        self.applier.apply("attack_neutral")
        self.assertTrue(self.pad.current.button[B.BUTTON_A] and centered(self.pad.current.main_stick))
        self.applier.apply("attack_left")
        self.assertTrue(centered(self.pad.current.main_stick))

    def test_side_shield_is_a_roll_on_the_ground_and_a_down_diagonal_in_the_air(self):
        self.applier.apply("shield_left", air=False)
        self.assertLess(self.pad.current.main_stick[0], 0.2)
        self.assertTrue(centered(self.pad.current.main_stick[1:]))
        self.applier.apply("shield_left", air=True)
        x, y = self.pad.current.main_stick
        self.assertTrue(0.2 < x < 0.35 and 0.2 < y < 0.35)
        self.assertEqual(self.named(["jump_right", "shield_right"], air=True)[-1], "shield_right")

    def test_holding_holds_and_does_not_press_again(self):
        for _ in range(5):
            self.applier.apply("attack_neutral")
            self.pad.flush()
        self.assertEqual(self.pad.count("PRESS", "A"), 1)
        self.assertEqual(self.pad.count("RELEASE", "A"), 0)
        self.applier.apply("neutral")
        self.assertEqual(self.pad.count("RELEASE", "A"), 1)
        self.applier.apply("attack_neutral")
        self.assertEqual(self.pad.count("PRESS", "A"), 2)

    def test_switching_buttons_releases_the_old_one(self):
        self.applier.apply("jump_left")
        self.applier.apply("grab")
        self.assertFalse(self.pad.current.button[B.BUTTON_X])
        self.assertTrue(self.pad.current.button[B.BUTTON_Z])
        self.assertEqual(self.pad.count("RELEASE", "X"), 1)

    def test_full_state_is_written_every_frame(self):
        self.applier.apply("neutral")
        before = len(self.pad.commands)
        self.applier.apply("neutral")
        kinds = [c[1] for c in self.pad.commands[before:] if c[0] == "SET"]
        self.assertEqual(kinds, ["MAIN", "C", "L", "R"])

    def test_press_after_libmelee_released_everything(self):
        self.applier.apply("attack_neutral")
        self.pad.release_all()
        self.applier.apply("attack_neutral")
        self.assertEqual(self.pad.count("PRESS", "A"), 2)

    def test_jump_out_of_shield_keeps_the_shield_and_the_old_stick_for_one_frame(self):
        for shield in ("shield", "light_shield"):
            self.applier.apply("neutral")
            self.applier.apply(shield)
            self.applier.apply("jump_left")
            now = self.pad.current
            self.assertTrue(now.button[B.BUTTON_X])
            self.assertEqual(now.button[B.BUTTON_L], shield == "shield")
            self.assertEqual(now.l_shoulder, 1.0)
            self.assertTrue(centered(now.main_stick))
            self.applier.apply("jump_left")
            now = self.pad.current
            self.assertTrue(now.button[B.BUTTON_X])
            self.assertFalse(now.button[B.BUTTON_L])
            self.assertEqual(now.l_shoulder, 0.0)
            self.assertLess(now.main_stick[0], 0.2)
        self.assertEqual(self.named(["shield", "shield", "jump_left", "jump_left"]), ["shield", "shield", "jump_neutral", "jump_left"])
        self.assertEqual(self.named(["shield", "jump_neutral", "jump_neutral"], air=True)[1:], ["jump_neutral", "jump_neutral"])
        self.applier.apply("shield")
        self.applier.apply("jump_neutral", air=True)
        self.assertFalse(self.pad.current.button[B.BUTTON_L])

    def test_falcon_dive_out_of_shield_taps_up_in_shield_first(self):
        self.applier.apply("shield")
        self.applier.apply("special_up")
        now = self.pad.current
        self.assertTrue(now.button[B.BUTTON_L] and not now.button[B.BUTTON_B])
        self.assertGreater(now.main_stick[1], 0.8)
        self.applier.apply("special_up")
        now = self.pad.current
        self.assertTrue(now.button[B.BUTTON_B] and not now.button[B.BUTTON_L])
        self.assertEqual(self.named(["shield", "special_up", "special_up"]), ["shield", "shield", "special_up"])

    def test_other_buttons_after_shield_are_sent_as_the_table_says(self):
        self.applier.apply("shield")
        self.applier.apply("attack_neutral")
        self.assertTrue(self.pad.current.button[B.BUTTON_A] and not self.pad.current.button[B.BUTTON_L])
        self.applier.apply("shield")
        self.applier.apply("grab")
        self.assertTrue(self.pad.current.button[B.BUTTON_Z] and not self.pad.current.button[B.BUTTON_L])

    def test_usual_sequences_get_their_own_names_back_from_the_dataset_labeller(self):
        cases = (["left"] * 4 + ["jump_left"] * 3 + ["left"] * 5 + ["attack_down"] * 4 + ["neutral"] * 2,
                 ["shield"] * 5 + ["grab"] * 2 + ["neutral"] * 3 + ["attack_neutral"] * 2 + ["attack_right"] * 3,
                 ["right"] * 3 + ["shield_right"] * 3 + ["shield"] * 4 + ["shield_down"] * 2 + ["light_shield"] * 3 + ["neutral"],
                 ["up"] * 2 + ["special_up"] * 3 + ["up"] * 4 + ["down"] * 3 + ["grab"] * 2 + ["jump_neutral"] * 2 + ["jump_right"] * 2)
        for air in (False, True):
            for sequence in cases:
                self.assertEqual(self.named(sequence, air), sequence, f"air {air}")

    def test_falcon_dive_held_longer_than_the_dataset_counts_it_is_named_up(self):
        self.assertEqual(self.named(["special_up"] * 6), ["special_up"] * (self.spec.special_hold + 1) + ["up"] * (5 - self.spec.special_hold))

    def test_expected_pre_matches_the_fake_game_for_any_sequence(self):
        rng = random.Random(4)
        for _ in range(4000):
            air = rng.random() < 0.4
            sent = self.applier.apply(rng.choice(self.table.names), air)
            self.pad.flush()
            got, want = melee_reads(self.pad.prev), expected_pre(sent)
            self.assertTrue(same_inputs(want, got), f"{want} {got}")
            self.assertEqual(int(got["buttons_physical"]), want["buttons_physical"])
            for key in ("joy_x", "joy_y", "c_x", "c_y", "trigger_l", "trigger_r"):
                self.assertAlmostEqual(float(got[key]), want[key], places=5, msg=key)

    def test_same_inputs_rejects_a_wrong_button_or_stick(self):
        want = expected_pre(self.table.inputs("jump_left"))
        self.assertTrue(same_inputs(want, dict(want)))
        self.assertFalse(same_inputs(want, {**want, "buttons_physical": 0x100}))
        self.assertFalse(same_inputs(want, {**want, "joy_x": 0.0}))
        self.assertFalse(same_inputs(want, {**want, "trigger_l": 1.0}))

    def test_held_state_starts_at_rest(self):
        self.assertEqual(Held(), Held(None, 0, (0.5, 0.5)))


if __name__ == "__main__":
    unittest.main()
