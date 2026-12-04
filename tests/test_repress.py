"""The opt-in fixes for held presses: --repress in the harness, the held-press fact, the play metrics; off leaves everything as it was."""
import copy
import json
import random
import unittest

import melee

import facts
import run_grid
from actions import ControllerApplier, Inputs, cstick_press, repress
from metrics import GameMetrics
from play import GameError, build_parser, config_from_args
from policy import PromptSpec, ReplayPolicy
from tests.helpers import ActionTable, FakeController, GameConfig, ROOT, consumed_reads, melee_reads, run_fake
from tests.test_facts import state, write_prompt
from tests.test_grid import args_for

B = melee.enums.Button
HOLDS = ("neutral", "left", "right", "up", "down", "shield", "shield_left", "shield_right", "shield_down", "light_shield")
KNEE_BEND, STANDING = 24, 14


def sent(mode, sequence, observed=None, air=False):
    """Inputs an applier in `mode` sends for a sequence of choices; observed[i] is self's action on the frame that consumed input i-1."""
    pad = FakeController(1)
    applier, out = ControllerApplier(pad, ActionTable(), mode), []
    for i, name in enumerate(sequence):
        if mode != "off":
            applier.observe((observed or {}).get(i, "STANDING"))
        out.append(applier.apply(name, air))
        pad.flush()
    return out, pad, applier


class RepressTest(unittest.TestCase):
    def test_off_is_the_default_and_sends_what_it_always_sent(self):
        rng = random.Random(3)
        sequence = [rng.choice(ActionTable().names) for _ in range(3000)]
        default_pad, off_pad = FakeController(1), FakeController(1)
        default, off = ControllerApplier(default_pad, ActionTable()), ControllerApplier(off_pad, ActionTable(), "off")
        for name in sequence:
            air = rng.random() < 0.3
            self.assertEqual(default.apply(name, air), off.apply(name, air))
        self.assertEqual(default_pad.commands, off_pad.commands)
        self.assertEqual(default.represses, 0)
        with self.assertRaises(ValueError):
            ControllerApplier(FakeController(1), ActionTable(), "sometimes")

    def test_a_repeated_c_stick_attack_is_let_go_and_flicked_again(self):
        for mode in ("pulse", "hands"):
            out, _, applier = sent(mode, ["right"] + ["attack_down"] * 5 + ["neutral"])
            self.assertEqual([cstick_press(i.c) for i in out], [0, 3, 0, 3, 0, 3, 0])
            self.assertTrue(all(i.main == out[0].main for i in out[:6]))
            self.assertEqual(applier.represses, 2)

    def test_left_and_right_are_one_press_but_up_and_down_and_a_quarter_turn_are_fresh(self):
        out, _, _ = sent("pulse", ["attack_left", "attack_right", "attack_right", "attack_up", "attack_down", "attack_left"])
        self.assertEqual([cstick_press(i.c) for i in out], [1, 0, 1, 2, 3, 1])
        self.assertLess(out[0].c[0], 0.5)
        self.assertGreater(out[2].c[0], 0.5)

    def test_buttons_pulse_and_the_stick_of_the_up_special_stays_up(self):
        for name, button in (("attack_neutral", "A"), ("grab", "Z"), ("special_up", "B"), ("jump_left", "X")):
            out, pad, _ = sent("pulse", [name] * 6)
            self.assertEqual([button in i.buttons for i in out], [True, False, True, False, True, False], name)
            self.assertEqual(pad.count("PRESS", button), 3, name)
            self.assertTrue(all(i.main == out[0].main for i in out), name)
        self.assertGreater(sent("pulse", ["special_up"] * 4)[0][1].main[1], 0.9)

    def test_the_same_button_under_another_name_is_still_held(self):
        out, _, _ = sent("pulse", ["jump_left", "jump_right", "jump_neutral"])
        self.assertEqual(["X" in i.buttons for i in out], [True, False, True])
        self.assertGreater(out[1].main[0], 0.9)
        out, _, _ = sent("pulse", ["grab", "attack_neutral", "grab"])
        self.assertEqual([sorted(i.buttons) for i in out], [["Z"], ["A"], ["Z"]])

    def test_sticks_and_shields_hold_exactly_as_before(self):
        rng = random.Random(8)
        sequence = [name for name in (rng.choice(HOLDS) for _ in range(400)) for _ in range(rng.randint(1, 6))]
        for mode in ("pulse", "hands"):
            self.assertEqual(sent(mode, sequence)[0], sent("off", sequence)[0])
            self.assertEqual(sent(mode, sequence)[2].represses, 0)

    def test_hands_leaves_a_jump_held_once_it_came_out_and_tries_again_while_it_did_not(self):
        out, _, _ = sent("hands", ["jump_right"] * 8, observed={5: "KNEE_BEND", 6: "KNEE_BEND", 7: "JUMPING_FORWARD"})
        self.assertEqual(["X" in i.buttons for i in out], [True, False, True, False, True, True, True, True])
        out, _, _ = sent("hands", ["jump_right"] * 3 + ["neutral"] + ["jump_right"] * 3, observed={1: "JUMPING_ARIAL_FORWARD", 2: "JUMPING_ARIAL_FORWARD", 5: "FALLING", 6: "FALLING"})
        self.assertEqual(["X" in i.buttons for i in out], [True, True, True, False, True, False, True])
        out, _, _ = sent("pulse", ["jump_right"] * 4, observed={1: "KNEE_BEND", 2: "KNEE_BEND", 3: "KNEE_BEND"})
        self.assertEqual(["X" in i.buttons for i in out], [True, False, True, False])

    def test_out_of_shield_jump_and_dive_keep_their_first_frame(self):
        out, _, _ = sent("pulse", ["shield", "jump_left", "jump_left", "jump_left"])
        self.assertEqual([sorted(i.buttons) for i in out], [["L"], ["L", "X"], [], ["X"]])
        out, _, _ = sent("pulse", ["shield", "special_up", "special_up", "special_up", "special_up"])
        self.assertEqual([sorted(i.buttons) for i in out], [["L"], ["L"], ["B"], [], ["B"]])

    def test_repress_only_drops_what_was_held(self):
        rest = Inputs(frozenset(), (0.5, 0.5), (0.5, 0.5), 0.0)
        press = Inputs(frozenset({"A"}), (1.0, 0.5), (0.5, 0.5), 0.0)
        self.assertIs(repress(press, rest), press)
        self.assertEqual(repress(press, press), Inputs(frozenset(), (1.0, 0.5), (0.5, 0.5), 0.0))
        jump = Inputs(frozenset({"X"}), (0.5, 0.5), (0.5, 0.5), 0.0)
        self.assertIs(repress(jump, jump, keep=("X",)), jump)


class RepressGameTest(unittest.TestCase):
    SEQUENCE = (["left"] * 3 + ["attack_right"] * 7 + ["neutral"] * 2 + ["special_up"] * 9 + ["shield"] * 4 + ["grab"] * 5 + ["jump_left"] * 6 + ["attack_left"] * 2
                + ["attack_right"] * 3 + ["attack_neutral"] * 4 + ["right"] * 5) * 8

    def play(self, mode, **console):
        cfg = GameConfig(repress=mode) if mode else GameConfig()
        return run_fake(ReplayPolicy(list(self.SEQUENCE)), cfg, in_game_frames=400, **console)

    def test_off_changes_nothing_in_a_game(self):
        default, console_a, _, decisions_a = self.play(None)
        off, console_b, _, decisions_b = self.play("off")
        timing = lambda row: {k: v for k, v in row.items() if "latency" not in k and "wall" not in k and k != "frames_per_second"}
        self.assertEqual(timing(default), timing(off))
        self.assertNotIn("repress", default)
        self.assertEqual([d.state for d in decisions_a], [d.state for d in decisions_b])
        self.assertEqual({f: {k: float(v) for k, v in r.items()} for f, r in consumed_reads(console_a).items()},
                         {f: {k: float(v) for k, v in r.items()} for f, r in consumed_reads(console_b).items()})

    def test_the_game_consumes_the_pulsed_inputs_and_the_model_sees_the_same_names_as_without_the_fix(self):
        default, console_a, _, decisions_a = self.play(None)
        for mode in ("pulse", "hands"):
            fixed, console_b, _, decisions_b = self.play(mode)
            self.assertEqual(fixed["input_check"]["mismatched"], 0)
            self.assertEqual((fixed["repress"], fixed["inputs_named_differently"]), (mode, default["inputs_named_differently"]))
            self.assertGreater(fixed["represses"], 60)
            self.assertEqual([d.state["history"] for d in decisions_a], [d.state["history"] for d in decisions_b])
            a_presses = lambda console: sum(1 for f in sorted(console.consumed)[1:] if int(melee_reads(console.consumed[f][1])["buttons_physical"]) & 0x100
                                            and not int(melee_reads(console.consumed[f - 1][1])["buttons_physical"]) & 0x100)
            self.assertGreater(a_presses(console_b), 1.8 * a_presses(console_a))

    def test_hands_reads_the_jump_from_the_game(self):
        frames = {f: KNEE_BEND for f in range(-123, 400)}
        held, console, _, _ = self.play("hands", self_states=frames)
        pulsed, other, _, _ = self.play("pulse", self_states=frames)
        x_frames = lambda c: sum(bool(int(melee_reads(c.consumed[f][1])["buttons_physical"]) & 0x400) for f in c.consumed)
        self.assertGreater(x_frames(console), 1.5 * x_frames(other))
        self.assertLess(held["represses"], pulsed["represses"])

    def test_an_unknown_mode_is_a_configuration_error(self):
        with self.assertRaises(GameError) as caught:
            run_fake(ReplayPolicy(["neutral"]), GameConfig(repress="twice"), in_game_frames=20)
        self.assertEqual(caught.exception.code, 5)


class OptionPlumbingTest(unittest.TestCase):
    def test_play_arguments(self):
        self.assertEqual(config_from_args(build_parser().parse_args([])).repress, "off")
        self.assertEqual(config_from_args(build_parser().parse_args(["--repress", "hands"])).repress, "hands")

    def test_grid_settings_and_commands_are_unchanged_unless_asked(self):
        args = args_for("/x")
        job = {"level": 5, "n": 0, "id": "L5_g000", "seed": 5000}
        config, command = run_grid.run_config(args), run_grid.game_command(args, job, 0, "/x/random", "tag")
        self.assertFalse({"repress", "metrics"} & set(config))
        self.assertFalse({"--repress", "--metrics"} & set(command))
        on = args_for("/x", repress="hands", metrics=True)
        self.assertEqual((run_grid.run_config(on)["repress"], run_grid.run_config(on)["metrics"]), ("hands", True))
        command = run_grid.game_command(on, job, 0, "/x/random", "tag")
        self.assertEqual(command[command.index("--repress") + 1], "hands")
        self.assertIn("--metrics", command)
        self.assertNotEqual(run_grid.config_tag(config), run_grid.config_tag(run_grid.run_config(on)))


class HeldFactTest(unittest.TestCase):
    def with_inputs(self, logged, pending):
        sample = state()
        sample["history"]["self_inputs"], sample["history"]["self_inputs_pending"] = logged, pending
        return sample

    def test_off_by_default_and_the_facts_line_is_unchanged(self):
        sample = self.with_inputs([["neutral", 22]], [["neutral", 3], ["attack_right", 5]])
        prompt = PromptSpec.load(write_prompt(facts=True))
        self.assertFalse(prompt.held_fact)
        self.assertEqual(prompt.input_text(sample), prompt.rules + "\nGame state: " + json.dumps(sample, separators=(",", ":")) + facts.facts_block(sample))
        self.assertEqual(facts.facts_block(sample), facts.MARK + " ".join(facts.facts(sample)))
        self.assertNotIn("prompt_held_fact", prompt.describe())
        self.assertNotIn("queued", prompt.input_text(sample))

    def test_names_the_held_press_and_what_does_not_work(self):
        cases = {"attack_right": ("attack_right again, or attack_left straight after it,", "will not attack again"), "attack_up": ("attack_up again only", "will not attack again"),
                 "grab": ("grab again only", "will not grab again"), "jump_left": ("jump_left again, or jump_neutral or jump_right straight after it,", "will not jump again"),
                 "special_up": ("special_up again only", "will not start Falcon Dive again"), "attack_neutral": ("attack_neutral again only", "will not attack again")}
        for name, parts in cases.items():
            line = facts.facts_text(self.with_inputs([["neutral", 22]], [["left", 6], [name, 2]]), held=True)
            self.assertIn(f"The last input you queued is {name}.", line)
            for part in parts:
                self.assertIn(part, line, name)
            self.assertTrue(line.endswith("choose a different input for one frame first."))

    def test_says_nothing_for_sticks_shields_and_an_empty_queue(self):
        for name in HOLDS:
            sample = self.with_inputs([["attack_right", 22]], [["attack_right", 6], [name, 2]])
            self.assertEqual(facts.held_fact(sample), [], name)
            self.assertEqual(facts.facts_text(sample, held=True), facts.facts_text(sample))
        self.assertEqual(facts.held_fact(self.with_inputs([["grab", 22]], [])), [])

    def test_a_falcon_dive_that_the_log_now_calls_up_is_still_held(self):
        held = self.with_inputs([["neutral", 20], ["special_up", 2]], [["special_up", 1], ["up", 7]])
        self.assertIn("The last input you queued is special_up.", facts.facts_text(held, held=True))
        let_go = self.with_inputs([["neutral", 21], ["special_up", 1]], [["special_up", 1], ["up", 7]])
        self.assertEqual(facts.held_fact(let_go), [])

    def test_turned_on_by_the_prompt_file_or_the_policy_option_and_recorded(self):
        sample = self.with_inputs([["neutral", 22]], [["neutral", 3], ["grab", 5]])
        on = PromptSpec.load(write_prompt(facts=True, held_fact=True))
        self.assertTrue(on.held_fact)
        self.assertTrue(on.input_text(sample).endswith("To grab again, choose a different input for one frame first."))
        self.assertEqual(on.describe()["prompt_held_fact"], facts.HELD_VERSION)
        self.assertTrue(PromptSpec.load(write_prompt(facts=True), held_fact=True).held_fact)
        self.assertFalse(PromptSpec.load(write_prompt(facts=True, held_fact=True), held_fact=False).held_fact)
        alone = PromptSpec.load(write_prompt(), held_fact=True)
        self.assertIn("\nFacts: The last input you queued is grab.", alone.input_text(sample))
        self.assertNotIn("You are on stage", alone.input_text(sample))



class MetricsTest(unittest.TestCase):
    def frame(self, me=None, them=None, pending="neutral"):
        sample = state(me=me, them=them)
        sample["stage"] = {"name": "FINAL_DESTINATION", "main_x": [-85.57, 85.57], "platforms_x1_x2_y": [], "blast": {"left": -246.0, "right": 246.0, "top": 188.0, "bottom": -140.0}}
        return sample

    def test_counts_moves_damage_and_repeats(self):
        metrics = GameMetrics(delay=9)
        script = [("STANDING", 1)] * 3 + [("FSMASH_MID", 1), ("FSMASH_MID", 2), ("STANDING", 1), ("FSMASH_MID", 1), ("GRAB", 1), ("UPSMASH", 1), ("UPSMASH", 2), ("UPSMASH", 1)]
        script += [("STANDING", 1)] * 20
        for frame, (action, age) in enumerate(script):
            name = "attack_right" if frame < 12 else "right" if frame < 20 else "attack_left"
            metrics(frame, self.frame(me={"action": action, "action_frame": age, "percent": 10 + frame // 10}, them={"percent": 2 * frame}), name)
        out = metrics.finish({"self": {"stocks_lost": 0}})
        self.assertEqual((out["smashes"], out["grabs"], out["decisions"]), (4, 1, len(script)))
        self.assertEqual((out["damage_dealt"], out["damage_taken"]), (2.0 * (len(script) - 1), 3.0))
        resolved = len(script) - 8
        self.assertEqual(out["could_matter"], resolved)
        self.assertEqual(out["repeats"], resolved - 3)
        self.assertEqual(out["held_presses"], 11 + (resolved - 21))
        self.assertEqual(out["deaths"], [])

    def test_classifies_a_fall_with_the_up_special_held_and_a_knock_out(self):
        metrics = GameMetrics(delay=2)
        frame = 0
        for _ in range(5):
            metrics(frame, self.frame(me={"stocks": 4}), "special_up"); frame += 1
        for k in range(60):
            metrics(frame, self.frame(me={"stocks": 4, "airborne": True, "action": "FALLING", "x": 120.0, "y": 10.0 - 2.5 * k}), "special_up"); frame += 1
        metrics(frame, self.frame(me={"stocks": 3, "action": "ENTRY"}), "neutral"); frame += 1
        for k in range(30):
            metrics(frame, self.frame(me={"stocks": 3, "airborne": True, "action": "DAMAGE_FLY_NEUTRAL", "hitstun_left": 40, "x": 8.0 * k, "y": 30.0}), "neutral"); frame += 1
        out = metrics.finish({"self": {"stocks_lost": 2}})
        first, second = out["deaths"]
        self.assertEqual((first["where"], first["kind"], first["asked_up_special"]), ("bottom", "fell_without_dive", True))
        self.assertGreater(first["held_up_special_frames"], 50)
        self.assertEqual((second["where"], second["kind"]), ("side", "knocked_out"))
        self.assertEqual((out["recovery_deaths"], out["recovery_deaths_without_dive"], out["recovery_deaths_up_special_asked_no_dive"], out["recovery_deaths_up_special_held"]), (1, 1, 1, 1))

    def test_a_fall_after_a_dive_is_told_apart(self):
        metrics = GameMetrics(delay=2)
        for frame in range(40):
            action = "FALLING" if frame < 5 else "FALCON_DIVE_AIR" if frame < 25 else "DEAD_FALL"
            metrics(frame, self.frame(me={"stocks": 4, "airborne": True, "action": action, "x": 130.0, "y": -3.5 * frame}), "special_up")
        out = metrics.finish({"self": {"stocks_lost": 1}})
        self.assertEqual(out["deaths"][0]["kind"], "fell_after_dive")
        self.assertEqual((out["recovery_deaths"], out["recovery_deaths_without_dive"]), (1, 0))

    def test_the_metrics_flag_adds_one_key_to_a_scripted_game(self):
        import subprocess
        from tests.helpers import PYTHON, scratch_dir
        out = scratch_dir("metrics")
        for name, extra in (("plain", []), ("measured", ["--metrics", "--repress", "hands"])):
            done = subprocess.run([PYTHON, str(ROOT / "play.py"), "--fake", "--policy", "random", "--seed", "3", "--out-dir", str(out), "--game-id", name, *extra],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
        plain, measured = (json.loads((out / "results" / f"{name}.json").read_text()) for name in ("plain", "measured"))
        self.assertEqual(set(measured) - set(plain), {"metrics", "repress", "represses"})
        self.assertEqual(measured["metrics"]["decisions"], measured["decisions"])
        self.assertEqual(plain["winner"], measured["winner"])


if __name__ == "__main__":
    unittest.main()
