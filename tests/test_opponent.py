"""--opponent phillip:<model>: port 2 driven by an opponent object; the CPU path is untouched without it. The sidecar test needs the Phillip venv and models."""
import os
import unittest

import melee

import run_grid
from tests.helpers import GameConfig, scratch_dir
from fakes import FakeConsole, FakeController
from opponent import PHILLIP_MODELS, PHILLIP_PYTHON, PhillipOpponent, parse_opponent, phillip_model_path
from play import GameError, build_parser, check_config, config_from_args, play_game
from policy import NeutralPolicy, RandomPolicy
import spec as spec_module


class ScriptedOpponent:
    """Presses A on every frame it is asked for and records the frames it was pushed."""

    def __init__(self):
        self.pushed, self.applied = [], 0

    def push(self, gamestate):
        self.pushed.append(int(gamestate.frame))

    def apply(self, controller):
        self.applied += 1
        controller.press_button(melee.Button.BUTTON_A)
        controller.tilt_analog(melee.Button.BUTTON_MAIN, 1.0, 0.5)

    def describe(self):
        return {"scripted": True, "steps": self.applied}


class StandingConsole(FakeConsole):
    """FakeConsole whose players report a real action, which Phillip's parser needs."""

    def step(self):
        gamestate = super().step()
        for player in (gamestate.players.values() if gamestate is not None else ()):
            player.action = melee.Action.STANDING
        return gamestate


def phillip_cfg(**kwargs):
    return GameConfig(opponent="phillip:bronze", cpu_level=0, **kwargs)


class OpponentLoopTest(unittest.TestCase):
    def test_opponent_drives_port_two_every_frame(self):
        console = FakeConsole(in_game_frames=300, cpu_level=0, stock_events=[(100, 2, 3), (200, 2, 2)])
        bot, cpu = console.add(FakeController(1)), console.add(FakeController(2))
        opponent = ScriptedOpponent()
        result = play_game(console, bot, cpu, NeutralPolicy(), phillip_cfg(), opponent=opponent)
        self.assertEqual(len(opponent.pushed), opponent.applied)
        self.assertEqual(opponent.pushed, sorted(set(opponent.pushed)))
        self.assertEqual(cpu.count("PRESS", melee.Button.BUTTON_A.value), opponent.applied)
        self.assertEqual(cpu.count("RELEASE_ALL"), result["replay_extra_frames"])
        self.assertEqual((result["opponent"], result["cpu_level"], result["opponent_config"]["steps"]), ("phillip:bronze", 0, opponent.applied))
        self.assertEqual(result["winner"], "self")

    def test_cpu_game_has_no_opponent_fields(self):
        console = FakeConsole(in_game_frames=200, cpu_level=1)
        bot, cpu = console.add(FakeController(1)), console.add(FakeController(2))
        result = play_game(console, bot, cpu, NeutralPolicy(), GameConfig())
        self.assertNotIn("opponent", result)
        self.assertEqual(cpu.count("PRESS"), 0)


class OpponentConfigTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_opponent("cpu"), ("cpu", None))
        self.assertEqual(parse_opponent("phillip:gold"), ("phillip", "gold"))
        for bad in ("phillip", "phillip:", "smashbot:x", "cpu:9"):
            with self.assertRaises(ValueError):
                parse_opponent(bad)
        self.assertEqual(phillip_model_path("gold", "/m"), "/m/gold.onnx")

    def test_level_must_be_zero_with_phillip(self):
        spec = spec_module.load()
        check_config(phillip_cfg(), spec)
        with self.assertRaises(GameError):
            check_config(GameConfig(opponent="phillip:bronze", cpu_level=9), spec)
        with self.assertRaises(GameError):
            check_config(GameConfig(opponent="phillip", cpu_level=0), spec)

    def test_play_arguments(self):
        cfg = config_from_args(build_parser().parse_args(["--opponent", "phillip:silver", "--cpu-level", "9"]))
        self.assertEqual((cfg.opponent, cfg.cpu_level), ("phillip:silver", 0))
        cfg = config_from_args(build_parser().parse_args(["--cpu-level", "9"]))
        self.assertEqual((cfg.opponent, cfg.cpu_level), ("cpu", 9))

    def test_grid_command_and_config(self):
        out = scratch_dir("opponent_grid")
        argv = ["--policy", "random", "--games", "2", "--levels", "9", "--out-dir", str(out), "--fake"]
        plain = run_grid.build_parser().parse_args(argv)
        plain.label = "random"
        self.assertNotIn("opponent", run_grid.run_config(plain))
        self.assertNotIn("--opponent", run_grid.game_command(plain, run_grid.plan([9], 1, 0)[0], 0, out))
        phillip = run_grid.build_parser().parse_args(argv + ["--opponent", "phillip:gold"])
        phillip.label, phillip.levels = "random", [0]
        command = run_grid.game_command(phillip, run_grid.plan([0], 1, 0)[0], 0, out)
        self.assertNotIn("--cpu-level", command)
        self.assertEqual(command[command.index("--opponent") + 1], "phillip:gold")
        self.assertEqual(run_grid.run_config(phillip)["opponent"], "phillip:gold")
        self.assertNotEqual(run_grid.config_tag(run_grid.run_config(plain)), run_grid.config_tag(run_grid.run_config(phillip)))
        self.assertEqual(run_grid.expected_fields(phillip, 0, 0)["opponent"], "phillip:gold")


@unittest.skipUnless(os.path.isfile(PHILLIP_PYTHON) and os.path.isfile(phillip_model_path("bronze")), f"needs {PHILLIP_PYTHON} and {PHILLIP_MODELS}/bronze.onnx")
class PhillipSidecarTest(unittest.TestCase):
    def test_bronze_plays_a_scripted_game(self):
        console = StandingConsole(in_game_frames=120, cpu_level=0, stock_events=[(-10, 2, 3), (-5, 2, 2)])
        bot, cpu = console.add(FakeController(1)), console.add(FakeController(2))
        opponent = PhillipOpponent("bronze", character="FOX", seed=3)
        try:
            result = play_game(console, bot, cpu, RandomPolicy(seed=1), phillip_cfg(), opponent=opponent)
        finally:
            opponent.close()
        config = result["opponent_config"]
        self.assertEqual((config["model"], config["delay"], config["character"]), ("bronze.onnx", 21, "FOX"))
        self.assertEqual(config["steps"], result["frames"] - console.spec.first_frame)
        self.assertGreater(cpu.count("SET"), 0)


if __name__ == "__main__":
    unittest.main()
