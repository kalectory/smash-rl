"""Game end detection, winner rule, setup checks and the self-destruct count."""
import unittest

import melee

from tests.helpers import GameConfig, run_fake
from fakes import FakeConsole, FakeController
from play import GameError, decide_winner, play_game
from policy import NeutralPolicy


class WinnerRuleTest(unittest.TestCase):
    def test_stocks_then_percent_then_draw(self):
        self.assertEqual(decide_winner(2, 150.0, 1, 0.0), "self")
        self.assertEqual(decide_winner(0, 0.0, 1, 200.0), "cpu")
        self.assertEqual(decide_winner(1, 40.0, 1, 90.0), "self")
        self.assertEqual(decide_winner(1, 90.0, 1, 40.0), "cpu")
        self.assertEqual(decide_winner(1, 50.4, 1, 50.9), "draw")


class GameEndTest(unittest.TestCase):
    def test_ends_when_the_cpu_has_lost_the_stock_count(self):
        result, console, _, _ = run_fake(NeutralPolicy(), stock_events=[(100, 2, 3), (200, 1, 3), (300, 2, 2)], percent_events=[(150, 1, 30.0)])
        self.assertEqual((result["winner"], result["end_reason"], result["frames"]), ("self", "stocks", 300))
        self.assertEqual((result["self"]["stocks"], result["cpu"]["stocks"], result["stock_difference"]), (1, 0, 1))
        self.assertTrue(result["win"])

    def test_ends_when_self_has_lost_the_stock_count(self):
        result, _, _, _ = run_fake(NeutralPolicy(), stock_events=[(100, 1, 3), (250, 1, 2)], percent_events=[(90, 1, 80.0), (100, 1, 0.0), (240, 1, 60.0)])
        self.assertEqual((result["winner"], result["end_reason"], result["frames"]), ("cpu", "stocks", 250))
        self.assertEqual(result["stock_difference"], -2)
        self.assertEqual(result["self_destructs"], 0)

    def test_full_stock_count_uses_the_games_own_end(self):
        events = [(50 * k, 2, 4 - k) for k in range(1, 5)]
        result, _, _, _ = run_fake(NeutralPolicy(), GameConfig(stocks=4), stock_events=events)
        self.assertEqual((result["winner"], result["frames"], result["stock_mode"]), ("self", 200, "game"))

    def test_time_limit_goes_to_stocks_then_percent(self):
        cfg = GameConfig(timer_minutes=0.05)
        result, _, _, _ = run_fake(NeutralPolicy(), cfg, stock_events=[(100, 1, 3)], percent_events=[(90, 1, 50.0)])
        self.assertEqual((result["winner"], result["end_reason"], result["frames"]), ("cpu", "time", 180))
        result, _, _, _ = run_fake(NeutralPolicy(), cfg, percent_events=[(90, 1, 50.0), (95, 2, 70.0)])
        self.assertEqual((result["winner"], result["end_reason"]), ("self", "time"))
        result, _, _, _ = run_fake(NeutralPolicy(), cfg)
        self.assertEqual(result["winner"], "draw")
        self.assertFalse(result["win"])

    def test_sudden_death_and_postgame_end_the_game(self):
        result, _, _, _ = run_fake(NeutralPolicy(), sudden_death_at=120, percent_events=[(50, 2, 10.0)])
        self.assertEqual((result["end_reason"], result["frames"], result["winner"]), ("time", 119, "self"))
        result, _, _, _ = run_fake(NeutralPolicy(), in_game_frames=200, percent_events=[(50, 1, 10.0)])
        self.assertEqual((result["end_reason"], result["winner"]), ("time", "cpu"))

    def test_a_stream_that_ends_mid_game_is_an_error_not_a_result(self):
        with self.assertRaises(GameError) as caught:
            run_fake(NeutralPolicy(), in_game_frames=200, postgame_frames=0, percent_events=[(50, 2, 10.0)])
        self.assertIn("stream ended", str(caught.exception))

    def test_both_players_losing_the_last_stock_on_one_frame_is_a_draw(self):
        result, _, _, _ = run_fake(NeutralPolicy(), stock_events=[(100, 1, 3), (150, 2, 3), (300, 1, 2), (300, 2, 2)], percent_events=[(290, 1, 30.0), (291, 2, 140.0)])
        self.assertEqual((result["winner"], result["end_reason"], result["stock_difference"], result["win"]), ("draw", "stocks", 0, False))

    def test_self_destruct_is_a_stock_lost_without_recent_damage(self):
        result, _, _, _ = run_fake(NeutralPolicy(), in_game_frames=1200, stock_events=[(100, 1, 3), (900, 1, 2)], percent_events=[(880, 1, 40.0)])
        self.assertEqual(result["self_destructs"], 1)
        result, _, _, _ = run_fake(NeutralPolicy(), in_game_frames=1200, stock_events=[(500, 1, 3), (900, 1, 2)], percent_events=[(100, 1, 40.0)])
        self.assertEqual((result["self_destructs"], result["cpu_self_destructs"]), (2, 0))
        result, _, _, _ = run_fake(NeutralPolicy(), in_game_frames=1200, stock_events=[(500, 2, 3), (900, 2, 2)], percent_events=[(890, 2, 40.0)])
        self.assertEqual((result["self_destructs"], result["cpu_self_destructs"]), (0, 1))

    def test_wrong_cpu_level_character_or_stage_aborts(self):
        for kwargs, cfg in (({"cpu_level": 1}, GameConfig(cpu_level=9)), ({"cpu_character": melee.Character.MARTH}, GameConfig(cpu_character="FOX")),
                            ({"stage": melee.Stage.DREAMLAND}, GameConfig(stage="BATTLEFIELD"))):
            with self.assertRaises(GameError) as caught:
                run_fake(NeutralPolicy(), cfg, **{"cpu_level": cfg.cpu_level, **kwargs})
            self.assertIn("wrong setup", str(caught.exception))

    def test_never_leaving_the_menus_aborts(self):
        with self.assertRaises(GameError):
            run_fake(NeutralPolicy(), GameConfig(max_menu_frames=50), menu_frames=100)
        console = FakeConsole(menu_frames=3, in_game_frames=0, postgame_frames=0)
        with self.assertRaises(GameError):
            play_game(console, console.add(FakeController(1)), console.add(FakeController(2)), NeutralPolicy(), GameConfig())

    def test_cpu_port_is_kept_neutral_and_result_counts_policy_use(self):
        result, console, _, decisions = run_fake(NeutralPolicy(), in_game_frames=300)
        cpu = console.controllers[1]
        self.assertTrue(all(not any(state.button.values()) for state in cpu.flushed))
        self.assertEqual(result["decisions"], len(decisions))
        self.assertEqual(result["policy_failures"], 0)
        self.assertIsNotNone(result["mean_decision_latency_ms"])

    def test_drain_frames_step_the_emulator_with_neutral_input(self):
        result, console, bot, _ = run_fake(NeutralPolicy(), GameConfig(drain_frames=20), in_game_frames=600, stock_events=[(100, 2, 3), (300, 2, 2)])
        self.assertEqual((result["frames"], result["replay_extra_frames"]), (300, 20))


if __name__ == "__main__":
    unittest.main()
