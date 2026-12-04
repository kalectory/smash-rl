"""run_grid: planning, resume, timeouts, summary; plus a real subprocess run with scripted games."""
import csv
import json
import subprocess
import unittest
from pathlib import Path

import run_grid
from tests.helpers import PYTHON, ROOT, scratch_dir


def args_for(out_dir, **overrides):
    argv = ["--policy", "random", "--games", "3", "--levels", "1,5,9", "--workers", "4", "--out-dir", str(out_dir), "--game-timeout", "60", "--fake"]
    args = run_grid.build_parser().parse_args(argv)
    args.label = "random"
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def fake_result(job_id, level, winner="self", diff=1):
    return {"game_id": job_id, "cpu_level": level, "winner": winner, "stock_difference": diff, "frames": 1000, "end_reason": "stocks", "self_destructs": 0,
            "policy_failures": 0, "decisions": 900, "mean_decision_latency_ms": 1.5, "input_check": {"checked": 900, "mismatched": 0}, "policy": "random"}


def option(command, name):
    return command[command.index(name) + 1]


class Recorder:
    """Stands in for the subprocess runner: writes a result for each game unless told to fail."""

    def __init__(self, fail=(), code=4, fail_times=None, extra=None):
        self.ran, self.fail, self.instances, self.commands = [], set(fail), [], []
        self.code, self.fail_times, self.extra = code, fail_times, extra or {}

    def __call__(self, command, log_path, timeout, env=None):
        job_id = option(command, "--game-id")
        level = int(option(command, "--cpu-level"))
        self.ran.append(job_id)
        self.commands.append(command)
        self.instances.append(option(command, "--instance"))
        if job_id in self.fail and (self.fail_times is None or self.ran.count(job_id) <= self.fail_times):
            Path(option(command, "--result")).with_name(f"{job_id}.error.json").write_text(json.dumps({"game_id": job_id, "error": "GameError: boom"}))
            return self.code, 0.1
        row = fake_result(job_id, level, "self" if level < 9 else "cpu", 1 if level < 9 else -2)
        row.update(seed=int(option(command, "--seed")), run_tag=option(command, "--run-tag"), cpu_character=option(command, "--cpu-character"),
                   stage=option(command, "--stage"), stocks=int(option(command, "--stocks")), delay=int(option(command, "--delay")),
                   decide_every=int(option(command, "--decide-every")), **self.extra)
        Path(option(command, "--result")).write_text(json.dumps(row))
        return 0, 0.1


class GridTest(unittest.TestCase):
    def test_plan_and_levels(self):
        jobs = run_grid.plan([1, 9], 2, base_seed=3)
        self.assertEqual([j["id"] for j in jobs], ["L1_g000", "L1_g001", "L9_g000", "L9_g001"])
        self.assertEqual(len({j["seed"] for j in jobs}), 4)
        self.assertEqual(run_grid.parse_levels("1-3,9"), [1, 2, 3, 9])

    def test_wilson_interval(self):
        low, high = run_grid.wilson(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=3)
        self.assertAlmostEqual(high, 0.7634, places=3)
        self.assertEqual(run_grid.wilson(0, 20)[0], 0.0)
        self.assertAlmostEqual(run_grid.wilson(20, 20)[1], 1.0)

    def test_resume_skips_games_that_have_a_result(self):
        out = scratch_dir("grid")
        first = Recorder(fail={"L5_g001"})
        summary = run_grid.run_grid(args_for(out), runner=first, out=lambda line: None)
        self.assertEqual((summary["planned"], summary["skipped"], summary["ran"], summary["failed"]), (9, 0, 9, 1))
        self.assertTrue((out / "random" / "results" / "L5_g001.error.json").is_file())
        second = Recorder()
        summary = run_grid.run_grid(args_for(out), runner=second, out=lambda line: None)
        self.assertEqual(second.ran, ["L5_g001"])
        self.assertEqual((summary["skipped"], summary["ran"], summary["failed"]), (8, 1, 0))
        third = Recorder()
        summary = run_grid.run_grid(args_for(out), runner=third, out=lambda line: None)
        self.assertEqual((third.ran, summary["skipped"]), ([], 9))

    def test_half_written_or_error_files_do_not_count_as_results(self):
        out = scratch_dir("grid")
        results = out / "random" / "results"
        results.mkdir(parents=True)
        (results / "L1_g000.json").write_text("{not json")
        (results / "L1_g001.json").write_text(json.dumps({"game_id": "L1_g001", "error": "boom"}))
        runner = Recorder()
        run_grid.run_grid(args_for(out, levels=[1]), runner=runner, out=lambda line: None)
        self.assertEqual(sorted(runner.ran), ["L1_g000", "L1_g001", "L1_g002"])

    def test_workers_get_distinct_instances(self):
        out = scratch_dir("grid")
        runner = Recorder()
        run_grid.run_grid(args_for(out, workers=3, first_instance=10), runner=runner, out=lambda line: None)
        self.assertTrue(set(runner.instances) <= {"10", "11", "12"})
        free = Recorder()
        run_grid.run_grid(args_for(scratch_dir("grid"), workers=3), runner=free, out=lambda line: None)
        self.assertEqual(set(free.instances), {"auto"})
        self.assertIn("--die-with-parent", free.commands[0])

    def test_summary_csv(self):
        out = scratch_dir("grid")
        run_grid.run_grid(args_for(out), runner=Recorder(), out=lambda line: None)
        with open(out / "random" / "summary.csv") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([r["cpu_level"] for r in rows], ["1", "5", "9"])
        self.assertEqual((rows[0]["games"], rows[0]["wins"], rows[0]["win_rate"]), ("3", "3", "1.0"))
        self.assertEqual((rows[2]["wins"], rows[2]["mean_stock_difference"]), ("0", "-2.0"))
        self.assertEqual(tuple(rows[0]), run_grid.SUMMARY_COLUMNS)

    def test_timeout_kills_the_whole_process_group(self):
        out = scratch_dir("grid")
        marker = out / "child.pid"
        script = f"import subprocess, sys, time; p = subprocess.Popen(['sleep', '300']); open({str(marker)!r}, 'w').write(str(p.pid)); time.sleep(300)"
        code, seconds = run_grid.run_command([PYTHON, "-c", script], out / "log.txt", timeout=2)
        self.assertIsNone(code)
        self.assertLess(seconds, 10)
        child = int(marker.read_text())
        self.assertNotIn(str(child), subprocess.run(["ps", "-o", "pid=", "-p", str(child)], capture_output=True, text=True).stdout)

    def test_timeout_is_recorded_and_retried_on_resume(self):
        out = scratch_dir("grid")
        calls = []

        def slow(command, log_path, timeout, env=None):
            calls.append(command[command.index("--game-id") + 1])
            return None, timeout
        summary = run_grid.run_grid(args_for(out, levels=[1], games=1), runner=slow, out=lambda line: None)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(json.loads((out / "random" / "results" / "L1_g000.error.json").read_text())["error"], "timeout")
        run_grid.run_grid(args_for(out, levels=[1], games=1), runner=slow, out=lambda line: None)
        self.assertEqual(calls, ["L1_g000", "L1_g000"])

    def test_a_result_written_before_the_wall_limit_hit_still_counts(self):
        out = scratch_dir("grid")
        good = Recorder()

        def late(command, log_path, timeout, env=None):
            good(command, log_path, timeout, env)
            return None, timeout
        summary = run_grid.run_grid(args_for(out, levels=[1], games=2), runner=late, out=lambda line: None)
        self.assertEqual((summary["failed"], summary["rows"][0]["games"], summary["rows"][0]["errors"]), (0, 2, 0))
        self.assertEqual(list((out / "random" / "results").glob("*.error.json")), [])

    def test_a_rerun_with_other_settings_is_refused_and_forced_runs_replace_old_results(self):
        out = scratch_dir("grid")
        run_grid.run_grid(args_for(out, levels=[1, 2], games=2), runner=Recorder(), out=lambda line: None)
        self.assertTrue((out / "random" / "config.json").is_file())
        changed = dict(levels=[1, 2], games=2, cpu_character="MARTH", stage="FINAL_DESTINATION", stocks=4, seed=7, decide_every=3)
        with self.assertRaises(ValueError) as caught:
            run_grid.run_grid(args_for(out, **changed), runner=Recorder(), out=lambda line: None)
        self.assertIn("cpu_character", str(caught.exception))
        forced = Recorder()
        summary = run_grid.run_grid(args_for(out, force_new_config=True, **changed), runner=forced, out=lambda line: None)
        self.assertEqual((len(forced.ran), summary["skipped"], summary["rows"][0]["games"]), (4, 0, 2))
        more = Recorder()
        summary = run_grid.run_grid(args_for(out, **{**changed, "games": 3}), runner=more, out=lambda line: None)
        self.assertEqual((sorted(more.ran), summary["rows"][0]["games"]), (["L1_g002", "L2_g002"], 3))
        self.assertEqual(run_grid.main(["--policy", "random", "--games", "2", "--levels", "1", "--out-dir", str(out), "--fake"]), run_grid.EXIT_CONFIG)

    def test_results_from_before_config_tracking_are_not_mixed_in(self):
        out = scratch_dir("grid")
        results = out / "random" / "results"
        results.mkdir(parents=True)
        (results / "L1_g000.json").write_text(json.dumps(fake_result("L1_g000", 1)))
        with self.assertRaises(ValueError) as caught:
            run_grid.run_grid(args_for(out, levels=[1], games=2), runner=Recorder(), out=lambda line: None)
        self.assertIn("no config.json", str(caught.exception))
        forced = Recorder()
        summary = run_grid.run_grid(args_for(out, levels=[1], games=2, force_new_config=True), runner=forced, out=lambda line: None)
        self.assertEqual((sorted(forced.ran), summary["rows"][0]["games"]), (["L1_g000", "L1_g001"], 2))

    def test_policy_arguments_are_part_of_the_settings_but_keys_are_not_stored(self):
        out = scratch_dir("grid")
        args = args_for(out, levels=[1], games=1, policy_arg=["latency_ms=1", "api_key=SECRET"])
        run_grid.run_grid(args, runner=Recorder(), out=lambda line: None)
        text = (out / "random" / "config.json").read_text()
        self.assertIn("latency_ms", text)
        self.assertNotIn("SECRET", text)
        with self.assertRaises(ValueError):
            run_grid.run_grid(args_for(out, levels=[1], games=1, policy_arg=["latency_ms=2"]), runner=Recorder(), out=lambda line: None)

    def test_a_failed_launch_is_retried_in_the_same_run_but_a_game_error_is_not(self):
        out = scratch_dir("grid")
        flaky = Recorder(fail={"L1_g000"}, code=run_grid.EXIT_SETUP, fail_times=1)
        summary = run_grid.run_grid(args_for(out, levels=[1], games=2), runner=flaky, out=lambda line: None)
        self.assertEqual((summary["failed"], flaky.ran.count("L1_g000")), (0, 2))
        self.assertFalse((out / "random" / "results" / "L1_g000.error.json").exists())
        out = scratch_dir("grid")
        broken = Recorder(fail={"L1_g000"}, code=4)
        summary = run_grid.run_grid(args_for(out, levels=[1], games=2), runner=broken, out=lambda line: None)
        self.assertEqual((summary["failed"], broken.ran.count("L1_g000"), summary["rows"][0]["errors"], summary["rows"][0]["complete"]), (1, 1, 1, 0))

    def test_errors_are_counted_from_files_and_cleared_by_a_later_success(self):
        out = scratch_dir("grid")
        run_grid.run_grid(args_for(out, levels=[1], games=3), runner=Recorder(fail={"L1_g001"}), out=lambda line: None)
        rows = run_grid.write_summary(out / "random", "random")
        self.assertEqual((rows[0]["games"], rows[0]["errors"]), (2, 1))
        summary = run_grid.run_grid(args_for(out, levels=[1], games=3), runner=Recorder(), out=lambda line: None)
        self.assertEqual((summary["rows"][0]["games"], summary["rows"][0]["errors"], summary["rows"][0]["complete"]), (3, 0, 1))

    def test_games_with_a_failing_policy_or_wrong_inputs_are_left_out_of_the_win_rate(self):
        rows = [fake_result(f"L1_g00{n}", 1, "cpu", -2) for n in range(4)] + [fake_result("L1_g004", 1, "self", 2)]
        rows[0]["policy_failures"] = 900
        rows[1]["input_check"] = {"checked": 900, "mismatched": 3}
        row = run_grid.summarize(rows, "x")[0]
        self.assertEqual((row["games"], row["wins"], row["excluded_games"], row["win_rate"]), (3, 1, 2, 0.3333))

    def test_identical_games_are_reported(self):
        rows = []
        for n in range(6):
            row = fake_result(f"L3_g00{n}", 3, "cpu", -2)
            row.update(self={"stocks": 0, "percent": 90.2}, cpu={"stocks": 2, "percent": 0.0}, frames=3002 if n < 5 else 2800)
            rows.append(row)
        self.assertEqual(run_grid.summarize(rows, "x")[0]["distinct_games"], 2)

    def test_wall_limit_defaults_to_the_worst_case_of_a_full_length_game(self):
        model = args_for(scratch_dir("grid"), policy="baseten", policy_arg=["timeout=30"], game_timeout=0.0)
        self.assertGreater(run_grid.game_timeout(model), 28800 * 60)
        self.assertEqual(run_grid.game_timeout(args_for(scratch_dir("grid"), game_timeout=25.0)), 25.0)
        slow = args_for(scratch_dir("grid"), policy_arg=["latency_ms=3000"], game_timeout=0.0)
        self.assertGreater(run_grid.game_timeout(slow), 28800 * 3)

    def test_seeds_are_unique_and_too_many_games_per_level_are_refused(self):
        jobs = run_grid.plan(range(1, 10), 1000, base_seed=0) + run_grid.plan(range(1, 10), 1000, base_seed=1)
        self.assertEqual(len({job["seed"] for job in jobs}), 18000)
        with self.assertRaises(ValueError):
            run_grid.plan([1], 1001, base_seed=0)

    def test_real_subprocesses_with_scripted_games(self):
        out = scratch_dir("grid")
        command = [PYTHON, str(ROOT / "run_grid.py"), "--policy", "random", "--games", "2", "--levels", "1,9", "--workers", "4", "--out-dir", str(out), "--fake"]
        done = subprocess.run(command, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        results = sorted(p.name for p in (out / "random" / "results").glob("*.json"))
        self.assertEqual(results, ["L1_g000.json", "L1_g001.json", "L9_g000.json", "L9_g001.json"])
        row = json.loads((out / "random" / "results" / "L9_g000.json").read_text())
        self.assertEqual((row["cpu_level"], row["fake"], row["input_check"]["mismatched"]), (9, True, 0))
        again = subprocess.run(command, capture_output=True, text=True, timeout=120)
        self.assertIn("4 already have results, 0 to run", again.stdout)

    def test_dump_decisions_writes_one_file_per_game_and_is_not_a_setting(self):
        out = scratch_dir("grid_dump")
        command = [PYTHON, str(ROOT / "run_grid.py"), "--policy", "random", "--games", "1", "--levels", "1", "--workers", "1", "--out-dir", str(out), "--fake"]
        done = subprocess.run(command + ["--dump-decisions"], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        rows = [json.loads(line) for line in (out / "random" / "decisions" / "L1_g000.jsonl").read_text().splitlines()]
        result = json.loads((out / "random" / "results" / "L1_g000.json").read_text())
        self.assertEqual(len(rows), result["decisions"])
        again = subprocess.run(command, capture_output=True, text=True, timeout=120)
        self.assertIn("1 already have results, 0 to run", again.stdout)


if __name__ == "__main__":
    unittest.main()
