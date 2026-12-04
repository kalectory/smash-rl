"""Collect one round of one-stock episodes: T tasks times G rollouts, on this machine, resumable, with a manifest."""
import argparse
import hashlib
import itertools
import json
import os
import queue
import signal
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for entry in (str(ROOT / "rl"), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import run_grid  # noqa: E402

FORMAT = "smash-rl-round/1"
MAX_GROUP = 64


def parse_numbers(text):
    """'1000-1063' or '3,5,9' as a sorted list of integers."""
    out = set()
    for part in str(text).split(","):
        first, _, last = part.partition("-")
        out.update(range(int(first), int(last or first) + 1))
    return sorted(out)


def plan_tasks(levels, characters, stages, seeds):
    """One task per (CPU level, CPU character, stage, emulator seed), in that nesting order."""
    tasks = []
    for level, character, stage, seed in itertools.product(levels, characters, stages, seeds):
        tasks.append({"index": len(tasks), "task_id": f"L{level}_{character}_{stage}_s{seed}", "cpu_level": level, "cpu_character": character, "stage": stage,
                      "emulator_seed": seed})
    return tasks


def policy_seed(base, task_index, rollout):
    return (base * 1_000_003 + task_index) * MAX_GROUP + rollout


def plan_episodes(tasks, group_size, seed_base):
    """G rollouts per task with the task's emulator seed and a policy seed of their own."""
    if not 1 <= group_size <= MAX_GROUP:
        raise ValueError(f"group size must be between 1 and {MAX_GROUP}")
    return [{"episode_id": f"{task['task_id']}_g{g:02d}", "task": task["index"], "g": g, "policy_seed": policy_seed(seed_base, task["index"], g)}
            for task in tasks for g in range(group_size)]


def round_config(args, tasks):
    """Everything that decides how the episodes of this round are played; a resumed round must have the same."""
    options = run_grid.policy_options(args.policy_arg)
    prompt = Path(options["tasks"]) if "tasks" in options else Path(args.prompt) if args.prompt else None
    snapshot = json.loads((ROOT / "spec_snapshot.json").read_text())
    content = {key: value for key, value in snapshot.items() if key != "source"}
    return {"format": FORMAT, "policy": args.policy, "policy_args": options, "prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest() if prompt and prompt.is_file() else None,
            "tasks": [{k: v for k, v in task.items() if k != "index"} for task in tasks], "group_size": args.group_size, "policy_seed_base": args.policy_seed_base,
            "decide_every": args.decide_every, "frame_cap": args.frame_cap, "delay": args.delay, "frame_trace": bool(args.frame_trace),
            "mode": "toy" if args.toy else "fake" if args.fake else "emulator", **({"repress": args.repress} if args.repress != "off" else {}),
            "dataset_spec_sha256": hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest(),
            **({"opponent": args.opponent, "opponent_threads": args.opponent_threads}
               if args.opponent != "cpu" or any(t.get("opponent", "cpu") != "cpu" for t in tasks) else {})}


def episode_command(args, job, task, directory, tag):
    command = [args.python, str(ROOT / "rl" / "rollout.py"), "--policy", args.policy, "--cpu-level", str(task["cpu_level"]), "--cpu-character", task["cpu_character"],
               "--stage", task["stage"], "--emulator-seed", str(task["emulator_seed"]), "--policy-seed", str(job["policy_seed"]),
               "--decide-every", str(args.decide_every), "--frame-cap", str(args.frame_cap), "--delay", str(args.delay), "--episode-id", job["episode_id"],
               "--out-dir", str(directory), "--out", str(Path(directory, "episodes", f"{job['episode_id']}.json.gz")),
               "--result", str(Path(directory, "results", f"{job['episode_id']}.json")), "--instance-dir", str(Path(directory, "inst", job["episode_id"])),
               "--run-tag", tag, "--die-with-parent", "--iso", args.iso, "--dolphin", args.dolphin]
    for pair in args.policy_arg or ():
        command += ["--policy-arg", pair]
    for extra in args.extra_site or ():
        command += ["--extra-site", extra]
    if args.prompt:
        command += ["--prompt", args.prompt]
    if args.repress != "off":
        command += ["--repress", args.repress]
    opponent = task.get("opponent", args.opponent)
    if opponent != "cpu":
        command += ["--opponent", opponent, "--opponent-threads", str(args.opponent_threads)]
    for flag in ("fake", "toy", "frame_trace", "keep_replay"):
        if getattr(args, flag):
            command.append("--" + flag.replace("_", "-"))
    return command


def episode_timeout(args):
    """Wall limit for one episode: the given value, or the worst case of every decision using its whole time allowance."""
    if args.episode_timeout > 0:
        return args.episode_timeout
    options = run_grid.policy_options(args.policy_arg)
    per_decision = 2 * float(options.get("timeout", 5.0)) if args.policy in ("baseten", "platform") else float(options.get("latency_ms", 0)) / 1000 + 0.05
    frames = args.frame_cap + 124
    return run_grid.BOOT_MARGIN_S + frames / 60 + frames / args.decide_every * per_decision


def read_row(directory, episode_id, tag):
    """The result row of a finished episode of this round, or None when the result or the episode file is missing or from other settings."""
    row = run_grid.read_result(Path(directory, "results", f"{episode_id}.json"))
    if row is None or row.get("run_tag") != tag or not Path(directory, "episodes", f"{episode_id}.json.gz").is_file():
        return None
    return row


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(directory, config, tag, tasks, jobs, label=None, workers=None):
    """manifest.json: the round's settings, tasks and one row per planned episode with its status, reward and file hash."""
    rows, counts = [], {"planned": len(jobs), "done": 0, "usable": 0, "unusable": 0, "errors": 0, "missing": 0, "wins": 0, "losses": 0, "cap_hits": 0, "decisions": 0}
    for job in jobs:
        task = tasks[job["task"]]
        entry = {"episode_id": job["episode_id"], "task_id": task["task_id"], "g": job["g"], "policy_seed": job["policy_seed"], "emulator_seed": task["emulator_seed"]}
        row = read_row(directory, job["episode_id"], tag)
        path = Path(directory, "episodes", f"{job['episode_id']}.json.gz")
        if row is None:
            failed = Path(directory, "results", f"{job['episode_id']}.error.json").is_file()
            entry["status"] = "error" if failed else "missing"
            counts["errors" if failed else "missing"] += 1
        else:
            reward = row["reward"]
            entry.update(status="done", usable=row["usable"], unusable_reasons=row["unusable_reasons"], reward=reward["reward"], win=reward["win"], loss=reward["loss"],
                         cap_hit=reward["cap_hit"], frames=row["frames"], decisions=row["decisions"], file=f"episodes/{path.name}", sha256=row["episode_sha256"],
                         bytes=row["episode_bytes"], file_matches=file_sha256(path) == row["episode_sha256"])
            counts["done"] += 1
            counts["usable" if row["usable"] else "unusable"] += 1
            counts["wins"] += reward["win"]
            counts["losses"] += reward["loss"]
            counts["cap_hits"] += reward["cap_hit"]
            counts["decisions"] += row["decisions"]
        rows.append(entry)
    rewards = [row["reward"] for row in rows if row["status"] == "done"]
    manifest = {"format": FORMAT, "label": label or Path(directory).name, "run_tag": tag, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": config,
                "workers": workers,
                "counts": {**counts, "tasks": len(tasks), "mean_reward": round(statistics.fmean(rewards), 6) if rewards else None}, "episodes": rows}
    path = Path(directory, "manifest.json")
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(json.dumps(manifest, indent=1) + "\n")
    os.replace(scratch, path)
    return manifest


def verify_manifest(directory):
    """(episode files that match their manifest hash, list of names that are missing or differ)."""
    manifest = json.loads(Path(directory, "manifest.json").read_text())
    good, bad = 0, []
    for row in manifest["episodes"]:
        if row["status"] != "done":
            continue
        path = Path(directory, row["file"])
        if path.is_file() and file_sha256(path) == row["sha256"]:
            good += 1
        else:
            bad.append(row["episode_id"])
    return good, bad


def run_round(args, runner=run_grid.run_command, out=run_grid.say):
    """Play every planned episode that has no result yet; returns the manifest."""
    directory = Path(args.round_dir)
    for sub in ("results", "logs", "episodes", "inst"):
        Path(directory, sub).mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args)
    jobs = plan_episodes(tasks, args.group_size, args.policy_seed_base)
    config = round_config(args, tasks)
    tag = run_grid.config_tag(config)
    run_grid.check_config_file(directory, config, args.force_new_config, out)
    todo = [job for job in jobs if read_row(directory, job["episode_id"], tag) is None]
    limit = episode_timeout(args)
    out(f"{directory.name}: {len(tasks)} tasks x {args.group_size} rollouts = {len(jobs)} episodes, {len(jobs) - len(todo)} already done, {len(todo)} to play "
        f"with {args.workers} workers, run tag {tag}, wall limit per episode {limit:.0f} s")
    lock, finished, stop = threading.Lock(), [0], threading.Event()
    slots = queue.Queue()
    for slot in range(args.workers):
        slots.put(slot)
    env = {**os.environ, "TMPDIR": os.environ.get("TMPDIR", run_grid.TMP), "PYTHONDONTWRITEBYTECODE": "1"}

    def one(job):
        if stop.is_set():
            return
        slot = slots.get()
        try:
            result_path = Path(directory, "results", f"{job['episode_id']}.json")
            error_path = result_path.with_name(result_path.stem + ".error.json")
            seconds, attempts = 0.0, 0
            while True:
                attempts += 1
                code, spent = runner(episode_command(args, job, tasks[job["task"]], directory, tag), Path(directory, "logs", f"{job['episode_id']}.log"), limit, env)
                seconds += spent
                row = read_row(directory, job["episode_id"], tag)
                if row is not None or stop.is_set() or attempts > args.retries or not run_grid.is_transient(code, error_path):
                    break
                stop.wait(2.0)
            if row is not None:
                error_path.unlink(missing_ok=True)
            elif code is None or not error_path.is_file():
                error_path.write_text(json.dumps({"game_id": job["episode_id"], "error": "timeout" if code is None else f"exit code {code}", "seconds": round(seconds, 1)}) + "\n")
            with lock:
                finished[0] += 1
                note = (f"reward {row['reward']['reward']:.3f}{'' if row['usable'] else ' UNUSABLE ' + ','.join(row['unusable_reasons'])}" if row is not None
                        else "FAILED (" + ("timeout" if code is None else f"exit code {code}") + ")")
                out(f"[{finished[0]}/{len(todo)}] {job['episode_id']} {note} in {seconds:.0f} s{f', {attempts} attempts' if attempts > 1 else ''}")
                if finished[0] % 32 == 0:
                    write_manifest(directory, config, tag, tasks, jobs, workers=args.workers)
        finally:
            slots.put(slot)

    def on_signal(number, _frame):
        stop.set()
        for process in list(run_grid.ACTIVE):
            run_grid.kill_group(process)
        raise SystemExit(128 + number)

    previous = {}
    if threading.current_thread() is threading.main_thread():
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            previous[number] = signal.signal(number, on_signal)
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(one, todo))
    finally:
        stop.set()
        for process in list(run_grid.ACTIVE):
            run_grid.kill_group(process)
        for number, handler in previous.items():
            signal.signal(number, handler)
        manifest = write_manifest(directory, config, tag, tasks, jobs, workers=args.workers)
    counts = manifest["counts"]
    out(f"manifest: {Path(directory, 'manifest.json')}: {counts['done']}/{counts['planned']} episodes done, {counts['usable']} usable, {counts['unusable']} unusable, "
        f"{counts['errors']} errors, {counts['missing']} missing, {counts['wins']} wins, {counts['losses']} losses, {counts['cap_hits']} cap hits, "
        f"mean reward {counts['mean_reward']}, {counts['decisions']} decisions")
    return manifest


def load_tasks(args):
    if args.tasks_file:
        raw = json.loads(Path(args.tasks_file).read_text())
        tasks = [{"index": i, "task_id": f"L{t['cpu_level']}_{t['cpu_character']}_{t['stage']}_s{t['emulator_seed']}", "cpu_level": int(t["cpu_level"]),
                 "cpu_character": t["cpu_character"], "stage": t["stage"], "emulator_seed": int(t["emulator_seed"]),
                 **({"opponent": t["opponent"]} if "opponent" in t else {})} for i, t in enumerate(raw)]
    else:
        tasks = plan_tasks(parse_numbers(args.levels), args.cpu_characters.split(","), args.stages.split(","), parse_numbers(args.emulator_seeds))
    from opponent import parse_opponent
    for task in tasks:
        opponent = task.get("opponent", args.opponent)
        parse_opponent(opponent)
        if (opponent == "cpu" and not 1 <= task["cpu_level"] <= 9) or (opponent != "cpu" and task["cpu_level"] != 0):
            raise ValueError("CPU opponents require level 1-9; controller opponents require level 0")
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Task ids must be unique; use distinct emulator seeds for distinct opponent tasks")
    return tasks


def first_difference(left, right):
    """Index of the first position where two sequences differ within their common length, or None."""
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return None


def world_view(state):
    """The state without the queued inputs, which are the only part that shows a choice before the game has consumed it."""
    history = {key: value for key, value in state["history"].items() if key != "self_inputs_pending"}
    return {**state, "history": history}


def opponent_view(state):
    history = state["history"]
    return {"opponent": state["opponent"], "projectiles": state["projectiles"], "actions": history["opponent_actions"], "xy": history["opponent_xy_4_8_16_frames_ago"]}


def determinism_report(round_dir):
    """Whether rollouts of one task start from the same state and stay identical until a differing choice has been consumed."""
    import rollout
    groups = {}
    for path in sorted(Path(round_dir, "episodes").glob("*.json.gz")):
        episode = rollout.read_episode(path)
        task = episode["task"]
        groups.setdefault((task["cpu_level"], task["cpu_character"], task["stage"], task["emulator_seed"]), []).append(episode)
    report = {"groups": 0, "groups_with_identical_first_state": 0, "groups_with_identical_menu_frames": 0, "pairs": 0, "pairs_consistent": 0,
              "pairs_with_identical_actions": 0, "pairs_with_frame_trace": 0, "violations": [], "first_action_difference_frame": [], "opponent_lag_frames": [],
              "cpu_trace_lag_frames": [], "cpu_input_trace_lag_frames": [], "group_detail": []}
    for key, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        report["groups"] += 1
        firsts = {json.dumps(e["decisions"][0]["s"], sort_keys=True) for e in members if e["decisions"]}
        menus = {e["result"]["menu_frames"] for e in members}
        starts = {e["first_frame"] for e in members}
        trace_starts = {tuple(e["frame_trace"][name][0] for name in ("self", "cpu", "cpu_inputs")) for e in members if "frame_trace" in e}
        report["groups_with_identical_first_state"] += len(firsts) == 1
        report["groups_with_identical_menu_frames"] += len(menus) == 1
        report["group_detail"].append({"task": list(key), "episodes": len(members), "distinct_first_states": len(firsts), "menu_frames": sorted(menus),
                                       "first_frames": sorted(starts), "distinct_first_frame_checksums": len(trace_starts) or None})
        for a, b in itertools.combinations(members, 2):
            report["pairs"] += 1
            delay = a["task"]["delay"]
            frames = [d["f"] for d in a["decisions"]]
            action = first_difference([d["a"] for d in a["decisions"]], [d["a"] for d in b["decisions"]])
            world = first_difference([world_view(d["s"]) for d in a["decisions"]], [world_view(d["s"]) for d in b["decisions"]])
            opponent = first_difference([opponent_view(d["s"]) for d in a["decisions"]], [opponent_view(d["s"]) for d in b["decisions"]])
            allowed = frames[action] + delay if action is not None else None
            problems = []
            for name, index in (("state", world), ("opponent", opponent)):
                if index is not None and (allowed is None or frames[index] < allowed):
                    problems.append(f"{name} differs at frame {frames[index]}, before a differing choice could act ({allowed})")
            if action is None:
                report["pairs_with_identical_actions"] += 1
            else:
                report["first_action_difference_frame"].append(frames[action])
                if opponent is not None:
                    report["opponent_lag_frames"].append(frames[opponent] - allowed)
            if "frame_trace" in a and "frame_trace" in b:
                report["pairs_with_frame_trace"] += 1
                first = a["frame_trace"]["first_frame"]
                for name, bucket in (("self", None), ("cpu", "cpu_trace_lag_frames"), ("cpu_inputs", "cpu_input_trace_lag_frames")):
                    index = first_difference(a["frame_trace"][name], b["frame_trace"][name])
                    if index is None:
                        continue
                    if allowed is None or first + index < allowed:
                        problems.append(f"{name} frame data differs at frame {first + index}, before a differing choice could act ({allowed})")
                    elif bucket:
                        report[bucket].append(first + index - allowed)
            if problems:
                report["violations"].append({"a": a["episode_id"], "b": b["episode_id"], "problems": problems})
            else:
                report["pairs_consistent"] += 1
    for name in ("first_action_difference_frame", "opponent_lag_frames", "cpu_trace_lag_frames", "cpu_input_trace_lag_frames"):
        values = sorted(report.pop(name))
        report[name] = {"n": len(values), "min": values[0], "median": values[len(values) // 2], "max": values[-1]} if values else {"n": 0}
    report["deterministic"] = bool(report["groups"]) and report["pairs_consistent"] == report["pairs"] and report["groups_with_identical_first_state"] == report["groups"]
    return report














def add_round_arguments(p):
    p.add_argument("--opponent", default="cpu", help="cpu or phillip:<model>; Phillip tasks must use level 0")
    p.add_argument("--opponent-threads", type=int, default=1)
    p.add_argument("--levels", default="4", help="CPU levels, such as 4 or 4-6 or 4,9")
    p.add_argument("--cpu-characters", default="FOX", help="comma separated")
    p.add_argument("--stages", default="BATTLEFIELD", help="comma separated")
    p.add_argument("--emulator-seeds", default="1000-1063", help="one task per seed, such as 1000-1063")
    p.add_argument("--group-size", type=int, default=8, help="rollouts per task, each with its own policy seed")
    p.add_argument("--policy-seed-base", type=int, default=0, help="change it to draw new policy seeds for the same tasks")
    p.add_argument("--decide-every", type=int, default=1, choices=(1, 2, 3, 6))
    p.add_argument("--frame-cap", type=int, default=7200)
    p.add_argument("--delay", type=int, default=9)
    p.add_argument("--workers", "-w", type=int, default=16, help="episodes in parallel")
    p.add_argument("--retries", type=int, default=2, help="extra attempts for an episode whose emulator failed to start or dropped")
    p.add_argument("--episode-timeout", type=float, default=0.0,
                   help="seconds before an episode is killed; 0 derives the limit from the policy timeout")
    p.add_argument("--frame-trace", action="store_true", help="store per-frame checksums in every episode, for the determinism check")
    p.add_argument("--keep-replay", action="store_true")
    p.add_argument("--force-new-config", action="store_true", help="continue in a round directory whose settings differ; old episodes are replayed")
    p.add_argument("--policy-arg", action="append", metavar="KEY=VALUE")
    p.add_argument("--repress", choices=("off", "pulse", "hands"), default="off", help="see play.py; off holds a repeated press as before")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    local = sub.add_parser("local", help="play the round on this machine")
    local.add_argument("--round-dir", required=True)
    local.add_argument("--policy", default="random")
    local.add_argument("--prompt", help="tasks file with the prompt wording, for policies that do not load one themselves")
    local.add_argument("--tasks-file", help="JSON list of {cpu_level, cpu_character, stage, emulator_seed} instead of the product of the four options")
    local.add_argument("--python", default=run_grid.PYTHON if os.path.exists(run_grid.PYTHON) else sys.executable)
    local.add_argument("--extra-site", action="append")
    local.add_argument("--iso", default=run_grid.ISO)
    local.add_argument("--dolphin", default="primary")
    local.add_argument("--fake", action="store_true")
    local.add_argument("--toy", action="store_true")
    add_round_arguments(local)
    check = sub.add_parser("check", help="determinism report for a round directory")
    check.add_argument("round_dir")
    verify = sub.add_parser("verify", help="compare a round directory's episode files with its manifest")
    verify.add_argument("round_dir")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "local":
            args.tasks_file = getattr(args, "tasks_file", None)
            manifest = run_round(args)
            return 0 if manifest["counts"]["done"] == manifest["counts"]["planned"] else 1
        if args.command == "check":
            report = determinism_report(args.round_dir)
            Path(args.round_dir, "determinism.json").write_text(json.dumps(report, indent=1) + "\n")
            print(json.dumps({key: value for key, value in report.items() if key != "group_detail"}, indent=1))
            return 0 if report["deterministic"] else 1
        good, bad = verify_manifest(args.round_dir)
        print(f"{good} episode files match the manifest, {len(bad)} missing or different")
        return 0 if not bad else 1
    except (ValueError, OSError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return run_grid.EXIT_CONFIG


if __name__ == "__main__":
    sys.exit(main())
