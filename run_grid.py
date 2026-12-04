"""Run N games at each CPU level for one policy, in parallel, resumable, with a summary CSV."""
import argparse
import csv
import hashlib
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from paths import ISO, RUNS, TMP, PYTHON
SUMMARY_COLUMNS = ("policy", "cpu_level", "games", "wins", "losses", "draws", "win_rate", "wilson_low", "wilson_high", "mean_stock_difference",
                   "mean_frames", "timeouts", "self_destructs", "policy_failures", "decisions", "mean_decision_latency_ms", "input_mismatches", "errors",
                   "wall_timeouts", "excluded_games", "distinct_games", "planned", "complete", "sample", "temperature", "prompt", "mean_prompt_tokens")
MAX_GAMES_PER_LEVEL = 1000
MATCH_FIELDS = ("cpu_character", "stage", "stocks", "delay", "decide_every")
GAME_ID = re.compile(r"^L(\d)_g(\d+)$")
EXIT_SETUP, EXIT_CONFIG = 3, 5
BOOT_MARGIN_S = 600


def wilson(wins, n, z=1.959964):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (math.nan, math.nan)
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def game_id(level, n):
    return f"L{level}_g{n:03d}"


def game_seed(base_seed, level, n):
    return base_seed * 100000 + level * 1000 + n


def plan(levels, games, base_seed):
    if games > MAX_GAMES_PER_LEVEL:
        raise ValueError(f"at most {MAX_GAMES_PER_LEVEL} games per level share one --seed; run the rest under another --seed and --label")
    return [{"level": level, "n": n, "id": game_id(level, n), "seed": game_seed(base_seed, level, n)} for level in levels for n in range(games)]


def policy_options(pairs):
    """--policy-arg pairs as a dict without credentials."""
    out = {}
    for pair in pairs or ():
        key, _, value = pair.partition("=")
        if "key" not in key.lower() and "token" not in key.lower().replace("tokenizer", ""):
            out[key] = value
    return out


def run_config(args):
    """Everything that decides how the games of this label are played; a resumed run must have the same."""
    options = policy_options(args.policy_arg)
    tasks = Path(options["tasks"]) if "tasks" in options else None
    if tasks is not None and tasks.is_file():
        options["tasks_sha256"] = hashlib.sha256(tasks.read_bytes()).hexdigest()
    snapshot = json.loads((ROOT / "spec_snapshot.json").read_text())
    content = {key: value for key, value in snapshot.items() if key != "source"}
    return {"policy": args.policy, "policy_args": options, "cpu_character": args.cpu_character, "stage": args.stage, "stocks": args.stocks,
            "timer_minutes": args.timer_minutes, "delay": args.delay, "decide_every": args.decide_every, "seed": args.seed, "fake": bool(args.fake),
            "strict_inputs": bool(args.strict_inputs), "max_policy_failure_rate": args.max_policy_failure_rate,
            **({"input_log": args.input_log} if args.input_log != "game" else {}),
            **({"repress": args.repress} if args.repress != "off" else {}), **({"metrics": True} if args.metrics else {}),
            **({"opponent": args.opponent} if args.opponent != "cpu" else {}), **({"hal_profile": args.hal_profile} if args.opponent.startswith("hal:") else {}),
            **({"hal_identity": args.hal_identity, "hal_return": args.hal_return} if args.opponent.startswith("hal:") else {}),
            **({"self_cpu_level": args.self_cpu_level, "self_character": args.self_character} if args.self_cpu_level else {}),
            "dataset_spec_sha256": hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()}


def config_tag(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def check_config_file(directory, config, force, out):
    """Write config.json on the first run of a label; refuse a later run whose settings differ unless forced."""
    path = Path(directory, "config.json")
    if path.is_file():
        stored = json.loads(path.read_text())
        changed = sorted(key for key in set(stored) | set(config) if stored.get(key) != config.get(key))
        if changed and not force:
            lines = [f"  {key}: stored {stored.get(key)!r}, now {config.get(key)!r}" for key in changed]
            raise ValueError(f"{path} was written by a run with different settings:\n" + "\n".join(lines)
                             + "\nUse another --label, or --force-new-config to rerun every game that was played with the old settings.")
        if changed:
            out(f"settings changed ({', '.join(changed)}); results from the old settings will be replaced")
    elif not force and any(read_result(p) is not None for p in Path(directory, "results").glob("*.json") if not p.name.endswith(".error.json")):
        raise ValueError(f"{directory} holds results but no config.json, so they were played by an earlier version of this harness with other inputs and "
                         "an unseeded emulator clock.\nUse another --label, or --force-new-config to replay those games here.")
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(json.dumps(config, indent=1) + "\n")
    os.replace(scratch, path)


def result_matches(row, expected):
    """True when a stored result was played with the settings in `expected`; only the run tag must be present, other missing fields pass."""
    return all(row.get(key, None if key == "run_tag" else want) == want for key, want in expected.items())


def expected_fields(args, level=None, n=None, tag=None):
    want = {key: getattr(args, key) for key in MATCH_FIELDS}
    if level is not None:
        want.update(cpu_level=level, seed=game_seed(args.seed, level, n))
    if tag is not None:
        want["run_tag"] = tag
    if args.opponent != "cpu":
        want["opponent"] = args.opponent
    if args.self_cpu_level:
        want["self_cpu_level"] = args.self_cpu_level
    return want


def read_result(path):
    try:
        row = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return row if isinstance(row, dict) and "winner" in row else None


def load_results(directory, args=None, tag=None):
    """Completed results under <directory>/results; with args, only those played with the settings of this run."""
    out = []
    for path in sorted(Path(directory, "results").glob("*.json")):
        if path.name.endswith(".error.json"):
            continue
        row = read_result(path)
        if row is None:
            continue
        if args is not None:
            parsed = GAME_ID.match(str(row.get("game_id", "")))
            level, n = (int(parsed.group(1)), int(parsed.group(2))) if parsed else (None, None)
            if not result_matches(row, expected_fields(args, level, n, tag)):
                continue
        out.append(row)
    return out


def load_errors(directory, have):
    """{level: {"errors": n, "wall_timeouts": n}} from the error files of games that have no result."""
    out = {}
    for path in sorted(Path(directory, "results").glob("*.error.json")):
        name = path.name[:-len(".error.json")]
        parsed = GAME_ID.match(name)
        if name in have or not parsed:
            continue
        try:
            error = str(json.loads(path.read_text()).get("error", ""))
        except (OSError, ValueError):
            error = ""
        row = out.setdefault(int(parsed.group(1)), {"errors": 0, "wall_timeouts": 0})
        row["errors"] += 1
        row["wall_timeouts"] += error == "timeout"
    return out


def failure_rate(row):
    return row.get("policy_failures", 0) / row["decisions"] if row.get("decisions") else 0.0


def outcome_key(row):
    return (row.get("frames"), json.dumps(row.get("self"), sort_keys=True), json.dumps(row.get("cpu"), sort_keys=True), row.get("game_id") if "self" not in row else None)


def is_excluded(row, max_failure_rate=0.01):
    """A finished game that must not count: the policy failed too often or the game did not consume the scheduled inputs."""
    return failure_rate(row) > max_failure_rate >= 0 or row.get("input_check", {}).get("mismatched", 0) > 0


def summarize(results, label, errors=None, planned=None, max_failure_rate=0.01):
    """One row per CPU level in SUMMARY_COLUMNS order."""
    rows = []
    errors, planned = errors or {}, planned or {}
    for level in sorted({r["cpu_level"] for r in results} | set(errors) | set(planned)):
        everything = [r for r in results if r["cpu_level"] == level]
        games = [r for r in everything if not is_excluded(r, max_failure_rate)]
        n, wins = len(games), sum(r["winner"] == "self" for r in games)
        low, high = wilson(wins, n)
        latency = [r["mean_decision_latency_ms"] for r in games if r.get("mean_decision_latency_ms") is not None]
        mean = lambda values: round(sum(values) / len(values), 3) if values else ""
        problem = errors.get(level, {})
        problem = problem if isinstance(problem, dict) else {"errors": problem}
        settings = [r.get("policy_config") or {} for r in games]
        unique = lambda key: "|".join(sorted({str(s[key]) for s in settings if s.get(key) is not None}))
        tokens = [s["mean_prompt_tokens"] for s in settings if s.get("mean_prompt_tokens")]
        want = planned.get(level, "")
        rows.append({
            "policy": label, "cpu_level": level, "games": n, "wins": wins, "losses": sum(r["winner"] == "cpu" for r in games),
            "draws": sum(r["winner"] == "draw" for r in games), "win_rate": round(wins / n, 4) if n else "", "wilson_low": round(low, 4) if n else "",
            "wilson_high": round(high, 4) if n else "", "mean_stock_difference": mean([r["stock_difference"] for r in games]),
            "mean_frames": mean([r["frames"] for r in games]), "timeouts": sum(r["end_reason"] == "time" for r in games),
            "self_destructs": sum(r["self_destructs"] for r in games), "policy_failures": sum(r["policy_failures"] for r in games),
            "decisions": sum(r["decisions"] for r in games), "mean_decision_latency_ms": mean(latency),
            "input_mismatches": sum(r["input_check"]["mismatched"] for r in everything), "errors": problem.get("errors", 0),
            "wall_timeouts": problem.get("wall_timeouts", 0), "excluded_games": len(everything) - n, "distinct_games": len({outcome_key(r) for r in games}),
            "planned": want, "complete": "" if want == "" else int(n >= want), "sample": unique("sample"), "temperature": unique("temperature"),
            "prompt": unique("prompt_sha256"), "mean_prompt_tokens": mean(tokens),
        })
    return rows


def write_summary(directory, label, args=None, tag=None, planned=None):
    results = load_results(directory, args, tag)
    rate = args.max_policy_failure_rate if args is not None else 0.01
    rows = summarize(results, label, load_errors(directory, {r["game_id"] for r in results}), planned, rate)
    path = Path(directory, "summary.csv")
    scratch = path.with_name(path.name + ".tmp")
    with open(scratch, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(scratch, path)
    return rows


def kill_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_command(command, log_path, timeout, env=None):
    """Run one game in its own process group; on timeout kill the whole group. Returns (exit code or None, seconds)."""
    started = time.time()
    with open(log_path, "ab") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        ACTIVE.add(process)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            kill_group(process)
            process.wait()
            ACTIVE.discard(process)
    return code, time.time() - started


ACTIVE = set()


def game_command(args, job, slot, directory, tag=None):
    instance = "auto" if args.first_instance is None else str(args.first_instance + slot)
    command = [args.python, str(ROOT / "play.py"), "--policy", args.policy, "--policy-label", args.label, "--cpu-level", str(job["level"]),
               "--cpu-character", args.cpu_character, "--stage", args.stage, "--stocks", str(args.stocks), "--timer-minutes", str(args.timer_minutes),
               "--decide-every", str(args.decide_every), "--delay", str(args.delay), "--seed", str(job["seed"]), "--game-id", job["id"],
               "--instance", instance, "--instance-dir", str(Path(directory, "inst", job["id"])),
               "--result", str(Path(directory, "results", f"{job['id']}.json")), "--iso", args.iso, "--dolphin", args.dolphin, "--die-with-parent",
               "--input-log", args.input_log,
               "--max-policy-failure-rate", str(args.max_policy_failure_rate), "--max-consecutive-policy-failures", str(args.max_consecutive_policy_failures)]
    if tag:
        command += ["--run-tag", tag]
    if args.repress != "off":
        command += ["--repress", args.repress]
    if args.metrics:
        command.append("--metrics")
    if args.dump_decisions:
        command += ["--dump-decisions", str(Path(directory, "decisions", f"{job['id']}.jsonl"))]
    for pair in args.policy_arg or ():
        command += ["--policy-arg", pair]
    for extra in args.extra_site or ():
        command += ["--extra-site", extra]
    for flag in ("fake", "allow_delay_mismatch"):
        if getattr(args, flag):
            command.append("--" + flag.replace("_", "-"))
    if not args.strict_inputs:
        command.append("--no-strict-inputs")
    if args.opponent != "cpu":
        at = command.index("--cpu-level")
        del command[at:at + 2]
        command += ["--opponent", args.opponent, "--opponent-threads", str(args.opponent_threads)]
        if args.opponent.startswith("hal:"):
            command += ["--hal-profile", args.hal_profile]
            if args.hal_identity is not None:
                command += ["--hal-identity", args.hal_identity]
            if args.hal_return is not None:
                command += ["--hal-return", str(args.hal_return)]
    if args.self_cpu_level:
        command += ["--self-cpu-level", str(args.self_cpu_level), "--self-character", args.self_character]
    return command


def game_timeout(args):
    """Wall limit for one game: the given value, or the worst case of every decision of a full-length game taking its whole time allowance."""
    if args.game_timeout > 0:
        return args.game_timeout
    options = policy_options(args.policy_arg)
    per_decision = 2 * float(options.get("timeout", 5.0)) if args.policy in ("baseten", "platform") else float(options.get("latency_ms", 0)) / 1000 + 0.05
    if args.opponent.startswith("hal:"):
        per_decision += 0.25 * args.decide_every
    frames = args.timer_minutes * 3600 + 124
    return BOOT_MARGIN_S + frames / 60 + frames / args.decide_every * per_decision


def is_transient(code, error_path):
    """A launch failure worth one more try in the same run: emulator setup, or the emulator dropping its connection."""
    if code == EXIT_SETUP:
        return True
    try:
        return "EnetDisconnected" in json.loads(Path(error_path).read_text()).get("error", "")
    except (OSError, ValueError):
        return False


def say(line):
    print(line, flush=True)


def run_grid(args, runner=run_command, command_for=game_command, out=say):
    directory = Path(args.out_dir, args.label)
    for sub in ("results", "logs", "inst"):
        Path(directory, sub).mkdir(parents=True, exist_ok=True)
    jobs = plan(args.levels, args.games, args.seed)
    config = run_config(args)
    tag = config_tag(config)
    check_config_file(directory, config, args.force_new_config, out)
    planned = {level: args.games for level in args.levels}
    done = {r["game_id"] for r in load_results(directory, args, tag)}
    todo = sorted((job for job in jobs if job["id"] not in done), key=lambda job: (job["n"], job["level"]))
    limit = game_timeout(args)
    out(f"{args.label}: {len(jobs)} games planned, {len(jobs) - len(todo)} already have results, {len(todo)} to run with {args.workers} workers -> {directory}")
    out(f"run tag {tag}, wall limit per game {limit:.0f} s ({'given' if args.game_timeout > 0 else 'worst case of a full-length game'})")
    slots = queue.Queue()
    for slot in range(args.workers):
        slots.put(slot)
    failed, lock, finished = {}, threading.Lock(), [0]
    stop = threading.Event()
    env = {**os.environ, "TMPDIR": os.environ.get("TMPDIR", TMP), "PYTHONDONTWRITEBYTECODE": "1"}

    def one(job):
        if stop.is_set():
            return
        slot = slots.get()
        try:
            result_path = Path(directory, "results", f"{job['id']}.json")
            error_path = result_path.with_name(result_path.stem + ".error.json")
            expected = expected_fields(args, job["level"], job["n"], tag)
            seconds, attempts = 0.0, 0
            while True:
                attempts += 1
                code, spent = runner(command_for(args, job, slot, directory, tag), Path(directory, "logs", f"{job['id']}.log"), limit, env)
                seconds += spent
                row = read_result(result_path)
                ok = row is not None and result_matches(row, expected)
                if ok or stop.is_set() or attempts > args.retries or not is_transient(code, error_path):
                    break
                stop.wait(2.0)
            if ok:
                error_path.unlink(missing_ok=True)
            else:
                reason = "timeout" if code is None else f"exit code {code}"
                if code is None or not error_path.is_file():
                    error_path.write_text(json.dumps({"game_id": job["id"], "error": reason, "seconds": round(seconds, 1)}) + "\n")
            if not args.keep_instance_dirs:
                home = Path(directory, "inst", job["id"], "User")
                if home.is_dir():
                    shutil.rmtree(home, ignore_errors=True)
            with lock:
                finished[0] += 1
                if not ok:
                    failed[job["level"]] = failed.get(job["level"], 0) + 1
                tries = f", {attempts} attempts" if attempts > 1 else ""
                out(f"[{finished[0]}/{len(todo)}] {job['id']} {'ok' if ok else 'FAILED (' + reason + ')'} in {seconds:.0f} s{tries}")
                if finished[0] % 10 == 0:
                    write_summary(directory, args.label, args, tag, planned)
        finally:
            slots.put(slot)

    def on_signal(number, _frame):
        stop.set()
        for process in list(ACTIVE):
            kill_group(process)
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
        for process in list(ACTIVE):
            kill_group(process)
        for number, handler in previous.items():
            signal.signal(number, handler)
        rows = write_summary(directory, args.label, args, tag, planned)
    out(f"summary: {Path(directory, 'summary.csv')}")
    for row in rows:
        notes = [f"errors {row['errors']}"]
        if row["wall_timeouts"]:
            notes.append(f"{row['wall_timeouts']} hit the wall limit")
        if row["excluded_games"]:
            notes.append(f"{row['excluded_games']} finished games excluded (policy failures or input mismatches)")
        if row["games"] and row["distinct_games"] < row["games"]:
            notes.append(f"only {row['distinct_games']} distinct outcomes")
        if row["complete"] == 0:
            notes.append(f"INCOMPLETE, {row['games']} of {row['planned']} games")
        out(f"  level {row['cpu_level']}: {row['wins']}/{row['games']} wins, win rate {row['win_rate']} [{row['wilson_low']}, {row['wilson_high']}], "
            f"mean stock difference {row['mean_stock_difference']}, {', '.join(notes)}")
    return {"planned": len(jobs), "skipped": len(jobs) - len(todo), "ran": len(todo), "failed": sum(failed.values()), "rows": rows}


def parse_levels(text):
    levels = set()
    for part in text.split(","):
        first, _, last = part.partition("-")
        levels.update(range(int(first), int(last or first) + 1))
    if not levels or min(levels) < 1 or max(levels) > 9:
        raise argparse.ArgumentTypeError("levels must be within 1-9, for example 1-9 or 1,3,9")
    return sorted(levels)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", required=True, help="random, neutral, replay, baseten or platform")
    p.add_argument("--policy-arg", action="append", metavar="KEY=VALUE", help="passed through to play.py, repeatable")
    p.add_argument("--label", help="name of this policy in results and plots; default is the policy name")
    p.add_argument("--games", "-n", type=int, default=20, help="games per CPU level")
    p.add_argument("--levels", type=parse_levels, default=list(range(1, 10)), help="subset such as 1-9 or 1,5,9")
    p.add_argument("--workers", "-w", type=int, default=16)
    p.add_argument("--cpu-character", default="FOX")
    p.add_argument("--stage", default="BATTLEFIELD")
    p.add_argument("--stocks", type=int, default=2)
    p.add_argument("--timer-minutes", type=float, default=8.0)
    p.add_argument("--decide-every", type=int, default=1)
    p.add_argument("--delay", type=int, default=9)
    p.add_argument("--allow-delay-mismatch", action="store_true")
    p.add_argument("--strict-inputs", action=argparse.BooleanOptionalAction, default=True, help="a game that consumes an input other than the scheduled one is an error")
    p.add_argument("--input-log", choices=("game", "choices"), default="game", help="see play.py")
    p.add_argument("--max-policy-failure-rate", type=float, default=0.01, help="a game with more failed decisions than this share is an error and is rerun")
    p.add_argument("--max-consecutive-policy-failures", type=int, default=30)
    p.add_argument("--seed", type=int, default=0, help="base seed; each game's seed sets its policy draws and its emulator clock")
    p.add_argument("--out-dir", default=os.path.join(RUNS, "grid"), help="results go to <out-dir>/<label>/")
    p.add_argument("--game-timeout", type=float, default=0.0, help="seconds before a game and its emulator are killed; 0 derives the worst case from the policy timeout")
    p.add_argument("--retries", type=int, default=2, help="extra attempts in the same run for a game whose emulator failed to start or dropped")
    p.add_argument("--first-instance", type=int, default=None, help="fixed emulator ports: workers use instance indexes from this one; default takes free ports")
    p.add_argument("--force-new-config", action="store_true", help="continue under a label whose config.json differs; old results are replaced")
    p.add_argument("--keep-instance-dirs", action="store_true", help="keep each game's Dolphin user directory (replays are always kept)")
    p.add_argument("--iso", default=ISO)
    p.add_argument("--dolphin", default="primary")
    p.add_argument("--python", default=PYTHON if os.path.exists(PYTHON) else sys.executable)
    p.add_argument("--extra-site", action="append")
    p.add_argument("--fake", action="store_true", help="scripted games with no emulator and no disc image")
    p.add_argument("--repress", choices=("off", "pulse", "hands"), default="off", help="see play.py; off holds a repeated press as before")
    p.add_argument("--metrics", action="store_true", help="add play metrics to every result, see play.py")
    p.add_argument("--dump-decisions", action="store_true", help="each game writes <label>/decisions/<game>.jsonl, see play.py; not part of the settings")
    p.add_argument("--opponent", default="cpu", help="cpu, phillip:<model> or hal:<bundle> to play every game against Phillip or HAL; results then have CPU level 0 and --levels is ignored")
    p.add_argument("--opponent-threads", type=int, default=2, help="onnxruntime threads per Phillip opponent, torch threads per HAL opponent")
    p.add_argument("--hal-profile", default="ranked", help="HAL profile (timing, identity, return target), see README.md; part of the settings")
    p.add_argument("--hal-identity", default=None, help="override the profile's HAL identity; part of the settings")
    p.add_argument("--hal-return", type=float, default=None, help="override the profile's HAL return target; part of the settings")
    p.add_argument("--self-cpu-level", type=int, default=0, choices=range(0, 10), help="1-9 makes port 1 a built-in CPU (opponent checks, see play.py); part of the settings")
    p.add_argument("--self-character", default="CPTFALCON", help="port 1's character with --self-cpu-level")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.label = args.label or args.policy
    if args.opponent != "cpu":
        sys.path.insert(0, str(ROOT))
        from opponent import HAL_PROFILES, opponent_files, parse_opponent, phillip_model_path
        try:
            kind, model = parse_opponent(args.opponent)
        except ValueError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return EXIT_CONFIG
        if kind == "phillip" and not os.path.isfile(phillip_model_path(model)):
            print(f"ERROR: Phillip model not found at {phillip_model_path(model)}; see PHILLIP.md", file=sys.stderr)
            return EXIT_CONFIG
        if kind == "hal":
            missing = [path for path in opponent_files(args.opponent) if not os.path.isfile(path)]
            if missing or args.hal_profile not in HAL_PROFILES:
                print(f"ERROR: HAL needs {missing} and a profile in {HAL_PROFILES}, got {args.hal_profile!r}; see README.md", file=sys.stderr)
                return EXIT_CONFIG
        args.levels = [0]
    if not args.fake:
        sys.path.insert(0, str(ROOT))
        import check_iso
        try:
            check_iso.require_iso(args.iso)
        except check_iso.IsoError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return error.code
    try:
        if args.policy in ("baseten", "platform"):
            sys.path.insert(0, str(ROOT))
            from policy import PromptSpec, truthy
            options = policy_options(args.policy_arg)
            PromptSpec.load(options.get("tasks"), allow_placeholder=truthy(options.get("allow_placeholder", "0")))
        summary = run_grid(args)
    except (ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return EXIT_CONFIG
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
