"""Play one one-stock episode against the CPU and capture every decision with its probabilities, for outcome training."""
import argparse
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import signal
import sys
import time
import traceback
import zlib
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for entry in (str(ROOT / "rl"), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import play  # noqa: E402
import spec as spec_module  # noqa: E402
from actions import ActionTable  # noqa: E402
from policy import PromptSpec, make_policy, sha256_text  # noqa: E402
from state import frame_record  # noqa: E402

FORMAT = "smash-rl-episode/1"
FRAME_CAP = 7200
DECIDE_EVERY = (1, 2, 3, 6)
PERCENT_SCALE, PERCENT_CLIP = 200.0, 0.5
HASH_CHARS = 16
MODEL_JOIN = "\n\n"
PROBABILITY_TOLERANCE = 1e-4


def terminal_reward(self_lost, cpu_lost, self_percent, cpu_percent):
    """Stock difference plus clipped percent difference, scaled to 0..1, with its two terms."""
    stock_term = float(cpu_lost - self_lost)
    percent_term = max(-PERCENT_CLIP, min(PERCENT_CLIP, (float(cpu_percent) - float(self_percent)) / PERCENT_SCALE))
    raw = stock_term + percent_term
    return {"reward": (raw + 1 + PERCENT_CLIP) / (2 * (1 + PERCENT_CLIP)), "raw": raw, "stock_term": stock_term, "percent_term": percent_term}


def checksum(fields):
    return zlib.crc32(repr(sorted((key, float(value)) for key, value in fields.items())).encode())


class FrameTap:
    """Console proxy that records stocks and percents of every in-game frame and, when asked, a checksum of each player's frame data."""

    def __init__(self, console, spec, trace=False):
        import melee
        self._console, self._spec, self._trace = console, spec, trace
        self._in_game = (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH)
        self.frames, self.stocks, self.percents = [], [], []
        self.trace = {"self": [], "cpu": [], "cpu_inputs": []}

    def __getattr__(self, name):
        return getattr(self._console, name)

    def step(self):
        gamestate = self._console.step()
        if gamestate is None or gamestate.menu_state not in self._in_game or not {1, 2} <= set(gamestate.players):
            return gamestate
        me, them = gamestate.players[1], gamestate.players[2]
        self.frames.append(int(gamestate.frame))
        self.stocks.append((int(me.stock), int(them.stock)))
        self.percents.append((float(me.percent), float(them.percent)))
        if self._trace:
            record = frame_record(gamestate, self._spec)
            self.trace["self"].append(checksum(record["post"][0]))
            self.trace["cpu"].append(checksum(record["post"][1]))
            self.trace["cpu_inputs"].append(checksum(record["pre"][1]))
        return gamestate

    def index_of(self, frame):
        """Position of the last recorded frame at or before `frame`."""
        for index in range(len(self.frames) - 1, -1, -1):
            if self.frames[index] <= frame:
                return index
        raise ValueError(f"no in-game frame at or before {frame} was recorded")


class ClientTap:
    """Proxy of an API client that reports the body of every post before passing it on."""

    def __init__(self, client, on_post):
        self._client, self._on_post = client, on_post

    def __getattr__(self, name):
        return getattr(self._client, name)

    def post(self, path, *args, **kwargs):
        self._on_post(path, kwargs.get("body"))
        return self._client.post(path, *args, **kwargs)


def sent_record(text, choices, tokens=None):
    """Hash of the text and of the choice list that left for the model, and the prompt length in tokens when the policy renders tokens itself."""
    return {"hash": input_hash(text), "choices": sha256_text(json.dumps([list(pair) for pair in choices]))[:HASH_CHARS], "tokens": tokens}


class CapturePolicy:
    """Wraps a policy and keeps the state, probabilities, choice and failure flag of every decision, and what was actually sent to the model."""

    def __init__(self, inner):
        self.inner = inner
        self.records = []
        self.taps = False
        self._sent = None
        own = getattr(inner, "__dict__", {})
        renderer, client = own.get("renderer"), own.get("client")
        if callable(renderer):
            def render(text, choices):
                prefix, choice_tokens = renderer(text, choices)
                self._sent = sent_record(text, choices, len(prefix))
                return prefix, choice_tokens
            inner.renderer, self.taps = render, True
        elif getattr(inner, "name", None) == "platform" and hasattr(client, "post"):
            def on_post(path, body):
                if path == "/v1/decisions" and body:
                    question = body["questions"][0]
                    self._sent = sent_record(body["input"] + MODEL_JOIN + question["instructions"], [(c["value"], c["description"]) for c in question["choices"]])
            inner.client, self.taps = ClientTap(client, on_post), True

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def act(self, state, actions):
        failures, retries = self.inner.failures, self.inner.retries
        self._sent = None
        name, probabilities = self.inner.act(state, actions)
        ordered = None
        if probabilities is not None:
            try:
                ordered = [float(probabilities[action]) for action in actions]
            except (KeyError, TypeError, ValueError):
                ordered = None
        self.records.append({"state": state, "probabilities": ordered, "returned": name, "fallback": self.inner.failures > failures,
                             "retried": self.inner.retries > retries, "sent": self._sent})
        return name, probabilities


def prompt_record(prompt, actions):
    """Everything needed to rebuild the text of any decision from its state object."""
    source = Path(prompt.source)
    return {
        "source": prompt.source, "file_sha256": hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None,
        "rules": prompt.rules, "instructions": prompt.instructions, "rules_sha256": sha256_text(prompt.rules),
        "instructions_sha256": sha256_text(prompt.instructions), "compact_json": prompt.compact_json, "facts": bool(prompt.facts),
        "choices": [list(pair) for pair in prompt.choices(actions)], "model_join": MODEL_JOIN, "is_placeholder": prompt.source == "builtin-default",
        **({"facts_version": prompt.describe().get("prompt_facts")} if prompt.facts else {}),
        **({"held_fact": prompt.describe().get("prompt_held_fact")} if getattr(prompt, "held_fact", False) else {}),
    }


def prompt_from_record(record):
    return PromptSpec(rules=record["rules"], instructions=record["instructions"], compact_json=record["compact_json"], source=record["source"],
                      descriptions={value: description for value, description in record["choices"]}, facts=record["facts"], held_fact=bool(record.get("held_fact")))


def input_hash(text):
    return sha256_text(text)[:HASH_CHARS]


def decision_input(episode, index, prompt=None):
    """The task input text of one captured decision: rules, state marker, state JSON and the optional facts line."""
    prompt = prompt or prompt_from_record(episode["prompt"])
    return prompt.input_text(episode["decisions"][index]["s"])


def model_text(episode, index, prompt=None):
    """The text the node policy renders for the model: the input, a blank line, the instructions."""
    return decision_input(episode, index, prompt) + episode["prompt"]["model_join"] + episode["prompt"]["instructions"]


def verify_prompts(episode):
    """Indexes of decisions whose rebuilt text does not hash to the stored input hash or, where it was captured, to the hash of the text that was sent."""
    prompt = prompt_from_record(episode["prompt"])
    tail = episode["prompt"]["model_join"] + episode["prompt"]["instructions"]
    bad = []
    for index, decision in enumerate(episode["decisions"]):
        text = prompt.input_text(decision["s"])
        if input_hash(text) != decision["h"] or ("m" in decision and input_hash(text + tail) != decision["m"]):
            bad.append(index)
    return bad


def episode_config(cpu_level, cpu_character, stage, emulator_seed, decide_every=3, frame_cap=FRAME_CAP, policy="random", policy_options=None,
                   episode_id="episode", delay=9, drain_frames=0, strict_inputs=True, max_consecutive_policy_failures=30, repress="off", opponent="cpu"):
    """GameConfig of a one-stock episode; the policy failure rate limit is off so that a failed decision marks the episode instead of losing it."""
    if decide_every not in DECIDE_EVERY:
        raise play.GameError(f"decide_every must be one of {DECIDE_EVERY}", play.EXIT_CONFIG)
    if frame_cap < 1:
        raise play.GameError("frame_cap must be positive", play.EXIT_CONFIG)
    if (opponent == "cpu" and not 1 <= cpu_level <= 9) or (opponent != "cpu" and cpu_level != 0):
        raise play.GameError("CPU opponents require level 1-9; controller opponents require level 0", play.EXIT_CONFIG)
    return play.GameConfig(cpu_level=cpu_level, cpu_character=cpu_character, stage=stage, stocks=1, timer_minutes=frame_cap / play.FRAMES_PER_MINUTE,
                           decide_every=decide_every, delay=delay, seed=emulator_seed, strict_inputs=strict_inputs, max_policy_failure_rate=-1.0,
                           max_consecutive_policy_failures=max_consecutive_policy_failures, policy=policy, policy_label=policy,
                           policy_options=dict(policy_options or {}), game_id=episode_id, drain_frames=drain_frames, repress=repress, opponent=opponent)


def unusable_reasons(result, records, applied, actions, expected_sent=None, tapped=False):
    """Why an episode must not be trained on; empty when every decision was sampled from captured probabilities of the text the episode file rebuilds."""
    reasons = []
    if not records:
        reasons.append("no_decisions")
    if any(record["fallback"] for record in records) or result["policy_failures"]:
        reasons.append("policy_fallback")
    if result["invalid_actions"] or any(record["returned"] != name for record, name in zip(records, applied)):
        reasons.append("invalid_action")
    if any(record["probabilities"] is None and not record["fallback"] for record in records):
        reasons.append("no_probabilities")
    if any(record["probabilities"] is not None and (len(record["probabilities"]) != len(actions) or min(record["probabilities"]) < 0
                                                    or not all(math.isfinite(p) for p in record["probabilities"])
                                                    or not math.isclose(sum(record["probabilities"]), 1, abs_tol=PROBABILITY_TOLERANCE))
           for record in records):
        reasons.append("bad_probabilities")
    if result["input_check"]["mismatched"]:
        reasons.append("input_mismatch")
    sent = [(record.get("sent"), record["fallback"]) for record in records]
    if tapped and any(got is None and not fallback for got, fallback in sent):
        reasons.append("sent_text_missing")
    if expected_sent is not None and any(got is not None and (got["hash"], got["choices"]) != want for (got, _), want in zip(sent, expected_sent)):
        reasons.append("sent_text_mismatch")
    config = result.get("policy_config") or {}
    if config.get("sample") is False or config.get("temperature") not in (None, 1, 1.0):
        reasons.append("not_sampled_from_q")
    return reasons


def build_episode(result, capture, applied, tap, prompt, actions, cfg, policy_seed, frame_cap, episode_id=None, extra=None):
    """Assemble the episode record from a finished game, the captured decisions and the per-frame tap."""
    records = capture.records
    if len(records) != len(applied):
        raise play.GameError(f"{len(records)} decisions were captured but {len(applied)} were applied")
    end = result["frames"]
    last = tap.index_of(end)
    before = last - 1 if result["end_reason"] == "stocks" and last > 0 else last
    self_percent, cpu_percent = tap.percents[before]
    self_lost, cpu_lost = result["self"]["stocks_lost"], result["cpu"]["stocks_lost"]
    reward = terminal_reward(self_lost, cpu_lost, self_percent, cpu_percent)
    reward.update(
        win=cpu_lost > self_lost, loss=self_lost > cpu_lost, simultaneous=bool(self_lost and cpu_lost), self_stocks_lost=self_lost, cpu_stocks_lost=cpu_lost,
        self_percent=round(self_percent, 2), cpu_percent=round(cpu_percent, 2), percent_frame=tap.frames[before],
        self_percent_final=round(tap.percents[last][0], 2), cpu_percent_final=round(tap.percents[last][1], 2),
        self_destruct=bool(result["self_destructs"]), cpu_self_destruct=bool(result["cpu_self_destructs"]), frames=end,
        cap_hit=result["end_reason"] == "time", end_reason=result["end_reason"], frame_cap=frame_cap,
    )
    index = {name: number for number, name in enumerate(actions)}
    decisions, expected_sent = [], []
    choices_hash = sent_record("", prompt.choices(actions))["choices"]
    for record, (frame, name) in zip(records, applied):
        text = prompt.input_text(record["state"])
        sent = record.get("sent")
        expected_sent.append((input_hash(text + MODEL_JOIN + prompt.instructions), choices_hash))
        decisions.append({"f": frame, "a": index.get(name, -1), "q": record["probabilities"], "fb": int(record["fallback"]), "rt": int(record["retried"]),
                          "h": input_hash(text), **({"m": sent["hash"], "n": sent["tokens"]} if sent else {}), "s": record["state"]})
    reasons = unusable_reasons(result, records, [name for _, name in applied], actions, expected_sent, capture.taps)
    summary = {key: result[key] for key in ("winner", "end_reason", "frames", "decisions", "decide_every", "delay", "input_offset", "policy_failures", "policy_retries",
                                            "policy_last_error", "invalid_actions", "input_check", "self_destructs", "cpu_self_destructs", "menu_frames",
                                            "mean_decision_latency_ms", "p50_decision_latency_ms", "p95_decision_latency_ms", "wall_time_s", "frames_per_second",
                                            "frame_gaps", "frames_without_raw_fields", "self", "cpu", "dataset")}
    episode = {
        "format": FORMAT, "episode_id": episode_id or cfg.game_id,
        "task": {"cpu_level": cfg.cpu_level, "cpu_character": cfg.cpu_character, "stage": cfg.stage, "emulator_seed": cfg.seed, "stocks": 1,
                 "decide_every": cfg.decide_every, "delay": cfg.delay, "frame_cap": frame_cap, **({"repress": cfg.repress} if cfg.repress != "off" else {})},
        "policy": {"kind": cfg.policy, "seed": policy_seed, "options": play.public_options(cfg.policy_options), "config": result.get("policy_config") or {}},
        "prompt": prompt_record(prompt, actions), "actions": list(actions), "reward": reward, "usable": not reasons, "unusable_reasons": reasons,
        "result": summary, "first_frame": tap.frames[0], "decisions": decisions,
    }
    if cfg.opponent != "cpu":
        episode["task"]["opponent"] = cfg.opponent
        summary.update(opponent=result["opponent"], opponent_config=result["opponent_config"])
    if tap._trace:
        episode["frame_trace"] = {"first_frame": tap.frames[0], **{key: values[:last + 1] for key, values in tap.trace.items()}}
    if extra:
        episode.update(extra)
    return episode


def run_episode(console, bot, cpu, policy, cfg, policy_seed, prompt=None, menu=None, spec=None, table=None, heartbeat=None, log=None, frame_trace=False,
                frame_cap=None, episode_id=None, extra=None, opponent=None):
    """Play one episode on a connected console and return the episode record."""
    spec = spec or spec_module.load()
    table = table or ActionTable(spec)
    prompt = prompt or getattr(policy, "prompt", None) or PromptSpec()
    capture, tap, applied = CapturePolicy(policy), FrameTap(console, spec, frame_trace), []
    result = play.play_game(tap, bot, cpu, capture, cfg, menu=menu, spec=spec, table=table, heartbeat=heartbeat, log=log,
                            on_decision=lambda frame, state, name: applied.append((frame, name)), opponent=opponent)
    cap = frame_cap if frame_cap is not None else int(round(cfg.timer_minutes * play.FRAMES_PER_MINUTE))
    return build_episode(result, capture, applied, tap, prompt, table.names, cfg, policy_seed, cap, episode_id, extra)


def dump_episode(episode):
    """Compact gzip bytes of an episode, the same bytes for the same content."""
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0, compresslevel=6) as handle:
        handle.write(json.dumps(episode, separators=(",", ":"), allow_nan=False).encode())
    return buffer.getvalue()


def write_episode(path, episode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dump_episode(episode)
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_bytes(data)
    os.replace(scratch, path)
    return hashlib.sha256(data).hexdigest(), len(data)


def read_episode(path, states=True):
    with gzip.open(path, "rt") as handle:
        episode = json.load(handle)
    if episode.get("format") != FORMAT:
        raise ValueError(f"{path}: format {episode.get('format')!r}, expected {FORMAT}")
    if not states:
        for decision in episode["decisions"]:
            decision.pop("s", None)
    return episode


def result_row(episode, sha256, size, path, run_tag=None, started=None, fake=None):
    """The small per-episode result written next to the episode file; it has the fields run_grid.read_result expects."""
    task, reward, summary = episode["task"], episode["reward"], episode["result"]
    row = {"game_id": episode["episode_id"], "episode_id": episode["episode_id"], "winner": summary["winner"], "win": reward["win"], **task,
           "seed": task["emulator_seed"], "policy_seed": episode["policy"]["seed"], "policy": episode["policy"]["kind"], "reward": reward,
           "usable": episode["usable"], "unusable_reasons": episode["unusable_reasons"], "decisions": summary["decisions"], "frames": summary["frames"],
           "end_reason": summary["end_reason"], "policy_failures": summary["policy_failures"], "policy_retries": summary["policy_retries"],
           "mean_decision_latency_ms": summary["mean_decision_latency_ms"], "wall_time_s": summary["wall_time_s"], "menu_frames": summary["menu_frames"],
           "input_check": summary["input_check"], "prompt_sha256": sha256_text(episode["prompt"]["rules"] + "\0" + episode["prompt"]["instructions"])[:16],
           "episode_file": str(path), "episode_sha256": sha256, "episode_bytes": size}
    if run_tag:
        row["run_tag"] = run_tag
    if started:
        row["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started))
    if fake:
        row["fake"] = fake
    return row


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", default="random", help="random, neutral, replay, baseten or platform")
    p.add_argument("--policy-arg", action="append", metavar="KEY=VALUE", help="policy option, repeatable, as for play.py")
    p.add_argument("--prompt", help="tasks file with the prompt wording, for policies that do not load one themselves")
    p.add_argument("--cpu-level", type=int, default=4, choices=range(0, 10))
    p.add_argument("--opponent", default="cpu")
    p.add_argument("--opponent-threads", type=int, default=1)
    p.add_argument("--cpu-character", default="FOX")
    p.add_argument("--stage", default="BATTLEFIELD")
    p.add_argument("--emulator-seed", type=int, default=0, help="sets the emulator clock, which seeds the game's random numbers")
    p.add_argument("--policy-seed", type=int, default=0, help="seeds the policy's sampling only")
    p.add_argument("--decide-every", type=int, default=1, choices=DECIDE_EVERY, help="ask the policy every k frames and hold its action in between")
    p.add_argument("--frame-cap", type=int, default=FRAME_CAP, help="the episode ends at this frame when no stock was lost")
    p.add_argument("--delay", type=int, default=9)
    p.add_argument("--strict-inputs", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-consecutive-policy-failures", type=int, default=30)
    p.add_argument("--episode-id", default="episode")
    p.add_argument("--out-dir", default=os.path.join(play.RUNS, "rl-single"), help="episodes/, results/ and inst/ are created here")
    p.add_argument("--out", help="episode file; default <out-dir>/episodes/<episode-id>.json.gz")
    p.add_argument("--result", help="result JSON; default <out-dir>/results/<episode-id>.json")
    p.add_argument("--instance", type=play.instance_arg, default=None)
    p.add_argument("--instance-dir", help="private emulator directory; default <out-dir>/inst/<episode-id>")
    p.add_argument("--keep-replay", action="store_true", help="keep the emulator directory with the replay and step 120 extra frames so the file is complete")
    p.add_argument("--frame-trace", action="store_true", help="store a checksum of each player's frame data for every frame, for determinism checks")
    p.add_argument("--run-tag", default="")
    p.add_argument("--die-with-parent", action="store_true")
    p.add_argument("--iso", default=play.ISO)
    p.add_argument("--dolphin", default="primary")
    p.add_argument("--stall-timeout", type=float, default=300.0)
    p.add_argument("--extra-site", action="append")
    p.add_argument("--fake", action="store_true", help="the harness's scripted game, no emulator; the outcome depends only on level and emulator seed")
    p.add_argument("--toy", action="store_true", help="scripted game whose damage depends on the inputs it consumed, no emulator")
    p.add_argument("--repress", choices=("off", "pulse", "hands"), default="off", help="see play.py; off holds a repeated press as before")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    for extra in args.extra_site or ():
        sys.path.append(extra)
    out_dir = Path(args.out_dir)
    episode_path = Path(args.out) if args.out else out_dir / "episodes" / f"{args.episode_id}.json.gz"
    result_path = Path(args.result) if args.result else out_dir / "results" / f"{args.episode_id}.json"
    error_path = result_path.with_name(result_path.stem + ".error.json")
    instance_dir = Path(args.instance_dir) if args.instance_dir else out_dir / "inst" / args.episode_id
    parent = os.getppid()
    if args.die_with_parent:
        play.LIBC.prctl(1, signal.SIGTERM)

    def log(message):
        print(f"[{time.strftime('%H:%M:%S')}] {args.episode_id}: {message}", flush=True)

    def on_signal(number, _frame):
        raise SystemExit(128 + number)

    previous = {number: signal.signal(number, on_signal) for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    policy = session = cfg = opponent = None
    started = time.time()

    def heartbeat(kind):
        if args.die_with_parent and os.getppid() != parent:
            raise SystemExit(128 + signal.SIGTERM)
        if session is not None:
            session.heartbeat(kind)

    try:
        options = play.parse_options(args.policy_arg)
        cfg = episode_config(args.cpu_level, args.cpu_character, args.stage, args.emulator_seed, args.decide_every, args.frame_cap, args.policy, options,
                             args.episode_id, args.delay, 120 if args.keep_replay else 0, args.strict_inputs, args.max_consecutive_policy_failures, args.repress, args.opponent)
        spec = spec_module.load()
        table = ActionTable(spec)
        play.check_config(cfg, spec)
        try:
            policy = make_policy(cfg.policy, seed=args.policy_seed, options=options, neutral=table.neutral)
            prompt = getattr(policy, "prompt", None) or (PromptSpec.load(args.prompt) if args.prompt else PromptSpec())
        except Exception as error:
            raise play.GameError(f"policy setup failed: {type(error).__name__}: {error}", play.EXIT_CONFIG) from error
        if cfg.opponent != "cpu":
            from opponent import HalOpponent, OpponentError, PhillipOpponent, parse_opponent
            try:
                kind, model = parse_opponent(cfg.opponent)
                common = dict(character=play.libmelee_character(cfg.cpu_character, spec).name,
                              seed=cfg.seed, threads=args.opponent_threads,
                              preexec_fn=play.set_parent_death_signal, log=log)
                opponent = (HalOpponent(model, profile="ranked", spec=spec, **common)
                            if kind == "hal" else PhillipOpponent(model, **common))
            except OpponentError as error:
                raise play.GameError(f"opponent setup failed: {error}", play.EXIT_CONFIG) from error
        shared = dict(prompt=prompt, spec=spec, table=table, heartbeat=heartbeat, log=log, frame_trace=args.frame_trace, frame_cap=args.frame_cap, opponent=opponent)
        if args.fake or args.toy:
            if args.toy:
                import toy
                console, bot, cpu = toy.toy_session(cfg)
            else:
                console, bot, cpu = play.fake_session(cfg)
            episode = run_episode(console, bot, cpu, policy, cfg, args.policy_seed, extra={"fake": "toy" if args.toy else "fake"}, **shared)
        else:
            import check_iso
            try:
                check_iso.require_iso(args.iso)
            except check_iso.IsoError as error:
                raise play.GameError(str(error), play.EXIT_ISO) from error
            dolphin = play.DOLPHINS.get(args.dolphin, args.dolphin)
            clock = play.emulator_clock(args.emulator_seed)
            with play.EmulatorSession(instance_dir, args.instance, args.iso, dolphin, stall_timeout=args.stall_timeout, log=log, clock=clock) as session:
                menu = play.LibmeleeMenu(session.bot, session.cpu, cfg, spec)
                extra = {"emulator": {"binary": dolphin, "clock": clock, "port": session.port}}
                episode = run_episode(session.console, session.bot, session.cpu, policy, cfg, args.policy_seed, menu=menu, extra=extra, **shared)
                replay = session.newest_replay()
            if replay is None:
                raise play.GameError("the emulator wrote no replay file, so this process may not have owned the game it watched")
            episode["emulator"]["replay"] = replay if args.keep_replay else None
        sha256, size = write_episode(episode_path, episode)
        play.write_json(result_path, result_row(episode, sha256, size, episode_path, args.run_tag, started, episode.get("fake")))
        error_path.unlink(missing_ok=True)
        reward = episode["reward"]
        log(f"reward {reward['reward']:.4f} ({'win' if reward['win'] else 'loss' if reward['loss'] else 'no stock'}, {reward['end_reason']}) at frame {reward['frames']}: "
            f"self {reward['self_percent']}%, cpu {reward['cpu_percent']}%, {len(episode['decisions'])} decisions, "
            f"{'usable' if episode['usable'] else 'UNUSABLE ' + ','.join(episode['unusable_reasons'])}, {size} bytes -> {episode_path}")
        return play.EXIT_OK
    except BaseException as error:
        if isinstance(error, (play.GameError, SystemExit)) and isinstance(error.code, int):
            code = error.code
        elif isinstance(error, KeyboardInterrupt):
            code = 130
        else:
            code = play.EXIT_ERROR
            traceback.print_exc()
        config = {**asdict(cfg), "policy_options": play.public_options(cfg.policy_options)} if cfg is not None else {}
        if config.get("repress") == "off":
            del config["repress"]
        play.write_json(error_path, {"game_id": args.episode_id, "error": f"{type(error).__name__}: {error}", "exit_code": code, "config": config,
                                     "policy_seed": args.policy_seed, "seconds": round(time.time() - started, 1)})
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return code
    finally:
        if opponent is not None:
            opponent.close()
        if policy is not None:
            policy.close()
        if not args.keep_replay and not (args.fake or args.toy):
            shutil.rmtree(instance_dir, ignore_errors=True)
        for number, handler in previous.items():
            signal.signal(number, handler)


if __name__ == "__main__":
    sys.exit(main())
