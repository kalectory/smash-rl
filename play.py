"""Play one game: Captain Falcon on port 1 driven by a policy with a fixed input delay, against the built-in CPU on port 2."""
import argparse
import atexit
import ctypes
import fcntl
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import spec as spec_module  # noqa: E402
from actions import REPRESS_MODES, ActionTable, ControllerApplier, expected_pre, same_inputs  # noqa: E402
from state import StateBuilder, frame_record, install_tap  # noqa: E402

from paths import ISO, RUNS, TMP, DOLPHIN
DOLPHINS = {"primary": DOLPHIN, "fallback": DOLPHIN}

BASE_PORT = 21441
AUTO_PORTS = range(BASE_PORT + 2000, BASE_PORT + 6000)
LOCK_DIR = os.path.join(RUNS, ".locks")
CLOCK_EPOCH = 946684800
FRAMES_PER_MINUTE = 3600
SELF_DESTRUCT_WINDOW = 300
READY_FRAMES = 12
EXIT_OK, EXIT_ERROR, EXIT_ISO, EXIT_SETUP, EXIT_GAME, EXIT_CONFIG = 0, 1, 2, 3, 4, 5
LIBC = ctypes.CDLL("libc.so.6", use_errno=True)


class GameError(RuntimeError):
    """A game that could not be set up or finished; .code is the process exit code."""

    def __init__(self, message, code=EXIT_GAME):
        super().__init__(message)
        self.code = code


@dataclass
class GameConfig:
    cpu_level: int = 1
    cpu_character: str = "FOX"
    stage: str = "BATTLEFIELD"
    stocks: int = 2
    timer_minutes: float = 8.0
    decide_every: int = 1
    delay: int = 9
    seed: int = 0
    input_offset: int = 1
    first_decision_frame: int = 0
    allow_delay_mismatch: bool = False
    strict_inputs: bool = True
    input_log: str = "game"
    max_policy_failure_rate: float = 0.01
    max_consecutive_policy_failures: int = 30
    max_menu_frames: int = 3600
    policy: str = "random"
    policy_label: str = ""
    policy_options: dict = field(default_factory=dict)
    game_id: str = "game"
    drain_frames: int = 0
    repress: str = "off"
    opponent: str = "cpu"
    self_cpu_level: int = 0
    self_character: str = "CPTFALCON"


def decide_winner(self_stocks, self_percent, cpu_stocks, cpu_percent):
    """More stocks wins, then lower percent, else a draw."""
    if self_stocks != cpu_stocks:
        return "self" if self_stocks > cpu_stocks else "cpu"
    if int(self_percent) != int(cpu_percent):
        return "self" if self_percent < cpu_percent else "cpu"
    return "draw"


def emulator_clock(seed):
    """Emulated real-time clock at boot, which seeds the game's random numbers; one value per seed."""
    return CLOCK_EPOCH + int(seed) % 1_000_000_000


def libmelee_character(name, spec):
    import melee
    if name in melee.Character.__members__:
        return melee.Character[name]
    if name in spec.internal:
        return melee.Character(spec.internal.index(name))
    raise GameError(f"unknown character {name!r}; use a libmelee name such as FOX, MARTH, FALCO, CPTFALCON, ZELDA or a dataset name such as CAPTAIN_FALCON", EXIT_CONFIG)


def check_config(cfg, spec):
    """Reject a game that cannot be set up before any emulator is started."""
    import melee
    if libmelee_character(cfg.cpu_character, spec) is melee.Character.SHEIK:
        raise GameError("the menu helper cannot make a CPU pick Sheik; use ZELDA", EXIT_CONFIG)
    if cfg.stage not in melee.Stage.__members__ or cfg.stage not in spec.stage_geometry:
        raise GameError(f"stage {cfg.stage!r} is not one of {sorted(spec.stage_geometry)}", EXIT_CONFIG)
    if cfg.delay != spec.delay and not cfg.allow_delay_mismatch:
        raise GameError(f"delay {cfg.delay} differs from the training delay {spec.delay}", EXIT_CONFIG)
    if not 1 <= cfg.input_offset <= cfg.delay:
        raise GameError(f"input offset {cfg.input_offset} must be between 1 and the delay {cfg.delay}", EXIT_CONFIG)
    if cfg.decide_every < 1:
        raise GameError("decide_every must be at least 1", EXIT_CONFIG)
    if cfg.input_log not in ("game", "choices"):
        raise GameError("input_log must be game or choices", EXIT_CONFIG)
    if cfg.repress not in REPRESS_MODES:
        raise GameError(f"repress must be one of {REPRESS_MODES}", EXIT_CONFIG)
    if cfg.opponent != "cpu":
        from opponent import parse_opponent
        try:
            parse_opponent(cfg.opponent)
        except ValueError as error:
            raise GameError(str(error), EXIT_CONFIG) from error
        if cfg.cpu_level != 0:
            raise GameError(f"opponent {cfg.opponent} plays from a controller port, so the CPU level must be 0, got {cfg.cpu_level}", EXIT_CONFIG)
    if cfg.self_cpu_level:
        if not 1 <= cfg.self_cpu_level <= 9:
            raise GameError(f"self CPU level must be 1-9, got {cfg.self_cpu_level}", EXIT_CONFIG)
        if libmelee_character(cfg.self_character, spec) is melee.Character.SHEIK:
            raise GameError("the menu helper cannot make a CPU pick Sheik; use ZELDA", EXIT_CONFIG)
        if cfg.policy in ("baseten", "platform"):
            raise GameError("port 1 is a CPU, so no model policy is called; use --policy random or neutral", EXIT_CONFIG)


class LibmeleeMenu:
    """Drives both cursors through character and stage select; the bot port starts the match after the CPU port had time to finish."""

    def __init__(self, bot, cpu, cfg, spec):
        import melee
        self.melee = melee
        self.helper = melee.MenuHelper()
        self.bot, self.cpu = bot, cpu
        self.level = cfg.cpu_level
        check_config(cfg, spec)
        self.character = libmelee_character(cfg.cpu_character, spec)
        self.stage = melee.Stage[cfg.stage]
        self.ready_frames = 0
        self.self_level = cfg.self_cpu_level
        self.self_character = libmelee_character(cfg.self_character, spec) if cfg.self_cpu_level else melee.Character.CPTFALCON

    def cpu_ready(self, gamestate):
        """True once port 2 shows the wanted character as a CPU of the wanted level (level 0: a controller port) with its slider released."""
        m = self.melee
        p = gamestate.players.get(2)
        status = m.enums.ControllerStatus.CONTROLLER_CPU if self.level else m.enums.ControllerStatus.CONTROLLER_HUMAN
        return bool(p and p.controller_status == status and int(p.cpu_level) == self.level and p.character == self.character
                    and p.coin_down and not p.is_holding_cpu_slider)

    def __call__(self, gamestate, menu_frames):
        m = self.melee
        if gamestate.menu_state == m.Menu.CHARACTER_SELECT:
            self.ready_frames = self.ready_frames + 1 if self.cpu_ready(gamestate) else 0
        start = gamestate.menu_state != m.Menu.CHARACTER_SELECT or self.ready_frames >= READY_FRAMES
        self.helper.menu_helper_simple(gamestate, self.bot, self.self_character, self.stage, cpu_level=self.self_level, costume=0, autostart=start, swag=False)
        self.helper.menu_helper_simple(gamestate, self.cpu, self.character, self.stage, cpu_level=self.level, costume=1, autostart=False, swag=False)


def check_setup(gamestate, cfg, spec):
    """Compare the first in-game frame with what was asked for and return the list of differences."""
    problems = []
    if sorted(gamestate.players) != [1, 2]:
        return [f"expected players on ports 1 and 2, got {sorted(gamestate.players)}"]
    bot, cpu = gamestate.players[1], gamestate.players[2]
    want = libmelee_character(cfg.cpu_character, spec)
    if cfg.self_cpu_level:
        mine = libmelee_character(cfg.self_character, spec)
        if bot.character != mine:
            problems.append(f"port 1 is {bot.character.name}, expected {mine.name}")
        if bot.cpu_level != cfg.self_cpu_level:
            problems.append(f"port 1 CPU level is {bot.cpu_level}, expected {cfg.self_cpu_level}")
    elif spec.character_name(int(bot.character.value)) != "CAPTAIN_FALCON":
        problems.append(f"port 1 is {bot.character.name}, expected Captain Falcon")
    if bot.cpu_level != 0 and not cfg.self_cpu_level:
        problems.append(f"port 1 is a level {bot.cpu_level} CPU, expected a controller")
    if cpu.character != want and not {cpu.character.name, want.name} <= {"ZELDA", "SHEIK"}:
        problems.append(f"port 2 is {cpu.character.name}, expected {want.name}")
    if cpu.cpu_level != cfg.cpu_level:
        problems.append(f"port 2 CPU level is {cpu.cpu_level}, expected {cfg.cpu_level}")
    if gamestate.stage.name != cfg.stage:
        problems.append(f"stage is {gamestate.stage.name}, expected {cfg.stage}")
    return problems


def play_game(console, bot, cpu, policy, cfg, menu=None, spec=None, table=None, clock=time.perf_counter, heartbeat=None, log=None, on_decision=None, opponent=None,
              on_probabilities=None):
    """Run the frame loop on an already connected console and return the result dict. With an opponent, port 2 plays its push()/apply() controller instead of the CPU. on_probabilities(frame, name, probabilities) sees each decision with the policy's probabilities, None when it fell back."""
    import melee
    spec = spec or spec_module.load()
    table = table or ActionTable(spec)
    check_config(cfg, spec)
    heartbeat = heartbeat or (lambda kind: None)
    log = log or (lambda message: None)
    names, neutral = table.names, table.neutral
    valid = set(names)
    applier = ControllerApplier(bot, table, cfg.repress)
    builder = StateBuilder(0, 1, spec, cfg.delay)
    logged = {}
    queue = deque([neutral] * (cfg.delay - cfg.input_offset))
    in_flight = deque([table.inputs(neutral)] * (cfg.input_offset - 1), maxlen=max(1, cfg.input_offset - 1))
    scheduled, latencies, trace = {}, [], []
    chosen = deque([neutral] * spec.window, maxlen=spec.window)
    current, started, reason, menu_frames = neutral, False, None, 0
    initial, last = None, None
    checked = mismatched = decisions = invalid = policy_seconds = failed_in_a_row = carried = renamed = 0
    destructs, last_damage = {"self": 0, "cpu": 0}, {"self": None, "cpu": None}
    timer_frames = int(round(cfg.timer_minutes * FRAMES_PER_MINUTE))
    began = clock()
    game_began = None
    while True:
        heartbeat("emulator")
        gamestate = console.step()
        if gamestate is None:
            reason = "stream_ended"
            break
        in_game = gamestate.menu_state in (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH)
        if not started:
            if not in_game:
                menu_frames += 1
                if menu_frames > cfg.max_menu_frames:
                    raise GameError(f"still in menus after {menu_frames} frames (menu {gamestate.menu_state.name})", EXIT_SETUP)
                if menu:
                    menu(gamestate, menu_frames)
                continue
            problems = check_setup(gamestate, cfg, spec)
            if problems:
                raise GameError("game started with the wrong setup: " + "; ".join(problems), EXIT_SETUP)
            started, game_began = True, clock()
            initial = {port: int(gamestate.players[port].stock) for port in (1, 2)}
            if cfg.stocks > min(initial.values()):
                raise GameError(f"asked for {cfg.stocks} stocks but the game gives {initial}", EXIT_SETUP)
            log(f"game started at frame {gamestate.frame} after {menu_frames} menu frames, stocks {initial}")
        elif not in_game:
            reason = "game_end"
            break
        if gamestate.menu_state == melee.Menu.SUDDEN_DEATH:
            reason = "time"
            break
        frame = int(gamestate.frame)
        consumed = builder.push(frame_record(gamestate, spec), logged.pop(frame, None)) if cfg.repress != "off" else builder.push(frame_record(gamestate, spec))
        air = builder.air()[1]
        if cfg.repress != "off":
            applier.observe(builder.action())
        want = scheduled.pop(frame, None)
        if want is not None:
            checked += 1
            renamed += want[0] != consumed
            if not same_inputs(want[1], builder.last_pre()):
                mismatched += 1
                if cfg.strict_inputs:
                    got = {key: float(builder.last_pre()[key]) for key in want[1]}
                    raise GameError(f"frame {frame}: the game consumed {got} but {want[1]} ({want[0]}) was scheduled; the input offset is not {cfg.input_offset}")
        me, them = gamestate.players[1], gamestate.players[2]
        now = {"frame": frame, "self_stocks": int(me.stock), "self_percent": float(me.percent), "cpu_stocks": int(them.stock), "cpu_percent": float(them.percent)}
        for who in ("self", "cpu") if last is not None else ():
            if now[f"{who}_percent"] > last[f"{who}_percent"]:
                last_damage[who] = frame
            if now[f"{who}_stocks"] < last[f"{who}_stocks"]:
                destructs[who] += last_damage[who] is None or frame - last_damage[who] > SELF_DESTRUCT_WINDOW
                last_damage[who] = None
        last = now
        if max(initial[1] - now["self_stocks"], initial[2] - now["cpu_stocks"]) >= cfg.stocks:
            reason = "stocks"
            break
        if frame >= timer_frames:
            reason = "time"
            break
        if opponent is not None:
            opponent.push(gamestate)
        if cfg.self_cpu_level:
            bot.release_all()
            opponent.apply(cpu) if opponent is not None else cpu.release_all()
            continue
        if frame >= cfg.first_decision_frame and (frame - cfg.first_decision_frame) % cfg.decide_every == 0:
            planned, held = list(in_flight)[:cfg.input_offset - 1], applier.held
            for queued in queue:
                inputs, held = table.decode(held, queued, air)
                planned.append(inputs)
            if cfg.input_log == "choices":
                names_sent = list(chosen)
                pending = names_sent[len(names_sent) - cfg.input_offset + 1:] + list(queue)
                state = builder.build(pending, names_sent[:len(names_sent) - cfg.input_offset + 1][-(spec.window - cfg.delay + 1):])
            else:
                pending = builder.predict(planned)
                state = builder.build(pending)
            heartbeat("policy")
            failures_before = policy.failures
            t0 = clock()
            name, probabilities = policy.act(state, names)
            spent = clock() - t0
            latencies.append(spent)
            policy_seconds += spent
            decisions += 1
            failed_in_a_row = failed_in_a_row + 1 if policy.failures > failures_before else 0
            if failed_in_a_row >= cfg.max_consecutive_policy_failures > 0:
                raise GameError(f"the policy failed {failed_in_a_row} decisions in a row at frame {frame}: {policy.last_error}")
            if name not in valid:
                invalid += 1
                name = current
            current = name
            if on_decision:
                on_decision(frame, state, name)
            if on_probabilities:
                on_probabilities(frame, name, probabilities)
            if len(trace) < 4:
                trace.append({"frame": frame, "pending": pending, "action": name})
        elif frame < cfg.first_decision_frame:
            current = neutral
        queue.append(current)
        send = queue.popleft()
        carried += not air and applier.last in table.shields and send != applier.last and (send in table.jumps or send == table.up_special)
        sent = applier.apply(send, air)
        chosen.append(send)
        scheduled[frame + cfg.input_offset] = (send, expected_pre(sent))
        if cfg.repress != "off" and sent is not applier.wanted:
            logged[frame + cfg.input_offset] = expected_pre(applier.wanted)
        if cfg.input_offset > 1:
            in_flight.append(applier.wanted if cfg.repress != "off" else sent)
        if opponent is None:
            cpu.release_all()
        else:
            opponent.apply(cpu)
    if not started:
        raise GameError(f"the emulator stream ended after {menu_frames} menu frames, before a game started", EXIT_SETUP)
    if reason == "stream_ended":
        raise GameError(f"the emulator stream ended in the middle of the game, after frame {last['frame'] if last else None}")
    ended = clock()
    drained = 0
    while reason in ("stocks", "time") and drained < cfg.drain_frames:
        applier.neutral()
        cpu.release_all()
        heartbeat("emulator")
        extra = console.step()
        if extra is None or extra.menu_state not in (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH):
            break
        drained += 1
    self_lost, cpu_lost = initial[1] - last["self_stocks"], initial[2] - last["cpu_stocks"]
    if reason == "game_end":
        reason = "stocks" if max(self_lost, cpu_lost) >= cfg.stocks else "time"
    both_out = reason == "stocks" and min(self_lost, cpu_lost) >= cfg.stocks
    winner = "draw" if both_out else decide_winner(cfg.stocks - self_lost, last["self_percent"], cfg.stocks - cpu_lost, last["cpu_percent"])
    failure_rate = policy.failures / decisions if decisions else 0.0
    if failure_rate > cfg.max_policy_failure_rate >= 0:
        raise GameError(f"the policy failed {policy.failures} of {decisions} decisions ({failure_rate:.1%}), above the limit of {cfg.max_policy_failure_rate:.1%}: {policy.last_error}")
    ms = sorted(1000 * v for v in latencies)
    describe = getattr(policy, "describe", None)
    return {
        "game_id": cfg.game_id, "policy": cfg.policy, "policy_label": cfg.policy_label or cfg.policy, "cpu_level": cfg.cpu_level,
        "cpu_character": cfg.cpu_character, "stage": cfg.stage, "seed": cfg.seed, "winner": winner, "win": winner == "self", "end_reason": reason,
        "stocks": cfg.stocks, "stock_mode": "game" if cfg.stocks == min(initial.values()) else f"first to lose {cfg.stocks} of {min(initial.values())}",
        "self": {"character": spec.character_name(int(libmelee_character(cfg.self_character, spec).value)) if cfg.self_cpu_level else "CAPTAIN_FALCON", "stocks": cfg.stocks - self_lost, "percent": round(last["self_percent"], 1), "stocks_lost": self_lost},
        "cpu": {"character": cfg.cpu_character, "level": cfg.cpu_level, "stocks": cfg.stocks - cpu_lost, "percent": round(last["cpu_percent"], 1), "stocks_lost": cpu_lost},
        "stock_difference": cpu_lost - self_lost, "frames": last["frame"], "game_seconds": round(max(0, last["frame"]) / 60, 1),
        "self_destructs": int(destructs["self"]), "cpu_self_destructs": int(destructs["cpu"]),
        "self_destruct_rule": f"stock lost with no damage taken in the {SELF_DESTRUCT_WINDOW} frames before",
        "policy_failures": policy.failures, "policy_failure_rate": round(failure_rate, 6), "policy_retries": policy.retries,
        "policy_last_error": policy.last_error, "invalid_actions": invalid, "policy_config": describe() if describe else {},
        "out_of_shield_frames": int(carried), "inputs_named_differently": int(renamed), "strict_inputs": cfg.strict_inputs, "input_log": cfg.input_log,
        "decisions": decisions, "decide_every": cfg.decide_every, "delay": cfg.delay, "input_offset": cfg.input_offset,
        "mean_decision_latency_ms": round(statistics.fmean(ms), 3) if ms else None,
        "p50_decision_latency_ms": round(ms[len(ms) // 2], 3) if ms else None, "p95_decision_latency_ms": round(ms[min(len(ms) - 1, int(0.95 * len(ms)))], 3) if ms else None,
        "wall_time_s": round(ended - began, 3), "game_wall_time_s": round(ended - game_began, 3), "policy_wall_time_s": round(policy_seconds, 3),
        "frames_per_second": round((last["frame"] - spec.first_frame + 1) / max(1e-9, ended - game_began), 1), "menu_frames": menu_frames,
        "input_check": {"checked": checked, "mismatched": mismatched}, "frame_gaps": builder.frame_gaps, "frames_without_raw_fields": builder.inexact_frames,
        "first_decisions": trace, "dataset": spec.provenance(), "replay": None, "replay_extra_frames": drained, "emulator_clock": None,
        **({"repress": cfg.repress, "represses": int(applier.represses)} if cfg.repress != "off" else {}),
        **({"opponent": cfg.opponent, "opponent_config": opponent.describe()} if opponent is not None else {}),
        **({"self_cpu_level": cfg.self_cpu_level} if cfg.self_cpu_level else {}),
    }


def set_parent_death_signal():
    """In the child: have the kernel SIGKILL the emulator if the harness process dies for any reason."""
    LIBC.prctl(1, signal.SIGKILL)


def harden_ini(home, clock=None):
    import configparser
    path = os.path.join(home, "Config", "Dolphin.ini")
    cfg = configparser.ConfigParser()
    cfg.optionxform = str
    cfg.read(path)
    for section, key, value in (("Analytics", "Enabled", "False"), ("Analytics", "PermissionAsked", "True"), ("General", "AutoUpdateTrack", ""),
                                ("Interface", "UsePanicHandlers", "False"), ("Core", "SlippiJukeboxEnabled", "False"), ("Slippi", "EnableJukebox", "False"),
                                ("Core", "SIDevice2", "0"), ("Core", "SIDevice3", "0"),
                                *((("Core", "EnableCustomRTC", "True"), ("Core", "CustomRTCValue", hex(clock))) if clock is not None else ())):
        if not cfg.has_section(section):
            cfg.add_section(section)
        cfg.set(section, key, value)
    with open(path, "w") as handle:
        cfg.write(handle)


def port_is_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def lock_port(port):
    """Exclusive lock on one emulator port for as long as the returned handle is open, or None when another game holds it."""
    os.makedirs(LOCK_DIR, exist_ok=True)
    handle = open(os.path.join(LOCK_DIR, f"port_{port}"), "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def claim_port(instance=None):
    """(port, lock handle) for an instance index, or for the first free port of the automatic range when instance is None."""
    if instance is None:
        for port in AUTO_PORTS:
            handle = lock_port(port)
            if handle is not None and port_is_free(port):
                return port, handle
            if handle is not None:
                handle.close()
        raise GameError(f"no free emulator port between {AUTO_PORTS.start} and {AUTO_PORTS.stop - 1}", EXIT_SETUP)
    port = BASE_PORT + instance
    handle = lock_port(port)
    if handle is None:
        raise GameError(f"UDP port {port} is held by another game (lock file {LOCK_DIR}/port_{port}); use --instance auto or distinct --instance values", EXIT_SETUP)
    if not port_is_free(port):
        handle.close()
        raise GameError(f"UDP port {port} is already in use by a process outside this harness", EXIT_SETUP)
    return port, handle


class EmulatorSession:
    """Owns one emulator process: claim a port, launch, connect, and kill it on every exit path."""

    def __init__(self, instance_dir, instance=None, iso=ISO, dolphin=DOLPHINS["primary"], connect_timeout=90, stall_timeout=300, log=None, clock=None):
        self.dir = Path(instance_dir)
        self.instance, self.iso, self.dolphin, self.clock = instance, iso, dolphin, clock
        self.port = self._port_lock = None
        self.connect_timeout, self.stall_timeout = connect_timeout, stall_timeout
        self.log = log or (lambda message: None)
        self.console = self.bot = self.cpu = None
        self.pid = None
        self._closed = False
        self._waiting, self._since = "setup", time.monotonic()
        self._stalled = False
        self._stop_watch = threading.Event()

    def heartbeat(self, kind):
        self._waiting, self._since = kind, time.monotonic()

    def _watch(self):
        while not self._stop_watch.wait(2.0):
            if self._waiting == "emulator" and time.monotonic() - self._since > self.stall_timeout:
                self._stalled = True
                self.log(f"no frame from the emulator for {self.stall_timeout} s, killing it")
                self._kill_process()
                try:
                    self.console.interrupt()
                except Exception:
                    pass
                return

    def _unblock_fifo_later(self, controller, opened):
        """If the emulator never opens the controller pipe, open the read end ourselves so connect() returns and the launch fails cleanly."""
        if not opened.wait(self.connect_timeout):
            self._stalled = True
            try:
                os.close(os.open(controller.pipe_path, os.O_RDONLY | os.O_NONBLOCK))
            except OSError:
                pass

    def __enter__(self):
        try:
            return self._start()
        except BaseException:
            self.close()
            raise

    def _start(self):
        import check_iso
        import melee
        check_iso.require_iso(self.iso)
        if not os.path.isfile(self.dolphin):
            raise GameError(f"emulator binary not found at {self.dolphin}", EXIT_SETUP)
        self.port, self._port_lock = claim_port(self.instance)
        home, replays = self.dir / "User", self.dir / "replays"
        if home.exists():
            shutil.rmtree(home)
        home.mkdir(parents=True)
        replays.mkdir(parents=True, exist_ok=True)
        os.makedirs(TMP, exist_ok=True)
        os.environ.setdefault("TMPDIR", TMP)
        atexit.register(self.close)
        self.console = melee.Console(
            path=self.dolphin, dolphin_home_path=str(home), tmp_home_directory=False, copy_home_directory=False, slippi_port=self.port, online_delay=0,
            blocking_input=True, polling_mode=False, setup_gecko_codes=True, fullscreen=False, gfx_backend="Null", disable_audio=True, emulation_speed=0,
            save_replays=True, replay_dir=str(replays), replay_monthly_folders=False, use_exi_inputs=True, enable_ffw=True, infinite_time=False, log_level=3,
        )
        install_tap(self.console)
        self.bot = melee.Controller(self.console, port=1, type=melee.ControllerType.STANDARD)
        self.cpu = melee.Controller(self.console, port=2, type=melee.ControllerType.STANDARD)
        harden_ini(str(home), self.clock)
        real_popen = subprocess.Popen
        subprocess.Popen = lambda *a, **k: real_popen(*a, preexec_fn=set_parent_death_signal, **k)
        try:
            self.console.run(iso_path=self.iso, **({"platform": "headless"} if self.console.is_mainline else {}))
        finally:
            subprocess.Popen = real_popen
        self.pid = self.console._process.pid
        (self.dir / "dolphin.pid").write_text(str(self.pid))
        self.log(f"emulator pid {self.pid} on UDP port {self.port}, clock {self.clock}")
        worker = self.console._slippstream._worker
        run_worker = worker._target

        def guarded_worker(**kwargs):
            set_parent_death_signal()
            run_worker(**kwargs)

        worker._target = guarded_worker
        if not self.console.connect():
            code = self.console._process.poll() if self.console._process else None
            raise GameError(f"could not connect to the emulator on port {self.port} (emulator exit code {code})", EXIT_SETUP)
        for controller in (self.bot, self.cpu):
            opened = threading.Event()
            threading.Thread(target=self._unblock_fifo_later, args=(controller, opened), daemon=True).start()
            controller.connect()
            opened.set()
            if self._stalled:
                raise GameError(f"the emulator did not open the controller pipe for port {controller.port} within {self.connect_timeout} s", EXIT_SETUP)
        threading.Thread(target=self._watch, daemon=True).start()
        return self

    def _kill_process(self):
        process = getattr(self.console, "_process", None) if self.console else None
        for pid in {self.pid, process.pid if process else None} - {None}:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        if process is not None:
            try:
                process.wait(timeout=10)
            except Exception:
                pass

    def newest_replay(self):
        files = sorted((self.dir / "replays").glob("**/*.slp"), key=lambda p: p.stat().st_mtime)
        return str(files[-1]) if files else None

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop_watch.set()
        self._kill_process()
        if self.console is not None:
            for controller in (self.bot, self.cpu):
                try:
                    controller.disconnect()
                except Exception:
                    pass
            try:
                self.console.stop()
            except Exception:
                try:
                    self.console._slippstream.shutdown()
                except Exception:
                    pass
        try:
            (self.dir / "dolphin.pid").unlink()
        except OSError:
            pass
        if self._port_lock is not None:
            self._port_lock.close()
            self._port_lock = None

    def __exit__(self, *exc):
        self.close()
        return False


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(json.dumps(payload, indent=1) + "\n")
    os.replace(scratch, path)


def fake_session(cfg):
    """A scripted game with no emulator, for dry runs of the whole pipeline; the outcome depends only on level and seed."""
    import random
    from fakes import FakeConsole, FakeController
    import melee
    rng = random.Random(cfg.seed * 7919 + cfg.cpu_level)
    self_wins = rng.random() < max(0.05, 0.9 - 0.09 * cfg.cpu_level)
    loser, other = (2, 1) if self_wins else (1, 2)
    events = [(200, loser, 3), (300, loser, 2)] + ([(250, other, 3)] if rng.random() < 0.5 else [])
    damage = [(150, loser, 40.0), (240, other, 30.0)]
    console = FakeConsole(in_game_frames=600, stock_events=events, percent_events=damage, cpu_level=cfg.cpu_level,
                          cpu_character=libmelee_character(cfg.cpu_character, spec_module.load()), stage=melee.Stage[cfg.stage],
                          **({"self_character": libmelee_character(cfg.self_character, spec_module.load()), "self_level": cfg.self_cpu_level} if cfg.self_cpu_level else {}))
    return console, console.add(FakeController(1)), console.add(FakeController(2))


def public_options(options):
    """Policy options with credentials left out, for files that are written to disk."""
    return {key: value for key, value in (options or {}).items() if "key" not in key.lower() and "token" not in key.lower().replace("tokenizer", "")}


def parse_options(pairs):
    out = {}
    for pair in pairs or ():
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--policy-arg takes key=value, got {pair!r}")
        out[key] = value
    return out


def instance_arg(text):
    if text == "auto":
        return None
    if not text.isdigit() or int(text) >= 2000:
        raise argparse.ArgumentTypeError("--instance takes auto or an index from 0 to 1999")
    return int(text)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", default="random", help="random, neutral, replay, baseten or platform")
    p.add_argument("--policy-arg", action="append", metavar="KEY=VALUE",
                   help="policy option, repeatable (url, model, tokenizer, timeout, sample, temperature, path, latency_ms, tasks, allow_placeholder, compact_json, facts)")
    p.add_argument("--policy-label", default="", help="name used in results and plots, defaults to the policy name")
    p.add_argument("--cpu-level", type=int, default=1, choices=range(1, 10))
    p.add_argument("--cpu-character", default="FOX")
    p.add_argument("--stage", default="BATTLEFIELD")
    p.add_argument("--stocks", type=int, default=2)
    p.add_argument("--timer-minutes", type=float, default=8.0)
    p.add_argument("--decide-every", type=int, default=1, help="ask the policy every k frames and repeat its action in between")
    p.add_argument("--delay", type=int, default=9, help="frames between the state a decision sees and the frame its action takes effect")
    p.add_argument("--allow-delay-mismatch", action="store_true", help="permit a delay other than the training delay")
    p.add_argument("--input-offset", type=int, default=1, help="frames between writing an input and the game consuming it")
    p.add_argument("--strict-inputs", action=argparse.BooleanOptionalAction, default=True, help="abort when the game consumes an input other than the scheduled one")
    p.add_argument("--input-log", choices=("game", "choices"), default="game",
                   help="what the state's input logs hold: the dataset's names for the inputs the game consumed (game), or the policy's own choices as serve_adapter.py does (choices)")
    p.add_argument("--max-policy-failure-rate", type=float, default=0.01, help="the game is an error when more than this share of decisions failed; negative disables")
    p.add_argument("--max-consecutive-policy-failures", type=int, default=30, help="abort the game after this many failed decisions in a row; 0 disables")
    p.add_argument("--seed", type=int, default=0, help="seeds the policy and the emulator clock, so seed and policy determine the game")
    p.add_argument("--game-id", default="game")
    p.add_argument("--instance", type=instance_arg, default=None, help=f"auto (default) takes a free port; an index 0-1999 uses UDP {BASE_PORT} + index")
    p.add_argument("--die-with-parent", action="store_true", help="stop the game when the process that started it dies")
    p.add_argument("--run-tag", default="", help="written into the result; run_grid.py uses it to tell apart results played with other settings")
    p.add_argument("--instance-dir", help="private directory for this emulator launch; default <out-dir>/inst/<game-id>")
    p.add_argument("--out-dir", default=os.path.join(RUNS, "single"))
    p.add_argument("--result", help="result JSON path; default <out-dir>/results/<game-id>.json")
    p.add_argument("--iso", default=ISO)
    p.add_argument("--dolphin", default="primary", help="primary, fallback, or a path to dolphin-emu")
    p.add_argument("--stall-timeout", type=float, default=300.0, help="seconds without a frame before the emulator is killed")
    p.add_argument("--extra-site", action="append", help="extra site-packages directory appended to sys.path (for tinker_cookbook or trajectory)")
    p.add_argument("--fake", action="store_true", help="scripted game with no emulator and no disc image")
    p.add_argument("--dump-states", help="write every decision as a JSON line with frame, state and action")
    p.add_argument("--dump-decisions", help="write every decision as a JSON line with frame, chosen action and the policy's probabilities for all actions (null when it fell back)")
    p.add_argument("--drain-frames", type=int, default=120, help="neutral frames stepped after the harness ends a game so the replay file is flushed to that point")
    p.add_argument("--repress", choices=REPRESS_MODES, default="off",
                   help="what a repeated attack, grab, special or jump choice sends: off holds the button, pulse lets it go for a frame and presses again, hands does the same but leaves a jump that came out held")
    p.add_argument("--metrics", action="store_true", help="add play metrics to the result: damage, moves started, repeated inputs, how each stock was lost")
    p.add_argument("--opponent", default="cpu", help="cpu (default: the built-in CPU at --cpu-level), phillip:<model> or hal:<bundle>, port 2 played by Phillip or HAL as --cpu-character; see README.md")
    p.add_argument("--opponent-threads", type=int, default=2, help="onnxruntime threads for a Phillip opponent, torch threads for a HAL opponent")
    p.add_argument("--hal-profile", default="ranked", help="HAL profile: ranked (HAL's ranked runner: 3-frame prefix, replan 4, IBDW#0, return 120), local, d2r2 or d3r2; see README.md")
    p.add_argument("--hal-identity", default=None, help="HAL's imitated identity (a connect code, PLATINUM, DIAMOND, MASTER or anonymous); default the profile's")
    p.add_argument("--hal-return", type=float, default=None, help="HAL's return target; default the profile's")
    p.add_argument("--self-cpu-level", type=int, default=0, choices=range(0, 10), help="1-9 makes port 1 a built-in CPU of --self-character instead of the policy, for opponent checks; 0 (default) plays the policy")
    p.add_argument("--self-character", default="CPTFALCON", help="port 1's character when --self-cpu-level is set")
    return p


def config_from_args(args):
    return GameConfig(
        cpu_level=args.cpu_level if args.opponent == "cpu" else 0, cpu_character=args.cpu_character, stage=args.stage, stocks=args.stocks, timer_minutes=args.timer_minutes,
        decide_every=args.decide_every, delay=args.delay, seed=args.seed, input_offset=args.input_offset, allow_delay_mismatch=args.allow_delay_mismatch,
        strict_inputs=args.strict_inputs, input_log=args.input_log, max_policy_failure_rate=args.max_policy_failure_rate,
        max_consecutive_policy_failures=args.max_consecutive_policy_failures, policy=args.policy, policy_label=args.policy_label or args.policy, policy_options=parse_options(args.policy_arg),
        game_id=args.game_id, drain_frames=args.drain_frames, repress=args.repress,
        **({"opponent": args.opponent} if args.opponent != "cpu" else {}),
        **({"self_cpu_level": args.self_cpu_level, "self_character": args.self_character} if args.self_cpu_level else {}),
    )


def main(argv=None):
    args = build_parser().parse_args(argv)
    for extra in args.extra_site or ():
        sys.path.append(extra)
    cfg = config_from_args(args)
    result_path = Path(args.result) if args.result else Path(args.out_dir) / "results" / f"{cfg.game_id}.json"
    error_path = result_path.with_name(result_path.stem + ".error.json")
    instance_dir = Path(args.instance_dir) if args.instance_dir else Path(args.out_dir) / "inst" / cfg.game_id
    parent = os.getppid()
    if args.die_with_parent:
        LIBC.prctl(1, signal.SIGTERM)

    def log(message):
        print(f"[{time.strftime('%H:%M:%S')}] {cfg.game_id}: {message}", flush=True)

    def on_signal(number, _frame):
        raise SystemExit(128 + number)

    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(number, on_signal)
    policy = dump = session = opponent = decisions_out = None
    started = time.time()

    def heartbeat(kind):
        if args.die_with_parent and os.getppid() != parent:
            raise SystemExit(128 + signal.SIGTERM)
        if session is not None:
            session.heartbeat(kind)

    try:
        spec = spec_module.load()
        table = ActionTable(spec)
        check_config(cfg, spec)
        from policy import make_policy
        try:
            policy = make_policy(cfg.policy, seed=cfg.seed, options=cfg.policy_options, neutral=table.neutral)
        except Exception as error:
            raise GameError(f"policy setup failed: {type(error).__name__}: {error}", EXIT_CONFIG) from error
        on_decision = None
        if args.dump_states:
            Path(args.dump_states).parent.mkdir(parents=True, exist_ok=True)
            dump = open(args.dump_states, "w")
            on_decision = lambda frame, state, name: dump.write(json.dumps({"frame": frame, "state": state, "action": name}, separators=(",", ":")) + "\n")
        on_probabilities = None
        if args.dump_decisions:
            Path(args.dump_decisions).parent.mkdir(parents=True, exist_ok=True)
            decisions_out = open(args.dump_decisions, "w")

            def on_probabilities(frame, name, probabilities):
                ordered = {key: probabilities[key] for key in table.names} if probabilities is not None else None
                decisions_out.write(json.dumps({"frame": frame, "action": name, "probabilities": ordered}, separators=(",", ":")) + "\n")
        metrics = None
        if args.metrics:
            from metrics import GameMetrics
            metrics, dumped = GameMetrics(cfg.delay, cfg.decide_every), on_decision
            on_decision = lambda frame, state, name: (metrics(frame, state, name), dumped(frame, state, name) if dumped else None)[0]
        if cfg.opponent != "cpu":
            from opponent import HalOpponent, OpponentError, PhillipOpponent, parse_opponent
            kind, model = parse_opponent(cfg.opponent)
            try:
                if kind == "hal":
                    opponent = HalOpponent(model, character=libmelee_character(cfg.cpu_character, spec).name, seed=cfg.seed, threads=args.opponent_threads,
                                           profile=args.hal_profile, spec=spec, preexec_fn=set_parent_death_signal, log=log, identity=args.hal_identity,
                                           desired_return=args.hal_return)
                else:
                    opponent = PhillipOpponent(model, character=libmelee_character(cfg.cpu_character, spec).name, seed=cfg.seed,
                                               threads=args.opponent_threads, preexec_fn=set_parent_death_signal, log=log)
            except OpponentError as error:
                raise GameError(f"opponent setup failed: {error}", EXIT_CONFIG) from error
        if args.fake:
            console, bot, cpu = fake_session(cfg)
            result = play_game(console, bot, cpu, policy, cfg, spec=spec, table=table, heartbeat=heartbeat, log=log, on_decision=on_decision, opponent=opponent,
                               on_probabilities=on_probabilities)
            result["fake"] = True
        else:
            import check_iso
            try:
                check_iso.require_iso(args.iso)
            except check_iso.IsoError as error:
                raise GameError(str(error), EXIT_ISO) from error
            dolphin = DOLPHINS.get(args.dolphin, args.dolphin)
            clock = emulator_clock(cfg.seed)
            with EmulatorSession(instance_dir, args.instance, args.iso, dolphin, stall_timeout=args.stall_timeout, log=log, clock=clock) as session:
                menu = LibmeleeMenu(session.bot, session.cpu, cfg, spec)
                result = play_game(session.console, session.bot, session.cpu, policy, cfg, menu=menu, spec=spec, table=table, heartbeat=heartbeat, log=log, on_decision=on_decision,
                                   opponent=opponent, on_probabilities=on_probabilities)
                result["replay"] = session.newest_replay()
                result.update(emulator=dolphin, emulator_clock=clock, emulator_port=session.port)
            if result["replay"] is None:
                raise GameError("the emulator wrote no replay file, so this process may not have owned the game it watched")
        if metrics is not None:
            result["metrics"] = metrics.finish(result)
        result["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started))
        if args.run_tag:
            result["run_tag"] = args.run_tag
        write_json(result_path, result)
        error_path.unlink(missing_ok=True)
        log(f"{result['winner']} wins by {result['end_reason']} at frame {result['frames']}: self {result['self']['stocks']} stocks {result['self']['percent']}%, "
            f"cpu {result['cpu']['stocks']} stocks {result['cpu']['percent']}%, {result['decisions']} decisions, {result['frames_per_second']} fps, result {result_path}")
        return EXIT_OK
    except BaseException as error:
        if isinstance(error, (GameError, SystemExit)) and isinstance(error.code, int):
            code = error.code
        elif isinstance(error, KeyboardInterrupt):
            code = 130
        else:
            code = EXIT_ERROR
            traceback.print_exc()
        shown = {key: value for key, value in asdict(cfg).items() if (key, value) not in (("repress", "off"), ("opponent", "cpu"), ("self_cpu_level", 0), ("self_character", "CPTFALCON"))}
        if cfg.opponent.startswith("hal:"):
            shown.update(hal_profile=args.hal_profile, hal_identity=args.hal_identity, hal_return=args.hal_return, **({"opponent_config": opponent.describe()} if opponent is not None else {}))
        write_json(error_path, {"game_id": cfg.game_id, "error": f"{type(error).__name__}: {error}", "exit_code": code, "config": {**shown, "policy_options": public_options(cfg.policy_options)},
                                "seconds": round(time.time() - started, 1)})
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return code
    finally:
        if dump is not None:
            dump.close()
        if decisions_out is not None:
            decisions_out.close()
        if policy is not None:
            policy.close()
        if opponent is not None:
            opponent.close()


if __name__ == "__main__":
    sys.exit(main())
