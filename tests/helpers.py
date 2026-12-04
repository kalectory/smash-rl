"""Shared pieces for the no-disc tests."""
import os
import sys
import tempfile
from collections import namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
SCRATCH = Path(tempfile.gettempdir()) / "smash-rl-tests"
PYTHON = sys.executable

import spec as spec_module  # noqa: E402
from actions import ActionTable, Quantizer  # noqa: E402
from fakes import FakeConsole, FakeController, melee_reads  # noqa: E402
from play import GameConfig, play_game  # noqa: E402


Decision = namedtuple("Decision", "frame state name")


def scratch_dir(name):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TMPDIR", str(SCRATCH))
    return Path(tempfile.mkdtemp(prefix=name + "_", dir=SCRATCH))


def run_fake(policy, cfg=None, console=None, **console_kwargs):
    """Play one scripted game and return (result, console, bot controller, decisions as (frame, state, action))."""
    cfg = cfg or GameConfig()
    console = console or FakeConsole(**{"input_offset": cfg.input_offset, "cpu_level": cfg.cpu_level, **console_kwargs})
    bot, cpu = console.add(FakeController(1)), console.add(FakeController(2))
    decisions = []
    result = play_game(console, bot, cpu, policy, cfg, on_decision=lambda frame, state, name: decisions.append(Decision(frame, state, name)))
    return result, console, bot, decisions


def consumed_names(console, port=1, airborne=False):
    """Action name the fake game consumed on each in-game frame, via the dataset quantizer; the fake player never leaves the ground."""
    spec = spec_module.load()
    quantizer = Quantizer(spec)
    out = {}
    for frame in sorted(console.consumed):
        action, _, _, _ = quantizer.push(**melee_reads(console.consumed[frame][port]), airborne=airborne, air=airborne)
        out[frame] = spec.actions[action]
    return out


def cycle(names, count, skip=()):
    usable = [n for n in names if n not in skip]
    return [usable[(7 * i + i // len(usable) + 1) % len(usable)] for i in range(count)]


def expected_reads(decisions, cfg, first, last):
    """Pre-frame inputs the game should report on every frame from first to last, replaying the decisions through a fresh applier."""
    from actions import ControllerApplier
    table = ActionTable()
    target = {}
    for d in decisions:
        for step in range(cfg.decide_every):
            target[d.frame + cfg.delay + step] = d.name
    pad = FakeController(1)
    applier, out = ControllerApplier(pad, table), {}
    for frame in range(first + cfg.input_offset, last + 1):
        applier.apply(target.get(frame, table.neutral))
        pad.flush()
        out[frame] = melee_reads(pad.prev)
    return out


def consumed_reads(console, port=1):
    return {frame: melee_reads(states[port]) for frame, states in console.consumed.items()}
