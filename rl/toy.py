"""A scripted opponent for offline runs: its openings and strikes come from the emulator seed and the consumed inputs decide the damage."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for entry in (str(ROOT / "rl"), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import melee  # noqa: E402

import spec as spec_module  # noqa: E402
from fakes import FakeConsole, FakeController, melee_reads  # noqa: E402

ATTACK_BITS, SHIELD_BITS = 0x100 | 0x10, 0x40 | 0x20
OPEN_RATE, STRIKE_RATE = 0.12, 0.06
HIT_DAMAGE, STRIKE_DAMAGE, STOCK_PERCENT = 4.0, 3.0, 100.0


class ToyConsole(FakeConsole):
    """FakeConsole in which attacking during an opening damages the CPU and an unshielded strike damages the player; 100 percent loses the stock."""

    def __init__(self, seed, in_game_frames=8000, **kwargs):
        super().__init__(in_game_frames=in_game_frames, **kwargs)
        self.seed = int(seed)
        self.over = False

    def script(self, frame):
        """(the CPU is open, the CPU strikes) on this frame, a function of the emulator seed and the frame only."""
        rng = random.Random(self.seed * 1_000_003 + frame)
        return rng.random() < OPEN_RATE, rng.random() < STRIKE_RATE

    def step(self):
        k = self.steps - self.menu_frames
        if 0 <= k < self.in_game_frames:
            self.advance(self.spec.first_frame + k)
        return super().step()

    def advance(self, frame):
        previous = self.consumed.get(frame - 1)
        if frame < 1 or self.over or previous is None:
            return
        reads = melee_reads(previous[1])
        attacking = bool(reads["buttons_physical"] & ATTACK_BITS) or abs(float(reads["c_x"])) + abs(float(reads["c_y"])) > 0
        shielding = bool(reads["buttons_physical"] & SHIELD_BITS) or float(reads["trigger_l"]) > 0.3
        is_open, strikes = self.script(frame)
        percent = dict(self.percent)
        if attacking and is_open:
            percent[2] += HIT_DAMAGE
        if strikes and not shielding:
            percent[1] += STRIKE_DAMAGE
        if percent != self.percent:
            self.percent_events[frame] = [(port, value) for port, value in percent.items()]
        lost = [port for port, value in percent.items() if value >= STOCK_PERCENT]
        if lost:
            self.stock_events[frame] = [(port, self.stocks[port] - 1) for port in lost]
            self.over = True


def toy_session(cfg):
    """(console, bot controller, cpu controller) for a toy game set up as cfg asks."""
    import play
    console = ToyConsole(cfg.seed, cpu_level=cfg.cpu_level, cpu_character=play.libmelee_character(cfg.cpu_character, spec_module.load()),
                         stage=melee.Stage[cfg.stage], input_offset=cfg.input_offset)
    return console, console.add(FakeController(1)), console.add(FakeController(2))
