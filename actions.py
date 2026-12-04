"""The 20 dataset actions: turn a name into controller inputs (the dataset's DECODE table), and name consumed inputs as collect_v2.controller() does."""
import copy
from dataclasses import dataclass

import numpy as np

import spec as spec_module

BUTTON_BITS = {"A": 0x100, "B": 0x200, "X": 0x400, "Y": 0x800, "Z": 0x10, "R": 0x20, "L": 0x40}
MANAGED = ("A", "B", "X", "Y", "Z", "L", "R")
LOGICAL_TO_PHYSICAL = {"none": (), "attack": ("A",), "special": ("B",), "jump": ("X",), "shield": ("L",), "grab": ("Z",), "light_shield": ()}
STICK_VECTORS = {
    "neutral": (0.0, 0.0), "right": (1.0, 0.0), "up_right": (0.7, 0.7), "up": (0.0, 1.0), "up_left": (-0.7, 0.7),
    "left": (-1.0, 0.0), "down_left": (-0.7, -0.7), "down": (0.0, -1.0), "down_right": (0.7, -0.7),
}
FULL_TRIGGER = 1.0
LIGHT_TRIGGER_VALUE = 1.0
STICK_TOLERANCE = 0.02
JUMPSQUAT = 24
REPRESS_MODES = ("off", "pulse", "hands")
PRESS_BUTTONS = ("A", "B", "X", "Z")
JUMP_OUT = frozenset(("KNEE_BEND", "JUMPING_ARIAL_FORWARD", "JUMPING_ARIAL_BACKWARD", "EDGE_JUMP_1_SLOW", "EDGE_JUMP_1_QUICK", "EDGE_JUMP_2_SLOW", "EDGE_JUMP_2_QUICK"))


@dataclass(frozen=True)
class Inputs:
    """One frame of controller state in libmelee units: sticks in 0..1 with 0.5 neutral, trigger in 0..1."""
    buttons: frozenset
    main: tuple
    c: tuple
    trigger: float


@dataclass(frozen=True)
class Held:
    """What the next frame's inputs depend on: the last action chosen, the carried main-stick class, and the stick actually sent."""
    decided: str = None
    carry: int = 0
    main: tuple = (0.5, 0.5)


def to_unit(vector):
    return (0.5 + vector[0] / 2, 0.5 + vector[1] / 2)


def cstick_press(c):
    """Which c-stick press the game sees: 0 at rest, 1 sideways (left and right are one press to the game), 2 up, 3 down."""
    x, y = c[0] - 0.5, c[1] - 0.5
    return 0 if x == 0 and y == 0 else 1 if abs(x) >= abs(y) else 2 if y > 0 else 3


def repress(target, before, keep=()):
    """`target` with each press the pad still holds from `before` let go for this frame, so that the next frame presses it again; buttons in `keep` stay down."""
    drop = frozenset(b for b in PRESS_BUTTONS if b in target.buttons and b in before.buttons and b not in keep)
    c = (0.5, 0.5) if cstick_press(target.c) and cstick_press(target.c) == cstick_press(before.c) else target.c
    return target if not drop and c == target.c else Inputs(target.buttons - drop, target.main, c, target.trigger)


class ActionTable:
    """Decoder for the dataset's choices, with two additions for inputs the label hides: a jump or Falcon Dive out of shield."""

    def __init__(self, spec=None):
        self.spec = spec or spec_module.load()
        s = self.spec
        self.names = list(s.actions)
        self.neutral = next(name for i, name in enumerate(self.names) if (s.decode_button[i], s.carry_source[i], s.decode_cstick[i]) == (0, 0, 0))
        self.shields = frozenset(name for i, name in enumerate(self.names) if s.buttons[s.decode_button[i]] in ("shield", "light_shield"))
        self.jumps = frozenset(name for i, name in enumerate(self.names) if s.buttons[s.decode_button[i]] == "jump")
        self.up_special = next(name for i, name in enumerate(self.names) if s.buttons[s.decode_button[i]] == "special")
        self.angled = {s.index[name]: s.sticks.index(stick) for name, stick in (("shield_left", "down_left"), ("shield_right", "down_right")) if name in s.index}

    def _buttons(self, index):
        button = self.spec.buttons[self.spec.decode_button[index]]
        trigger = FULL_TRIGGER if button == "shield" else LIGHT_TRIGGER_VALUE if button == "light_shield" else 0.0
        return frozenset(LOGICAL_TO_PHYSICAL[button]), trigger

    def decode(self, held, name, air=False):
        """(Inputs, Held) for `name` on the frame after `held`; air is airborne or jumpsquat on the last frame seen, as in the dataset."""
        s = self.spec
        index = s.index[name]
        buttons, trigger = self._buttons(index)
        source = s.carry_source[index]
        carry = source if source >= 0 else held.carry
        stick = self.angled[index] if air and index in self.angled else carry
        main = to_unit(STICK_VECTORS[s.sticks[stick]])
        c = to_unit(STICK_VECTORS[s.csticks[s.decode_cstick[index]]])
        if not air and held.decided in self.shields and held.decided != name:
            shield_buttons, shield_trigger = self._buttons(s.index[held.decided])
            if name in self.jumps:
                return Inputs(buttons | shield_buttons, held.main, c, shield_trigger), Held(name, carry, held.main)
            if name == self.up_special:
                return Inputs(shield_buttons, main, c, shield_trigger), Held(name, carry, main)
        return Inputs(buttons, main, c, trigger), Held(name, carry, main)

    def inputs(self, name, air=False):
        """Inputs for `name` from rest, with nothing carried."""
        return self.decode(Held(), name, air)[0]

    def meaning(self, name):
        """What the dataset says this choice sends and what it is for."""
        return self.spec.decode[name], self.spec.meaning[name]


class ControllerApplier:
    """Writes one action per frame as a full controller state, pressing and releasing only what changed."""

    def __init__(self, controller, table, repress="off"):
        import melee
        if repress not in REPRESS_MODES:
            raise ValueError(f"repress must be one of {REPRESS_MODES}")
        self.controller = controller
        self.table = table
        self.repress = repress
        self.wanted = self.sent = Inputs(frozenset(), (0.5, 0.5), (0.5, 0.5), 0.0)
        self.jump_out = False
        self.represses = 0
        self._button = {name: getattr(melee.enums.Button, f"BUTTON_{name}") for name in MANAGED}
        self._main, self._c, self._l, self._r = melee.enums.Button.BUTTON_MAIN, melee.enums.Button.BUTTON_C, melee.enums.Button.BUTTON_L, melee.enums.Button.BUTTON_R
        self.held = Held()

    @property
    def last(self):
        return self.held.decided

    def observe(self, action):
        """Note self's action on the frame that consumed the last inputs: a held jump is left alone once a jump has come out of it."""
        self.jump_out = "X" in self.sent.buttons and (self.jump_out or action in JUMP_OUT)

    def apply(self, name, air=False):
        """Send the inputs for one action and return them."""
        target, self.held = self.table.decode(self.held, name, air)
        if self.repress != "off":
            self.wanted = target
            target = self.sent = repress(target, self.sent, ("X",) if self.repress == "hands" and self.jump_out else ())
            self.represses += target is not self.wanted
        pressed = self.controller.current.button
        for label in MANAGED:
            button = self._button[label]
            want = label in target.buttons
            if want and not pressed[button]:
                self.controller.press_button(button)
            elif pressed[button] and not want:
                self.controller.release_button(button)
        self.controller.tilt_analog(self._main, *target.main)
        self.controller.tilt_analog(self._c, *target.c)
        self.controller.press_shoulder(self._l, target.trigger)
        self.controller.press_shoulder(self._r, 0.0)
        return target

    def neutral(self):
        return self.apply(self.table.neutral)


def sector(x, y):
    """Dataset stick class: 0 when both axes are zero, else 1 + the nearest of eight directions starting at right."""
    if x == 0 and y == 0:
        return 0
    return int(np.round(np.degrees(np.arctan2(y, x)) / 45).astype(np.int64) % 8) + 1


def cstick_class(x, y):
    if x == 0 and y == 0:
        return 0
    if abs(x) >= abs(y):
        return 3 if x < 0 else 4
    return 1 if y > 0 else 2


def air_flags(post):
    """(airborne, airborne or jumpsquat) from one player's post-frame fields, or both False before the first frame."""
    if post is None:
        return False, False
    airborne = bool(post["airborne"] > 0)
    return airborne, airborne or int(post["state"]) == JUMPSQUAT


class Quantizer:
    """Frame-by-frame copy of collect_v2.controller(): which input counts, then the 20-way label, given the previous frame's air flags."""

    def __init__(self, spec=None):
        self.spec = spec or spec_module.load()
        self.a = self.spec.index
        self.columns = {name: k for k, (name, _, _) in enumerate(self.spec.inputs)}
        self.logical = [code for _, _, code in self.spec.inputs]
        self.threshold = np.float32(self.spec.light_trigger - 1e-4)
        self.fast_fall_y = np.float32(self.spec.fast_fall_y)
        self.reset()

    def reset(self):
        self.index = 0
        count = len(self.spec.inputs)
        self.before = [False] * count
        self.pressed_at = [-1] * count
        self.won = [False] * count
        self.shield_at_press = [False] * count
        self.last_stick_frame = -1
        self.last_cstick = 0
        self.last_jy = np.float32(0.0)

    def copy(self):
        """An independent quantizer in the same state, for naming inputs that have not been consumed yet."""
        other = copy.copy(self)
        other.before, other.pressed_at, other.won, other.shield_at_press = list(self.before), list(self.pressed_at), list(self.won), list(self.shield_at_press)
        return other

    def push(self, buttons_physical, joy_x, joy_y, c_x, c_y, trigger_l, trigger_r, airborne=False, air=False):
        """Consume one frame of pre-frame inputs in replay units and return (action index, button, stick, cstick)."""
        s, a = self.spec, self.a
        bits = int(buttons_physical)
        trigger = max(np.float32(trigger_l), np.float32(trigger_r))
        jx, jy = np.float32(joy_x), np.float32(joy_y)
        stick = sector(jx, jy)
        cstick = cstick_class(np.float32(c_x), np.float32(c_y))
        held = [bool(bits & bit) if bit else (cstick != 0 if name == "C" else bool(trigger >= self.threshold)) for name, bit, _ in s.inputs]
        rise = [on and not was for on, was in zip(held, self.before)]
        rise[self.columns["C"]] = cstick != 0 and cstick != self.last_cstick
        for k, up in enumerate(rise):
            if up:
                self.pressed_at[k] = self.index
        ages = [self.index - self.pressed_at[k] if on else 1 << 30 for k, on in enumerate(held)]
        newest = min(range(len(ages)), key=lambda k: (ages[k], k))
        digital = held[self.columns["L"]] or held[self.columns["R"]]
        analog = held[self.columns["TRIGGER"]]
        ground = not air
        for k, up in enumerate(rise):
            if up:
                self.won[k] = k == newest
                self.shield_at_press[k] = (digital or analog) and ground
        if stick != 0:
            self.last_stick_frame = self.index
        any_held = any(held)
        fresh = any_held and self.pressed_at[newest] == max(self.pressed_at) and self.won[newest]
        cls = self.logical[newest] if fresh else 0
        if cls == 2 and ages[newest] > s.special_hold:
            cls = 0
        if cls == 6 and ages[newest] > 0 and (stick != 0 or cstick != 0):
            cls = 0
        if cls == 1 and ages[newest] > 0 and self.last_stick_frame >= self.pressed_at[newest]:
            cls = 0
        on_shield = self.shield_at_press[newest] if any_held else False
        if cls == 0 and digital and ground:
            cls = 4
        if cls == 0 and analog and not digital and stick == 0 and cstick == 0:
            cls = 6
        if cls == 6 and digital:
            cls = 4
        left, right, diagonal = stick in (4, 5, 6), stick in (1, 2, 8), stick in (2, 4, 6, 8)
        axis = (0 if jx < 0 else 1) if abs(jx) >= abs(jy) else (2 if jy > 0 else 3)
        cardinal = {5: 0, 1: 1, 3: 2, 7: 3}.get(stick, axis)
        fast_fall = airborne and stick in (6, 8) and jy <= self.fast_fall_y and self.last_jy > self.fast_fall_y
        plain = a["neutral"] if stick == 0 else (a["left"], a["right"], a["up"], a["down"])[cardinal]
        if fast_fall:
            plain = a["down"]
        self.before, self.last_cstick, self.last_jy = held, cstick, jy
        self.index += 1
        button = 0 if cls == 7 else cls
        return self._label(cls, stick, cstick, left, right, cardinal, plain, on_shield), button, stick, cstick

    def _label(self, cls, stick, cstick, left, right, cardinal, plain, on_shield):
        a = self.a
        if cls == 5 or (cls == 1 and on_shield):
            return a["grab"]
        if cls == 6:
            return a["light_shield"]
        if cls == 4:
            return a["shield_left"] if left else a["shield_right"] if right else a["shield_down"] if stick == 7 else a["shield"]
        if cls == 7 and on_shield:
            return (a["shield"], a["jump_neutral"], a["shield_down"], a["shield_left"], a["shield_right"])[cstick]
        if cls == 7:
            return (a["attack_neutral"], a["attack_up"], a["attack_down"], a["attack_left"], a["attack_right"])[cstick]
        if cls == 2 and stick in (2, 3, 4):
            return a["special_up"]
        if cls == 2:
            return plain
        if cls == 3:
            return a["jump_neutral"] + (1 if left else 2 if right else 0)
        if cls == 1:
            return a["attack_neutral"] if stick == 0 else (a["attack_left"], a["attack_right"], a["attack_up"], a["attack_down"])[cardinal]
        return plain


def raw_stick(value):
    """What Melee reports for one stick axis sent through libmelee's fix_analog_stick: deadzoned and scaled to -1..1."""
    raw = max(-80, min(80, round((value - 0.5) * 160)))
    return 0.0 if abs(raw) < 23 else raw / 80


def expected_pre(inputs):
    """The replay-unit pre-frame inputs the game should report after consuming these controller inputs."""
    bits = sum(BUTTON_BITS[name] for name in inputs.buttons)

    def stick(pair):
        x, y = raw_stick(pair[0]), raw_stick(pair[1])
        norm = (x * x + y * y) ** 0.5
        return (x / norm, y / norm) if norm > 1 else (x, y)

    (jx, jy), (cx, cy) = stick(inputs.main), stick(inputs.c)
    return {"buttons_physical": bits, "joy_x": jx, "joy_y": jy, "c_x": cx, "c_y": cy, "trigger_l": round(inputs.trigger * 140) / 140, "trigger_r": 0.0}


def same_inputs(want, got):
    """True when the pre-frame inputs the game consumed are the expected ones: buttons exactly, axes within a small tolerance."""
    if int(got["buttons_physical"]) & 0xF70 != want["buttons_physical"]:
        return False
    return all(abs(float(got[key]) - want[key]) <= STICK_TOLERANCE for key in ("joy_x", "joy_y", "c_x", "c_y", "trigger_l", "trigger_r"))
