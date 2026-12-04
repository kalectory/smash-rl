"""Stand-ins for the emulator: a FakeConsole that produces scripted GameStates and FakeControllers that record what they were sent."""
import copy
import math

import melee
import numpy as np
from melee.controller import ControllerState, fix_analog_stick, fix_analog_trigger

import spec as spec_module

BITS = {"A": 0x100, "B": 0x200, "X": 0x400, "Y": 0x800, "Z": 0x10, "R": 0x20, "L": 0x40, "START": 0x1000}


class FakeController:
    """Same calls as melee.Controller; every command is appended to .commands and .current tracks the state."""

    def __init__(self, port=1):
        self.port = port
        self.current = ControllerState()
        self.prev = ControllerState()
        self.commands = []
        self.flushed = []

    def press_button(self, button):
        self.current.button[button] = True
        self.commands.append(("PRESS", button.value))

    def release_button(self, button):
        self.current.button[button] = False
        self.commands.append(("RELEASE", button.value))

    def press_shoulder(self, button, amount):
        if button == melee.enums.Button.BUTTON_L:
            self.current.l_shoulder = amount
        else:
            self.current.r_shoulder = amount
        self.commands.append(("SET", button.value, fix_analog_trigger(amount)))

    def tilt_analog(self, button, x, y):
        x, y = fix_analog_stick(x), fix_analog_stick(y)
        if button == melee.enums.Button.BUTTON_MAIN:
            self.current.main_stick = (x, y)
        else:
            self.current.c_stick = (x, y)
        self.commands.append(("SET", button.value, x, y))

    def release_all(self):
        self.current = ControllerState()
        self.commands.append(("RELEASE_ALL",))

    def flush(self):
        self.prev = copy.deepcopy(self.current)
        self.flushed.append(self.prev)
        self.commands.append(("FLUSH",))

    def connect(self):
        return True

    def disconnect(self):
        pass

    def count(self, kind, value=None):
        return sum(1 for c in self.commands if c[0] == kind and (value is None or c[1] == value))


def melee_reads(controller_state):
    """Pre-frame inputs Melee would report after polling this controller state through Dolphin's pipe device."""
    def axis(value):
        raw = max(-80, min(80, math.floor((value - 0.5) * 254)))
        return 0.0 if abs(raw) < 23 else raw / 80

    def stick(pair):
        x, y = axis(pair[0]), axis(pair[1])
        norm = math.hypot(x, y)
        return (x / norm, y / norm) if norm > 1 else (x, y)

    bits = sum(BITS[b.name.replace("BUTTON_", "")] for b, on in controller_state.button.items() if on and b.name.replace("BUTTON_", "") in BITS)
    (jx, jy), (cx, cy) = stick(controller_state.main_stick), stick(controller_state.c_stick)
    left = min(1.0, math.floor(fix_analog_trigger(controller_state.l_shoulder) * 255) / 140)
    right = min(1.0, math.floor(fix_analog_trigger(controller_state.r_shoulder) * 255) / 140)
    f32 = np.float32
    return {"buttons_physical": bits, "joy_x": f32(jx), "joy_y": f32(jy), "c_x": f32(cx), "c_y": f32(cy), "trigger_l": f32(left), "trigger_r": f32(right)}


class FakeConsole:
    """Scripted game: menu frames, then in-game frames from -123, then postgame; one frame per step(), inputs consumed one frame after they are flushed."""

    def __init__(self, in_game_frames=600, menu_frames=5, postgame_frames=3, stage=melee.Stage.BATTLEFIELD, cpu_character=melee.Character.FOX, cpu_level=3,
                 stocks=4, stock_events=(), percent_events=(), self_states=None, sudden_death_at=None, spec=None, input_offset=1,
                 self_character=melee.Character.CPTFALCON, self_level=0):
        self.spec = spec or spec_module.load()
        self.controllers = []
        self.in_game_frames, self.menu_frames, self.postgame_frames = in_game_frames, menu_frames, postgame_frames
        self.stage, self.cpu_character, self.cpu_level = stage, cpu_character, cpu_level
        self.self_character, self.self_level = self_character, self_level
        self.stocks = {1: stocks, 2: stocks}
        self.percent = {1: 0.0, 2: 0.0}
        self.stock_events, self.percent_events = {}, {}
        for frame, port, value in stock_events:
            self.stock_events.setdefault(frame, []).append((port, value))
        for frame, port, value in percent_events:
            self.percent_events.setdefault(frame, []).append((port, value))
        self.self_states = self_states or {}
        self.sudden_death_at = sudden_death_at
        self.input_offset = input_offset
        self.steps = 0
        self.stopped = False
        self.consumed = {}
        self.pending_inputs = []

    def add(self, controller):
        self.controllers.append(controller)
        return controller

    def stop(self):
        self.stopped = True

    def step(self):
        for controller in self.controllers:
            controller.flush()
        n = self.steps
        self.steps += 1
        if n < self.menu_frames:
            return melee.GameState(frame=n, menu_state=melee.Menu.CHARACTER_SELECT)
        k = n - self.menu_frames
        if k >= self.in_game_frames:
            return melee.GameState(frame=k, menu_state=melee.Menu.POSTGAME_SCORES) if k < self.in_game_frames + self.postgame_frames else None
        frame = self.spec.first_frame + k
        self.pending_inputs.append({c.port: copy.deepcopy(c.prev) for c in self.controllers})
        neutral = {c.port: ControllerState() for c in self.controllers}
        used = self.pending_inputs[-self.input_offset] if k >= self.input_offset else neutral
        if k == 0:
            used = neutral
        self.consumed[frame] = used
        for port, value in self.stock_events.get(frame, ()):
            self.stocks[port] = value
        for port, value in self.percent_events.get(frame, ()):
            self.percent[port] = value
        menu = melee.Menu.SUDDEN_DEATH if self.sudden_death_at is not None and frame >= self.sudden_death_at else melee.Menu.IN_GAME
        gs = melee.GameState(frame=frame, stage=self.stage, menu_state=menu)
        slp = {"pre": {}, "post": {}, "items": []}
        f32 = np.float32
        for port, character in ((1, self.self_character), (2, self.cpu_character)):
            x = f32((-40 if port == 1 else 40) + 0.25 * math.sin(frame / 20 + port))
            state = int(self.self_states.get(frame, 14)) if port == 1 else 14 + (frame // 50) % 2
            p = melee.PlayerState(character=character, percent=self.percent[port], stock=self.stocks[port], cpu_level=self.cpu_level if port == 2 else self.self_level)
            p.position.x, p.position.y = x, f32(0)
            p.controller_state = used.get(port, ControllerState())
            gs.players[port] = p
            slp["pre"][port - 1] = melee_reads(p.controller_state)
            slp["post"][port - 1] = {
                "character": int(character.value), "state": state, "x": x, "y": f32(0), "facing": f32(1 if port == 1 else -1), "percent": f32(self.percent[port]),
                "shield": f32(60), "stocks": int(self.stocks[port]), "state_age": f32(k % 30), "flags2": 0, "flags4": 0, "misc_as": f32(0), "airborne": 0,
                "jumps": 2, "hurtbox": 0, "vel_self_x_air": f32(0), "vel_self_y": f32(0), "vel_attack_x": f32(0), "vel_attack_y": f32(0), "vel_self_x_ground": f32(0),
            }
        gs.custom["slp"] = slp
        return gs
