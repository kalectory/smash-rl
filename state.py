"""Build the model's state object from live libmelee GameStates, matching collect_v2.build_state on replays."""
import json
import math
from collections import deque

import numpy as np

import spec as spec_module
from actions import Quantizer, air_flags, expected_pre

EV_PRE, EV_POST, EV_ITEM = 0x37, 0x38, 0x3B
BUFFER_FRAMES = 96
_DTYPES = {}


def _record_dtype(fields, width):
    """Structured dtype over one raw event, keeping only the fields that fit in this Slippi version's payload."""
    key = (id(fields), width)
    if key not in _DTYPES:
        kept = [(n, o, d) for n, o, d in fields if o + d.itemsize <= width]
        _DTYPES[key] = np.dtype({"names": [n for n, _, _ in kept], "formats": [d for _, _, d in kept], "offsets": [o for _, o, _ in kept], "itemsize": width})
    return _DTYPES[key]


def decode_event(event_bytes, fields, width):
    """One raw pre-frame, post-frame or item event as {field: numpy scalar}, with the values slp_raw would read."""
    row = np.frombuffer(bytes(event_bytes[:width]), dtype=_record_dtype(fields, width), count=1)[0]
    return {name: row[name] for name in row.dtype.names}


def install_tap(console, spec=None):
    """Make a libmelee Console attach the raw Slippi fields of every frame to gamestate.custom['slp']."""
    spec = spec or spec_module.load()
    pre, post, item = console._Console__pre_frame, console._Console__post_frame, console._Console__item_update

    def bucket(gamestate):
        return gamestate.custom.setdefault("slp", {"pre": {}, "post": {}, "items": []})

    def tap_player(kind, fields, command, original):
        def handler(gamestate, event_bytes):
            if event_bytes[6] == 0:
                bucket(gamestate)[kind][int(event_bytes[5])] = decode_event(event_bytes, fields, console.eventsize[command])
            return original(gamestate, event_bytes)
        return handler

    def tap_item(gamestate, event_bytes):
        bucket(gamestate)["items"].append(decode_event(event_bytes, spec.item_fields, console.eventsize[EV_ITEM]))
        return item(gamestate, event_bytes)

    console._Console__pre_frame = tap_player("pre", spec.pre_fields, EV_PRE, pre)
    console._Console__post_frame = tap_player("post", spec.post_fields, EV_POST, post)
    console._Console__item_update = tap_item
    return console


def _button_bits(buttons):
    bits = 0
    for button, on in buttons.items():
        name = button.name.replace("BUTTON_", "")
        bits |= {"A": 0x100, "B": 0x200, "X": 0x400, "Y": 0x800, "Z": 0x10, "R": 0x20, "L": 0x40, "START": 0x1000}.get(name, 0) if on else 0
    return bits


def _approximate(gamestate):
    """Raw-field dicts rebuilt from GameState attributes; flags and action frame are approximations of the replay values."""
    out = {"pre": {}, "post": {}, "items": []}
    f32 = np.float32
    for port, p in gamestate.players.items():
        c = p.controller_state
        state = int(p.action.value)
        out["pre"][port - 1] = {
            "buttons_physical": _button_bits(c.button), "joy_x": f32((c.main_stick[0] - 0.5) * 2), "joy_y": f32((c.main_stick[1] - 0.5) * 2),
            "c_x": f32((c.c_stick[0] - 0.5) * 2), "c_y": f32((c.c_stick[1] - 0.5) * 2), "trigger_l": f32(c.l_shoulder), "trigger_r": f32(c.r_shoulder),
        }
        out["post"][port - 1] = {
            "character": int(p.character.value), "state": state, "x": f32(p.position.x), "y": f32(p.position.y), "facing": f32(1 if p.facing else -1),
            "percent": f32(p.percent), "shield": f32(p.shield_strength), "stocks": int(p.stock), "state_age": f32(p.action_frame),
            "flags2": 0x20 if p.hitlag_left > 0 else 0, "flags4": 0x02 if p.hitstun_frames_left > 0 and 75 <= state <= 91 else 0,
            "misc_as": f32(p.hitstun_frames_left), "airborne": int(not p.on_ground), "jumps": int(p.jumps_left), "hurtbox": int(bool(p.invulnerable)),
            "vel_self_x_air": f32(p.speed_air_x_self), "vel_self_y": f32(p.speed_y_self), "vel_attack_x": f32(p.speed_x_attack),
            "vel_attack_y": f32(p.speed_y_attack), "vel_self_x_ground": f32(p.speed_ground_x_self),
        }
    for q in gamestate.projectiles:
        out["items"].append({"type": int(q.type.value), "state": int(q.subtype), "x": f32(q.position.x), "y": f32(q.position.y), "vx": f32(q.speed.x),
                             "vy": f32(q.speed.y), "spawn_id": int(q.spawn_id), "owner": int(q.owner) - 1})
    return out


def frame_record(gamestate, spec=None):
    """Everything the state needs from one frame, in replay units, with 0-based ports."""
    spec = spec or spec_module.load()
    slp = gamestate.custom.get("slp") if isinstance(gamestate.custom, dict) else None
    exact = bool(slp and slp.get("post"))
    slp = slp if exact else _approximate(gamestate)
    return {"frame": int(gamestate.frame), "index": int(gamestate.frame) - spec.first_frame, "stage": gamestate.stage.name, "pre": slp["pre"],
            "post": slp["post"], "items": slp["items"], "exact": exact}


def run_lengths(names):
    out = []
    for name in names:
        if out and out[-1][0] == name:
            out[-1][1] += 1
        else:
            out.append([name, 1])
    return out


def clean(value, digits):
    """Rounded float with negative zero folded into zero, as the dataset writes it."""
    return round(float(value), digits) + 0.0


def dumps_state(state, compact=True):
    return json.dumps(state, allow_nan=False, separators=(",", ":")) if compact else json.dumps(state, allow_nan=False)


class StateBuilder:
    """Rolling window of frame records for one game, from which build() returns the prompt state for the newest frame."""

    def __init__(self, self_port=0, opponent_port=1, spec=None, delay=None):
        self.spec = spec or spec_module.load()
        self.sp, self.op = self_port, opponent_port
        self.delay = self.spec.delay if delay is None else delay
        self.quantizer = Quantizer(self.spec)
        self.records = deque(maxlen=BUFFER_FRAMES)
        self.inputs = deque(maxlen=BUFFER_FRAMES)
        self.frame_gaps = 0
        self.inexact_frames = 0

    def push(self, record, named=None):
        """Add the next frame; returns the action name the game consumed for self on that frame, or the name of `named` when the harness logs other inputs than it sent."""
        if self.records and record["index"] != self.records[-1]["index"] + 1:
            self.frame_gaps += 1
        self.inexact_frames += not record["exact"]
        pre = record["pre"][self.sp]
        if named is not None:
            pre = {**pre, "buttons_physical": named["buttons_physical"], "c_x": named["c_x"], "c_y": named["c_y"]}
        airborne, air = self.air()
        action, _, _, _ = self.quantizer.push(pre["buttons_physical"], pre["joy_x"], pre["joy_y"], pre["c_x"], pre["c_y"], pre["trigger_l"], pre["trigger_r"],
                                              airborne, air)
        self.records.append(record)
        self.inputs.append(action)
        return self.spec.actions[action]

    def __len__(self):
        return len(self.records)

    def air(self):
        """(airborne, airborne or jumpsquat) of self on the newest frame held, which is what the dataset uses to label the next frame's input."""
        return air_flags(self.records[-1]["post"][self.sp] if self.records else None)

    def action(self):
        """Name of self's action on the newest frame held, or None before the first frame."""
        if not self.records:
            return None
        post = self.records[-1]["post"][self.sp]
        return self.spec.action_name(int(post["character"]), int(post["state"]))

    def last_pre(self):
        """Raw pre-frame inputs the game consumed for self on the newest frame."""
        return self.records[-1]["pre"][self.sp]

    def predict(self, inputs):
        """Names the dataset would give these not yet consumed controller inputs, in order, if self stays on the ground or in the air as now."""
        quantizer = self.quantizer.copy()
        airborne, air = self.air()
        return [self.spec.actions[quantizer.push(**expected_pre(one), airborne=airborne, air=air)[0]] for one in inputs]

    def _at(self, back):
        """Record `back` frames before the newest one, clamped to the oldest frame held."""
        return self.records[max(0, len(self.records) - 1 - back)]

    def _view(self, port, extra=None):
        s = self.spec
        post = self._at(0)["post"][port]
        st, char = int(post["state"]), int(post["character"])
        left = post["misc_as"]
        out = {
            "character": s.character_name(char), "stocks": int(post["stocks"]), "percent": int(post["percent"]),
            "x": clean(post["x"], 1), "y": clean(post["y"], 1),
            "vel": [clean(post["vel_self_x_air"], 2), clean(post["vel_self_y"], 2)],
            "knockback": [clean(post["vel_attack_x"], 2), clean(post["vel_attack_y"], 2)],
            "facing": "right" if post["facing"] > 0 else "left", "airborne": bool(post["airborne"]), "jumps_left": int(post["jumps"]),
            "action": s.action_name(char, st), "action_frame": int(post["state_age"]),
            "hitstun_left": max(0, int(left)) if 75 <= st <= 91 and not math.isnan(left) else 0, "shield": int(round(float(post["shield"]))),
            "invulnerable": bool(post["hurtbox"] != 0 or st in (12, 13)),
        }
        if extra:
            out.update(extra)
        return out

    def can_act(self):
        """The dataset's state.self.can_act: judged from the newest frame alone with the named lock rules and the lag table."""
        post = self._at(0)["post"][self.sp]
        st = int(post["state"])
        count = max(0, int(np.nan_to_num(post["misc_as"]))) if 75 <= st <= 91 else 0
        hitlag = bool(int(post["flags2"]) & 0x20)
        own_aerial = 65 <= st <= 69 and count == 0
        named = (st <= 10 or int(post["stocks"]) == 0 or st in (11, 12, 322, 323, 324) or (hitlag and not own_aerial) or count > 1
                 or 223 <= st <= 232 or 239 <= st <= 243 or st in (183, 191))
        bucket = int(np.clip(np.floor(np.nan_to_num(np.float32(post["state_age"])) + 1e-6).astype(np.int64), -1, 199)) + 1
        lag = bool(self.spec.locked[min(st, 399), bucket])
        return bool(not named and (not lag or count == 1))

    def _projectiles(self):
        s = self.spec
        now = self._at(0)
        if not now["items"]:
            return []
        me = now["post"][self.sp]
        sx, sy = float(me["x"]), float(me["y"])
        previous = {int(row["spawn_id"]): row for row in self._at(1)["items"]} if len(self.records) > 1 else {}
        found = []
        for row in now["items"]:
            kind = int(row["type"])
            if kind not in s.projectile_types:
                continue
            x, y = float(row["x"]), float(row["y"])
            q = previous.get(int(row["spawn_id"]))
            vx, vy = float(row["vx"]), float(row["vy"])
            if q is not None and math.hypot(x - float(q["x"]), y - float(q["y"])) <= s.projectile_jump:
                vx, vy = x - float(q["x"]), y - float(q["y"])
            if abs(vx) + abs(vy) <= 1e-4:
                if kind not in s.resting_hazards:
                    continue
                vx = vy = 0.0
            owner = int(row["owner"])
            found.append((math.hypot(x - sx, y - sy), int(row["spawn_id"]), {
                "owner": "self" if owner == self.sp else "opponent" if owner == self.op else "none", "type": s.item_name(kind),
                "x": clean(x, 1), "y": clean(y, 1), "vx": clean(vx, 2), "vy": clean(vy, 2),
            }))
        found.sort(key=lambda row: row[:2])
        return [row[2] for row in found[:s.max_projectiles]]

    def _events(self, port):
        """Action changes over the last window as [frames_ago, new action], oldest first, capped like the dataset."""
        s = self.spec
        n = len(self.records)
        i = self.records[-1]["index"]
        oldest = i - (n - 1)
        lo = max(1, i - s.window + 1, oldest + 1)
        out = []
        for t in range(lo, i + 1):
            post, before = self.records[t - oldest]["post"][port], self.records[t - oldest - 1]["post"][port]
            if int(post["state"]) != int(before["state"]):
                out.append([i - t, s.action_name(int(post["character"]), int(post["state"]))])
        return out[-s.max_events:]

    def _lagged_xy(self, port):
        out = []
        for k in self.spec.position_lags:
            post = self._at(k)["post"][port]
            out.append([clean(post["x"], 1), clean(post["y"], 1)])
        return out

    def consumed(self, count=None):
        """Names of the inputs the game consumed for self, oldest first, ending at the newest frame."""
        count = self.spec.window - self.delay + 1 if count is None else count
        return [self.spec.actions[a] for a in list(self.inputs)[-count:]]

    def build(self, pending, self_inputs=None):
        """Prompt state for the newest frame; pending holds the delay-1 names of the queued inputs, self_inputs overrides the log of consumed inputs."""
        s = self.spec
        pending = list(pending)
        logged = self.consumed() if self_inputs is None else list(self_inputs)
        if len(pending) != self.delay - 1:
            raise ValueError(f"expected {self.delay - 1} pending inputs, got {len(pending)}")
        now = self._at(0)
        stage = now["stage"]
        if stage not in s.stage_geometry:
            raise ValueError(f"stage {stage} has no geometry in the dataset")
        if "vel_self_y" not in now["post"][self.sp] or (now["items"] and "owner" not in now["items"][0]):
            raise ValueError(f"this recording lacks velocity or item owner fields; the dataset needs Slippi {'.'.join(map(str, s.min_version))} or later")
        return {
            "stage": {"name": stage, **s.stage_geometry[stage]},
            "self": self._view(self.sp, {"can_act": self.can_act()}),
            "opponent": self._view(self.op),
            "projectiles": self._projectiles(),
            "history": {
                "opponent_actions": self._events(self.op), "self_actions": self._events(self.sp),
                "self_xy_4_8_16_frames_ago": self._lagged_xy(self.sp), "opponent_xy_4_8_16_frames_ago": self._lagged_xy(self.op),
                "self_inputs": run_lengths(logged), "self_inputs_pending": run_lengths(pending),
            },
        }
