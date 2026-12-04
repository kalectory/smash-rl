"""Dataset constants and tables, read from spec_snapshot.json."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

SNAPSHOT = Path(__file__).resolve().parent / "spec_snapshot.json"


class Spec:
    def __init__(self, raw):
        self.raw = raw
        self.source = raw["source"]
        self.delay = raw["delay"]
        self.window = raw["window"]
        self.first_frame = raw["first_frame"]
        self.min_version = tuple(raw["min_version"])
        self.stage_geometry = raw["stage_geometry"]
        self.internal = tuple(raw["internal"])
        self.inputs = tuple((name, bit, code) for name, bit, code in raw["inputs"])
        self.buttons = tuple(raw["buttons"])
        self.sticks = tuple(raw["sticks"])
        self.csticks = tuple(raw["csticks"])
        self.light_trigger = raw["light_trigger"]
        self.special_hold = raw["special_hold"]
        self.fast_fall_y = raw["fast_fall_y"]
        self.actions = tuple(raw["actions"])
        self.index = {name: i for i, name in enumerate(self.actions)}
        self.carry_source = tuple(raw["carry_source"])
        self.decode_button = tuple(raw["decode_button"])
        self.decode_cstick = tuple(raw["decode_cstick"])
        self.decode = dict(raw["decode"])
        self.meaning = dict(raw["meaning"])
        self.character_state_start = raw["character_state_start"]
        self.projectile_types = frozenset(raw["projectile_types"])
        self.resting_hazards = frozenset(raw["resting_hazards"])
        self.projectile_jump = raw["projectile_jump"]
        self.item_names = {int(k): v for k, v in raw["item_names"].items()}
        self.max_projectiles = raw["max_projectiles"]
        self.max_events = raw["max_events"]
        self.position_lags = tuple(raw["position_lags"])
        self.common_names = {int(k): v for k, v in raw["common_names"].items()}
        self.pre_fields = tuple((n, o, np.dtype(d)) for n, o, d in raw["pre_fields"])
        self.post_fields = tuple((n, o, np.dtype(d)) for n, o, d in raw["post_fields"])
        self.item_fields = tuple((n, o, np.dtype(d)) for n, o, d in raw["item_fields"])
        self.has_lock_table = raw["locked"] is not None
        self.has_special_names = raw["specials"] is not None
        self.locked = np.zeros((400, 201), bool)
        for state, spans in (raw["locked"] or {}).items():
            for first, last in spans:
                self.locked[int(state), first + 1:last + 2] = True
        self.specials = {}
        for key, name in (raw["specials"] or {}).items():
            character, state = key.split(":")
            self.specials[(int(character), int(state))] = name

    def action_name(self, character, state):
        if state < self.character_state_start:
            return self.common_names.get(state, f"UNKNOWN_{state}")
        return self.specials.get((character, state), f"CHARACTER_STATE_{state}")

    def character_name(self, character):
        return self.internal[character] if character < len(self.internal) else f"CHARACTER_{character}"

    def item_name(self, kind):
        return self.item_names.get(int(kind), f"ITEM_{int(kind)}")

    def provenance(self):
        return {**self.source, "has_lock_table": self.has_lock_table, "has_special_names": self.has_special_names}


@lru_cache(maxsize=4)
def load(path=None):
    path = Path(path) if path else SNAPSHOT
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Restore spec_snapshot.json from this repository.")
    return Spec(json.loads(path.read_text()))
