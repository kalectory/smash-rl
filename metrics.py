"""Opt-in play metrics computed from the decision stream of one game: damage, moves started, repeated inputs and how each stock was lost."""
from collections import deque

PRESS = {"jump_neutral": "X", "jump_left": "X", "jump_right": "X", "attack_neutral": "A", "attack_left": "C-side", "attack_right": "C-side", "attack_up": "C-up", "attack_down": "C-down",
         "special_up": "B", "grab": "Z"}
MOVES = {
    "smashes": ("FSMASH_HIGH", "FSMASH_MID_HIGH", "FSMASH_MID", "FSMASH_MID_LOW", "FSMASH_LOW", "UPSMASH", "DOWNSMASH"),
    "aerials": ("NAIR", "FAIR", "BAIR", "UAIR", "DAIR"), "grabs": ("GRAB", "GRAB_RUNNING"), "dives": ("FALCON_DIVE_GROUND", "FALCON_DIVE_AIR"),
    "jumps": ("KNEE_BEND", "JUMPING_ARIAL_FORWARD", "JUMPING_ARIAL_BACKWARD"), "rolls": ("ROLL_FORWARD", "ROLL_BACKWARD"), "air_dodges": ("AIRDODGE",),
    "jabs": ("NEUTRAL_ATTACK_1",), "shields": ("SHIELD_START",),
}
FREE = ("FALLING", "FALLING_AERIAL", "TUMBLING", "JUMPING_FORWARD", "JUMPING_BACKWARD", "JUMPING_ARIAL_FORWARD", "JUMPING_ARIAL_BACKWARD", "DAMAGE_FLY_NEUTRAL",
        "DAMAGE_FLY_TOP", "DAMAGE_FLY_LOW", "DAMAGE_FLY_HIGH", "DAMAGE_FLY_ROLL", "DAMAGE_AIR_1", "DAMAGE_AIR_2", "DAMAGE_AIR_3")
LEDGE = ("EDGE_CATCHING", "EDGE_HANGING")
EDGE_MARGIN, WINDOW = 25.0, 900


class GameMetrics:
    """Call with (frame, state, action name) for every decision, then finish(result) for the metrics dict."""

    def __init__(self, delay=9, decide_every=1):
        self.delay, self.every = delay, decide_every
        self.counts = {key: 0 for key in ("decisions", "could_matter", "repeats", "held_presses", "press_choices", *MOVES)}
        self.dealt = self.taken = 0.0
        self.before = None
        self.last_name = None
        self.chosen = {}
        self.unresolved = deque()
        self.window = deque(maxlen=WINDOW)
        self.deaths = []
        self.choices = {key: {} for key in ("all", "could_matter", "off_stage", "off_stage_free")}

    def __call__(self, frame, state, name):
        me, them = state["self"], state["opponent"]
        counts, before = self.counts, self.before
        counts["decisions"] += 1
        while self.unresolved and self.unresolved[0][0] + self.delay - 1 <= frame:
            _, chosen, previous = self.unresolved.popleft()
            if me["can_act"]:
                counts["could_matter"] += 1
                self.choices["could_matter"][chosen] = self.choices["could_matter"].get(chosen, 0) + 1
                counts["repeats"] += chosen == previous
                counts["press_choices"] += chosen in PRESS
                counts["held_presses"] += chosen in PRESS and PRESS[chosen] == PRESS.get(previous)
        self.unresolved.append((frame, name, self.last_name))
        self.last_name = name
        for step in range(self.every):
            self.chosen[frame + step] = name
        self.chosen.pop(frame - self.delay - 2, None)
        if before is not None:
            mine, theirs = before["self"], before["opponent"]
            if me["stocks"] < mine["stocks"]:
                self.deaths.append(self._death())
                self.window.clear()
            elif me["percent"] > mine["percent"]:
                self.taken += me["percent"] - mine["percent"]
            if them["stocks"] == theirs["stocks"] and them["percent"] > theirs["percent"]:
                self.dealt += them["percent"] - theirs["percent"]
            if me["action"] != mine["action"] or me["action_frame"] < mine["action_frame"]:
                for key, actions in MOVES.items():
                    counts[key] += me["action"] in actions
        left, right = state["stage"]["main_x"]
        effective, earlier = self.chosen.get(frame - self.delay), self.chosen.get(frame - self.delay - 1)
        free = before is not None and before["self"]["action"] in FREE and before["self"]["hitstun_left"] == 0
        off = bool(me["airborne"]) and me["action"] not in LEDGE and (not left <= me["x"] <= right or me["y"] < -2)
        for key in ("all",) + (("off_stage",) if off else ()) + (("off_stage_free",) if off and me["hitstun_left"] == 0 else ()):
            self.choices[key][name] = self.choices[key].get(name, 0) + 1
        self.window.append({"air": bool(me["airborne"]), "off": off, "x": me["x"], "y": me["y"], "hitstun": me["hitstun_left"], "action": me["action"],
                            "asked": effective == "special_up" and off, "held": effective == "special_up" and earlier == "special_up" and free and off,
                            "blast": state["stage"]["blast"]})
        self.before = state

    def _death(self):
        """Where and how the stock that just ended was lost, from the frames since Falcon last stood on something."""
        if not self.window:
            return {"where": "unknown", "kind": "unknown"}
        frames = list(self.window)
        start = max((i + 1 for i, row in enumerate(frames) if not row["air"]), default=0)
        fall, last = frames[start:] or frames[-1:], frames[-1]
        blast = last["blast"]
        where = ("bottom" if last["y"] < blast["bottom"] + EDGE_MARGIN else "side" if not blast["left"] + EDGE_MARGIN <= last["x"] <= blast["right"] - EDGE_MARGIN
                 else "top" if last["y"] > blast["top"] - EDGE_MARGIN else "other")
        dive = next((i for i, row in enumerate(fall) if row["action"].startswith("FALCON_DIVE")), None)
        dodge = next((i for i, row in enumerate(fall) if row["action"] == "AIRDODGE"), None)
        first = min(i for i in (dive, dodge, len(fall)) if i is not None)
        if where != "bottom" or last["hitstun"] > 0:
            kind = "knocked_out"
        elif dive is not None and (dodge is None or dive < dodge):
            kind = "fell_after_dive"
        elif dodge is not None:
            kind = "fell_after_air_dodge"
        else:
            kind = "fell_without_dive"
        return {"where": where, "kind": kind, "airborne_frames": len(fall), "asked_up_special": any(row["asked"] for row in fall[:first]),
                "held_up_special_frames": sum(row["held"] for row in fall[:first]), "y_at_dive": fall[dive]["y"] if dive is not None else None}

    def finish(self, result):
        """The metrics dict; the stock that ended the game is not in the decision stream and is read from the result."""
        deaths = list(self.deaths)
        if result["self"]["stocks_lost"] > len(deaths):
            deaths.append(self._death())
        fell = [d for d in deaths if d["kind"].startswith("fell")]
        return {**self.counts, "damage_dealt": round(self.dealt, 1), "damage_taken": round(self.taken, 1), "deaths": deaths, "choices": self.choices, "recovery_deaths": len(fell),
                "recovery_deaths_without_dive": sum(d["kind"] != "fell_after_dive" for d in fell),
                "recovery_deaths_up_special_asked_no_dive": sum(d["kind"] != "fell_after_dive" and d["asked_up_special"] for d in fell),
                "recovery_deaths_up_special_held": sum(d["held_up_special_frames"] >= 3 for d in fell)}
