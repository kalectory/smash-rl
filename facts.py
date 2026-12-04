"""Short plain-language facts computed from one prompt state, for the optional Facts line after the state JSON."""
import math

VERSION = "v1"
HELD_VERSION = "h1"
HELD_AGAIN = {"attack_neutral": "attack", "attack_left": "attack", "attack_right": "attack", "attack_up": "attack", "attack_down": "attack", "grab": "grab",
              "special_up": "start Falcon Dive", "jump_neutral": "jump", "jump_left": "jump", "jump_right": "jump"}
HELD_ALSO = {"attack_left": "attack_right", "attack_right": "attack_left", "jump_neutral": "jump_left or jump_right",
             "jump_left": "jump_neutral or jump_right", "jump_right": "jump_neutral or jump_left"}
SPECIAL_NAMED_FRAMES = 3
MARK = "\nFacts: "
INVALID = (KeyError, TypeError, ValueError, IndexError, OverflowError)
GRAVITY, TERMINAL_FALL, KNOCKBACK_DECAY = 0.13, 2.9, 0.051
JUMP_RISE, DIVE_RISE, LEDGE_REACH = 28.0, 37.0, 18.0
REACH_X, REACH_Y, NEAR_X = 20.0, 20.0, 45.0
EDGE_WARNING_FRAMES, PROJECTILE_FRAMES, MAX_LANDING_FRAMES = 30, 60, 90
LCANCEL_LEAD = (1, 3)
PROJECTION, AIR_SPEED = 0.7, 1.12
AERIALS = ("NAIR", "FAIR", "BAIR", "UAIR", "DAIR")
HELPLESS = ("DEAD_FALL", "SPECIAL_FALL_FORWARD", "SPECIAL_FALL_BACK")
DIVING = ("FALCON_DIVE_GROUND", "FALCON_DIVE_AIR")
LEDGE = ("EDGE_CATCHING", "EDGE_HANGING")
LYING = ("TECH_MISS_UP", "TECH_MISS_DOWN", "LYING_GROUND_UP", "LYING_GROUND_DOWN", "LYING_GROUND_UP_HIT", "DAMAGE_GROUND")
HOLDING = ("GRAB_PULLING", "GRAB_RUNNING_PULLING", "GRAB_WAIT", "GRAB_PUMMEL")
HELD = ("GRAB_PULLING_HIGH", "GRABBED_WAIT_HIGH", "PUMMELED_HIGH", "GRAB_PULL", "GRABBED", "GRAB_PUMMELED")
SHIELDING = ("SHIELD_START", "SHIELD", "SHIELD_REFLECT", "SHIELD_STUN")
DODGING = ("ROLL_FORWARD", "ROLL_BACKWARD", "SPOTDODGE", "AIRDODGE")
RUNNING = ("WALK_SLOW", "WALK_MIDDLE", "WALK_FAST", "DASHING", "RUNNING", "RUN_DIRECT", "RUN_BRAKE", "TURNING_RUN", "KNEE_BEND")
ATTACK_STARTS = ("NEUTRAL_ATTACK", "LOOPING_ATTACK", "DASH_ATTACK", "FTILT", "UPTILT", "DOWNTILT", "FSMASH", "UPSMASH", "DOWNSMASH", "GETUP_ATTACK",
                 "GROUND_ATTACK", "EDGE_ATTACK")
SPECIAL_WORDS = ("LASER", "SHINE", "SIDE_B", "UP_B", "DOWN_B", "NEUTRAL_B", "FALCON_PUNCH", "RAPTOR_BOOST", "FALCON_KICK", "FALCON_DIVE")


def delay_of(state):
    """Frames until the choice takes effect: one more than the queued inputs."""
    return 1 + sum(int(count) for _, count in state["history"]["self_inputs_pending"])


def gone(action):
    """True between losing a stock and standing on the stage again."""
    return (action.startswith("DEAD_") and action not in HELPLESS) or action.startswith("ON_HALO") or action.startswith("ENTRY")


def off_stage(player, stage):
    left, right = stage["main_x"]
    inside = left <= player["x"] <= right
    return bool(player["airborne"]) and player["action"] not in LEDGE and (not inside or player["y"] < -2)


def nearer_edge(x, stage):
    """(side of the nearer edge, direction to the stage center, distance inside that edge, negative when past it)."""
    left, right = stage["main_x"]
    if x < (left + right) / 2:
        return "left", "right", x - left
    return "right", "left", right - x


def drift(player, xy_4_ago):
    """Horizontal speed in units per frame: exact in the air, from the last four frames on the ground."""
    if player["airborne"] or player["hitstun_left"] > 0:
        return player["vel"][0] + player["knockback"][0]
    speed = (player["x"] - xy_4_ago[0]) / 4
    return speed if abs(speed) <= 6 else 0.0


def fall(player, stage, frames, speed_x):
    """(frames until landing or None, height after `frames` frames) for a free fall under Falcon's gravity."""
    x, y = player["x"], player["y"]
    vy, (kx, ky) = player["vel"][1], player["knockback"]
    left, right = stage["main_x"]
    floors = [(left, right, 0.0)] + [tuple(p) for p in stage.get("platforms_x1_x2_y", ()) if not isinstance(p[2], str)]
    y_then = y
    for frame in range(1, MAX_LANDING_FRAMES + 1):
        before = y
        x, y = x + speed_x, y + vy + ky
        tops = [top for x1, x2, top in floors if x1 <= x <= x2 and before >= top > y]
        if tops:
            return frame, (max(tops) if frame <= frames else y_then)
        if frame == frames:
            y_then = y
        vy = vy if vy < -TERMINAL_FALL else max(vy - GRAVITY, -TERMINAL_FALL)
        size = math.hypot(kx, ky)
        if size > 0:
            scale = max(0.0, size - KNOCKBACK_DECAY) / size
            kx, ky = kx * scale, ky * scale
    return None, y_then


def status(player, delay, who="They are"):
    """One sentence on what a player is stuck in, or None."""
    action, stun = player["action"], int(player["hitstun_left"])
    if stun > 0:
        return f"{who} in hitstun for {stun} more frames." if stun > delay else f"{who} in hitstun for only {stun} more frames."
    if action in LYING:
        return f"{who} lying on the ground."
    if action in HELPLESS:
        return f"{who} helpless until landing."
    if action.endswith("_LANDING") or action == "LANDING_SPECIAL":
        return f"{who} in landing lag."
    if action.startswith("SHIELD_BREAK"):
        return f"{who} stunned by a broken shield."
    return None


def doing(action):
    """What the opponent's action means for Falcon, or None."""
    if action in SHIELDING:
        return "They are shielding."
    if action in DODGING:
        return "They are dodging."
    if action in ("GRAB", "GRAB_RUNNING"):
        return "They are trying to grab."
    if action in AERIALS or action.startswith(ATTACK_STARTS):
        return f"They are attacking ({action})."
    if any(word in action for word in SPECIAL_WORDS):
        return f"They are using a special move ({action})."
    return None


def self_facts(state):
    me, stage, delay = state["self"], state["stage"], delay_of(state)
    action = me["action"]
    if gone(action):
        return ["You are respawning."]
    side, toward, inside = nearer_edge(me["x"], stage)
    if action in LEDGE:
        return [f"You are hanging on the {side} ledge. The stage is to your {toward}."]
    speed = drift(me, state["history"]["self_xy_4_8_16_frames_ago"][0])
    falling = bool(me["airborne"]) and action not in DODGING and not action.startswith("FALCON_DIVE")
    inside = inside if me["airborne"] else max(0.0, inside)
    landing, y_then = fall(me, stage, delay, speed) if falling else (None, me["y"])
    out = []
    if off_stage(me, stage):
        level = f"{-me['y']:.0f} below" if me["y"] < 0 else f"{me['y']:.0f} above"
        where, back = (f"{-inside:.0f} past the {side} edge", toward) if inside < 0 else (f"under the stage, {inside:.0f} inside the {side} edge", side)
        out.append(f"You are OFF STAGE, {where} and {level} the ledge. The way back is to your {back}.")
        depth, jumps = max(0.0, -y_then), int(me["jumps_left"])
        if action in HELPLESS:
            out.append(f"You are helpless and only holding {back} can still help.")
        elif action == "AIRDODGE":
            out.append("You are air dodging and will be helpless after it.")
        elif action in DIVING:
            out.append(f"Falcon Dive is in progress and holding {back} steers it.")
        else:
            if me["hitstun_left"] > 0:
                out.append(status(me, delay, "You are"))
            if inside < 0 and y_then > 0 and y_then * AIR_SPEED >= -inside * TERMINAL_FALL * 1.5:
                reach = f"You are high enough that holding {back} brings you back over the stage."
            elif depth <= DIVE_RISE + LEDGE_REACH:
                reach = "special_up alone can reach the ledge from this height."
            elif jumps > 0 and depth <= JUMP_RISE + DIVE_RISE + LEDGE_REACH:
                reach = "You are too low for special_up alone, but the jump and then special_up can reach the ledge."
            elif jumps > 0:
                reach = "You are very low, and only the jump and special_up at once might reach the ledge."
            else:
                reach = "You are very low, and special_up is the only thing left."
            out.append(f"You have {jumps} jump{'' if jumps == 1 else 's'} left. {reach}")
        return out
    if me["airborne"]:
        out.append(f"You are in the air above the stage, {inside:.0f} from the {side} edge" + (f", landing in about {landing} frames." if landing else "."))
    else:
        out.append(f"You are on stage on {'the ground' if me['y'] < 1 else 'a platform'}, {inside:.0f} from the {side} edge.")
    left, right = stage["main_x"]
    moving = bool(me["airborne"]) or me["hitstun_left"] > 0 or action in RUNNING
    if moving and abs(speed) > 0.25:
        way = "right" if speed > 0 else "left"
        frames = ((right - me["x"]) if speed > 0 else (me["x"] - left)) / abs(speed)
        if landing and landing <= frames:
            pass
        elif frames <= delay:
            out.append(f"You are moving {way} and will cross the {way} edge before your choice takes effect.")
        elif frames <= EDGE_WARNING_FRAMES:
            out.append(f"You are moving {way} and will cross the {way} edge in about {frames:.0f} frames.")
    if action in HOLDING:
        out.append("You are holding the opponent.")
    elif action in HELD:
        out.append("The opponent is holding you.")
    elif action in DIVING:
        out.append("Falcon Dive is in progress and leaves you helpless until you land.")
    elif action in AERIALS and landing and delay + LCANCEL_LEAD[0] <= landing <= delay + LCANCEL_LEAD[1]:
        out.append("Your aerial attack lands soon, so the L-cancel input is due now.")
    else:
        stuck = status(me, delay, "You are")
        out += [stuck] if stuck else []
    return out


def opponent_facts(state):
    me, them, stage, delay = state["self"], state["opponent"], state["stage"], delay_of(state)
    action = them["action"]
    if gone(me["action"]) or off_stage(me, stage):
        return []
    if gone(action):
        return ["The opponent is respawning and cannot be hit yet."]
    dx, dy = them["x"] - me["x"], them["y"] - me["y"]
    side = "right" if dx > 0 else "left"
    height = "level with you" if abs(dy) < 5 else f"{abs(dy):.0f} {'above' if dy > 0 else 'below'} you"
    history = state["history"]
    before = history["opponent_xy_4_8_16_frames_ago"][0][0] - history["self_xy_4_8_16_frames_ago"][0][0]
    rate = (dx - before) / 4
    then = dx + PROJECTION * rate * delay if abs(rate) <= 8 else dx
    then_side = "right" if then > 0 else "left"
    if abs(then) <= REACH_X and abs(dy) <= REACH_Y:
        reach = "in reach"
    elif abs(then) <= REACH_X:
        reach = "above your reach" if dy > 0 else "below your reach"
    else:
        reach = "close" if abs(then) <= NEAR_X else "far"
    out = [f"The opponent is {abs(dx):.0f} to your {side} and {height}; when your choice takes effect, about {abs(then):.0f} to your {then_side}, {reach}."]
    out.append("You are facing them." if (me["facing"] == "right") == (dx > 0) else "You are facing away from them.")
    edge, _, inside = nearer_edge(them["x"], stage)
    if action in LEDGE:
        out.append(f"They are hanging on the {edge} ledge.")
    elif off_stage(them, stage):
        out.append(f"They are off stage past the {edge} edge." if inside < 0 else f"They are under the stage near the {edge} edge.")
    stuck = status(them, delay)
    if stuck:
        out.append(stuck)
    elif them["invulnerable"]:
        out.append("They cannot be hit right now.")
    else:
        act = doing(action)
        out += [act] if act else []
    return out


def projectile_facts(state):
    me = state["self"]
    soonest = None
    for item in state["projectiles"]:
        gap = item["x"] - me["x"]
        if item["owner"] == "self" or item["vx"] == 0 or (item["vx"] > 0) == (gap > 0) or abs(item["y"] - me["y"]) > 30:
            continue
        frames = abs(gap) / abs(item["vx"])
        if frames <= PROJECTILE_FRAMES and (soonest is None or frames < soonest[0]):
            soonest = (frames, item["type"], "right" if gap > 0 else "left")
    if soonest is None:
        return []
    return [f"A projectile ({soonest[1]}) is coming from your {soonest[2]} and reaches you in about {soonest[0]:.0f} frames."]


def facts(state):
    """The fact sentences for one state; a part whose fields are missing is left out."""
    out = []
    for part in (self_facts, opponent_facts, projectile_facts):
        try:
            out += part(state)
        except INVALID:
            pass
    return out


def held_fact(state):
    """Which press is still held at the end of the queued inputs, and that choosing it again will not press it again; empty when none is."""
    history = state["history"]
    runs = [run for run in list(history["self_inputs"]) + list(history["self_inputs_pending"]) if run[1] > 0]
    merged = []
    for name, count in runs:
        if merged and merged[-1][0] == name:
            merged[-1][1] += count
        else:
            merged.append([name, count])
    if not history["self_inputs_pending"] or not merged:
        return []
    name = merged[-1][0]
    if name == "up" and len(merged) > 1 and merged[-2] == ["special_up", SPECIAL_NAMED_FRAMES]:
        name = "special_up"
    if name not in HELD_AGAIN:
        return []
    also = f", or {HELD_ALSO[name]} straight after it," if name in HELD_ALSO else ""
    return [f"The last input you queued is {name}. Choosing {name} again{also} only keeps it held and will not {HELD_AGAIN[name]} again. "
            f"To {HELD_AGAIN[name]} again, choose a different input for one frame first."]


def facts_text(state, held=False, base=True):
    """The facts as one line of text, empty when nothing could be computed; held adds the held-press sentence, base=False leaves only that one."""
    out = facts(state) if base else []
    if held:
        try:
            out += held_fact(state)
        except INVALID:
            pass
    return " ".join(out)


def facts_block(state, held=False, base=True):
    """What the prompt appends after the state JSON: the marker and the facts, or nothing."""
    text = facts_text(state, held, base)
    return f"{MARK}{text}" if text else ""
