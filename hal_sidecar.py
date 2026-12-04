"""HAL (ericyuegu/hal, MIT) as a subprocess for opponent.py under HAL's own venv: one version-neutral frame in on stdin, the next frame's controller out (see README.md)."""
import argparse
import hashlib
import json
import os
import pickle
import struct
import sys
import time
import traceback
from pathlib import Path

# name: (fixed prefix, replan interval, horizon, identity, return target or None for the checkpoint's p90); the harness blocks on HAL, so the whole delay is a fixed prefix as in scripts/control_timing.py:62-65.
PROFILES = {
    "ranked": (3, 4, 8, "IBDW#0", 120.0),  # hal/eval/ranked.py: FrameTiming(2, 1, 3, 4, 8) at :82-83, RankedConfig.advantage 120.0 at :65, identity IBDW#0 at :392
    "local": (0, 2, 4, "IBDW#0", None),  # hal/scripts/policy.py _play_local: FrameTiming(0, 0, 0, 2, 4), --imitate default IBDW#0, return_p90
    "d2r2": (2, 2, 4, "anonymous", None),  # scripts/eval_kv_cache.py cached-prefix-two CPU-9 protocol: FrameTiming(0, 0, 2, 2, 4), player_identity None, p90
    "d3r2": (3, 2, 8, "IBDW#0", 120.0),  # harness-defined, not a HAL configuration: ranked conditioning with replanning every 2 frames
}
POST_NAMES = {"character": "character", "state": "action", "facing": "direction", "percent": "percent", "shield": "shield", "last_attack_landed": "last_attack_landed",
              "combo_count": "combo_count", "last_hit_by": "last_hit_by", "stocks": "stock", "state_age": "state_age", "misc_as": "misc_as", "airborne": "airborne",
              "ground": "ground", "jumps": "jumps_used", "l_cancel": "l_cancel", "hurtbox": "hurtbox_state", "hitlag": "hitlag_left", "animation_index": "animation_index",
              "instance_hit_by": "last_hit_by_instance", "instance_id": "instance_id"}
VELOCITY_NAMES = (("vel_self_x_air", "self_x_air"), ("vel_self_y", "self_y"), ("vel_attack_x", "knockback_x"), ("vel_attack_y", "knockback_y"), ("vel_self_x_ground", "self_x_ground"))
BUTTON_BITS = {"A": 0x0100, "B": 0x0200, "X": 0x0400, "Y": 0x0800, "Z": 0x0010, "R": 0x0020, "L": 0x0040, "D_UP": 0x0008}
SOURCE_FILE = "hal-source.json"


def read_message(stream):
    header = stream.read(4)
    if len(header) < 4:
        return None
    size = struct.unpack("<I", header)[0]
    data = stream.read(size)
    if len(data) < size:
        return None
    return pickle.loads(data)


def write_message(stream, payload):
    data = pickle.dumps(payload, protocol=4)
    stream.write(struct.pack("<I", len(data)) + data)
    stream.flush()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_post(raw):
    """libmelee-fork canonical Post dict (melee/_canonical.py read_post) from the raw Slippi post-frame fields the harness decodes; absent fields stay None."""
    if raw is None:
        return None
    post = {new: raw.get(old) for old, new in POST_NAMES.items()}
    post["position"] = {"x": raw.get("x"), "y": raw.get("y")}
    flags = tuple(raw.get(f"flags{i}") for i in range(1, 6))
    post["state_flags"] = flags if None not in flags else None
    velocities = {new: raw.get(old) for old, new in VELOCITY_NAMES}
    post["velocities"] = velocities if None not in velocities.values() else None
    return post


def canonical_pre(raw):
    """Canonical Pre dict (melee/_canonical.py read_pre) for the fields HAL reads: sticks, physical triggers and physical buttons."""
    if raw is None:
        return None
    return {"joystick": {"x": raw.get("joy_x"), "y": raw.get("joy_y")}, "cstick": {"x": raw.get("c_x"), "y": raw.get("c_y")},
            "triggers": raw.get("trigger"), "buttons": raw.get("buttons"), "buttons_physical": raw.get("buttons_physical"),
            "triggers_physical": {"l": raw.get("trigger_l"), "r": raw.get("trigger_r")}}


def canonical_item(raw):
    """Canonical Item dict (melee/_canonical.py read_item); owner stays the raw Slippi value (-1 or 0..3) as in the fork."""
    return {"type": raw.get("type"), "state": raw.get("state"), "direction": raw.get("facing"), "velocity": {"x": raw.get("vx"), "y": raw.get("vy")},
            "position": {"x": raw.get("x"), "y": raw.get("y")}, "damage": raw.get("damage"), "timer": raw.get("timer"), "id": raw.get("spawn_id"),
            "owner": raw.get("owner"), "instance_id": raw.get("instance_id")}


def canonical_frame(message, stage):
    """The dict hal/sim/session.py:218-222 canonical_frame() builds from the fork's GameState.to_canonical_dict(), from one harness frame message."""
    ports = {}
    for port in (1, 2):
        post, pre = message["post"].get(port), message["pre"].get(port)
        if post is not None:
            ports[port] = {"leader": {"pre": canonical_pre(pre), "post": canonical_post(post)}, "follower": None}
    return {"id": int(message["frame"]), "ports": ports, "items": [canonical_item(item) for item in message["items"]], "stage": stage}


class HalPlayer:
    """HAL's PolicyBatchAdapter driven one frame at a time, the way its __call__ does (hal/eval/policy.py:139-166)."""

    def __init__(self, args):
        import torch
        import melee
        from hal.eval.policy import PolicyBatchAdapter
        from hal.eval.scheduling import FrameTiming
        from hal.inference.action_sequence_artifact import load_action_sequence_policy
        from hal.inference.api import RuntimeConfig
        from hal.inference.engine import freeze_inference_runtime
        from hal.sim.rollout import Slot
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        torch.manual_seed(args.seed)
        prefix, replan, horizon, profile_identity, profile_return = PROFILES[args.profile]
        self.melee = melee
        self.port, self.opponent_port = args.port, args.opponent_port
        self.character = melee.Character[args.character]
        started = time.perf_counter()
        # hal/eval/ranked.py:259-270 and hal/scripts/policy.py:187-196: kv_cache history, one stream, a single transport delay, prepared horizon and prefix.
        self.policy = load_action_sequence_policy(args.bundle, device="cpu", seed=args.seed, compiled=False, history_mode="kv_cache", kv_update_frames=replan)
        runtime = RuntimeConfig(1, (0,), replan_interval_frames=replan)
        self.policy.prepare_prediction(runtime, horizon, prefix)
        self.timing = FrameTiming(0, 0, prefix, replan, horizon)
        chosen = profile_identity if args.identity is None else args.identity
        identity = None if chosen in ("", "none", "anonymous") else chosen
        player_id = self.policy._player_id(identity)  # hal/inference/action_sequence_policy.py:175 raises on a code absent from the checkpoint
        target = profile_return if args.desired_return is None else args.desired_return
        desired_return = self.policy.return_p90 if target is None else float(target)
        # Every HAL entry point uses observed actions except the official window profile (hal/scripts/policy.py:174).
        self.adapter = PolicyBatchAdapter(self.policy, runtime, self.timing, player_identity=identity, desired_return=desired_return,
                                          temperature=args.temperature, observed_actions=True)
        self.slot = Slot(0, self.port)
        self.load_seconds = time.perf_counter() - started
        self.matchup = None
        self.stage = None
        self.info = {"prefix": prefix, "replan": replan, "horizon": horizon, "identity": identity or "anonymous", "desired_return": desired_return,
                     "player_id": int(player_id), "return_target": "p90" if target is None else "fixed",
                     "return_p90": self.policy.return_p90, "checkpoint_sha256": self.policy.checkpoint_sha256, "policy_name": self.policy.spec.name,
                     "sampling_seed": self.policy.sampling_seed, "kv_update_frames": replan, "device": "cpu", "dtype": "float32"}
        freeze_inference_runtime()

    def step(self, message):
        from hal.controller import controller_to_action_vec
        from hal.eval.observations import applied_action_from_frame
        from hal.inference.action_sequence_artifact import REQUIRED_OBSERVATION_FIELDS
        from hal.representation.observations import flatten_canonical_frame, project_observation_columns
        from hal.sim.rollout import ObservationRow
        if not message.get("exact", True):
            raise ValueError("frame without raw Slippi fields; HAL would see approximated features")
        if self.stage is None:
            self.stage = int(self.melee.Stage[message["stage"]].value)
        frame = canonical_frame(message, self.stage)
        if self.matchup is None:
            # hal/eval/netplay.py:95-98 and hal/sim/worker.py:100-103 read each port's character from the first live frame's post.
            self.matchup = {"stage": self.stage, "character": {port: int(frame["ports"][port]["leader"]["post"]["character"]) for port in (1, 2)}}
            if self.matchup["character"][self.port] != self.character.value:
                raise ValueError(f"port {self.port} plays character {self.matchup['character'][self.port]}, expected {self.character.name}")
        # hal/sim/worker.py:104-112 flattens {**frame, "_matchup": metadata}; hal/eval/observations.py:59-72 projects the required columns and reads the applied pre.
        flat = project_observation_columns(flatten_canonical_frame({**frame, "_matchup": self.matchup}), REQUIRED_OBSERVATION_FIELDS)
        applied = controller_to_action_vec(applied_action_from_frame(frame, self.port))
        before = self.adapter._states[self.slot].scheduler.sequence if self.slot in self.adapter._states else 0
        action = self.adapter._step({self.slot: ObservationRow(frame["id"], flat, applied)})[self.slot]
        scheduler = self.adapter._states[self.slot].scheduler
        return action, scheduler.sequence != before, scheduler

    def counters(self, scheduler):
        return {"deadline_misses": scheduler.deadline_misses, "prefix_mismatches": scheduler.prefix_mismatches, "transport_corrections": scheduler.transport_corrections,
                "exhausted_chunks": scheduler.exhausted_chunks, "neutral_fallback_frames": scheduler.neutral_fallback_frames, "submission_gaps": scheduler.submission_gaps,
                "neutral_actions": self.adapter.neutral_actions, "total_actions": self.adapter.total_actions}


class FakeAction:
    def __init__(self, main_x, main_y, c_x, c_y, trigger_l, trigger_r, buttons):
        self.main_x, self.main_y, self.c_x, self.c_y, self.trigger_l, self.trigger_r, self.buttons = main_x, main_y, c_x, c_y, trigger_l, trigger_r, buttons


class FakeHal:
    """No torch, no HAL: walks toward the opponent and presses A on even frames, and reports what it saw so tests can check ports and controller delivery."""

    def __init__(self, args):
        self.port, self.opponent_port = args.port, args.opponent_port
        self.load_seconds = 0.0
        self.sent = {}
        self.info = {"prefix": 0, "replan": 1, "horizon": 1, "identity": "fake", "fake": True}
        self.observed = {"checked": 0, "mismatched": 0}
        self.seen = []

    def step(self, message):
        frame = canonical_frame(message, message["stage"])
        number = frame["id"]
        ego, opponent = frame["ports"][self.port]["leader"], frame["ports"][self.opponent_port]["leader"]
        sent = self.sent.pop(number, None)
        if sent is not None and ego["pre"] is not None:
            self.observed["checked"] += 1
            pre = ego["pre"]
            self.observed["mismatched"] += (pre["buttons_physical"] & 0x0F78) != sent.buttons or abs(pre["joystick"]["x"] - sent.main_x) > 0.02
        toward = 1.0 if opponent["post"]["position"]["x"] > ego["post"]["position"]["x"] else -1.0
        action = FakeAction(toward, 0.0, 0.0, 0.0, 0.0, 0.0, BUTTON_BITS["A"] if number % 2 == 0 else 0)
        self.sent[number + 1] = action
        self.seen.append({"frame": number, "ego_x": ego["post"]["position"]["x"], "opponent_x": opponent["post"]["position"]["x"],
                          "ego_character": ego["post"]["character"], "items": len(frame["items"])})
        return action, True, None

    def counters(self, scheduler):
        return dict(self.observed, last_seen=self.seen[-1] if self.seen else None)


def describe_source(args):
    """Commit and hashes of the HAL code and bundle this sidecar runs, read from the venv's hal-source.json written at install."""
    out = {}
    source = Path(sys.prefix, SOURCE_FILE)
    if source.is_file():
        out.update(json.loads(source.read_text()))
    if not args.fake:
        from importlib import metadata
        out["packages"] = {name: metadata.version(name) for name in ("hal", "torch", "melee", "numpy")}
        out["bundle"] = os.path.basename(args.bundle)
        out["bundle_sha256"] = file_sha256(args.bundle)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True, help="path to a HAL .hal bundle")
    p.add_argument("--port", type=int, default=2, help="the port HAL plays")
    p.add_argument("--opponent-port", type=int, default=1)
    p.add_argument("--character", default="FOX", help="the character on HAL's port, a libmelee name")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--identity", default=None, help="anonymous, a connect code in the checkpoint vocabulary, or PLATINUM, DIAMOND, MASTER; default the profile's")
    p.add_argument("--desired-return", type=float, default=None, help="return target; default the profile's (ranked 120, others the checkpoint's p90)")
    p.add_argument("--profile", choices=sorted(PROFILES), default="ranked")
    p.add_argument("--threads", type=int, default=4, help="torch intra-op threads")
    p.add_argument("--fake", action="store_true", help="scripted stand-in for tests: no torch, no bundle")
    args = p.parse_args(argv)
    out, inp = sys.stdout.buffer, sys.stdin.buffer
    sys.stdout = sys.stderr
    try:
        started = time.perf_counter()
        player = FakeHal(args) if args.fake else HalPlayer(args)
        info = {"model": "fake" if args.fake else os.path.basename(args.bundle), "profile": "fake" if args.fake else args.profile, "port": args.port,
                "opponent_port": args.opponent_port, "character": args.character, "seed": args.seed, "temperature": args.temperature, "threads": args.threads,
                **player.info, **describe_source(args)}
        info["load_seconds"] = round(time.perf_counter() - started, 2)
    except BaseException as error:
        write_message(out, {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
        return 1
    write_message(out, {"ready": True, **info})
    steps, spent = 0, 0.0
    while True:
        message = None
        try:
            message = read_message(inp)
            if message is None:
                return 0
            t0 = time.perf_counter()
            action, requested, scheduler = player.step(message)
            elapsed = time.perf_counter() - t0
            spent += elapsed
            steps += 1
            write_message(out, {"main": (float(action.main_x), float(action.main_y)), "c": (float(action.c_x), float(action.c_y)),
                                "l": float(action.trigger_l), "r": float(action.trigger_r), "buttons": int(action.buttons),
                                "request_ms": 1000 * elapsed if requested else None, "step_ms": 1000 * spent / steps, "counters": player.counters(scheduler)})
        except BaseException as error:
            write_message(out, {"error": f"frame {message.get('frame') if isinstance(message, dict) else None}: {type(error).__name__}: {error}",
                                "traceback": traceback.format_exc()})
            return 1


if __name__ == "__main__":
    sys.exit(main())
