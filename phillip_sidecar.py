"""Phillip (vladfi1/slippi-ai, MIT) as a subprocess for opponent.py: pickled libmelee GameStates in on stdin, one controller state per frame out on stdout.

Runs under the Phillip venv's Python (PHILLIP_PYTHON), never under the harness venv. Messages are a 4-byte little-endian length and a pickle.
"""
import argparse
import hashlib
import os
import pickle
import struct
import sys
import time
import traceback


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
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("<I", len(data)) + data)
    stream.flush()


def limit_threads(threads):
    """slippi-ai builds its own onnxruntime SessionOptions; cap the thread pools so several games can share the machine."""
    import onnxruntime as ort
    base = ort.SessionOptions

    def options():
        made = base()
        made.intra_op_num_threads = threads
        made.inter_op_num_threads = 1
        return made

    ort.SessionOptions = options


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def build(args):
    import melee
    from slippi_ai import eval_lib, saving
    state = saving.load_state_from_disk(args.model)
    summary = eval_lib.AgentSummary.from_state(state)
    character = melee.Character[args.character]
    if character not in summary.characters:
        raise ValueError(f"{os.path.basename(args.model)} does not play {character.name}; it plays {[c.name for c in summary.characters]}")
    opponent = melee.Character[args.opponent_character]
    if opponent not in summary.opponents:
        raise ValueError(f"{os.path.basename(args.model)} was not trained against {opponent.name}; its opponents are {[c.name for c in summary.opponents]}")
    agent = eval_lib.build_delayed_agent(state, console_delay=0, batch_size=1, sample_temperature=args.temperature,
                                         onnx=dict(seed=args.seed, providers=["CPUExecutionProvider"]))
    agent.warmup()
    info = {"model": os.path.basename(args.model), "sha256": file_sha256(args.model), "delay": int(agent.delay), "policy_delay": int(agent.policy.delay),
            "agent_type": summary.type.name, "character": character.name, "characters": [c.name for c in summary.characters],
            "temperature": args.temperature, "seed": args.seed, "threads": args.threads}
    return agent, info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="path to a Phillip .onnx export")
    p.add_argument("--port", type=int, default=2, help="the port Phillip plays")
    p.add_argument("--opponent-port", type=int, default=1)
    p.add_argument("--character", default="FOX", help="the character on Phillip's port, a libmelee name")
    p.add_argument("--opponent-character", default="CPTFALCON")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=2, help="onnxruntime intra-op threads")
    args = p.parse_args(argv)
    out, inp = sys.stdout.buffer, sys.stdin.buffer
    sys.stdout = sys.stderr
    try:
        import numpy as np
        from slippi_ai import utils
        from slippi_db.parse_libmelee import Parser
        limit_threads(args.threads)
        started = time.perf_counter()
        agent, info = build(args)
        info["load_seconds"] = round(time.perf_counter() - started, 2)
    except BaseException as error:
        write_message(out, {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
        return 1
    write_message(out, {"ready": True, **info})
    parser, steps, spent = None, 0, 0.0
    decode = agent.policy.controller_head.decode_controller
    while True:
        gamestate = read_message(inp)
        if gamestate is None:
            return 0
        try:
            t0 = time.perf_counter()
            reset = parser is None
            if reset:
                parser = Parser(ports=(args.port, args.opponent_port))
            game = parser.get_game(gamestate)
            game = utils.map_single_structure(lambda x: np.expand_dims(x, 0), game)
            outputs = agent.step(game, np.array([reset]))
            action = decode(utils.map_single_structure(lambda x: x[0], outputs.controller_state))
            buttons = {name: bool(getattr(action.buttons, name)) for name in action.buttons._fields}
            spent += time.perf_counter() - t0
            steps += 1
            write_message(out, {"buttons": buttons, "main": (float(action.main_stick.x), float(action.main_stick.y)),
                                "c": (float(action.c_stick.x), float(action.c_stick.y)), "shoulder": float(action.shoulder), "step_ms": 1000 * spent / steps})
        except BaseException as error:
            write_message(out, {"error": f"frame {getattr(gamestate, 'frame', None)}: {type(error).__name__}: {error}", "traceback": traceback.format_exc()})
            return 1


if __name__ == "__main__":
    sys.exit(main())
