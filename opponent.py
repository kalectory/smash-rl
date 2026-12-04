"""Opponents other than the built-in CPU: port 2 as a pipe-controlled port driven every frame by Phillip (vladfi1/slippi-ai) in phillip_sidecar.py or by HAL (ericyuegu/hal) in hal_sidecar.py."""
import copy
import os
import pickle
import select
import statistics
import struct
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHILLIP_PYTHON = os.environ.get("PHILLIP_PYTHON", str(ROOT / ".deps/phillip/.venv/bin/python"))
PHILLIP_MODELS = os.environ.get("PHILLIP_MODELS", str(ROOT / ".deps/phillip-models"))
HAL_HOME = os.environ.get("HAL_HOME", str(ROOT / ".deps/hal"))
HAL_PYTHON = os.environ.get("HAL_PYTHON", os.path.join(HAL_HOME, ".venv/bin/python"))
HAL_WEIGHTS = os.environ.get("HAL_WEIGHTS", os.path.join(HAL_HOME, "weights"))
HAL_PROFILES = ("ranked", "d3r2", "d2r2", "local")
HAL_THREADS = 2
HAL_BUTTONS = (("A", 0x0100), ("B", 0x0200), ("X", 0x0400), ("Y", 0x0800), ("Z", 0x0010), ("R", 0x0020), ("L", 0x0040), ("D_UP", 0x0008))
READY_TIMEOUT_S = 600
STEP_TIMEOUT_S = 120


class OpponentError(RuntimeError):
    pass


def parse_opponent(text):
    """(kind, model) from an --opponent value: cpu, phillip:<model name or path to an .onnx file>, or hal:<bundle name or path to a .hal file>."""
    kind, _, model = (text or "cpu").partition(":")
    if kind == "cpu" and not model:
        return "cpu", None
    if kind in ("phillip", "hal") and model:
        return kind, model
    raise ValueError(f"--opponent takes cpu, phillip:<model> or hal:<bundle>, got {text!r}")


def phillip_model_path(model, models_dir=None):
    if model.endswith(".onnx") or os.sep in model:
        return str(Path(model).resolve())
    return str(Path(models_dir or PHILLIP_MODELS, model + ".onnx"))


def hal_bundle_path(model, weights_dir=None):
    if model.endswith(".hal") or os.sep in model:
        return str(Path(model).resolve())
    return str(Path(weights_dir or HAL_WEIGHTS, model + ".hal"))


def opponent_files(text):
    """(python, model file) an --opponent value needs on this machine, or (None, None) for the CPU."""
    kind, model = parse_opponent(text)
    if kind == "phillip":
        return PHILLIP_PYTHON, phillip_model_path(model)
    if kind == "hal":
        return HAL_PYTHON, hal_bundle_path(model)
    return None, None


def _read_exact(stream, size, deadline, who="Phillip"):
    chunks, have = [], 0
    while have < size:
        left = deadline - time.monotonic()
        if left <= 0 or not select.select([stream], [], [], left)[0]:
            raise OpponentError(f"timed out waiting for {who}")
        chunk = os.read(stream.fileno(), size - have)
        if not chunk:
            raise OpponentError(f"{who}'s process closed its output")
        chunks.append(chunk)
        have += len(chunk)
    return b"".join(chunks)


class PhillipOpponent:
    """Drives one controller with Phillip; push() the frame's GameState after console.step(), apply() the controller before the next step()."""

    kind = "phillip"

    def __init__(self, model, character="FOX", seed=0, port=2, opponent_port=1, threads=2, temperature=1.0, python=PHILLIP_PYTHON, models_dir=None,
                 preexec_fn=None, log=None):
        self.model = model
        self.path = phillip_model_path(model, models_dir)
        self.name = f"phillip:{model}"
        self.log = log or (lambda message: None)
        self.info = {}
        self.steps = self.pending = 0
        self.wait_seconds = 0.0
        self.step_ms = None
        if not os.path.isfile(python):
            raise OpponentError(f"Phillip's Python not found at {python}; see README.md")
        if not os.path.isfile(self.path):
            raise OpponentError(f"Phillip model not found at {self.path}; see README.md")
        command = [python, "-I", str(ROOT / "phillip_sidecar.py"), "--model", self.path, "--port", str(port), "--opponent-port", str(opponent_port),
                   "--character", character, "--seed", str(seed), "--threads", str(threads), "--temperature", str(temperature)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, preexec_fn=preexec_fn)
        try:
            ready = self._receive(READY_TIMEOUT_S)
        except BaseException:
            self.process.kill()
            self.close()
            raise
        self.info = {key: value for key, value in ready.items() if key != "ready"}
        self.log(f"Phillip {self.info.get('model')} ready in {self.info.get('load_seconds')} s, delay {self.info.get('delay')} frames, playing {character}")

    def _receive(self, timeout):
        deadline = time.monotonic() + timeout
        try:
            size = struct.unpack("<I", _read_exact(self.process.stdout, 4, deadline))[0]
            message = pickle.loads(_read_exact(self.process.stdout, size, deadline))
        except OpponentError as error:
            code = self.process.poll()
            raise OpponentError(f"{error} (Phillip exit code {code})") from None
        if "error" in message:
            raise OpponentError(f"Phillip failed: {message['error']}\n{message.get('traceback', '')}")
        return message

    def push(self, gamestate):
        """Send the frame to Phillip without waiting, so its inference overlaps the policy's decision."""
        if self.pending:
            raise OpponentError("push() twice without apply()")
        state = copy.copy(gamestate)
        state.custom = {}
        data = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
        try:
            self.process.stdin.write(struct.pack("<I", len(data)) + data)
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise OpponentError(f"Phillip's process is gone (exit code {self.process.poll()}): {error}") from None
        self.pending = 1

    def apply(self, controller):
        """Set the controller to Phillip's output for the frame pushed last; the console sends it on the next step()."""
        import melee
        if not self.pending:
            controller.release_all()
            return
        t0 = time.perf_counter()
        reply = self._receive(STEP_TIMEOUT_S)
        self.wait_seconds += time.perf_counter() - t0
        self.pending = 0
        self.steps += 1
        self.step_ms = reply.get("step_ms")
        for name, on in reply["buttons"].items():
            button = melee.Button(name)
            if on:
                controller.press_button(button)
            else:
                controller.release_button(button)
        controller.tilt_analog(melee.Button.BUTTON_MAIN, *reply["main"])
        controller.tilt_analog(melee.Button.BUTTON_C, *reply["c"])
        controller.press_shoulder(melee.Button.BUTTON_L, reply["shoulder"])

    def describe(self):
        return {**self.info, "steps": self.steps, "mean_step_ms": round(self.step_ms, 3) if self.step_ms is not None else None,
                "mean_wait_ms": round(1000 * self.wait_seconds / self.steps, 3) if self.steps else None}

    def close(self):
        process = getattr(self, "process", None)
        if process is None:
            return
        self.process = None
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()


def _builtin(value):
    """Plain Python number from a numpy scalar, so the frame pickles without numpy or libmelee types."""
    return value.item() if hasattr(value, "item") else value


def hal_message(record, stage):
    """Version-neutral frame for hal_sidecar.py from state.frame_record(): raw Slippi pre, post and item fields as builtins, ports 1-based as libmelee numbers them."""
    def plain(fields):
        return {name: _builtin(value) for name, value in fields.items()}
    return {"frame": int(record["frame"]), "stage": stage, "exact": bool(record["exact"]),
            "pre": {int(port) + 1: plain(fields) for port, fields in record["pre"].items()},
            "post": {int(port) + 1: plain(fields) for port, fields in record["post"].items()},
            "items": [plain(item) for item in record["items"]]}


def apply_hal_controller(controller, reply):
    """Set one frame of HAL's logical inputs the way hal/sim/inputs.py apply_inputs does; our libmelee Controller's fix_analog maps [0, 1] to the same wire bytes as HAL's fix_analog_stick_signed."""
    import melee
    (main_x, main_y), (c_x, c_y) = reply["main"], reply["c"]
    controller.tilt_analog(melee.Button.BUTTON_MAIN, (main_x + 1.0) / 2.0, (main_y + 1.0) / 2.0)
    controller.tilt_analog(melee.Button.BUTTON_C, (c_x + 1.0) / 2.0, (c_y + 1.0) / 2.0)
    controller.press_shoulder(melee.Button.BUTTON_L, reply["l"])
    controller.press_shoulder(melee.Button.BUTTON_R, reply["r"])
    for name, bit in HAL_BUTTONS:
        button = melee.Button["BUTTON_" + name]
        if reply["buttons"] & bit:
            controller.press_button(button)
        else:
            controller.release_button(button)


class HalOpponent:
    """Drives one controller with HAL; push() the frame's GameState after console.step(), apply() the controller before the next step()."""

    kind = "hal"

    def __init__(self, model, character="FOX", seed=0, port=2, opponent_port=1, threads=HAL_THREADS, profile="ranked", temperature=1.0, python=HAL_PYTHON,
                 weights_dir=None, fake=False, spec=None, preexec_fn=None, log=None, identity=None, desired_return=None):
        self.model = model
        self.path = hal_bundle_path(model, weights_dir)
        self.name = f"hal:{model}"
        self.log = log or (lambda message: None)
        self.spec = spec
        self.info = {}
        self.steps = self.pending = self.inexact = 0
        self.wait_seconds = 0.0
        self.step_ms = None
        self.request_ms, self.counters = [], {}
        if profile not in HAL_PROFILES:
            raise OpponentError(f"HAL profile {profile!r} is not one of {HAL_PROFILES}")
        if not os.path.isfile(python):
            raise OpponentError(f"HAL's Python not found at {python}; see README.md")
        if not fake and not os.path.isfile(self.path):
            raise OpponentError(f"HAL bundle not found at {self.path}; see README.md")
        command = [python, "-I", str(ROOT / "hal_sidecar.py"), "--bundle", self.path, "--port", str(port), "--opponent-port", str(opponent_port),
                   "--character", character, "--seed", str(seed), "--threads", str(threads), "--profile", profile, "--temperature", str(temperature)]
        if identity is not None:
            command += ["--identity", identity]
        if desired_return is not None:
            command += ["--desired-return", str(float(desired_return))]
        if fake:
            command.append("--fake")
        scratch = os.path.join(HAL_HOME, "tmp")
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
        if os.path.isdir(scratch):
            env.update(TMPDIR=scratch, TORCH_HOME=os.path.join(HAL_HOME, "cache/torch"), HF_HOME=os.path.join(HAL_HOME, "cache/hf"))
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, preexec_fn=preexec_fn, env=env)
        try:
            ready = self._receive(READY_TIMEOUT_S)
        except BaseException:
            self.process.kill()
            self.close()
            raise
        self.info = {key: value for key, value in ready.items() if key != "ready"}
        self.log(f"HAL {self.info.get('model')} ready in {self.info.get('load_seconds')} s, profile {self.info.get('profile')}, {threads} torch threads, playing {character}")

    def _receive(self, timeout):
        deadline = time.monotonic() + timeout
        try:
            size = struct.unpack("<I", _read_exact(self.process.stdout, 4, deadline, "HAL"))[0]
            message = pickle.loads(_read_exact(self.process.stdout, size, deadline, "HAL"))
        except OpponentError as error:
            code = self.process.poll()
            raise OpponentError(f"{error} (HAL exit code {code})") from None
        if "error" in message:
            raise OpponentError(f"HAL failed: {message['error']}\n{message.get('traceback', '')}")
        return message

    def push(self, gamestate):
        """Send the frame's raw Slippi fields to HAL without waiting, so its inference overlaps the policy's decision."""
        from state import frame_record
        if self.pending:
            raise OpponentError("push() twice without apply()")
        record = frame_record(gamestate, self.spec)
        self.inexact += not record["exact"]
        data = pickle.dumps(hal_message(record, gamestate.stage.name), protocol=4)
        try:
            self.process.stdin.write(struct.pack("<I", len(data)) + data)
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise OpponentError(f"HAL's process is gone (exit code {self.process.poll()}): {error}") from None
        self.pending = 1

    def apply(self, controller):
        """Set the controller to HAL's output for the frame after the one pushed last; the console sends it on the next step()."""
        if not self.pending:
            controller.release_all()
            return
        t0 = time.perf_counter()
        reply = self._receive(STEP_TIMEOUT_S)
        self.wait_seconds += time.perf_counter() - t0
        self.pending = 0
        self.steps += 1
        self.step_ms = reply.get("step_ms")
        if reply.get("request_ms") is not None:
            self.request_ms.append(reply["request_ms"])
        self.counters = reply.get("counters") or {}
        apply_hal_controller(controller, reply)

    def describe(self):
        ms = sorted(self.request_ms)
        return {**self.info, "steps": self.steps, "requests": len(ms), "mean_step_ms": round(self.step_ms, 3) if self.step_ms is not None else None,
                "p50_request_ms": round(ms[len(ms) // 2], 3) if ms else None, "p95_request_ms": round(ms[min(len(ms) - 1, int(0.95 * len(ms)))], 3) if ms else None,
                "mean_request_ms": round(statistics.fmean(ms), 3) if ms else None, "max_request_ms": round(ms[-1], 3) if ms else None,
                "mean_wait_ms": round(1000 * self.wait_seconds / self.steps, 3) if self.steps else None, "frames_without_raw_fields": self.inexact,
                "schedule": self.counters}

    def close(self):
        process = getattr(self, "process", None)
        if process is None:
            return
        self.process = None
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()
