"""Policies that pick one of the 20 actions from the state object."""
import configparser
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

from facts import HELD_VERSION, VERSION as FACTS_VERSION, facts_block
from state import dumps_state

BENCH_TASKS = Path(__file__).resolve().parent / "prompts/default.json"
STATE_MARK = "\nGame state: "
DEFAULT_RULES = (
    "You are playing Captain Falcon in Super Smash Bros. Melee and choose a controller input as a strong tournament player would. "
    "Your choice takes effect 9 frames after the state shown. Positions are in game units with the stage center at x=0."
)
DEFAULT_INSTRUCTIONS = "Choose the controller action that takes effect 9 frames from now."
INVALID = (KeyError, TypeError, ValueError, OverflowError, IndexError)


class Policy:
    """Given the state object and the action list, return (action name, probabilities by name or None)."""
    name = "policy"

    def __init__(self):
        self.failures = 0
        self.retries = 0
        self.calls = 0
        self.last_error = None

    def reset(self, seed=None):
        pass

    def act(self, state, actions):
        raise NotImplementedError

    def close(self):
        pass

    def describe(self):
        """Settings that decide how this policy plays, written into every result."""
        return {"kind": self.name}


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed=0, latency_s=0.0):
        super().__init__()
        self.seed = seed
        self.rng = random.Random(seed)
        self.latency_s = latency_s

    def describe(self):
        return {"kind": self.name, "sampling_seed": self.seed, "latency_ms": round(1000 * self.latency_s, 3)}

    def reset(self, seed=None):
        if seed is not None:
            self.rng = random.Random(seed)

    def act(self, state, actions):
        self.calls += 1
        if self.latency_s:
            time.sleep(self.latency_s)
        p = 1 / len(actions)
        return self.rng.choice(list(actions)), {name: p for name in actions}


class NeutralPolicy(Policy):
    name = "neutral"

    def __init__(self, neutral="neutral"):
        super().__init__()
        self.neutral = neutral

    def act(self, state, actions):
        self.calls += 1
        return self.neutral, None


class ReplayPolicy(Policy):
    """Plays back a recorded action sequence, one entry per decision, then repeats `after`."""
    name = "replay"

    def __init__(self, sequence, after="neutral"):
        super().__init__()
        self.sequence = list(sequence)
        self.after = after
        self.seen = []

    def act(self, state, actions):
        name = self.sequence[self.calls] if self.calls < len(self.sequence) else self.after
        self.calls += 1
        self.seen.append(state)
        return name, None


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class PromptSpec:
    """Rules text, question wording, choice descriptions and state JSON layout of the training benchmark."""
    rules: str = DEFAULT_RULES
    instructions: str = DEFAULT_INSTRUCTIONS
    compact_json: bool = True
    source: str = "builtin-default"
    descriptions: dict = None
    tasks_checked: int = 0
    facts: bool = False
    held_fact: bool = False

    @classmethod
    def load(cls, tasks_path=None, allow_placeholder=False, compact_json=None, check=1000, facts=None, held_fact=None):
        """Take the wording from a benchmark tasks file after checking that the harness reproduces the input of its tasks byte for byte."""
        path = Path(tasks_path or BENCH_TASKS)
        if not path.is_file():
            if allow_placeholder:
                return cls(compact_json=True if compact_json is None else compact_json, facts=bool(facts), held_fact=bool(held_fact))
            raise FileNotFoundError(f"no prompt wording: {path} does not exist. Pass tasks=<benchmark tasks.json> so the model sees the text it was trained on, "
                                    "or allow_placeholder=1 to play with a built-in text it was never trained on.")
        tasks = list(json.loads(path.read_text()).values())
        if not tasks:
            raise ValueError(f"{path}: no tasks")
        stride = max(1, len(tasks) // check)
        prompt = None
        for number, task in enumerate(tasks[::stride]):
            rules, mark, state_text = task["input"].partition(STATE_MARK)
            if not mark:
                raise ValueError(f"{path}: a task input has no '{STATE_MARK.strip()}' marker, so the prompt layout is not rules + state")
            if prompt is None:
                compact = '": ' not in state_text[:200] if compact_json is None else compact_json
                prompt = cls(rules=rules, instructions=task["instructions"], compact_json=compact, source=str(path), descriptions=cls._descriptions(path, task),
                             facts=bool(task.get("facts")) if facts is None else bool(facts),
                             held_fact=bool(task.get("held_fact")) if held_fact is None else bool(held_fact))
            if rules != prompt.rules:
                raise ValueError(f"{path}: the rules text differs between tasks (task {number * stride}); per-task rules are not supported, so the prompt would be wrong")
            if task["instructions"] != prompt.instructions:
                raise ValueError(f"{path}: the instructions differ between tasks (task {number * stride})")
            try:
                rebuilt = dumps_state(json.loads(state_text), prompt.compact_json)
            except ValueError:
                rebuilt = None
            if rebuilt != state_text:
                raise ValueError(f"{path}: task {number * stride} has text after the state or a JSON layout the harness does not reproduce")
            if cls._descriptions(path, task) != prompt.descriptions:
                raise ValueError(f"{path}: the choices differ between tasks (task {number * stride})")
            prompt.tasks_checked += 1
        return prompt

    @staticmethod
    def _descriptions(path, task):
        """{choice: description} when the task carries its own choice list, else None."""
        choices = task.get("choices")
        if choices is None:
            return None
        if all(isinstance(choice, str) for choice in choices):
            return {choice: choice.replace("_", " ") for choice in choices}
        if all(isinstance(choice, dict) and {"value", "description"} <= set(choice) for choice in choices):
            return {choice["value"]: choice["description"] for choice in choices}
        raise ValueError(f"{path}: unrecognized choices layout")

    def input_text(self, state):
        text = f"{self.rules}{STATE_MARK}{dumps_state(state, self.compact_json)}"
        if self.held_fact:
            return text + facts_block(state, held=True, base=self.facts)
        return text + facts_block(state) if self.facts else text

    def choices(self, actions):
        if self.descriptions is not None and list(self.descriptions) != list(actions):
            raise ValueError("the benchmark's choice list differs from the harness action list")
        return [(name, (self.descriptions or {}).get(name, name.replace("_", " "))) for name in actions]

    def describe(self):
        return {"prompt_source": self.source, "prompt_rules_sha256": sha256_text(self.rules), "prompt_instructions_sha256": sha256_text(self.instructions),
                "prompt_sha256": sha256_text(self.rules + "\0" + self.instructions)[:16], "compact_json": self.compact_json,
                "prompt_tasks_checked": self.tasks_checked, "prompt_is_placeholder": self.source == "builtin-default",
                **({"prompt_facts": FACTS_VERSION} if self.facts else {}), **({"prompt_held_fact": HELD_VERSION} if self.held_fact else {})}


class ModelPolicy(Policy):
    """Shared timeout, single retry and repeat-previous fallback for the two model clients."""

    def __init__(self, prompt=None, timeout=5.0, sample=True, temperature=1.0, seed=0, fallback="neutral"):
        super().__init__()
        self.prompt = prompt or PromptSpec.load()
        self.timeout = timeout
        self.sample = sample
        self.temperature = temperature
        self.seed = seed
        self.rng = random.Random(seed)
        self.previous = None
        self.fallback = fallback
        self.prompt_tokens = 0
        self.prompt_token_calls = 0

    def describe(self):
        mean = round(self.prompt_tokens / self.prompt_token_calls, 1) if self.prompt_token_calls else None
        return {"kind": self.name, "model": getattr(self, "model", None), "sample": self.sample, "temperature": self.temperature if self.sample else None,
                "sampling_seed": self.seed if self.sample else None, "timeout_s": self.timeout, "prompt_tokens": self.prompt_tokens or None,
                "mean_prompt_tokens": mean, **self.prompt.describe()}

    def reset(self, seed=None):
        self.previous = None
        if seed is not None:
            self.seed, self.rng = seed, random.Random(seed)

    def _decide(self, state, actions):
        raise NotImplementedError

    def _pick(self, actions, probabilities):
        if not self.sample:
            return max(actions, key=lambda name: probabilities[name])
        weights = [probabilities[name] ** (1 / self.temperature) for name in actions]
        return self.rng.choices(list(actions), weights=weights)[0]

    def act(self, state, actions):
        self.calls += 1
        for attempt in (0, 1):
            try:
                probabilities = self._decide(state, actions)
                if set(probabilities) != set(actions) or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-4):
                    raise ValueError("probabilities do not cover exactly the requested actions or do not sum to one")
                self.previous = self._pick(actions, probabilities)
                return self.previous, probabilities
            except Exception as error:
                self.last_error = f"{type(error).__name__}: {error}"[:300]
                self.retries += attempt == 0
        self.failures += 1
        self.previous = self.previous if self.previous in actions else self.fallback
        return self.previous, None


class CookbookRenderer:
    """Token ids for a decision prompt, rendered the way smash_latency/baseten/direct_latency.py does (rules_first layout)."""

    def __init__(self, tokenizer_name):
        try:
            from tinker_cookbook import model_info, renderers
            from tinker_cookbook.recipes.decisions import decision as cookbook
            from tinker_cookbook.tokenizer_utils import get_tokenizer
        except ImportError as error:
            raise RuntimeError(
                "Install the model dependencies: pip install -r requirements-model.txt"
            ) from error
        self._cookbook = cookbook
        self._renderer = cookbook.DecisionRenderer(renderers.get_renderer(model_info.get_recommended_renderer_name(tokenizer_name), get_tokenizer(tokenizer_name)))

    def __call__(self, text, choices):
        rendered = self._renderer.render(self._cookbook.Decision(text, choices))
        return rendered.tokens[:rendered.choice_pos], [rendered.label_tokens[label] for label, _ in choices]


def load_baseten_key():
    if os.environ.get("BASETEN_API_KEY"):
        return os.environ["BASETEN_API_KEY"]
    parsed = configparser.ConfigParser()
    parsed.read(Path.home() / ".trussrc")
    return parsed["baseten"]["api_key"].strip()


class BasetenPolicy(ModelPolicy):
    """Scores the 20 choice tokens with one completions request to a vLLM endpoint."""
    name = "baseten"

    def __init__(self, url, model, renderer=None, tokenizer="thinkingmachines/Inkling-2-Small", api_key=None, transport=None, **kwargs):
        super().__init__(**kwargs)
        import httpx
        self.url, self.model = url, model
        self.renderer = renderer or CookbookRenderer(tokenizer)
        headers = {"Authorization": f"Api-Key {api_key or load_baseten_key()}", "User-Agent": "python-httpx"}
        self.client = httpx.Client(headers=headers, timeout=self.timeout, follow_redirects=False, trust_env=False, transport=transport)

    def _decide(self, state, actions):
        text = f"{self.prompt.input_text(state)}\n\n{self.prompt.instructions}"
        prefix, choice_tokens = self.renderer(text, self.prompt.choices(actions))
        self.prompt_tokens += len(prefix)
        self.prompt_token_calls += 1
        payload = {"model": self.model, "prompt": prefix, "max_tokens": 1, "temperature": 0, "logprobs": 0, "logprob_token_ids": choice_tokens,
                   "return_tokens_as_token_ids": True, "return_token_ids": True, "add_special_tokens": False}
        response = self.client.post(self.url, json=payload, timeout=self.timeout)
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
        return dict(zip(actions, choice_probabilities(response.content, self.model, prefix, choice_tokens)))

    def close(self):
        self.client.close()


def choice_probabilities(content, model, prefix, choice_tokens):
    """Softmax over the requested choice tokens, after the checks direct_latency.ordered_probabilities applies."""
    payload = json.loads(content)
    if payload["model"] != model:
        raise ValueError("response model differs from the configured model")
    (choice,) = payload["choices"]
    if choice["prompt_token_ids"] != list(prefix):
        raise ValueError("response prompt token IDs differ from the request")
    (sampled,) = choice["token_ids"]
    (scores,) = choice["logprobs"]["top_logprobs"]
    requested = [f"token_id:{token}" for token in choice_tokens]
    if (not isinstance(scores, dict) or set(requested).difference(scores) or scores.keys() - {*requested, f"token_id:{sampled}"}
            or any(type(score) not in (float, int) or not math.isfinite(score) for score in scores.values())):
        raise ValueError("response contains invalid token scores")
    top = max(scores[token] for token in requested)
    weights = [math.exp(scores[token] - top) for token in requested]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


class PlatformPolicy(ModelPolicy):
    """Calls the Trajectory decisions API; the live API allows one decision per trajectory, so each call opens and completes its own."""
    name = "platform"

    def __init__(self, model="thinkingmachines/Inkling-2-Mini", client=None, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        if client is None:
            try:
                from trajectory import Client
            except ImportError as error:
                raise RuntimeError(
                    "PlatformPolicy needs the optional trajectory SDK: pip install trajectory"
                ) from error
            client = Client(timeout=self.timeout, max_retries=0)
        self.client = client

    def _decide(self, state, actions):
        tid = self.client.trajectories.create().tid
        try:
            response = self.client.post(
                "/v1/decisions", cast_to=dict,
                options={"headers": {"X-Trajectory-Id": tid, "Idempotency-Key": f"decision-{tid}"}},
                body={"model": self.model, "input": self.prompt.input_text(state),
                      "questions": [{"type": "choice", "name": "action", "instructions": self.prompt.instructions,
                                     "choices": [{"value": value, "description": description} for value, description in self.prompt.choices(actions)]}]},
            )
            return {entry["value"]: entry["probability"] for entry in response["result"]["probabilities"]}
        finally:
            try:
                self.client.trajectories.complete(tid, termination_reason="ENV_DONE")
            except Exception as error:
                self.last_error = f"complete failed: {type(error).__name__}: {error}"[:300]

    def close(self):
        close = getattr(self.client, "close", None)
        if close:
            close()


def truthy(value):
    return str(value).lower() in ("1", "true", "yes", "on")


def make_policy(kind, seed=0, options=None, neutral="neutral"):
    """Build a policy from its name and a dict of string options (see README for the keys)."""
    o = dict(options or {})
    if kind == "random":
        return RandomPolicy(seed, latency_s=float(o.get("latency_ms", 0)) / 1000)
    if kind == "neutral":
        return NeutralPolicy(neutral)
    if kind == "replay":
        return ReplayPolicy(json.loads(Path(o["path"]).read_text()), after=o.get("after", neutral))
    if kind not in ("baseten", "platform"):
        raise ValueError(f"unknown policy {kind!r}; choose random, neutral, replay, baseten or platform")
    prompt = PromptSpec.load(o.get("tasks"), allow_placeholder=truthy(o.get("allow_placeholder", "0")),
                             compact_json=truthy(o["compact_json"]) if "compact_json" in o else None, facts=truthy(o["facts"]) if "facts" in o else None,
                             held_fact=truthy(o["held_fact"]) if "held_fact" in o else None)
    shared = dict(timeout=float(o.get("timeout", 5.0)), sample=truthy(o.get("sample", "1")), temperature=float(o.get("temperature", 1.0)), seed=seed,
                  fallback=neutral, prompt=prompt)
    if kind == "baseten":
        return BasetenPolicy(o["url"], o.get("model", "smash-inkling-2-mini-base"), tokenizer=o.get("tokenizer", "thinkingmachines/Inkling-2-Small"),
                             api_key=o.get("api_key"), **shared)
    return PlatformPolicy(o.get("model", "thinkingmachines/Inkling-2-Mini"), **shared)
