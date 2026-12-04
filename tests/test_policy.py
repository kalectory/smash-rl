"""Policies, exercised only against local fakes."""
import hashlib
import json
import math
import unittest

import httpx

import policy as policy_module
from play import GameError
from tests.helpers import ActionTable, GameConfig, run_fake
from policy import BasetenPolicy, NeutralPolicy, PlatformPolicy, PromptSpec, RandomPolicy, ReplayPolicy, STATE_MARK, make_policy
from tests.helpers import scratch_dir

NAMES = ActionTable().names
STATE = {"stage": {"name": "BATTLEFIELD"}, "self": {"x": 1.0}}


def fake_renderer(text, choices):
    return [ord(ch) % 251 for ch in text[:64]] + [7], [1000 + i for i in range(len(choices))]


def vllm_handler(model="m", favourite=3, calls=None, fail_first=0, bad=None):
    def handler(request):
        body = json.loads(request.content)
        if calls is not None:
            calls.append(body)
        if calls is not None and len(calls) <= fail_first:
            return httpx.Response(503, text="warming up")
        tokens = body["logprob_token_ids"]
        scores = {f"token_id:{t}": (-0.1 if i == favourite else -5.0) for i, t in enumerate(tokens)}
        payload = {"model": model, "choices": [{"prompt_token_ids": body["prompt"], "token_ids": [tokens[favourite]], "logprobs": {"top_logprobs": [scores]}}]}
        if bad == "model":
            payload["model"] = "other"
        if bad == "missing":
            scores.pop(f"token_id:{tokens[0]}")
        return httpx.Response(200, json=payload)
    return handler


def baseten(handler, **kwargs):
    kwargs.setdefault("sample", False)
    return BasetenPolicy("http://local.test/predict", "m", renderer=fake_renderer, api_key="local", transport=httpx.MockTransport(handler), prompt=PromptSpec(), **kwargs)


class FakeTrajectories:
    def __init__(self):
        self.created, self.completed = [], []

    def create(self):
        self.created.append(f"t{len(self.created)}")
        return type("T", (), {"tid": self.created[-1]})()

    def complete(self, tid, termination_reason):
        self.completed.append((tid, termination_reason))


class FakeClient:
    def __init__(self, fail=0, favourite="grab"):
        self.trajectories = FakeTrajectories()
        self.posts, self.fail, self.favourite = [], fail, favourite

    def post(self, path, cast_to, options, body):
        self.posts.append((path, options, body))
        if len(self.posts) <= self.fail:
            raise TimeoutError("slow")
        values = [c["value"] for c in body["questions"][0]["choices"]]
        rest = 0.4 / (len(values) - 1)
        return {"result": {"choice": self.favourite, "probabilities": [{"value": v, "probability": 0.6 if v == self.favourite else rest} for v in values]}}


class SimplePolicyTest(unittest.TestCase):
    def test_random_is_uniform_over_twenty_and_seeded(self):
        a, b, c = RandomPolicy(5), RandomPolicy(5), RandomPolicy(6)
        first = [a.act(STATE, NAMES)[0] for _ in range(200)]
        self.assertEqual(first, [b.act(STATE, NAMES)[0] for _ in range(200)])
        self.assertNotEqual(first, [c.act(STATE, NAMES)[0] for _ in range(200)])
        self.assertEqual(set(first), set(NAMES))
        self.assertTrue(math.isclose(sum(a.act(STATE, NAMES)[1].values()), 1.0))

    def test_neutral_and_replay(self):
        self.assertEqual(NeutralPolicy().act(STATE, NAMES), ("neutral", None))
        replay = ReplayPolicy(["grab", "up"], after="neutral")
        self.assertEqual([replay.act(STATE, NAMES)[0] for _ in range(4)], ["grab", "up", "neutral", "neutral"])

    def test_make_policy(self):
        self.assertIsInstance(make_policy("random", seed=1), RandomPolicy)
        self.assertIsInstance(make_policy("neutral"), NeutralPolicy)
        with self.assertRaises(ValueError):
            make_policy("nope")

    def test_prompt_spec_reads_the_benchmark_wording(self):
        path = scratch_dir("prompt") / "tasks.json"
        path.write_text(json.dumps({"t1": {"input": 'RULES TEXT' + STATE_MARK + '{"stage":{"name":"X"}}', "instructions": "PICK", "choices": NAMES}}))
        prompt = PromptSpec.load(path)
        self.assertEqual((prompt.rules, prompt.instructions, prompt.compact_json), ("RULES TEXT", "PICK", True))
        self.assertEqual(prompt.input_text(STATE), 'RULES TEXT' + STATE_MARK + json.dumps(STATE, separators=(",", ":")))
        self.assertEqual(prompt.choices(NAMES)[6], ("jump_left", "jump left"))
        self.assertEqual(prompt.describe()["prompt_source"], str(path))
        self.assertFalse(prompt.describe()["prompt_is_placeholder"])

    def test_a_missing_tasks_file_is_an_error_unless_the_placeholder_is_allowed(self):
        missing = scratch_dir("prompt") / "missing.json"
        with self.assertRaises(FileNotFoundError) as caught:
            PromptSpec.load(missing)
        self.assertIn("allow_placeholder=1", str(caught.exception))
        allowed = PromptSpec.load(missing, allow_placeholder=True)
        self.assertEqual((allowed.source, allowed.describe()["prompt_is_placeholder"]), ("builtin-default", True))

    def write_tasks(self, tasks):
        path = scratch_dir("prompt") / "tasks.json"
        path.write_text(json.dumps(tasks))
        return path

    def test_every_sampled_task_must_be_reproduced_byte_for_byte(self):
        state = lambda n, compact=True: json.dumps({"self": {"x": n + 0.5}, "history": [["left", n]]}, **({"separators": (",", ":")} if compact else {}))
        good = {f"t{n}": {"input": "RULES" + STATE_MARK + state(n), "instructions": "PICK"} for n in range(50)}
        prompt = PromptSpec.load(self.write_tasks(good))
        self.assertEqual((prompt.tasks_checked, prompt.compact_json), (50, True))
        spaced = {f"t{n}": {"input": "RULES" + STATE_MARK + state(n, False), "instructions": "PICK"} for n in range(50)}
        self.assertFalse(PromptSpec.load(self.write_tasks(spaced)).compact_json)
        for broken, message in (({"input": "RULES against FOX" + STATE_MARK + state(7), "instructions": "PICK"}, "rules text differs"),
                                ({"input": "RULES" + STATE_MARK + state(7) + "\nAnswer now.", "instructions": "PICK"}, "text after the state"),
                                ({"input": "RULES" + STATE_MARK + state(7), "instructions": "CHOOSE"}, "instructions differ"),
                                ({"input": "RULES " + state(7), "instructions": "PICK"}, "marker")):
            with self.assertRaises(ValueError) as caught:
                PromptSpec.load(self.write_tasks({**good, "t7": broken}))
            self.assertIn(message, str(caught.exception))

    def test_a_single_wording_file_with_an_empty_state_is_accepted(self):
        prompt = PromptSpec.load(self.write_tasks({"prompt": {"input": "RULES" + STATE_MARK + "{}", "instructions": "PICK"}}))
        self.assertEqual((prompt.rules, prompt.tasks_checked), ("RULES", 1))

    def test_choice_descriptions_come_from_the_tasks_file_when_it_has_them(self):
        choices = [{"value": name, "description": f"do {name}"} for name in NAMES]
        prompt = PromptSpec.load(self.write_tasks({"t": {"input": "R" + STATE_MARK + "{}", "instructions": "PICK", "choices": choices}}))
        self.assertEqual(prompt.choices(NAMES)[3], ("up", "do up"))
        other = PromptSpec.load(self.write_tasks({"t": {"input": "R" + STATE_MARK + "{}", "instructions": "PICK", "choices": NAMES[:19]}}))
        with self.assertRaises(ValueError):
            other.choices(NAMES)

    def test_model_policies_need_a_tasks_file_and_sample_by_default(self):
        real = policy_module.CookbookRenderer
        policy_module.CookbookRenderer = lambda tokenizer: fake_renderer
        try:
            options = {"url": "http://local.test/predict", "api_key": "local"}
            with self.assertRaises(FileNotFoundError):
                make_policy("baseten", seed=3, options={**options, "tasks": "/nonexistent/tasks.json"})
            tasks = self.write_tasks({"prompt": {"input": "RULES" + STATE_MARK + "{}", "instructions": "PICK"}})
            sampled = make_policy("baseten", seed=3, options={**options, "tasks": str(tasks)})
            self.assertEqual((sampled.sample, sampled.temperature, sampled.seed), (True, 1.0, 3))
            described = sampled.describe()
            self.assertEqual((described["sample"], described["sampling_seed"], described["prompt_source"]), (True, 3, str(tasks)))
            self.assertNotIn("local", json.dumps(described))
            greedy = make_policy("baseten", seed=3, options={**options, "tasks": str(tasks), "sample": "0"})
            self.assertEqual((greedy.sample, greedy.describe()["temperature"]), (False, None))
            placeholder = make_policy("baseten", options={**options, "tasks": "/nonexistent/tasks.json", "allow_placeholder": "1"})
            self.assertTrue(placeholder.describe()["prompt_is_placeholder"])
        finally:
            policy_module.CookbookRenderer = real


class BasetenPolicyTest(unittest.TestCase):
    def test_request_shape_and_argmax(self):
        calls = []
        policy = baseten(vllm_handler(calls=calls, favourite=11))
        name, probabilities = policy.act(STATE, NAMES)
        self.assertEqual(name, NAMES[11])
        self.assertTrue(math.isclose(sum(probabilities.values()), 1.0))
        body = calls[0]
        self.assertEqual((body["max_tokens"], body["temperature"], body["logprobs"], body["add_special_tokens"]), (1, 0, 0, False))
        self.assertEqual(body["logprob_token_ids"], [1000 + i for i in range(20)])
        self.assertTrue(all(type(t) is int for t in body["prompt"]))
        self.assertEqual((policy.failures, policy.retries), (0, 0))
        self.assertEqual((policy.prompt_tokens, policy.describe()["mean_prompt_tokens"]), (len(body["prompt"]), float(len(body["prompt"]))))

    def test_one_retry_then_success(self):
        calls = []
        policy = baseten(vllm_handler(calls=calls, fail_first=1, favourite=2))
        self.assertEqual(policy.act(STATE, NAMES)[0], NAMES[2])
        self.assertEqual((len(calls), policy.failures, policy.retries), (2, 0, 1))

    def test_failure_repeats_the_previous_action_and_is_counted(self):
        calls = []
        policy = baseten(vllm_handler(calls=calls, favourite=4))
        self.assertEqual(policy.act(STATE, NAMES)[0], NAMES[4])
        policy.client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(500, text="down")))
        self.assertEqual(policy.act(STATE, NAMES), (NAMES[4], None))
        self.assertEqual(policy.act(STATE, NAMES), (NAMES[4], None))
        self.assertEqual((policy.failures, policy.calls), (2, 3))
        self.assertIn("HTTP 500", policy.last_error)

    def test_first_call_failure_falls_back_to_neutral(self):
        def timeout(request):
            raise httpx.ReadTimeout("slow", request=request)
        policy = baseten(timeout, timeout=0.01)
        self.assertEqual(policy.act(STATE, NAMES), ("neutral", None))
        self.assertEqual((policy.failures, policy.retries), (1, 1))

    def test_invalid_responses_are_failures(self):
        for bad in ("model", "missing"):
            policy = baseten(vllm_handler(bad=bad))
            self.assertEqual(policy.act(STATE, NAMES), ("neutral", None))
            self.assertEqual(policy.failures, 1)

    def test_sampling_is_seeded(self):
        picks = [[baseten(vllm_handler(favourite=1), sample=True, seed=s).act(STATE, NAMES)[0] for _ in range(1)] for s in (1, 1, 2, 3, 4, 5, 6, 7)]
        self.assertEqual(picks[0], picks[1])
        self.assertIn(NAMES[1], [p[0] for p in picks])

    def test_sampling_follows_the_probabilities_and_temperature(self):
        policy = baseten(vllm_handler(favourite=1), sample=True, seed=9)
        picks = [policy.act(STATE, NAMES)[0] for _ in range(400)]
        self.assertTrue(0.75 < picks.count(NAMES[1]) / 400 < 0.97)
        self.assertGreater(len(set(picks)), 5)
        cold = baseten(vllm_handler(favourite=1), sample=True, seed=9, temperature=0.2)
        self.assertEqual({cold.act(STATE, NAMES)[0] for _ in range(100)}, {NAMES[1]})

    def test_a_dead_endpoint_aborts_the_game_instead_of_counting_as_a_loss(self):
        with self.assertRaises(GameError) as caught:
            run_fake(baseten(lambda request: httpx.Response(500, text="down")), GameConfig(), in_game_frames=200)
        self.assertIn("30 decisions in a row", str(caught.exception))

    def test_a_game_with_too_many_scattered_failures_is_an_error(self):
        calls = []

        def flaky(request):
            calls.append(1)
            return httpx.Response(500, text="down") if (len(calls) // 2) % 20 == 0 else vllm_handler()(request)
        with self.assertRaises(GameError) as caught:
            run_fake(baseten(flaky), GameConfig(), in_game_frames=400)
        self.assertIn("above the limit", str(caught.exception))
        result, _, _, _ = run_fake(baseten(flaky), GameConfig(max_policy_failure_rate=0.5), in_game_frames=400)
        self.assertGreater(result["policy_failures"], 5)
        self.assertAlmostEqual(result["policy_failure_rate"], result["policy_failures"] / result["decisions"], places=5)

    def test_result_records_how_the_policy_was_run(self):
        result, _, _, _ = run_fake(baseten(vllm_handler(), sample=True, seed=5), GameConfig(), in_game_frames=200)
        config = result["policy_config"]
        self.assertEqual((config["kind"], config["sample"], config["temperature"], config["sampling_seed"], config["prompt_is_placeholder"]),
                         ("baseten", True, 1.0, 5, True))
        self.assertEqual(len(config["prompt_rules_sha256"]), 64)
        self.assertGreater(config["mean_prompt_tokens"], 10)


class BasetenOverHttpTest(unittest.TestCase):
    def test_real_http_round_trip_against_the_local_fake_server(self):
        import threading
        from tests.fake_vllm_server import make_server
        server = make_server(model="m")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/predict"
            hashed = lambda text, choices: (list(hashlib.sha256(text.encode()).digest()), [1000 + i for i in range(len(choices))])
            policy = BasetenPolicy(url, "m", renderer=hashed, api_key="local", prompt=PromptSpec(), timeout=5)
            picks = {policy.act({"n": n}, NAMES)[0] for n in range(40)}
            self.assertEqual((policy.failures, server.requests), (0, 40))
            self.assertGreater(len(picks), 5)
            policy.close()
        finally:
            server.shutdown()
            server.server_close()


class PlatformPolicyTest(unittest.TestCase):
    def test_each_decision_opens_and_completes_its_own_trajectory(self):
        client = FakeClient()
        policy = PlatformPolicy(model="some/model", client=client, prompt=PromptSpec(), sample=False)
        for _ in range(3):
            name, probabilities = policy.act(STATE, NAMES)
            self.assertEqual(name, "grab")
        self.assertEqual(client.trajectories.created, ["t0", "t1", "t2"])
        self.assertEqual(client.trajectories.completed, [("t0", "ENV_DONE"), ("t1", "ENV_DONE"), ("t2", "ENV_DONE")])
        path, options, body = client.posts[0]
        self.assertEqual(path, "/v1/decisions")
        self.assertEqual(options["headers"], {"X-Trajectory-Id": "t0", "Idempotency-Key": "decision-t0"})
        self.assertEqual(body["model"], "some/model")
        self.assertEqual([c["value"] for c in body["questions"][0]["choices"]], NAMES)
        self.assertIn(STATE_MARK, body["input"])

    def test_retry_once_then_fall_back(self):
        client = FakeClient(fail=1)
        policy = PlatformPolicy(client=client, prompt=PromptSpec(), sample=False)
        self.assertEqual(policy.act(STATE, NAMES)[0], "grab")
        self.assertEqual((policy.retries, policy.failures, len(client.trajectories.completed)), (1, 0, 2))
        client.fail = 99
        self.assertEqual(policy.act(STATE, NAMES), ("grab", None))
        self.assertEqual(policy.failures, 1)
        self.assertEqual(len(client.trajectories.created), len(client.trajectories.completed))


if __name__ == "__main__":
    unittest.main()
