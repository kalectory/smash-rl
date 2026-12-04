"""The optional Facts line: off means the old prompt byte for byte, on appends sentences computed from the state alone."""
import copy
import json
import unittest
from pathlib import Path

import httpx

import facts
from policy import BasetenPolicy, PromptSpec, STATE_MARK, make_policy
import policy as policy_module
from tests.helpers import ActionTable, ROOT, scratch_dir

NAMES = ActionTable().names
CONTROL = ROOT / "prompts/default.json"
SHIPPED = ROOT / "prompts" / "default.json"
STAGE = {"name": "BATTLEFIELD", "main_x": [-68.4, 68.4], "platforms_x1_x2_y": [[-57.6, -20.0, 27.2], [20.0, 57.6, 27.2], [-18.8, 18.8, 54.4]],
         "blast": {"left": -224.0, "right": 224.0, "top": 200.0, "bottom": -108.8}}


def player(**changes):
    base = {"character": "CAPTAIN_FALCON", "stocks": 2, "percent": 30, "x": 0.0, "y": 0.0, "vel": [0.0, 0.0], "knockback": [0.0, 0.0], "facing": "right",
            "airborne": False, "jumps_left": 2, "action": "STANDING", "action_frame": 5, "hitstun_left": 0, "shield": 60, "invulnerable": False}
    return {**base, **changes}


def state(me=None, them=None, projectiles=(), me_before=None, them_before=None):
    me = player(can_act=True, **(me or {}))
    them = player(**{"character": "FOX", "x": 40.0, "facing": "left", **(them or {})})
    return {"stage": copy.deepcopy(STAGE), "self": me, "opponent": them, "projectiles": list(projectiles),
            "history": {"opponent_actions": [], "self_actions": [],
                        "self_xy_4_8_16_frames_ago": [list(me_before or (me["x"], me["y"]))] * 3,
                        "opponent_xy_4_8_16_frames_ago": [list(them_before or (them["x"], them["y"]))] * 3,
                        "self_inputs": [["neutral", 22]], "self_inputs_pending": [["neutral", 8]]}}


def write_prompt(rules="RULES", **extra):
    path = scratch_dir("facts") / "prompt.json"
    path.write_text(json.dumps({"prompt": {"input": rules + STATE_MARK + "{}", "instructions": "PICK", **extra}}))
    return path


class FactsOffTest(unittest.TestCase):
    def test_without_the_option_the_prompt_is_byte_for_byte_the_old_one(self):
        sample = state(me={"x": -80.0, "y": -20.0, "airborne": True, "jumps_left": 1, "action": "FALLING"})
        old = lambda rules: rules + "\nGame state: " + json.dumps(sample, allow_nan=False, separators=(",", ":"))
        self.assertEqual(PromptSpec().input_text(sample), old(policy_module.DEFAULT_RULES))
        for path in (write_prompt(),):
            if not path.is_file():
                continue
            wording = json.loads(path.read_text())["prompt"]
            prompt = PromptSpec.load(path)
            self.assertFalse(prompt.facts)
            self.assertEqual(prompt.input_text(sample), old(wording["input"][:-len(STATE_MARK + "{}")]))
            self.assertEqual(prompt.input_text(sample), wording["input"][:-2] + json.dumps(sample, separators=(",", ":")))
            self.assertNotIn("prompt_facts", prompt.describe())
        forced_off = PromptSpec.load(write_prompt(facts=True), facts=False)
        self.assertEqual(forced_off.input_text(sample), old("RULES"))

    def test_the_request_text_only_changes_when_facts_are_on(self):
        sample, seen = state(), []

        def renderer(text, choices):
            seen.append(text)
            return [1, 2, 3], [1000 + i for i in range(len(choices))]

        def handler(request):
            body = json.loads(request.content)
            scores = {f"token_id:{t}": -1.0 for t in body["logprob_token_ids"]}
            return httpx.Response(200, json={"model": "m", "choices": [{"prompt_token_ids": body["prompt"], "token_ids": [1000], "logprobs": {"top_logprobs": [scores]}}]})
        for prompt in (PromptSpec.load(write_prompt()), PromptSpec.load(write_prompt(facts=True))):
            BasetenPolicy("http://local.test/predict", "m", renderer=renderer, api_key="local", transport=httpx.MockTransport(handler), prompt=prompt).act(sample, NAMES)
        plain = "RULES" + STATE_MARK + json.dumps(sample, separators=(",", ":"))
        self.assertEqual(seen[0], plain + "\n\nPICK")
        self.assertEqual(seen[1], plain + "\nFacts: " + facts.facts_text(sample) + "\n\nPICK")


class FactsOnTest(unittest.TestCase):
    def test_the_option_and_the_prompt_file_both_turn_facts_on(self):
        sample = state()
        plain = "RULES" + STATE_MARK + json.dumps(sample, separators=(",", ":"))
        from_file = PromptSpec.load(write_prompt(facts=True))
        self.assertEqual(from_file.input_text(sample), plain + facts.MARK + facts.facts_text(sample))
        self.assertEqual(from_file.describe()["prompt_facts"], facts.VERSION)
        self.assertTrue(PromptSpec.load(write_prompt(), facts=True).facts)
        real = policy_module.CookbookRenderer
        policy_module.CookbookRenderer = lambda tokenizer: None
        try:
            options = {"url": "http://local.test/predict", "api_key": "local"}
            self.assertFalse(make_policy("baseten", options={**options, "tasks": str(write_prompt())}).prompt.facts)
            self.assertTrue(make_policy("baseten", options={**options, "tasks": str(write_prompt()), "facts": "1"}).prompt.facts)
            self.assertTrue(make_policy("baseten", options={**options, "tasks": str(write_prompt(facts=True))}).prompt.facts)
            self.assertFalse(make_policy("baseten", options={**options, "tasks": str(write_prompt(facts=True)), "facts": "0"}).prompt.facts)
        finally:
            policy_module.CookbookRenderer = real

    def test_facts_are_a_pure_function_of_the_state(self):
        sample = state(me={"x": -80.0, "y": -20.0, "airborne": True, "jumps_left": 1, "action": "FALLING"})
        frozen = json.dumps(sample)
        self.assertEqual(facts.facts_text(sample), facts.facts_text(json.loads(frozen)))
        self.assertEqual(json.dumps(sample), frozen)
        self.assertNotIn("\n", facts.facts_text(sample))

    def test_a_state_without_the_needed_fields_gets_no_block(self):
        bare = {"stage": {"name": "BATTLEFIELD"}, "self": {"x": 1.0}}
        self.assertEqual(facts.facts_block(bare), "")
        self.assertEqual(PromptSpec(facts=True).input_text(bare), PromptSpec().input_text(bare))

    def test_on_stage_and_opponent_sentences(self):
        text = facts.facts_text(state(me={"x": 10.0}, them={"x": 24.0, "action": "SHIELD"}))
        self.assertIn("You are on stage on the ground, 58 from the right edge.", text)
        self.assertIn("The opponent is 14 to your right and level with you; when your choice takes effect, about 14 to your right, in reach.", text)
        self.assertIn("You are facing them.", text)
        self.assertIn("They are shielding.", text)
        closing = facts.facts_text(state(me={"x": 0.0, "facing": "left"}, them={"x": 60.0}, them_before=(68.0, 0.0)))
        self.assertIn("The opponent is 60 to your right and level with you; when your choice takes effect, about 47 to your right, far.", closing)
        self.assertIn("You are facing away from them.", closing)
        stunned = facts.facts_text(state(them={"x": 15.0, "y": 30.0, "airborne": True, "action": "DAMAGE_FLY_HIGH", "hitstun_left": 25}))
        self.assertIn("above your reach", stunned)
        self.assertIn("They are in hitstun for 25 more frames.", stunned)
        self.assertIn("They are in hitstun for only 4 more frames.", facts.facts_text(state(them={"action": "DAMAGE_HIGH_1", "hitstun_left": 4})))
        self.assertIn("The opponent is respawning and cannot be hit yet.", facts.facts_text(state(them={"action": "ON_HALO_DESCENT"})))
        self.assertIn("They are hanging on the right ledge.", facts.facts_text(state(them={"x": 71.0, "y": -23.0, "airborne": True, "action": "EDGE_HANGING"})))

    def test_edges_and_landing(self):
        running = state(me={"x": 50.0, "action": "RUNNING"}, me_before=(41.0, 0.0))
        self.assertIn("You are moving right and will cross the right edge before your choice takes effect.", facts.facts_text(running))
        walking = state(me={"x": 40.0, "action": "WALK_FAST"}, me_before=(35.2, 0.0))
        self.assertIn("You are moving right and will cross the right edge in about 24 frames.", facts.facts_text(walking))
        self.assertNotIn("cross", facts.facts_text(state(me={"x": 50.0, "action": "ROLL_FORWARD"}, me_before=(41.0, 0.0))))
        jumping = state(me={"x": 0.0, "y": 20.0, "airborne": True, "vel": [0.0, -2.0], "action": "FALLING", "jumps_left": 1})
        self.assertIn("You are in the air above the stage, 68 from the right edge, landing in about 9 frames.", facts.facts_text(jumping))
        aerial = state(me={"x": 0.0, "y": 30.0, "airborne": True, "vel": [0.0, -2.9], "action": "FAIR", "jumps_left": 1})
        self.assertIn("landing in about 11 frames. Your aerial attack lands soon, so the L-cancel input is due now.", facts.facts_text(aerial))
        early = state(me={"x": 0.0, "y": 60.0, "airborne": True, "vel": [0.0, -2.9], "action": "FAIR", "jumps_left": 1})
        self.assertNotIn("L-cancel", facts.facts_text(early))

    def test_off_stage_sentences(self):
        def off(**changes):
            return facts.facts_text(state(me={"x": -80.0, "airborne": True, "action": "FALLING", **changes}))
        near = off(y=-10.0, vel=[0.0, -1.0], jumps_left=1)
        self.assertIn("You are OFF STAGE, 12 past the left edge and 10 below the ledge. The way back is to your right.", near)
        self.assertIn("You have 1 jump left. special_up alone can reach the ledge from this height.", near)
        self.assertNotIn("opponent", near)
        self.assertIn("You have 1 jump left. You are too low for special_up alone, but the jump and then special_up can reach the ledge.", off(y=-45.0, vel=[0.0, -2.9], jumps_left=1))
        self.assertIn("You have 0 jumps left. You are very low, and special_up is the only thing left.", off(y=-45.0, vel=[0.0, -2.9], jumps_left=0))
        self.assertIn("You are high enough that holding right brings you back over the stage.", off(y=80.0, jumps_left=0))
        self.assertIn("You are helpless and only holding right can still help.", off(y=-10.0, action="DEAD_FALL"))
        self.assertIn("Falcon Dive is in progress and holding right steers it.", off(y=-10.0, action="FALCON_DIVE_AIR"))
        self.assertIn("You are air dodging and will be helpless after it.", off(y=-10.0, action="AIRDODGE"))
        under = facts.facts_text(state(me={"x": 66.0, "y": -30.0, "airborne": True, "action": "FALLING"}))
        self.assertIn("under the stage, 2 inside the right edge and 30 below the ledge. The way back is to your right.", under)
        ledge = facts.facts_text(state(me={"x": -71.0, "y": -23.0, "airborne": True, "action": "EDGE_HANGING"}))
        self.assertIn("You are hanging on the left ledge. The stage is to your right.", ledge)

    def test_projectiles_and_other_states(self):
        laser = {"owner": "opponent", "type": "FOX_LASER", "x": 60.0, "y": 5.0, "vx": -5.0, "vy": 0.0}
        self.assertIn("A projectile (FOX_LASER) is coming from your right and reaches you in about 12 frames.", facts.facts_text(state(projectiles=[laser])))
        self.assertNotIn("projectile", facts.facts_text(state(projectiles=[{**laser, "vx": 5.0}])))
        self.assertNotIn("projectile", facts.facts_text(state(projectiles=[{**laser, "owner": "self"}])))
        self.assertIn("You are holding the opponent.", facts.facts_text(state(me={"action": "GRAB_WAIT"})))
        self.assertIn("You are lying on the ground.", facts.facts_text(state(me={"action": "LYING_GROUND_UP"})))
        self.assertEqual(facts.facts_text(state(me={"action": "ON_HALO_DESCENT", "y": 80.0, "airborne": True})), "You are respawning.")
        longer = state()
        longer["history"]["self_inputs_pending"] = [["neutral", 17]]
        self.assertEqual(facts.delay_of(longer), 18)


class ShippedPromptTest(unittest.TestCase):
    def test_the_facts_prompt_loads_and_keeps_the_control_wording(self):
        prompt = PromptSpec.load(SHIPPED)
        self.assertTrue(prompt.facts)
        self.assertLess(len(prompt.rules), 4500)
        self.assertEqual([name for name in NAMES if name not in prompt.rules], [])
        self.assertIn("Facts", prompt.rules)
        rendered = prompt.input_text(state())
        self.assertTrue(rendered.startswith(prompt.rules + STATE_MARK + "{"))
        self.assertIn(facts.MARK + "You are on stage", rendered)
        if CONTROL.is_file():
            control = PromptSpec.load(CONTROL)
            self.assertEqual(prompt.instructions, control.instructions)
            head, _, choices = control.rules.partition("What the choices send.")
            self.assertTrue(prompt.rules.startswith(head) and prompt.rules.endswith(choices))


if __name__ == "__main__":
    unittest.main()
