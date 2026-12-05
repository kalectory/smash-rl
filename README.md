# Smash RL

Captain Falcon in Super Smash Bros. Melee, controlled by a decision model. Play
against the built-in CPU, Phillip, or HAL; collect games; train with Tinker.

The model receives structured game state and chooses one of 20 controller inputs.
Decisions take effect nine frames later. Dolphin pauses while the model answers.
The default prompt includes movement history, queued inputs, and computed geometry
and timing facts. This is state-based control, not screenshot control.

## Weights

[Melee decision LoRA on Hugging Face](https://huggingface.co/neilkale/inkling-2-mini-melee-decision-lora)
contains the PEFT adapter in `round3/`, for
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
The weights repo is private; collaborators need Hugging Face access separately.

## Setup

Linux, Python 3.12, and an ExiAI Dolphin build are required for real games.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Install the headless emulator:

```sh
mkdir -p .deps/dolphin
curl -fL https://github.com/vladfi1/slippi-Ishiiruka/releases/download/exi-ai-0.2.0/Slippi_Online-x86_64-ExiAI.AppImage \
  -o .deps/dolphin/Slippi.AppImage
chmod +x .deps/dolphin/Slippi.AppImage
(cd .deps/dolphin && ./Slippi.AppImage --appimage-extract)
```

Supply your own **NTSC 1.02** Melee ISO. Game binaries and model weights are not
included or downloaded by the harness.

```sh
export MELEE_ISO=/path/to/SSBM.iso
python check_iso.py
```

`DOLPHIN_BIN` overrides the emulator path. `SMASH_RUNS` and `SMASH_TMP` override
the output and scratch directories; defaults are `runs/` and `runs/.tmp/`.

## Play

```sh
python play.py --policy random --cpu-level 7 --stage FINAL_DESTINATION \
  --stocks 2 --repress hands --out-dir runs/random
```

For a vLLM-compatible completions endpoint that supports `logprob_token_ids`:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-model.txt
python play.py --policy baseten \
  --policy-arg url=http://127.0.0.1:8000/v1/completions \
  --policy-arg api_key=local --policy-arg model=YOUR_SERVED_MODEL \
  --cpu-level 9 --repress hands --out-dir runs/model
```

`baseten` is the endpoint policy's historical name; the endpoint can run anywhere.
It scores all 20 choices and samples locally. Set `--policy-arg sample=false` for
greedy evaluation. The default tokenizer is `thinkingmachines/Inkling-2-Small`;
override it with `--policy-arg tokenizer=...` for another compatible model.

For a parallel evaluation, use `run_grid.py` with the same policy arguments:

```sh
python run_grid.py --policy random --levels 7-9 --games 20 --workers 16 \
  --stage BATTLEFIELD --repress hands --out-dir runs/eval
```

Results, errors, replays, and summaries go under the selected output directory.
Input checks verify that the game consumed the controller inputs sent for each
frame. Each game uses an isolated emulator directory and UDP port.

## Opponents

Install [Phillip](https://github.com/vladfi1/slippi-ai) and/or
[HAL](https://github.com/ericyuegu/hal) in separate environments following their
upstream instructions. HAL uses its own libmelee fork. Keep that environment
separate from this harness.

```sh
export PHILLIP_PYTHON=/path/to/phillip/venv/bin/python
export PHILLIP_MODELS=/path/to/phillip-models
export HAL_PYTHON=/path/to/hal/venv/bin/python
export HAL_WEIGHTS=/path/to/hal/weights

python play.py --policy random --opponent phillip:gold --repress hands
python play.py --policy random --opponent hal:hal-250m --hal-profile ranked --repress hands
```

Phillip looks for `<name>.onnx`; HAL looks for `<name>.hal`. Both also accept
absolute model paths. The default opponent character is Fox. HAL's `ranked`
profile uses a three-frame prefix, replans every four frames, and conditions on
`IBDW#0` with return target 120. Phillip retains the delay in its checkpoint.

## Train

The included trainer uses **Tinker directly**, not Trajectory's training API.
An agent needs a Linux machine, the ISO and emulator above, model dependencies,
and a funded Tinker account with access to the chosen model. Set `TINKER_API_KEY`
in the environment, then:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-model.txt
python train.py --out-dir runs/train --updates 8 --workers 16 --budget-usd 200
```

This starts from Inkling 2 Mini and trains against CPU levels 7–9 on Battlefield
and Final Destination. `--checkpoint tinker://...` starts from existing weights.
`--project-id` selects a Tinker project if needed.
Training from the base model does not require access to the private HF adapter.

The optional `--policy platform` client in `play.py` calls Trajectory's decision
API. It does not connect collected games to a Trajectory training run. Using only
Trajectory SDK credentials for training requires an additional benchmark/reward
ingestion and training integration; that path is not included here.

Each round collects four sampled one-stock episodes per initial condition, then
makes one score-centering update with reward advantages centered within each
group and KL regularization to the captured behavior policy. Rollouts use the
current training weights, refreshed after every update. Thirty-two decision
times per episode are sampled for training by default. Stock-taking is the main
reward; clipped damage difference provides additional signal.

The frame cap is 7,200 (two minutes of game time). Truncated or broken episodes
are counted and skipped individually; completed siblings can still train. This
learner does not bootstrap truncated returns. Checkpoints and periodic matched
game evaluations are saved under `--out-dir`; `status.json` reports progress.
Action-distribution movement is logged for diagnosis; it does not reject updates
or change the configured learning rate. Use game results to assess improvement.
Ctrl-C stops collection and closes the remote training session.

For the Bronze/Gold/HAL mixture:

```sh
python train.py --out-dir runs/ladder --tasks-file tasks.json \
  --eval-opponents phillip:gold,hal:hal-250m --updates 8 --workers 16
```

The usage guard estimates gross token cost, without discounts or credits. Default
rates match the specified Inkling 2 Mini pool; set `--prefill-price`,
`--sample-price`, and `--train-price` when using another model or changed pricing.
See `python train.py --help` for the other controls.

## Tests

No ISO, model key, or emulator is needed:

```sh
python -m unittest discover -s tests -t .
python play.py --fake --policy random --out-dir runs/smoke
```

The harness uses [libmelee](https://github.com/vladfi1/libmelee) and
[ExiAI Dolphin](https://github.com/vladfi1/slippi-Ishiiruka). Model rendering and
training use [Tinker](https://github.com/thinking-machines-lab/tinker-cookbook).
