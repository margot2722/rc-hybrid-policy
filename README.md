# rc-hybrid-policy

Reality Check hybrid policy. Entry point `policy.hybrid:HybridPolicy` (`policy/hybrid.py`).

- **Picker first, unchanged:** `policy/picker_policy.py`, `picker.py`, `parse.py`, `perception.py`, `goalview.py`,
  `kin.py`, `arm.json` are copied verbatim from EddieSemenov/cre-a-team-policy, branch `picker`, commit `124d337`.
- **Lost detection:** the planner returns no plan twice in a row (instruction it cannot parse, no fixture, no
  matching part), the picker runs out of attempts, or the arm moves < 0.01 rad for 200 steps (10 s).
- **Handover:** the VLA drives for the rest of the repetition, starting from the picker's commanded target
  (every step clipped to ±0.05 rad). `HYBRID_VLA=auto` uses pi0.5 (`policy/pi05_rc.py`) when
  `/weights/paligemma_tokenizer/` exists, else SmolVLA (`policy/smolvla_rc.py`). If no VLA loads, the
  picker runs alone.
- **Weights:** everything loads offline from `/weights`. SmolVLA: `mc2722/smolvla-rc-v3` (`policy/`, `smolvlm2/`).
  pi0.5: a repo with `policy/` and `paligemma_tokenizer/`.
- /act time guard: after 82 s of cumulative /act time in a repetition the policy holds (the cap is 90 s).

The rest of this file is the starter README.

# Reality Check policy starter

Copy this folder into a new public GitHub repository; it becomes your policy
project. Rules and limits are in [`contestants/RULES.md`](../contestants/RULES.md),
the full submission guide in [`contestants/SUBMIT.md`](../contestants/SUBMIT.md)
and the HTTP contract in [`docs/api.md`](../docs/api.md).

Judging runs your policy in the published image with no internet access. Use its installed packages
or permissible pure-Python code included in your repository; requirements files do not install new
dependencies. Load all model files from the mounted `/weights` snapshot. See the
[image package list](../contestants/KNOWN-ISSUES.md#packages) and
[submission guide](../contestants/SUBMIT.md#import-paths-working-directory-and-the-sandbox).

## The path

1. **The policy is `policy/picker_policy.py`.** `load()` builds the planner (no weights are read:
   the policy is scripted); `act(obs)` returns a chunk of actions. `manifest.json` names the class:
   `"entry_point": "policy.picker_policy:PickerPolicy"`.
2. **Upload your weights** to your own public, ungated Hugging Face model repo (safetensors
   recommended; no archives). Gated repos cannot be submitted. Upload pretrained weights even when unchanged.
   Everything `load()` reads goes in that one repo; the
   repo root is `/weights` and several models go in subfolders (`/weights/<subfolder>`,
   [your model](../contestants/SUBMIT.md#your-model)). Every judged run downloads the
   pinned commit again, so keep the repo public and the commit intact until results
   are final. To try the
   flow before you have a model, `python3 scripts/make_example_weights.py OUT_DIR`
   writes a checkpoint the example loads (standard library only; no torch needed);
   practice runs it with `--weights-dir OUT_DIR` and no `--model`.
3. **Test locally.** `python3 scripts/selftest.py --weights DIR` (your model snapshot) must end with
   `ALL PASS`: it runs your `load()` and `act()` on a real step-0 observation. `CONTRACT ONLY: …`
   means they did not run here, and says why and what to do; `FAILED: …` names the first failed check.
   Optional: run your real model on the public tasks with the practice tool
   ([PRACTICE.md](../contestants/PRACTICE.md)).
4. **Push and submit.** Push to public GitHub, then submit the repository URL,
   a branch, tag or commit, and the model link in the dashboard
   ([SUBMIT.md, Steps](../contestants/SUBMIT.md#steps)).

Never commit weights; `.gitignore` already excludes common checkpoint files.

## What is in here

| Path | What it is |
|---|---|
| `policy/picker_policy.py` | The policy: the act loop round the scripted planner in `policy/picker.py` (`parse.py` reads the instruction, `perception.py` and `goalview.py` the pictures) |
| `manifest.json` | `contract`, `schema_version` and `entry_point`. The model link you submit in the dashboard selects the model |
| `scripts/selftest.py` | Checks the manifest, your entry point and the HTTP contract; never downloads a model |
| `scripts/make_example_weights.py` | Writes the example checkpoint |
| `scripts/sample_obs/` | The six step-0 current and goal JPEGs the self-test sends to your `act()` |
| `rc_sdk/` | Serves `/healthz`, `/readyz` and `/act` around your `Policy` class. Keep it; judging uses the image's own copy |
| `examples/` | Optional alternatives, below |

## Optional

- **Serve HTTP yourself.** Set `entry_point` to a program (`"serve.py"`) that
  listens on `0.0.0.0:$RC_POLICY_PORT` and implements the contract. Copy both
  files of `examples/server_fastapi/` or `examples/server_stdlib/` to the
  repository root. The self-test starts both examples and checks them.
- **LeRobot SmolVLA.** `examples/smolvla/smolvla.py` wraps `lerobot/smolvla_base`.
  Copy it to `policy/` and set `entry_point` to
  `policy.smolvla:ExamplePolicy`.

The examples show the contract; they are not score baselines.
