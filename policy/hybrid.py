"""Hybrid policy: Eddie's scripted picker (policy/picker_policy.py, unchanged) drives first; when it is lost,
a VLA (pi0.5 or SmolVLA, loaded offline from /weights) drives for the rest of the repetition.

Lost = the planner returns no plan LOST_AFTER_NONE times in a row (instruction it cannot parse, no fixture,
no matching part), the picker used all its attempts, or the measured arm moved < STALL_RAD for STALL_STEPS
steps (10 s at 20 Hz). The VLA continues from the picker's commanded target, so every step stays within
±0.05 rad. VLA choice: HYBRID_VLA=pi05|smolvla|none (default auto: pi05 if /weights/paligemma_tokenizer exists).
"""
from __future__ import annotations

import os
import time
from typing import Any

import numpy as np

from rc_sdk.policy import Policy

from .picker_policy import PickerPolicy

HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
MAX_D = 0.05
LOST_AFTER_NONE = int(os.environ.get("HYBRID_LOST_AFTER_NONE", "2"))
STALL_STEPS = int(os.environ.get("HYBRID_STALL_STEPS", "200"))
STALL_RAD = float(os.environ.get("HYBRID_STALL_RAD", "0.01"))
ACT_BUDGET_S = float(os.environ.get("HYBRID_ACT_BUDGET_S", "82"))
HOLD = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}


def _weights() -> str:
    return os.environ.get("RC_WEIGHTS_DIR") or "/weights"


def _load_vla():
    choice = os.environ.get("HYBRID_VLA", "auto")
    if choice == "auto":
        choice = "pi05" if os.path.isdir(os.path.join(_weights(), "paligemma_tokenizer")) else "smolvla"
    if choice == "none":
        return None, "none"
    try:
        if choice == "pi05":
            from .pi05_rc import Pi05RCPolicy as cls
        else:
            from .smolvla_rc import SmolVLARCPolicy as cls
        vla = cls()
        vla.load()
        return vla, choice
    except Exception as exc:  # no usable VLA: the picker alone
        print(f"[hybrid] VLA {choice} failed to load: {exc!r}; picker only", flush=True)
        return None, "none"


class HybridPolicy(Policy):
    def load(self) -> None:
        self.picker = PickerPolicy()
        self.picker.load()
        planner = self.picker.planner
        raw_plan = planner.plan

        def plan(*a, **k):  # record the planner's verdict without changing it
            out = raw_plan(*a, **k)
            self._last_info = out[1]
            self._nones = 0 if out[0] else self._nones + 1
            return out

        planner.plan = plan
        self.vla, self.vla_name = _load_vla()
        self._episode = None
        print(f"[hybrid] ready, vla={self.vla_name}", flush=True)

    def _reset(self, ep, obs) -> None:
        self._episode, self._lost, self._why = ep, False, ""
        self._targets: dict[int, np.ndarray] = {}
        self._target = np.asarray(HOME_Q, float)
        self._nones, self._last_info = 0, None
        self._ref_q = np.asarray(obs["proprio"]["joint_pos"], float)
        self._ref_g = float(obs["proprio"].get("gripper", 1.0))
        self._ref_step = int(obs["step"])
        self._act_s = 0.0

    def _track(self, step: int, out: dict[str, Any]) -> dict[str, Any]:
        acts = out["actions"] if out.get("type") == "action_chunk" else [out]
        clean, tgt = [], self._target.copy()
        for i, a in enumerate(acts):
            d = np.clip(np.nan_to_num(np.asarray(a["values"], float)), -MAX_D, MAX_D)
            tgt = tgt + d
            self._targets[step + i + 1] = tgt.copy()
            clean.append({"type": "joint_delta", "values": [float(v) for v in d],
                          "gripper": float(np.clip(a.get("gripper", 1.0), 0.0, 1.0))})
        return {"type": "action_chunk", "actions": clean}

    def _check_lost(self, obs: dict[str, Any], step: int) -> str:
        q = np.asarray(obs["proprio"]["joint_pos"], float)
        g = float(obs["proprio"].get("gripper", 1.0))
        if np.max(np.abs(q - self._ref_q)) > STALL_RAD or abs(g - self._ref_g) > 0.05:
            self._ref_q, self._ref_g, self._ref_step = q, g, step
        elif step - self._ref_step >= STALL_STEPS:
            return f"no progress for {step - self._ref_step} steps"
        if self._nones >= LOST_AFTER_NONE:
            return f"no plan x{self._nones}: {self._last_info}"
        if self.picker.attempts >= 7:
            return "picker out of attempts"
        return ""

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        ep, step = obs.get("episode_id"), int(obs.get("step", 0))
        if ep != self._episode or step == 0:
            self._reset(ep, obs)
        if step in self._targets:
            self._target = self._targets[step]
        elif self._targets:
            self._target = self._targets[max(k for k in self._targets if k <= step)] if min(self._targets) <= step \
                else self._target
        try:
            if self._act_s > ACT_BUDGET_S:
                out = {"type": "action_chunk", "actions": [HOLD] * 16}
            else:
                out = self._act(obs, ep, step)
        finally:
            self._act_s += time.time() - t0
        return self._track(step, out)

    def _act(self, obs, ep, step):
        if not self._lost:
            why = self._check_lost(obs, step) if self.vla is not None else ""
            if not why:
                out = self.picker.act(obs)
                why = self._check_lost(obs, step) if self.vla is not None else ""
                if not why:
                    return out
            self._lost, self._why = True, why
            print(f"[hybrid] ep={ep} step={step} picker lost ({why}): {self.vla_name} takes over", flush=True)
            v = self.vla
            v._episode, v._plan, v._memo = ep, {}, None
            v._target = self._target.copy()
            v.policy.reset()
        return self.vla.act(obs)
