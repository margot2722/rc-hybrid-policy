"""Reality Check policy: scripted camera picker (look, find the part, pick it, drop it in the tray).

No learned weights. Kinematics come from arm.json in this folder (extracted from the simulator's own
UR12e + 2F-140 model), perception is OpenCV colour segmentation on the wrist camera.
"""
from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rc_sdk.policy import Policy

from .kin import Arm
from .picker import Planner

HERE = Path(__file__).resolve().parent
MAX_ATTEMPTS = 7
HOLD = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}


def _rgb(b64: str) -> np.ndarray:
    buf = np.frombuffer(base64.b64decode(b64), np.uint8)
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class PickerPolicy(Policy):
    def load(self) -> None:
        self.planner = Planner(Arm(HERE / "arm.json"))
        self.look = self.planner.look_chunk()
        self.look_steps = len(self.look)
        self.episode = None
        self.plan = None
        self.plan_start = None
        self.attempts = 0
        self.checks, self.pending = [], None
        print("[picker] ready", flush=True)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        ep, step = obs["episode_id"], int(obs["step"])
        if ep != self.episode or step == 0:
            self.episode, self.plan, self.plan_start, self.attempts = ep, None, None, 0
            self.checks, self.pending = [], None
            self.planner.reset()
            try:    # the right tripod camera at the start, and its picture of the finished scene
                right, goal = (obs.get("images") or {}).get("right"), (obs.get("goal") or {}).get("right")
                self.planner.start_right = _rgb(right) if right and step == 0 else None
                self.planner.goal_right = _rgb(goal) if goal else None
            except Exception:
                self.planner.start_right = self.planner.goal_right = None
        if self.attempts >= MAX_ATTEMPTS:
            return {"type": "action_chunk", "actions": [HOLD] * 16}
        if step < self.look_steps:
            return {"type": "action_chunk", "actions": self.look[step:min(step + 16, self.look_steps)]}
        if self.plan is None:
            t = time.time()
            try:
                right = (obs.get("images") or {}).get("right")
                self.planner.right_rgb = _rgb(right) if right else None
            except Exception:
                self.planner.right_rgb = None
            try:
                plan, info = self.planner.plan(_rgb(obs["images"]["wrist"]), obs.get("instruction", ""))
            except Exception as exc:  # never crash the repetition
                plan, info = None, {"error": repr(exc)}
            print(f"[picker] ep={ep} step={step} plan={'ok' if plan else 'none'} "
                  f"len={len(plan) if plan else 0} {time.time() - t:.2f}s {info}", flush=True)
            if plan is None:
                self.attempts += 1  # nothing to pick (or no fixture): hold at the look pose and look again
                return {"type": "action_chunk", "actions": [HOLD] * (1 if self.attempts < MAX_ATTEMPTS else 16)}
            self.plan, self.plan_start = plan, step
            self.checks = list(getattr(self.planner, "checks", []))
        k = step - self.plan_start
        if self.pending is not None and k == self.pending[0] + 1:
            # this observation was taken right after the lift: did the fingers come up with the part?
            idx, abort = self.pending
            self.pending = None
            try:
                held = self.planner.holding(_rgb(obs["images"]["wrist"]), (obs.get("proprio") or {}).get("gripper"))
            except Exception:
                held = True
            print(f"[picker] ep={ep} step={step} grasp check: {'held' if held else 'EMPTY, abort'}", flush=True)
            if not held:
                self.planner.empty_grasps = getattr(self.planner, "empty_grasps", 0) + 1
                self.plan, self.plan_start, k = abort, step, 0
        chunk = self.plan[k:k + 16]
        for idx, abort in self.checks:
            if k <= idx < k + len(chunk):
                chunk = self.plan[k:idx + 1]       # end the chunk on the check pose so the next image shows it
                self.pending = (idx, abort)
                self.checks = [c for c in self.checks if c[0] != idx]
                break
        if chunk:
            return {"type": "action_chunk", "actions": chunk}
        # the plan ended back at the look pose: look again and retry if a part is still out
        self.attempts += 1
        if self.attempts >= MAX_ATTEMPTS:
            return {"type": "action_chunk", "actions": [HOLD] * 16}
        self.plan = None
        return self.act(obs)
