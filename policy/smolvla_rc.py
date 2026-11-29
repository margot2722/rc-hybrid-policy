"""SmolVLA fine-tuned on Reality Check demos (mc2722/smolvla-rc-v3) behind the Policy class.

The model reads the wrist/left/right views, the 7-d state (6 joint positions + measured gripper)
and the instruction, and predicts a chunk of absolute targets: 6 joint positions + gripper
(0 = closed, 1 = open). This wrapper turns them into joint_delta actions relative to the tracked
commanded target (HOME_Q + the clamped deltas applied so far), not the measured joint_pos.

/weights layout (everything loads offline from here):
    policy/      fine-tuned SmolVLA checkpoint (config, model.safetensors, processors)
    smolvlm2/    HuggingFaceTB/SmolVLM2-500M-Video-Instruct (config, tokenizer, processor)
    smolvla_base/ lerobot/smolvla_base, unchanged (provenance)
"""
from __future__ import annotations

import base64
import io
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from rc_sdk.contract import CAMERA_VIEWS, MAX_JOINT_DELTA
from rc_sdk.policy import Policy

HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
JOINT_LIMITS = (6.28319, 6.28319, 2.792526803190927, 6.28319, 6.28319, 6.28319)
TWO_PI = 2.0 * math.pi
CHUNK = int(os.environ.get("RC_CHUNK", "16"))


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def _jpeg_chw(payload: str) -> torch.Tensor:
    with Image.open(io.BytesIO(base64.b64decode(payload))) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def to_deltas(pred: np.ndarray, target: np.ndarray) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Absolute predictions [T, 7] -> joint_delta actions and the target after each one.

    Joint 6 (wrist 3) is moved to the 2π-equivalent angle nearest the current target first,
    so a prediction off by ±2π does not spin the wrist.
    """
    actions, targets = [], []
    tgt = target.astype(np.float64).copy()
    lim = np.asarray(JOINT_LIMITS)
    for row in pred:
        q = row[:6].astype(np.float64).copy()
        q[5] += TWO_PI * round((tgt[5] - q[5]) / TWO_PI)
        d = np.clip(q - tgt, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
        new = np.clip(tgt + d, -lim, lim)
        d = new - tgt
        tgt = new
        g = float(np.clip(row[6], 0.0, 1.0)) if np.isfinite(row[6]) else 1.0
        actions.append({"type": "joint_delta", "values": [float(v) for v in d], "gripper": g})
        targets.append(tgt.copy())
    return actions, targets


class SmolVLARCPolicy(Policy):
    def load(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        root = weights_dir()
        ckpt, vlm = root / "policy", root / "smolvlm2"
        if not (ckpt / "model.safetensors").is_file() or not (vlm / "config.json").is_file():
            raise RuntimeError(f"{root} must contain policy/ and smolvlm2/")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = PreTrainedConfig.from_pretrained(str(ckpt))
        cfg.device = self.device
        cfg.vlm_model_name = str(vlm)
        cfg.load_vlm_weights = False  # VLM weights are inside the fine-tuned checkpoint
        self.policy = SmolVLAPolicy.from_pretrained(str(ckpt), config=cfg).to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=str(ckpt),
            preprocessor_overrides={"device_processor": {"device": self.device},
                                    "tokenizer_processor": {"tokenizer_name": str(vlm)}})
        self.cam_keys = [f"observation.images.{v}" for v in CAMERA_VIEWS]
        self._episode: Any = None
        self._plan: dict[int, np.ndarray] = {}
        self._target = np.asarray(HOME_Q, dtype=np.float64)
        self._memo: tuple[Any, Any, dict[str, Any]] | None = None
        print(f"[smolvla_rc] loaded {ckpt} on {self.device}", flush=True)

    def _target_at(self, episode_id: Any, step: int) -> np.ndarray:
        if episode_id != self._episode or step == 0:
            self._episode, self._plan = episode_id, {}
            self._target = np.asarray(HOME_Q, dtype=np.float64)
            self.policy.reset()
        elif step in self._plan:  # chunk elements applied so far (the runner may cut a chunk short)
            self._target = self._plan[step]
        elif self._plan:
            self._target = self._plan[max(self._plan)]
        return self._target

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        episode_id, step = obs.get("episode_id"), int(obs.get("step", 0))
        if self._memo is not None and self._memo[:2] == (episode_id, step):
            return self._memo[2]
        target = self._target_at(episode_id, step)
        p = obs["proprio"]
        frame: dict[str, Any] = {
            "observation.state": torch.tensor(list(p["joint_pos"]) + [float(p.get("gripper", 1.0))], dtype=torch.float32),
            "task": obs.get("instruction") or "",
        }
        for key, view in zip(self.cam_keys, CAMERA_VIEWS):
            frame[key] = _jpeg_chw(obs["images"][view])
        torch.manual_seed(hash((str(episode_id), step)) & 0x7FFFFFFF)
        with torch.inference_mode():
            chunk = self.post(self.policy.predict_action_chunk(self.pre(frame)))
        pred = chunk.detach().float().cpu().numpy().reshape(-1, 7)[:CHUNK]
        actions, targets = to_deltas(pred, target)
        self._plan = {step + i + 1: t for i, t in enumerate(targets)}
        out = {"type": "action_chunk", "actions": actions}
        self._memo = (episode_id, step, out)
        return out
