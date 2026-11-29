"""Forward kinematics and IK for the UR12e + 2F-140 TCP, from the engine's own model (arm.json).

World frame = simulator world: table top at z = 0, robot base at (0, 0, 0.187).
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np

def _qmat(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def _axis_rot(axis, a):
    axis = np.asarray(axis, float); axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K

class Arm:
    def __init__(self, path: str | Path):
        spec = json.loads(Path(path).read_text())
        self.tip_chain, self.cam_chain = spec["tip_chain"], spec["cam_chain"]
        self.tip_site = (np.array(spec["tip_site"]["pos"]), _qmat(spec["tip_site"]["quat"]))
        self.cam = (np.array(spec["cam"]["pos"]), _qmat(spec["cam"]["quat"]))
        self.cam_fovy = spec["cam"]["fovy"]

    @staticmethod
    def _walk(chain, q):
        p, R = np.zeros(3), np.eye(3)
        for b in chain:
            p = p + R @ np.array(b["pos"]); R = R @ _qmat(b["quat"])
            if b["joint"] is not None:
                R = R @ _axis_rot(b["axis"], q[b["joint"]])  # joint pos is at body origin (jpos 0)
        return p, R

    BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link",
                  "wrist_3_link", "tool0")

    def joint_origins(self, q):
        """Base-frame positions of the joint origins the real arm's safety box watches."""
        p, R = np.zeros(3), np.eye(3)
        base, out = None, []
        for b in self.tip_chain:
            p = p + R @ np.array(b["pos"]); R = R @ _qmat(b["quat"])
            if b["joint"] is not None:
                R = R @ _axis_rot(b["axis"], q[b["joint"]])
            if b["name"] == "base_link":
                base = p.copy()
            if b["name"] in self.BOX_BODIES:
                out.append(p.copy())
        return np.array(out) - base

    def safety_margin(self, q):
        """Smallest distance (m, or rad for joints) to the protective-stop limits; negative = violation."""
        P = self.joint_origins(q)
        m = min(P[:, 2].min() + 0.20, 0.45 - P[:, 1].max(), P[:, 1].min() + 0.60,
                P[:, 0].min() + 0.50, 0.95 - P[:, 0].max())
        j1 = -2.932028
        m = min(m, q[0] - (j1 - math.pi / 2), (j1 + math.pi / 2) - q[0])
        m = min(m, q[2] - math.radians(-160.0), math.radians(-30.0) - q[2])
        return m

    def flange(self, q):
        """tool0 origin (the point the real arm's 0.6 m/s safety limit watches)."""
        chain = []
        for b in self.tip_chain:
            chain.append(b)
            if b["name"] == "tool0":
                break
        return self._walk(chain, q)[0]

    def tip(self, q):
        p, R = self._walk(self.tip_chain, q)
        sp, sR = self.tip_site
        return p + R @ sp, R @ sR

    def camera(self, q):
        p, R = self._walk(self.cam_chain, q)
        cp, cR = self.cam
        return p + R @ cp, R @ cR

    def ik(self, q0, pos, R_target, iters=200, tol=1e-4):
        """Damped least squares on position + orientation of the TCP site."""
        q = np.array(q0, float)
        for _ in range(iters):
            p, R = self.tip(q)
            ep = pos - p
            Re = R_target @ R.T
            eo = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
            err = np.r_[ep, 0.5 * eo]
            if np.linalg.norm(ep) < tol and np.linalg.norm(eo) < 1e-3:
                return q, True
            J = np.zeros((6, 6)); h = 1e-6
            for i in range(6):
                dq = q.copy(); dq[i] += h
                p2, R2 = self.tip(dq)
                Rd = R2 @ R.T
                J[:3, i] = (p2 - p) / h
                J[3:, i] = 0.5 * np.array([Rd[2, 1] - Rd[1, 2], Rd[0, 2] - Rd[2, 0], Rd[1, 0] - Rd[0, 1]]) / h * 0.5
            lam = 1e-3
            q = q + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), err)
        return q, False
