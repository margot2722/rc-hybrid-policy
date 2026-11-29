"""Read the goal images: which seats of the fixture hold a part when the task is done.

Every observation carries three goal views of the finished scene (same parts, fixture pose and lighting).
The wrist goal view is taken with the arm at home, so its camera pose is known from the arm's own
kinematics. Given the fixture pose (measured from the look image), each seat's place in that image is known,
and a seat that holds a grey part looks different from an empty cyan one.
"""
from __future__ import annotations
import math
import numpy as np
import cv2

from . import perception as P

HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
BLOCK_TOP = 0.115
# seat: (fixture-frame xy, inner radius, outer radius of the ring to sample, height of the surface seen there)
# bolts: the head on top of the block (across-flats 24 / 36 / 46, head 10 / 15 / 18.7 mm high)
# nuts: the ring between the nut's hole and its flats (hole 24 / 30 / 36, flats 36 / 46 / 55, top = floor + thickness)
SEATS = {
    "bore_m16": ((0.0072, 0.0035), 0.000, 0.010, BLOCK_TOP + 0.010),
    "bore_m24": ((0.0072, 0.0860), 0.000, 0.015, BLOCK_TOP + 0.015),
    "bore_m30": ((0.0072, -0.0825), 0.000, 0.019, BLOCK_TOP + 0.0187),
    "hex_m24": ((0.07735, -0.0825), 0.0135, 0.0170, 0.105 + 0.0215),
    "hex_m30": ((0.07735, 0.0775), 0.0165, 0.0220, 0.102 + 0.0256),
    "hex_m36": ((0.07735, -0.0050), 0.0195, 0.0265, 0.100 + 0.0310),
}
TRAY_X, TRAY_Y, TRAY_Z = (-0.117, -0.030), (-0.107, 0.107), 0.012   # inside the tray walls, a part's mid height
OCCUPIED_MIN = 0.30      # share of a seat's sample pixels that turned from fixture colour to part colour
ARM_ROWS = 205           # below this row the home view shows the gripper, not the scene


def _grey(rgb):
    """Pixels that look like a kit part: bright and without colour (the fixture is saturated cyan)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[..., 1] < 75) & (hsv[..., 2] > 95)


def seat_scores(goal_rgb, home_rgb, arm, fxy, fyaw):
    """{seat: share of its sample pixels that are part-coloured in the goal view and were not at the
    start, or None when the seat is outside the home view or behind the gripper}. Seats: the three
    holes, the three hex pockets and "tray"."""
    cp, cR = arm.camera(HOME_Q)
    fovy = arm.cam_fovy
    c, s = math.cos(fyaw), math.sin(fyaw)
    R = np.array([[c, -s], [s, c]])
    g_goal = _grey(goal_rgb)
    g_home = _grey(home_rgb) if home_rgb is not None else np.zeros_like(g_goal)
    new = g_goal & ~g_home
    h, w = new.shape
    out = {}
    def sample(pts):
        uv = np.round(P.project(cp, cR, fovy, pts)).astype(int)
        ok = (uv[:, 0] >= 2) & (uv[:, 0] < w - 2) & (uv[:, 1] >= 2) & (uv[:, 1] < ARM_ROWS)
        if ok.mean() < 0.7:
            return None
        uv = uv[ok]
        return float(new[uv[:, 1], uv[:, 0]].mean())
    for seat, (loc, r0, r1, z) in SEATS.items():
        pts = []
        for r in np.linspace(r0, r1, 4):
            for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):
                pts.append(np.r_[fxy + R @ (np.array(loc) + r * np.array([math.cos(a), math.sin(a)])), z])
        out[seat] = sample(np.array(pts))
    # a bolt head or a nut on the block stands 13 cm above the tray floor and can cover it in the picture:
    # blank the picture around every seat that reads occupied before looking into the tray
    for seat, (loc, r0, r1, z) in SEATS.items():
        if out[seat] is not None and out[seat] > OCCUPIED_MIN:
            ring = [np.r_[fxy + R @ (np.array(loc) + (r1 + 0.008) * np.array([math.cos(a), math.sin(a)])), zz]
                    for a in np.linspace(0, 2 * math.pi, 16, endpoint=False) for zz in (BLOCK_TOP, z)]
            hull = cv2.convexHull(np.round(P.project(cp, cR, fovy, np.array(ring))).astype(np.int32))
            m8 = new.astype(np.uint8)
            cv2.fillConvexPoly(m8, hull, 0)
            new = m8.astype(bool)
    # the tray: any part-coloured patch inside it. Score = the densest 30 mm window, so one small nut counts.
    best, seen = 0.0, 0
    for x in np.arange(TRAY_X[0], TRAY_X[1] + 1e-9, 0.0145):
        for y in np.arange(TRAY_Y[0], TRAY_Y[1] + 1e-9, 0.0153):
            pts = [np.r_[fxy + R @ np.array([x + dx, y + dy]), TRAY_Z] for dx in (-0.006, 0, 0.006) for dy in (-0.006, 0, 0.006)]
            v = sample(np.array(pts))
            if v is not None:
                seen += 1
                best = max(best, v)
    out["tray"] = best if seen >= 20 else None
    return out


def occupied(goal_rgb, home_rgb, arm, fxy, fyaw):
    """{seat: True | False | None (cannot tell)} for the finished scene."""
    return {k: (None if v is None else v > OCCUPIED_MIN) for k, v in seat_scores(goal_rgb, home_rgb, arm, fxy, fyaw).items()}


# ---------------------------------------------------------------- the right-hand tripod camera
# Nominal pose from assets/cell/cell.json (world frame: table top at z = 0). Each episode moves it by a few
# centimetres and degrees, so it is re-fitted on the fixture, whose shape and pose are known.
RIGHT_POS = np.array([1.1212, -0.1976, 0.3731 + 0.187])
_rx, _ry = np.array([0.43279, 0.90074, -0.03695]), np.array([-0.59615, 0.3167, 0.73777])
RIGHT_R = np.stack([_rx, _ry, np.cross(_rx, _ry)], 1)
RIGHT_FOVY = 54.9
_BLOCK = [(x, y, z) for x in (-0.026, 0.125) for y in (-0.115, 0.115) for z in (0.0, 0.115)]
_TRAY = [(x, y, z) for x in (-0.125, -0.026) for y in (-0.115, 0.115) for z in (0.0, 0.022)]


def _rot(v):
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _silhouette(cam_pos, cam_R, fovy, fxy, fyaw, shape=(P.H, P.W)):
    c, s = math.cos(fyaw), math.sin(fyaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    m = np.zeros(shape, np.uint8)
    for box in (_BLOCK, _TRAY):
        pts = np.array(box) @ R.T + np.r_[fxy, 0.0]
        uv = P.project(cam_pos, cam_R, fovy, pts)
        if np.all(np.isfinite(uv)) and np.abs(uv).max() < 5000:
            cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
    return m


def _cyan_filled(rgb):
    cyan, _ = P.masks(rgb)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cyan)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = np.zeros(cyan.shape, np.uint8)
    cv2.drawContours(m, cnts, -1, 1, -1)
    return m


def fit_right_camera(right_rgb, fxy, fyaw, iters=220):
    """This episode's pose of the right camera: start from the nominal pose and turn / shift it until the
    fixture drawn from its known shape and pose covers the cyan seen in the image. Returns (pos, R, overlap);
    overlap is the intersection over union, about 0.9 when the fit is good."""
    obs = _cyan_filled(right_rgb)
    if obs is None or obs.sum() < 400:
        return RIGHT_POS.copy(), RIGHT_R.copy(), 0.0
    def pose(x):
        return RIGHT_POS + x[3:], _rot(x[:3]) @ RIGHT_R
    def cost(x):
        p, R = pose(x)
        sil = _silhouette(p, R, RIGHT_FOVY, fxy, fyaw)
        inter = float((sil & obs).sum()); union = float((sil | obs).sum())
        prior = float(np.sum((x[:3] / 0.09) ** 2) + np.sum((x[3:] / 0.06) ** 2))
        return 1.0 - inter / max(union, 1.0) + 0.004 * prior
    # Nelder-Mead on the six numbers (three small rotations, three shifts)
    n = 6
    sim = [np.zeros(n)] + [np.eye(n)[i] * (0.02 if i < 3 else 0.015) for i in range(n)]
    f = [cost(x) for x in sim]
    for _ in range(iters):
        order = np.argsort(f); sim = [sim[i] for i in order]; f = [f[i] for i in order]
        cen = np.mean(sim[:-1], 0)
        xr = cen + (cen - sim[-1]); fr = cost(xr)
        if fr < f[0]:
            xe = cen + 2 * (cen - sim[-1]); fe = cost(xe)
            sim[-1], f[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < f[-2]:
            sim[-1], f[-1] = xr, fr
        else:
            xc = cen + 0.5 * (sim[-1] - cen); fc = cost(xc)
            if fc < f[-1]:
                sim[-1], f[-1] = xc, fc
            else:
                sim = [sim[0]] + [sim[0] + 0.5 * (x - sim[0]) for x in sim[1:]]
                f = [f[0]] + [cost(x) for x in sim[1:]]
        if abs(f[-1] - f[0]) < 1e-5:
            break
    x = sim[int(np.argmin(f))]
    p, R = pose(x)
    sil = _silhouette(p, R, RIGHT_FOVY, fxy, fyaw)
    iou = float((sil & obs).sum()) / max(float((sil | obs).sum()), 1.0)
    return p, R, iou


def moved_parts(start_right, goal_right, cam, points, radius=0.012):
    """For table points [(x, y, z)] (parts seen at the start), how much the right view differs there
    between the start and the goal picture: {index: mean absolute difference in grey levels, or None when
    the point is out of view}. A part that leaves the table for a seat scores high; one that stays, near 0."""
    pos, R = cam[0], cam[1]
    a = cv2.GaussianBlur(cv2.cvtColor(start_right, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.int16)
    b = cv2.GaussianBlur(cv2.cvtColor(goal_right, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.int16)
    diff = np.abs(a - b)
    h, w = diff.shape
    out = {}
    for i, pt in enumerate(points):
        ring = [np.asarray(pt, float) + np.array([radius * r * math.cos(t), radius * r * math.sin(t), 0.0])
                for r in (0.0, 0.5, 1.0) for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        uv = np.round(P.project(pos, R, RIGHT_FOVY, np.array(ring))).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        out[i] = float(diff[uv[ok, 1], uv[ok, 0]].mean()) if ok.mean() > 0.7 else None
    return out


# ---------------------------------------------------------------- where parts end, from the right camera
# Start picture against goal picture (910 scenes with truth): a pocket that fills is called right 2,730 of
# 2,730 times and is never out of view, a hole 2,727 of 2,730, the ground round a bolt a washer lands on
# 822 of 824. The tray is hidden by the block and is not read.
SIDE_FILLED = 4.0      # grey levels of difference at a seat above which a part ends there
SIDE_EMPTY = 1.5       # and under which the seat ends as it started
SIDE_AROUND = 6.0      # the same for the ring of table round a standing bolt (a washer lands on its head)


def _diff(a_rgb, b_rgb):
    a = cv2.GaussianBlur(cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.int16)
    b = cv2.GaussianBlur(cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.int16)
    return np.abs(a - b)


def _region(diff, cam, pts):
    uv = np.round(P.project(cam[0], cam[1], RIGHT_FOVY, np.array(pts))).astype(int)
    h, w = diff.shape
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return float(diff[uv[ok, 1], uv[ok, 0]].mean()) if ok.mean() > 0.7 else None


def _ring(c, r0, r1, z, k=4, m=20):
    return [np.r_[np.asarray(c, float) + r * np.array([math.cos(a), math.sin(a)]), z] for r in np.linspace(r0, r1, k)
            for a in np.linspace(0, 2 * math.pi, m, endpoint=False)]


def side_seats(start_right, goal_right, cam, fxy, fyaw):
    """{seat: difference between the start and the goal picture there, or None out of view} for the three
    holes and the three hex pockets. A hole counts what sits on it: a bolt head, or a washer lying round it."""
    diff = _diff(start_right, goal_right)
    c, s = math.cos(fyaw), math.sin(fyaw)
    R = np.array([[c, -s], [s, c]])
    out = {}
    for seat, (loc, r0, r1, z) in SEATS.items():
        w = fxy + R @ np.array(loc)
        v = _region(diff, cam, _ring(w, r0, r1, z))
        if seat.startswith("bore"):
            ring = _region(diff, cam, _ring(w, 0.021, 0.028, BLOCK_TOP + 0.003))
            v = ring if v is None else (v if ring is None else max(v, ring))
        out[seat] = v
    return out


def side_around(start_right, goal_right, cam, points):
    """{index: difference on the ring of table round each point}: high where a washer ends up round a bolt
    that stands there."""
    diff = _diff(start_right, goal_right)
    return {i: _region(diff, cam, _ring(np.asarray(pt, float)[:2], 0.017, 0.028, 0.020)) for i, pt in enumerate(points)}


def seen_parts(start_right, cam, points, radius=0.012):
    """{index: share of the pixels round each table point that look like a kit part (bright, colourless)
    in the start picture, or None out of view}. A part hidden behind the block shows the block there."""
    g = _grey(start_right)
    h, w = g.shape
    out = {}
    for i, pt in enumerate(points):
        ring = [np.asarray(pt, float) + np.array([radius * r * math.cos(t), radius * r * math.sin(t), 0.0])
                for r in (0.0, 0.5, 1.0) for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        uv = np.round(P.project(cam[0], cam[1], RIGHT_FOVY, np.array(ring))).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        out[i] = float(g[uv[ok, 1], uv[ok, 0]].mean()) if ok.mean() > 0.7 else None
    return out
