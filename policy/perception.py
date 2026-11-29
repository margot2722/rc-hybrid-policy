"""Find parts and the fixture tray in the wrist image taken at the home pose (step 0)."""
from __future__ import annotations
import math
import numpy as np
import cv2

W, H = 640, 360

def ray(cam_pos, cam_R, fovy_deg, u, v):
    f = (H / 2) / math.tan(math.radians(fovy_deg) / 2)
    d = cam_R @ np.array([(u - W / 2) / f, -(v - H / 2) / f, -1.0])
    return cam_pos, d / np.linalg.norm(d)

def to_plane(cam_pos, cam_R, fovy, uv, z):
    """Pixels (N,2) -> world points on the plane at height z."""
    f = (H / 2) / math.tan(math.radians(fovy) / 2)
    uv = np.asarray(uv, float).reshape(-1, 2)
    dc = np.stack([(uv[:, 0] - W / 2) / f, -(uv[:, 1] - H / 2) / f, -np.ones(len(uv))], 1)
    dw = dc @ cam_R.T
    t = (z - cam_pos[2]) / dw[:, 2]
    return cam_pos + dw * t[:, None]

def project(cam_pos, cam_R, fovy, pts):
    f = (H / 2) / math.tan(math.radians(fovy) / 2)
    pc = (np.asarray(pts, float) - cam_pos) @ cam_R
    return np.stack([W / 2 + f * pc[:, 0] / -pc[:, 2], H / 2 - f * pc[:, 1] / -pc[:, 2]], 1)

def masks(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    cyan = ((h >= 80) & (h <= 110) & (s > 90) & (v > 80)).astype(np.uint8)
    cyan = cv2.morphologyEx(cyan, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bright = ((s < 70) & (v > 140)).astype(np.uint8)
    return cyan, bright

def find_fixture(cyan, cam_pos, cam_R, fovy):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cyan)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(lab == k)
    return np.stack([xs, ys], 1)

def blob_part(blob, cam_pos, cam_R, fovy, z_part=0.015):
    """Measure one blob (a uint8 mask of a single part): centre, long axis, length, width and hexagon
    features, all on the plane at height z_part. None when the blob is off the table in front of the robot."""
    ys, xs = np.nonzero(blob)
    P = to_plane(cam_pos, cam_R, fovy, np.stack([xs, ys], 1), z_part)[:, :2]
    # only parts on the table in front of the robot
    c = P.mean(0)
    if not (0.42 < c[0] < 1.1 and -0.7 < c[1] < 0.7):
        return None
    C = np.cov((P - c).T) if len(P) > 2 else np.eye(2) * 1e-6
    w, V = np.linalg.eigh(C)
    axis = V[:, 1]
    proj = (P - c) @ axis
    length = proj.max() - proj.min()
    width = np.ptp((P - c) @ V[:, 0])
    # hexagon phase: boundary radius modulates 6-fold, peaks at the corners
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hex_corner, hexness, mean_r, af_hex = None, 0.0, 0.0, 0.0
    if cnts:
        b = max(cnts, key=len).reshape(-1, 2).astype(float)
        B = to_plane(cam_pos, cam_R, fovy, b, z_part)[:, :2] - c
        th = np.arctan2(B[:, 1], B[:, 0]); r = np.hypot(B[:, 0], B[:, 1])
        z6 = np.sum((r - r.mean()) * np.exp(6j * th))
        hex_corner = float(np.angle(z6) / 6)
        hexness = float(abs(z6) / (len(r) * max(r.mean(), 1e-6)))
        mean_r = float(r.mean())
        # across-flats: width of the outline along the three flat normals (corner + 30 deg + k*60)
        widths = []
        for k6 in range(3):
            nrm = hex_corner + math.pi / 6 + k6 * math.pi / 3
            pr6 = B @ np.array([math.cos(nrm), math.sin(nrm)])
            widths.append(np.percentile(pr6, 97) - np.percentile(pr6, 3))
        af_hex = float(np.median(widths))
    return {"af_hex": af_hex, "hexness": hexness, "mean_r": mean_r, "hex_corner": hex_corner, "xy": c, "axis": axis,
            "length": float(length), "width": float(width), "area_m2": float(len(P)), "px": int(len(xs)),
            "uv": np.stack([xs, ys], 1)}


def find_parts(rgb, cam_pos, cam_R, fovy, z_part=0.015, min_px=25):
    cyan, bright = masks(rgb)
    keep_out = cv2.dilate(cyan, np.ones((11, 11), np.uint8))
    m = bright & (1 - keep_out)
    # the open fingers sit at fixed pixels at the home pose
    m[205:, 185:265] = 0
    m[205:, 420:515] = 0
    m[300:, :] = 0
    m[200:, 260:420] = 0
    m[145:220, 285:375] = 0  # see-through reflection that sits here in every look image
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    parts = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < min_px:
            continue
        blob = (lab == k).astype(np.uint8)
        part = blob_part(blob, cam_pos, cam_R, fovy, z_part)
        if part is not None:
            parts.append((part, blob))
    parts = _join_fragments(parts, cam_pos, cam_R, fovy, z_part)
    parts.sort(key=lambda p: -p["length"] * max(p["width"], 0.005))
    return parts, cyan


JOIN_GAP = np.ones((9, 9), np.uint8)   # pieces of one bolt lie within four pixels of each other
BOLT_MAX = 0.135                       # no kit bolt is longer than this from above (m)
BOLT_HEAD = 0.056                      # nor wider (the M30 head, seen from a low angle)


def _end_widths(P2, axis):
    """Width of a blob (points on the table plane) in its two end quarters along the axis."""
    c = P2.mean(0)
    pr, pe = (P2 - c) @ axis, (P2 - c) @ np.array([-axis[1], axis[0]])
    lo, hi = pr.min(), pr.max()
    q = 0.25 * (hi - lo)
    w = lambda m: float(np.percentile(pe[m], 95) - np.percentile(pe[m], 5)) if m.sum() > 3 else 0.0
    return w(pr < lo + q), w(pr > hi - q)


def _join_fragments(parts, cam_pos, cam_R, fovy, z_part):
    """A bolt far from the camera can come out as two blobs, the threaded shank and the bright head, up to
    four pixels apart (17% of lying M30 bolts in the look data, which then measure as M24). Join a shank
    with the piece at its end when the two together still look like one kit bolt. Measured on 640 look
    images: a nut or washer lying at the end of a whole bolt is round and the bolt already shows its head
    (one end over 1.6 times wider than the other); a head piece is oblong and the shank has no wide end."""
    parts = list(parts)
    again = True
    while again:
        again = False
        for i, (a, am) in enumerate(parts):
            if a["length"] < 1.8 * max(a["width"], 1e-3):
                continue
            grown = None
            for j, (b, bm) in enumerate(parts):
                if j == i or b["length"] < 1.2 * b["width"] or np.linalg.norm(b["xy"] - a["xy"]) > BOLT_MAX:
                    continue
                if abs((b["xy"] - a["xy"]) @ np.array([-a["axis"][1], a["axis"][0]])) > 0.012:
                    continue                                  # not in line with the shank
                if grown is None:
                    grown = cv2.dilate(am, JOIN_GAP)
                if not (grown & bm).any():
                    continue
                w0, w1 = _end_widths(to_plane(cam_pos, cam_R, fovy, a["uv"], z_part)[:, :2], a["axis"])
                if max(w0, w1) > 1.6 * max(min(w0, w1), 1e-3):
                    continue                                  # it has a head already: a whole bolt
                both = blob_part(am | bm, cam_pos, cam_R, fovy, z_part)
                if both is None or both["length"] > BOLT_MAX or both["length"] < 2.1 * both["width"] \
                        or both["width"] > BOLT_HEAD or both["length"] < 1.15 * max(a["length"], b["length"]):
                    continue
                parts = [q for k, q in enumerate(parts) if k not in (i, j)] + [(both, am | bm)]
                again = True
                break
            if again:
                break
    return [p for p, _ in parts]


def find_leaners(rgb, cyan, cam_pos, cam_R, fovy, fxy, Rf, face_x=0.125, half_y=0.115):
    """Small bolts on their head leaning against the block's lean face (fixture +x face).
    find_parts cannot see them: the block top overhangs most of the bolt in the look image and the rest
    falls inside the dilated cyan keep-out. What shows is a small solid bright blob glued to the face.
    Returns [{"y": fixture-local position along the face, "px": blob size}], biggest first."""
    _, bright = masks(rgb)
    m = bright & (1 - cyan)
    m[205:, :] = 0                       # the arm and the fingers
    near = cv2.dilate(cyan, np.ones((11, 11), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if not 14 <= area <= 110:
            continue
        ys, xs = np.nonzero(lab == k)
        if near[ys, xs].mean() < 0.3:    # it has to hug the block
            continue
        L = (to_plane(cam_pos, cam_R, fovy, np.stack([xs, ys], 1), 0.03)[:, :2] - fxy) @ Rf
        x0, x1, y0, y1 = L[:, 0].min(), L[:, 0].max(), L[:, 1].min(), L[:, 1].max()
        if not (face_x < x0 < face_x + 0.03 and x1 < face_x + 0.045 and -half_y < y0 and y1 < half_y):
            continue
        if x1 - x0 > 0.030 or y1 - y0 > 0.030:   # washers lying at the face are wider
            continue
        blob = (lab == k).astype(np.uint8)
        cnts, hier = cv2.findContours(blob, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is not None and any(h[3] >= 0 for h in hier[0]):   # a ring: washer or nut
            continue
        hull = cv2.contourArea(cv2.convexHull(max(cnts, key=len)))
        if hull > 0 and area < 0.6 * hull:
            continue
        out.append({"y": float((y0 + y1) / 2) - 0.0045, "px": area})
    out.sort(key=lambda d: -d["px"])
    return out


def find_fixture_pose(cyan, cam_pos, cam_R, fovy, z=0.0):
    """Fixture footprint centre (xy) and yaw from the cyan mask, projected on the plane at height z."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cyan)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(lab == k)
    Pw = to_plane(cam_pos, cam_R, fovy, np.stack([xs, ys], 1), z)[:, :2].astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(Pw)
    # yaw is the long side (fixture local x, 250 mm) direction; resolve the 90/180 deg ambiguity near -90 deg
    a = math.radians(ang) if w >= h else math.radians(ang + 90)
    cands = [a + k * math.pi / 2 for k in range(-4, 5)]
    yaw = min(cands, key=lambda t: abs(((t + math.pi / 2) + math.pi) % (2 * math.pi) - math.pi))
    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
    return np.array([cx, cy]), yaw


def finger_gap(rgb):
    """Gap in px between the two dark finger links near the bottom of the wrist view (median over rows).
    Closed on nothing the links touch (~25 px); closed on any kit part they stay apart (46+ px).
    Returns -1 when the fingers can't be found (then the caller assumes the part is held)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    dark = hsv[..., 2] < 45
    h, w = dark.shape
    gaps = []
    for r in range(int(h * 0.80), h - 5, 5):
        xs = np.nonzero(dark[r, w // 2 - 150:w // 2 + 150])[0]
        if len(xs) >= 2:
            gaps.append(int(np.diff(xs).max()))
    return int(np.median(gaps)) if len(gaps) >= 3 else -1
