"""A clause that names no kind ("the two parts", "it") must never pick clutter: it may move something only
when the table holds exactly as many parts as it names. Needs numpy and opencv (not in CI).
  python3 tests/test_none_kind.py [policy repo root]"""
import os, sys
root = next((a for a in sys.argv[1:] if not a.startswith("-")), os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
import numpy as np
from policy import picker as K
from policy.parse import parse_instruction, clause_skill
def part(L, W, h=0.0, xy=(0.6, -0.3)):
    return {"length": L, "width": W, "hexness": h, "xy": np.array(xy), "axis": np.array([1.0, 0.0]), "uv": np.zeros((0, 2), int), "mean_r": W / 2}
bolt, nut, washer, clutter = part(0.118, 0.033), part(0.046, 0.045, 0.03), part(0.058, 0.058, 0.004), part(0.022, 0.021, 0.02)
cases = [("Put the two parts in the tray.", [bolt, nut], 2), ("Put the two parts in the tray.", [bolt, nut, clutter], 0),
         ("Put both parts in the tray.", [bolt, washer, clutter, clutter], 0), ("Place all four parts in the tray.", [bolt, nut, washer, clutter], 4),
         ("Place all four parts in the tray.", [bolt, nut, washer], 0), ("Put it in the tray.", [nut], 1), ("Put it in the tray.", [nut, clutter], 0),
         ("Move everything into the tray.", [bolt, nut], 0)]
bad = 0
for text, parts, want in cases:
    cl = parse_instruction(text) or K._keyword_clauses(K._normalise(text))
    got = 0
    for c in cl:
        c.update(skill=clause_skill(c), placed=False, count={}, mem=None, n_seen=0)
        if c["skill"]:
            ctx = {"parts": list(parts), "free": list(parts), "tray": np.zeros(2), "single": len(cl) == 1, "low": text.lower(), "kinds": {d["kind"] for d in cl}}
            got += len(K.Planner._cands(None, c, ctx))
    ok = got == want
    bad += not ok
    print(("ok   " if ok else "MISS ") + f"{text:36} {len(parts)} parts on the table -> {got} candidates (want {want})  clauses {[(c['kind'], c['seat']) for c in cl]}")
print("misses:", bad, "of", len(cases))
sys.exit(1 if bad else 0)
