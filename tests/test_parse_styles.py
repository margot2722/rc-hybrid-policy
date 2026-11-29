"""Instruction styles the hidden tasks may use (Eddie, 29 Nov): seats named by what fits, groups, ordering,
exclusions and "leave X on the table". Each instruction with the clauses it must produce, in order.
  python3 tests/test_parse_styles.py [policy repo root] [-v]        (exit code 1 on any miss)
A clause is (kind, seat) plus the qualifiers that matter: rank, near, size, all, other, standing."""
import os, sys
root = next((a for a in sys.argv[1:] if not a.startswith("-")), os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
from policy.parse import parse_instruction
G = lambda kind, seat, **q: dict(kind=kind, seat=seat, **q)
T = [
 # seats named by what fits
 ("Put the nut where it fits on the fixture, then the smaller bolt where it fits.", [G("nut", "pocket"), G("bolt", "hole", rank="min")]),
 ("Put the bolt where it belongs.", [G("bolt", "hole")]),
 ("Place the nut in its place.", [G("nut", "pocket")]),
 ("Set the washer in the slot for it.", [G("washer", "hole")]),
 ("Put the bolt in the correct hole.", [G("bolt", "hole")]),
 ("Place the nut in the right pocket.", [G("nut", "pocket")]),
 ("Seat the bolt in the proper hole and the nut in the proper pocket.", [G("bolt", "hole"), G("nut", "pocket")]),
 ("Put the nut onto the fixture.", [G("nut", "pocket")]),
 ("Place the larger bolt on the fixture where it belongs.", [G("bolt", "hole", rank="max")]),
 ("Put the washer where it belongs.", [G("washer", "hole")]),
 ("Place the nut nearest the robot in its place.", [G("nut", "pocket", near=("robot", "min"))]),
 # a part with no seat at all: never nothing
 ("Fit the bolt.", [G("bolt", "hole")]),
 ("Deal with the nut.", [G("nut", "pocket")]),
 ("Put away the washer.", [G("washer", "tray")]),
 # groups: one goal per part
 ("Put the two smaller bolts in their holes.", [G("bolt", "hole", rank="min"), G("bolt", "hole", rank="mid")]),
 ("Put the two larger bolts where they fit.", [G("bolt", "hole", rank="max"), G("bolt", "hole", rank="mid")]),
 ("Put the two smaller nuts in the tray.", [G("nut", "tray", rank="min"), G("nut", "tray", rank="mid")]),
 ("Seat both nuts in their pockets.", [G("nut", "pocket", all=True)]),
 ("Put all three washers in the tray.", [G("washer", "tray", all=True)]),
 ("Place each bolt in the hole that fits it.", [G("bolt", "hole", all=True)]),
 ("Put each nut where it fits.", [G("nut", "pocket", all=True)]),
 ("Move both bolts to the tray.", [G("bolt", "tray", all=True)]),
 ("Put all three bolts in their holes.", [G("bolt", "hole", all=True)]),
 ("Put the smaller of the two bolts in its hole.", [G("bolt", "hole", rank="min")]),
 # ordering
 ("First put the nut where it fits, then the bolt where it fits.", [G("nut", "pocket"), G("bolt", "hole")]),
 ("Put the bolt in its hole, and after that the nut in its pocket.", [G("bolt", "hole"), G("nut", "pocket")]),
 ("Seat the nut first and the bolt second.", [G("nut", "pocket"), G("bolt", "hole")]),
 ("The bolt goes in its hole after the nut is seated.", [G("nut", "pocket"), G("bolt", "hole")]),
 ("Before the bolt goes in its hole, put the washer in the tray.", [G("washer", "tray"), G("bolt", "hole")]),
 ("Put the washer in the tray, then the nut where it fits, then the bolt where it fits.",
  [G("washer", "tray"), G("nut", "pocket"), G("bolt", "hole")]),
 ("Nut in its pocket, bolt in its hole, washer in the tray, in that order.",
  [G("nut", "pocket"), G("bolt", "hole"), G("washer", "tray")]),
 ("Put the smaller bolt where it fits, then the larger bolt where it fits.",
  [G("bolt", "hole", rank="min"), G("bolt", "hole", rank="max")]),
 # exclusions and "leave X on the table"
 ("Put the bolt where it fits and leave the nut on the table.", [G("bolt", "hole")]),
 ("Leave the washer on the table and put the nut in its pocket.", [G("nut", "pocket")]),
 ("Put both nuts where they fit; leave the bolt on the table.", [G("nut", "pocket", all=True)]),
 ("Move the smaller bolt to the tray, leave the larger bolt on the table.", [G("bolt", "tray", rank="min")]),
 ("Leave the nuts on the table. Put the bolt in the correct hole.", [G("bolt", "hole")]),
 ("Put the two smaller bolts in their holes and leave the largest bolt on the table.",
  [G("bolt", "hole", rank="min"), G("bolt", "hole", rank="mid")]),
 ("Seat the two bigger nuts in the pockets that fit them and leave the smallest nut on the table.",
  [G("nut", "pocket", rank="max"), G("nut", "pocket", rank="mid")]),
 ("Only the nut goes on the fixture; the washers stay on the table.", [G("nut", "pocket")]),
 ("Do not move the bolt. Put the washer in the tray.", [G("washer", "tray")]),
 ("Put the nut in the tray, not the washer.", [G("nut", "tray")]),
 ("Put the bolt closest to the tray where it fits and leave the other bolt on the table.", [G("bolt", "hole", near=("tray", "min"))]),
]
verbose = "-v" in sys.argv
miss = 0
for text, want in T:
    try:
        got = parse_instruction(text) or []
    except Exception as exc:
        got = [{"kind": "ERROR", "seat": repr(exc)[:60]}]
    ok = len(got) == len(want)
    if ok:
        for g, w in zip(got, want):
            for k, v in w.items():
                gv = g.get(k)
                if k == "near":
                    gv = tuple(gv) if gv else None
                ok = ok and gv == v
            for k in ("rank", "all"):                   # a qualifier the goal does not have must not appear
                if k not in w and g.get(k):
                    ok = False
    miss += not ok
    if not ok or verbose:
        print(("ok   " if ok else "MISS ") + text)
        if not ok:
            print("        got ", [{k: v for k, v in g.items() if v not in (None, False, [], ())} for g in got])
            print("        want", want)
print(f"misses: {miss} of {len(T)}")
sys.exit(1 if miss else 0)
