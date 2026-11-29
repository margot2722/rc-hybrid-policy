"""The two washer goals that are not the tray: onto a bolt standing on its head, and over a named hole.
  python3 tests/test_parse_washer_goals.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from policy.parse import parse_instruction, clause_skill

VERBS = ["Slide", "Put", "Drop", "Place", "Set", "Slip", "Lower", "Fit", "Thread", "Move", "Rest", "Get", "Hang", "Stack"]
PREPS = ["over", "onto", "on", "around", "on top of", "down over", "atop"]
BOLT = ["the standing bolt", "the bolt's shank", "the upright bolt", "the bolt", "the shank of the bolt",
        "the bolt that is standing on its head", "the upside-down bolt", "the inverted bolt", "the vertical bolt",
        "the shank of the standing bolt", "the bolt which is standing head down", "the bolt that is standing up"]
WASHER = ["the washer", "the ring", "the flat ring", "the large washer", "the M33 washer"]
ON_BOLT = [f"{v} {w} {p} {b}." for v in VERBS for p in PREPS for b in BOLT for w in WASHER] + [
    "Slide the washer down the shank of the standing bolt until it rests on the head.",
    "Place the washer so the standing bolt passes through it.",
    "The bolt is standing on its head; slide the washer over its shank.",
    "There is a bolt standing upright. Drop the washer over it.",
    "Slide the washer onto the shank.",
    "Pick up the ring and lower it over the bolt's shank.",
    "Ring the standing bolt with the washer.",
]
HOLE = [("Lay the washer flat over the largest hole.", "m30"), ("Place the washer over the biggest hole.", "m30"),
        ("Put the washer over the M30 hole.", "m30"), ("Put the washer over the M24 hole.", "m24"),
        ("Lay the washer over the middle hole.", "m24"), ("Place the washer on top of the medium-sized hole.", "m24"),
        ("Place the washer over the smallest hole.", "m16"), ("Cover the M16 hole with the washer.", "m16"),
        ("Lay the washer over the hole for the biggest bolt.", "m30"),
        ("Put the washer over the hole that fits the largest bolt.", "m30"),
        ("Place the washer over the hole that matches the M24 bolt.", "m24"),
        ("Set the washer on the hole meant for the smallest bolt.", "m16"), ("Centre the washer on the widest hole.", "m30"),
        ("Lay the ring over the 30 mm hole.", "m30"), ("Put the washer over the hole for the M30 bolt.", "m30"),
        ("Cover the largest hole with the washer.", "m30"), ("The washer goes over the middle-sized hole.", "m24"),
        ("Put the washer over the bore of the medium bolt.", "m24"), ("Lay the washer over the M24 bore.", "m24"),
        ("Put the washer on the hole where the shortest bolt goes.", "m16"),
        ("Lay the washer over the hole of the longest bolt.", "m30"),
        ("Place the washer over the second-largest hole.", "m24"), ("Put the washer over the narrowest hole.", "m16"),
        ("Place the washer over the hole.", None), ("Lay the washer flat over the hole in the fixture.", None)]
KEEP = [("Put the washer and the bolt in the tray.", [("washer", "tray"), ("bolt", "tray")]),
        ("Put the washer in the tray.", [("washer", "tray")]),
        ("Stand the bolt upright in the tray.", [("bolt", "tray")]),
        ("Seat the bolt, then the washer.", [("bolt", "hole"), ("washer", "tray")]),
        ("Put the bolt in its hole and the washer in the tray.", [("bolt", "hole"), ("washer", "tray")]),
        ("Lay the washer over the largest hole, then put the bolt through it.", [("washer", "hole"), ("bolt", "hole")]),
        ("Drop the washer in the tray; do not touch the bolt.", [("washer", "tray")])]
bad = []
for t in ON_BOLT:
    cl = parse_instruction(t)
    if [clause_skill(c) for c in cl] != ["washer_on_bolt"]:
        bad.append((t, [(c["kind"], c["seat"]) for c in cl]))
for t, size in HOLE:
    cl = parse_instruction(t)
    if len(cl) != 1 or clause_skill(cl[0]) != "washer_hole" or cl[0].get("seat_size") != size:
        bad.append((t, [(c["kind"], c["seat"], c.get("seat_size")) for c in cl]))
for t, want in KEEP:
    got = [(c["kind"], c["seat"]) for c in parse_instruction(t)]
    if got != want:
        bad.append((t, got))
for b in bad[:20]:
    print("  FAIL", b)
print(f"{len(ON_BOLT) + len(HOLE) + len(KEEP)} sentences, {len(bad)} failed")
sys.exit(1 if bad else 0)
