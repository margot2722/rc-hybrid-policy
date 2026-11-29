"""Phrasings where the second part has no seat word of its own: every part named must get a clause.
  python3 tests/test_parse_elliptical.py <policy worktree>"""
import os, sys
root = next((a for a in sys.argv[1:] if not a.startswith("-")), os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
from policy.parse import parse_instruction, clause_skill
T = [
 ("Lay the washer over the hole and put the bolt through it.", ["washer_hole", "bolt_hole"]),
 ("Drop the washer onto its hole and the bolt through it.", ["washer_hole", "bolt_hole"]),
 ("Place the washer over the hole that fits the bolt, then push the bolt through.", ["washer_hole", "bolt_hole"]),
 ("Put the washer over the hole, then the bolt through the washer.", ["washer_hole", "bolt_hole"]),
 ("Set the washer on the matching hole and insert the bolt through it.", ["washer_hole", "bolt_hole"]),
 ("Cover the hole with the washer and then insert the bolt.", ["washer_hole", "bolt_hole"]),
 ("Washer over the hole first, then the bolt through the washer.", ["washer_hole", "bolt_hole"]),
 ("Put the washer over the bolt's hole and seat the bolt through it.", ["washer_hole", "bolt_hole"]),
 ("Insert the bolt through the washer into its hole after laying the washer over the hole.", ["washer_hole", "bolt_hole"]),
 ("Put the nut in its hex pocket and the bolt in its hole.", ["nut_pocket", "bolt_hole"]),
 ("Seat the bolt in its hole, then the nut.", ["bolt_hole", "nut_pocket"]),
 ("Put the nut in its pocket, then the bolt.", ["nut_pocket", "bolt_hole"]),
 ("Put the bolt in the tray and the nut too.", ["tray", "tray"]),
 ("Put the bolt in the tray, then the washer.", ["tray", "tray"]),
 ("Place the nut in its hex pocket and then seat the smaller bolt.", ["nut_pocket", "bolt_hole"]),
 ("Put the bolt and the nut in their seats on the fixture.", ["bolt_hole", "nut_pocket"]),
 ("Seat the bolt and the nut.", ["bolt_hole", "nut_pocket"]),
 ("Insert the bolt nearer the tray into the hole that matches its size.", ["bolt_hole"]),
 ("Slide the washer over the standing bolt.", ["washer_on_bolt"]),   # has a skill since 29 Nov 01:10
 ("Put the washer in the tray.", ["tray"]),
 ("Lay the washer over the hole that matches the bolt, then insert the bolt through the washer into its hole.", ["washer_hole", "bolt_hole"]),
]
bad = 0
for t, want in T:
    got = [clause_skill(c) for c in (parse_instruction(t) or [])]
    ok = got == want
    bad += not ok
    print(("ok   " if ok else "MISS ") + f"{t:92} -> {got}" + ("" if ok else f"   want {want}"))
print("misses:", bad, "of", len(T))
sys.exit(1 if bad else 0)
