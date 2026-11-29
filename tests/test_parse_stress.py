"""Parser stress test (Eddie, 29 Nov): instructions written blind, from the task types and not from the
parser's rules, each with the goals it must produce.
  python3 tests/test_parse_stress.py <policy worktree> [-v]
A goal is (kind, seat) plus the qualifiers that matter: rank min / max / mid, near (ref, min|max), size, all,
other, standing. A part the sentence says to leave alone must get no clause. Order matters."""
import os, sys
root = next((a for a in sys.argv[1:] if not a.startswith("-")), os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
from policy.parse import parse_instruction
G = lambda kind, seat, **q: dict(kind=kind, seat=seat, **q)
T = [
 # tray
 ("Move the bolt into the tray.", [G("bolt", "tray")]),
 ("The washer needs to end up in the tray.", [G("washer", "tray")]),
 ("Take the nut off the table and leave it in the tray.", [G("nut", "tray")]),
 ("Get both washers into the tray.", [G("washer", "tray", all=True)]),
 ("Tidy the nuts away into the tray.", [G("nut", "tray", all=True)]),
 ("Put every bolt in the tray.", [G("bolt", "tray", all=True)]),
 ("Stand the bolt on its head in the tray.", [G("bolt", "tray", standing=True)]),
 # nut to pocket
 ("Fit the nut into the hex pocket made for its size.", [G("nut", "pocket")]),
 ("The nut belongs in its hex pocket; put it there.", [G("nut", "pocket")]),
 ("Press the larger nut into the pocket where it fits.", [G("nut", "pocket", rank="max")]),
 ("Find the pocket that fits the nut and seat it.", [G("nut", "pocket")]),
 ("Put the nut where it fits.", [G("nut", "pocket")]),
 ("Seat the M30 nut in the pocket that matches it.", [G("nut", "pocket", size="m30")]),
 # bolt to hole
 ("Insert the bolt in the hole for its size.", [G("bolt", "hole")]),
 ("Push the bolt down into the hole where it fits.", [G("bolt", "hole")]),
 ("The bolt should go into its matching bore.", [G("bolt", "hole")]),
 ("Insert the bolt where it fits.", [G("bolt", "hole")]),
 ("Put the M24 bolt in the hole for its size.", [G("bolt", "hole", size="m24")]),
 ("Place the medium bolt in its hole.", [G("bolt", "hole", rank="mid")]),
 # relative
 ("Slot the shorter bolt into its hole.", [G("bolt", "hole", rank="min")]),
 ("Put the bolt closest to the tray in the hole that fits it.", [G("bolt", "hole", near=("tray", "min"))]),
 ("Seat the smaller of the two bolts in its hole.", [G("bolt", "hole", rank="min")]),
 ("Take the bolt farthest from the robot and drop it in the tray.", [G("bolt", "tray", near=("robot", "max"))]),
 ("Place the nut nearest the robot into its hex pocket.", [G("nut", "pocket", near=("robot", "min"))]),
 # two placements
 ("Put the bolt in its hole and the nut in its hex pocket.", [G("bolt", "hole"), G("nut", "pocket")]),
 ("The nut goes in its pocket and the bolt goes in the tray.", [G("nut", "pocket"), G("bolt", "tray")]),
 ("Drop the washer in the tray and fit the bolt into its hole.", [G("washer", "tray"), G("bolt", "hole")]),
 ("Put the bigger of the two nuts into its hex pocket and the smaller one in the tray.",
  [G("nut", "pocket", rank="max"), G("nut", "tray", rank="min")]),
 ("The bolt nearer the robot belongs in the tray; the other bolt goes in its hole.",
  [G("bolt", "tray", near=("robot", "min")), G("bolt", "hole", other=True)]),
 ("Lay the washer over the hole and put the bolt through it.", [G("washer", "hole"), G("bolt", "hole")]),
 # ordered
 ("First seat the nut in its hex pocket, then insert the bolt into its hole.", [G("nut", "pocket"), G("bolt", "hole")]),
 ("Put the bolt in the tray. After that, put the nut in its pocket.", [G("bolt", "tray"), G("nut", "pocket")]),
 ("First the washer into the tray, then the nut where it fits.", [G("washer", "tray"), G("nut", "pocket")]),
 ("Insert the smaller bolt into its hole, and after that seat the nut for its size.",
  [G("bolt", "hole", rank="min"), G("nut", "pocket")]),
 ("Start with the nut: place it in its hex pocket. Then put the bolt where it fits.", [G("nut", "pocket"), G("bolt", "hole")]),
 ("Before you put the bolt in its hole, place the nut in its pocket.", [G("nut", "pocket"), G("bolt", "hole")]),
 ("Seat the nut in its pocket, then the bolt where it fits.", [G("nut", "pocket"), G("bolt", "hole")]),
 # exclusions
 ("Move only the bolt to the tray and leave the nuts where they are.", [G("bolt", "tray")]),
 ("Put the shorter bolt in its hole; leave the longer bolt on the table.", [G("bolt", "hole", rank="min")]),
 ("Leave the washers alone and put the nut in its hex pocket.", [G("nut", "pocket")]),
 ("Place the larger nut in its pocket. Do not touch the smaller nut.", [G("nut", "pocket", rank="max")]),
 ("Only the smaller washer goes in the tray; the other one stays on the table.", [G("washer", "tray", rank="min")]),
 ("Without moving the nut, put the bolt into its hole.", [G("bolt", "hole")]),
 ("Put the nut in the tray but leave the bolt in place.", [G("nut", "tray")]),
]
verbose = "-v" in sys.argv
miss = 0
for text, want in T:
    try:
        got = parse_instruction(text) or []
    except Exception as exc:
        got = [{"kind": "ERROR", "seat": repr(exc)[:40]}]
    ok = len(got) == len(want)
    if ok:
        for g, w in zip(got, want):
            for k, v in w.items():
                gv = g.get(k)
                if k == "near":
                    gv = tuple(gv) if gv else None
                if gv != v:
                    ok = False
    miss += not ok
    if not ok or verbose:
        short = [{k: v for k, v in g.items() if v not in (None, False, [], ())} for g in got]
        print(("ok   " if ok else "MISS ") + text)
        if not ok:
            print("        got ", short)
            print("        want", want)
print(f"misses: {miss} of {len(T)}")
sys.exit(1 if miss else 0)
