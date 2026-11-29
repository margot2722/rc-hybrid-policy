"""Hidden-style instructions (Eddie, 29 Nov, top priority list): zeroing bugs, empty parses, counts,
seat-first forms, bolt through washer, a hole size named for the washer.
  python3 tests/test_parse_hidden.py [policy repo root] [-v]        (exit code 1 on any miss)
A clause is (kind, seat) plus the qualifiers that matter: rank, near, size, all, other, standing, n_parts
(parts a kind-less group names) and seat_size (the hole a washer goes over). A decoy in a seat scores 0, so
a part the sentence says to leave gets no clause, and a qualifier the goal does not have must not appear."""
import os, sys
root = next((a for a in sys.argv[1:] if not a.startswith("-")), os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
from policy.parse import parse_instruction
G = lambda kind, seat, **q: dict(kind=kind, seat=seat, **q)
T = [
 # 1. zeroing bugs: a part to leave must get no clause; one part named must give one goal
 ("Put the bolt in its hole and leave the nut on the table.", [G("bolt", "hole")]),
 ("Keep the washer on the table; the nut goes in its pocket.", [G("nut", "pocket")]),
 ("Insert the smaller bolt in its hole. The larger bolt stays behind.", [G("bolt", "hole", rank="min")]),
 ("The nut stays where it is; put the bolt in the tray.", [G("bolt", "tray")]),
 ("Of the two bolts, insert the smaller into its hole.", [G("bolt", "hole", rank="min")]),
 ("Of the two nuts, put the larger one in its pocket.", [G("nut", "pocket", rank="max")]),
 ("Of the three bolts, put the medium one in its hole.", [G("bolt", "hole", rank="mid")]),
 ("Put the nut in its pocket; keep the bolts on the table.", [G("nut", "pocket")]),
 ("Leave both washers on the table and put the bolt in the tray.", [G("bolt", "tray")]),
 ("The washer remains on the table while the nut goes to the tray.", [G("nut", "tray")]),
 ("Put the M30 nut in its pocket and leave the M24 nut where it is.", [G("nut", "pocket", size="m30")]),
 ("Drop the smaller washer in the tray; the larger washer stays.", [G("washer", "tray", rank="min")]),
 ("Put the bolt nearest the tray into its hole.", [G("bolt", "hole", near=("tray", "min"))]),
 # 2. empty parses: the part's own seat
 ("Put the bolt where it fits.", [G("bolt", "hole")]),
 ("Put the nut where it belongs.", [G("nut", "pocket")]),
 ("Put the bolt and the nut in their matching seats on the fixture.", [G("bolt", "hole"), G("nut", "pocket")]),
 ("Place the bolt in the correct hole.", [G("bolt", "hole")]),
 ("Place the nut in the right pocket.", [G("nut", "pocket")]),
 ("Put the nut in the correct hole or pocket.", [G("nut", "pocket")]),
 ("Put the bolt in the right hole or pocket.", [G("bolt", "hole")]),
 ("Seat the nut.", [G("nut", "pocket")]),
 ("Insert the bolt.", [G("bolt", "hole")]),
 ("Put the nut where it fits on the fixture, then the smaller bolt where it fits.", [G("nut", "pocket"), G("bolt", "hole", rank="min")]),
 ("Put the nut in the hex pocket for its size, then the bolt in the hole for its size.", [G("nut", "pocket"), G("bolt", "hole")]),
 # 3. counts: one goal per part, up to four
 ("Put each bolt in its hole.", [G("bolt", "hole", all=True)]),
 ("Put every nut in its pocket.", [G("nut", "pocket", all=True)]),
 ("Put all three washers in the tray.", [G("washer", "tray", all=True)]),
 ("Put the two smaller bolts in their holes.", [G("bolt", "hole", rank="min"), G("bolt", "hole", rank="mid")]),
 ("Put the two larger nuts in their pockets.", [G("nut", "pocket", rank="max"), G("nut", "pocket", rank="mid")]),
 ("Fill each pocket with the nut that fits.", [G("nut", "pocket", all=True)]),
 ("Put the two parts in the tray.", [G(None, "tray", all=True, n_parts=2)]),
 ("Put both parts in the tray.", [G(None, "tray", all=True, n_parts=2)]),
 ("Place all four parts in the tray.", [G(None, "tray", all=True, n_parts=4)]),
 ("Put the bolt in the tray, then the nut as well.", [G("bolt", "tray"), G("nut", "tray")]),
 ("Put the bolt in its hole, then the nut as well.", [G("bolt", "hole"), G("nut", "pocket")]),
 ("Put the bigger nut in its pocket first, then the smaller one.", [G("nut", "pocket", rank="max"), G("nut", "pocket", rank="min")]),
 ("The bigger bolt first, then the smaller one, each in its hole.", [G("bolt", "hole", rank="max"), G("bolt", "hole", rank="min")]),
 ("Put the bolt, the nut and the washer in the tray.", [G("bolt", "tray"), G("nut", "tray"), G("washer", "tray")]),
 ("Put the bolt in its hole, the nut in its pocket, the washer in the tray and the other nut in the tray too.",
  [G("bolt", "hole"), G("nut", "pocket"), G("washer", "tray"), G("nut", "tray", other=True)]),
 ("First the nut in its pocket, then the bolt in its hole, then the washer in the tray.",
  [G("nut", "pocket"), G("bolt", "hole"), G("washer", "tray")]),
 ("Put the shorter bolt in the tray and the longer bolt in its hole.", [G("bolt", "tray", rank="min"), G("bolt", "hole", rank="max")]),
 # 4. seat first
 ("Tray for the washer, matching hole for the bolt.", [G("washer", "tray"), G("bolt", "hole")]),
 ("Tray: the washer and the nut. Fixture: the bolt in its hole.", [G("washer", "tray"), G("nut", "tray"), G("bolt", "hole")]),
 ("Into the tray goes the washer.", [G("washer", "tray")]),
 ("Pocket for the nut, tray for the bolt.", [G("nut", "pocket"), G("bolt", "tray")]),
 ("Hole: the smaller bolt. Tray: the larger bolt.", [G("bolt", "hole", rank="min"), G("bolt", "tray", rank="max")]),
 ("The tray is for the nut; the hole is for the bolt.", [G("nut", "tray"), G("bolt", "hole")]),
 # 5. bolt through washer: the washer over the hole, then the bolt
 ("Insert the bolt through the washer.", [G("washer", "hole"), G("bolt", "hole")]),
 ("Put the bolt in its hole with the washer underneath its head.", [G("washer", "hole"), G("bolt", "hole")]),
 ("Lay the washer over the hole and put the bolt through it.", [G("washer", "hole"), G("bolt", "hole")]),
 ("Seat the bolt through the washer in its hole.", [G("washer", "hole"), G("bolt", "hole")]),
 ("Put the washer over the hole, then the bolt through the washer into the hole.", [G("washer", "hole"), G("bolt", "hole")]),
 ("The bolt goes into its hole with the washer under its head.", [G("washer", "hole"), G("bolt", "hole")]),
 # 6. a hole size named for the washer
 ("Lay the washer over the M24 hole.", [G("washer", "hole", seat_size="m24")]),
 ("Place the washer on the M16 hole and insert the bolt through it.", [G("washer", "hole", seat_size="m16"), G("bolt", "hole")]),
 ("Put the washer over the largest hole.", [G("washer", "hole", seat_size="m30")]),
 ("Put the washer over the hole that matches the M30 bolt, then insert the bolt through it.", [G("washer", "hole", seat_size="m30"), G("bolt", "hole")]),
 # the independent check of 135e05a (29 Nov): sentences it still missed
 ("Of the two bolts, stand the longest on its head in the tray.", [G("bolt", "tray", rank="max", standing=True)]),
 ("Put the bolt that is not the longer one in its hole.", [G("bolt", "hole", rank="min")]),
 ("The bolt that is not the longer one goes in the tray.", [G("bolt", "tray", rank="min")]),
 ("Insert the bolt that isn't the larger one into its hole.", [G("bolt", "hole", rank="min")]),
 ("Fill each hole with the bolt that fits it.", [G("bolt", "hole", all=True)]),
 ("Fill all three hex pockets with their matching nuts.", [G("nut", "pocket", all=True)]),
 ("Tray: the longer bolt and the washer. Fixture: the shorter bolt in its hole, the nut in its pocket.",
  [G("bolt", "tray", rank="max"), G("washer", "tray"), G("bolt", "hole", rank="min"), G("nut", "pocket")]),
 ("Insert the bolt into its hole through the washer.", [G("washer", "hole"), G("bolt", "hole")]),
 # the outside check of 0cc828f (29 Nov): its exact sentences
 ("Put the nut that is neither the largest nor the smallest in its pocket.", [G("nut", "pocket", rank="mid")]),
 ("Put the bolt that is neither the longest nor the shortest in its hole.", [G("bolt", "hole", rank="mid")]),
 ("Put each of the two nuts in its pocket.", [G("nut", "pocket", all=True)]),
 ("Seat each of the three nuts in the pocket that fits it.", [G("nut", "pocket", all=True)]),
 ("Put each of the three bolts in its hole.", [G("bolt", "hole", all=True)]),
 ("Lay the washer over the middle-sized hole.", [G("washer", "hole", seat_size="m24")]),
 ("Seat both parts in the fixture: the bolt in its hole and the nut in its pocket.", [G("bolt", "hole"), G("nut", "pocket")]),
 # two goals with a washer, and "ring" for the washer (outside analysis, 29 Nov)
 ("Put the washer in the tray and the bolt in its hole.", [G("washer", "tray"), G("bolt", "hole")]),
 ("Put the washer in the tray, then insert the bolt into the hole that matches its size.", [G("washer", "tray"), G("bolt", "hole")]),
 ("Lay the washer over the M30 hole and put the nut in the tray.", [G("washer", "hole", seat_size="m30"), G("nut", "tray")]),
 ("Place the washer flat over the M30 hole, then drop the nut into the tray.", [G("washer", "hole", seat_size="m30"), G("nut", "tray")]),
 ("Put the ring in the tray.", [G("washer", "tray")]),
 ("Put the large flat ring in the tray.", [G("washer", "tray", rank="max")]),
 ("Move the flat ring to the tray and seat the bolt in its hole.", [G("washer", "tray"), G("bolt", "hole")]),
 ("The washer goes in the tray; the bolt goes where it fits.", [G("washer", "tray"), G("bolt", "hole")]),
 ("Put the bolt in its hole and the washer in the tray.", [G("bolt", "hole"), G("washer", "tray")]),
 ("Drop the washer into the tray, then seat the nut where it fits.", [G("washer", "tray"), G("nut", "pocket")]),
 # others that must keep working
 ("Put the nut in its pocket after the bolt is in its hole.", [G("bolt", "hole"), G("nut", "pocket")]),
 ("Stand the bolt on its head in the tray.", [G("bolt", "tray", standing=True)]),
 ("Slide the washer over the standing bolt.", [G("washer", "on_bolt")]),
 ("Put the other bolt in the tray.", [G("bolt", "tray", other=True)]),
 ("Only the larger nut goes in a pocket.", [G("nut", "pocket", rank="max")]),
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
            for k in ("rank", "all", "size", "other", "seat_size"):     # nothing the goal does not have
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
