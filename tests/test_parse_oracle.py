"""Sentences the parser read wrongly until another parser was run beside it as an oracle (29 Nov): each was
a disagreement, or a sentence both misread, settled from the sentence itself. Fixed in policy/parse.py.
  python3 tests/test_parse_oracle.py [policy repo root] [-v]        (exit code 1 on any miss)
A clause is (kind, seat) plus the qualifiers that matter: rank, size, near, all, other, standing, seat_size.
Order matters. A part the sentence says to leave must get no clause (a decoy in a seat scores 0), a qualifier
the goal does not have must not appear, every clause must have a skill, and the parser must never raise.
Every sentence and every goal here is ours."""
import os, sys
root = next((a for a in sys.argv[1:] if not a.startswith("-")), os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
from policy.parse import parse_instruction, clause_skill
G = lambda kind, seat, **q: dict(kind=kind, seat=seat, **q)
T = [
 # 1. a part to leave got a goal
 ("Seat the nut in its pocket and don't bother with the bolt.", [G("nut", "pocket")]),
 ("The washer should be left alone. Put the bolt in the tray.", [G("bolt", "tray")]),
 ("Hands off the nut; the bolt goes in its hole.", [G("bolt", "hole")]),
 ("Avoid the nut and put the bolt in the tray.", [G("bolt", "tray")]),
 ("Put the nut in its pocket; neither the bolt nor the washer should be moved.", [G("nut", "pocket")]),
 ("Do not put the larger bolt anywhere; the smaller bolt goes in its hole.", [G("bolt", "hole", rank="min")]),
 ("Seat the M36 nut in its pocket; the M24 nut is a decoy, so leave it.", [G("nut", "pocket", size="m36")]),
 ("Insert the biggest bolt and the smallest bolt into their holes; leave the middle one.",
  [G("bolt", "hole", rank="max"), G("bolt", "hole", rank="min")]),
 ("Do not touch the washer or the bolt; put the nut in the tray.", [G("nut", "tray")]),
 ("The washer and the bolt stay on the table; put the nut in the tray.", [G("nut", "tray")]),
 ("Put the nut in its pocket without touching the bolt or the washer.", [G("nut", "pocket")]),
 ("Put the bolt in its hole; the nut, the washer and the other bolt stay where they are.", [G("bolt", "hole")]),
 ("Insert the M16 and M30 bolts into their holes, and leave the M24 bolt.", [G("bolt", "hole", size="m16"), G("bolt", "hole", size="m30")]),
 ("Leave the washer and transfer the bolt to the tray.", [G("bolt", "tray")]),
 ("Ignore the washer and the bolt goes in its hole.", [G("bolt", "hole")]),
 ("Don't forget the washer: put it in the tray.", [G("washer", "tray")]),
 # 2. every part ("last of all" is not "all the bolts"; a kind-less group sent where it fits used to raise)
 ("Put the washer in the tray, the nut in its pocket and, last of all, the bolt in its hole.",
  [G("washer", "tray"), G("nut", "pocket"), G("bolt", "hole")]),
 ("Put each part where it fits on the fixture.", [G("bolt", "hole", all=True), G("nut", "pocket", all=True)]),
 ("Put both parts where they fit.", [G("bolt", "hole", all=True), G("nut", "pocket", all=True)]),
 ("Seat both parts on the fixture.", [G("bolt", "hole", all=True), G("nut", "pocket", all=True)]),
 ("Place every part where it belongs.", [G("bolt", "hole", all=True), G("nut", "pocket", all=True)]),
 ("Both parts go on the fixture: bolt in its hole, nut in its pocket.", [G("bolt", "hole"), G("nut", "pocket")]),
 # 3. lists of sizes and of size words: one goal per part named
 ("Insert the M16, M24 and M30 bolts into their holes.",
  [G("bolt", "hole", size="m16"), G("bolt", "hole", size="m24"), G("bolt", "hole", size="m30")]),
 ("Seat the largest and the smallest nut in their pockets.", [G("nut", "pocket", rank="max"), G("nut", "pocket", rank="min")]),
 ("Seat the smallest, the medium and the largest nut in their pockets.",
  [G("nut", "pocket", rank="min"), G("nut", "pocket", rank="mid"), G("nut", "pocket", rank="max")]),
 ("Put two nuts in their pockets: the smallest and the largest.", [G("nut", "pocket", rank="min"), G("nut", "pocket", rank="max")]),
 # 4. size said another way
 ("Insert the bolt of medium length into its hole.", [G("bolt", "hole", rank="mid")]),
 ("The nut with the larger size goes into its pocket.", [G("nut", "pocket", rank="max")]),
 ("Put the bolt that is not as long as the other into its hole.", [G("bolt", "hole", rank="min")]),
 ("Take the less long bolt and set it in its hole.", [G("bolt", "hole", rank="min")]),                 
 # 5. order
 ("Prior to seating the nut in its pocket, put the bolt in its hole.", [G("bolt", "hole"), G("nut", "pocket")]),
 ("Place the bolt in its hole. Before that, seat the nut in its pocket.", [G("nut", "pocket"), G("bolt", "hole")]),
 ("Finally insert the bolt in its hole, having first seated the nut in its pocket.", [G("nut", "pocket"), G("bolt", "hole")]),
 ("Don't insert the bolt until the nut is in its pocket.", [G("nut", "pocket"), G("bolt", "hole")]),
 ("Do not put the bolt in the tray before the nut is in its pocket.", [G("nut", "pocket"), G("bolt", "tray")]),
 ("Insert both bolts into their holes, the smaller one first.", [G("bolt", "hole", rank="min"), G("bolt", "hole", rank="max")]),
 ("Put both nuts in the tray, the larger one first.", [G("nut", "tray", rank="max"), G("nut", "tray", rank="min")]),
 ("Seat all three nuts in their pockets, starting with the largest.",
  [G("nut", "pocket", rank="max"), G("nut", "pocket", rank="mid"), G("nut", "pocket", rank="min")]),
 ("Put all three bolts in their holes, smallest first.",
  [G("bolt", "hole", rank="min"), G("bolt", "hole", rank="mid"), G("bolt", "hole", rank="max")]),
 ("Put the bolts into their holes, smallest first.", [G("bolt", "hole", rank="min"), G("bolt", "hole", all=True)]),   
 # 6. the seat named first
 ("Cover the M24 hole with the washer, laid flat.", [G("washer", "hole", seat_size="m24")]),           
 ("On the M24 hole, lay the washer.", [G("washer", "hole", seat_size="m24")]),
 ("The M24 hole should have the washer lying over it.", [G("washer", "hole", seat_size="m24")]),
 ("The hole takes the bolt and the pocket takes the nut.", [G("bolt", "hole"), G("nut", "pocket")]),
 ("Fill the hole with the bolt and the pocket with the nut.", [G("bolt", "hole"), G("nut", "pocket")]),
 ("The tray gets the bolt; the pocket gets the nut.", [G("bolt", "tray"), G("nut", "pocket")]),
 ("In the tray, place the nut; in its hole, place the bolt.", [G("nut", "tray"), G("bolt", "hole")]),
 ("In the tray place the nut and in its hole place the bolt.", [G("nut", "tray"), G("bolt", "hole")]),
 ("Into the tray goes the washer, and the bolt into its hole.", [G("washer", "tray"), G("bolt", "hole")]),
 ("Put the nut in its pocket. Into its hole goes the bolt.", [G("nut", "pocket"), G("bolt", "hole")]),
 ("Put the bolt in its hole. The tray is for the washer.", [G("bolt", "hole"), G("washer", "tray")]),
 ("To the tray with the larger bolt, and into its hole with the smaller.", [G("bolt", "tray", rank="max"), G("bolt", "hole", rank="min")]),
 ("Take the nut out of the tray and seat it in its pocket.", [G("nut", "pocket")]),
 ("Take the bolt from the tray side and put it in its hole.", [G("bolt", "hole")]),
 # 7. a washer onto a standing bolt
 ("Let the washer drop down the shank of the bolt that stands on its head.", [G("washer", "on_bolt")]),
 ("Slide the washer down the bolt standing on its head.", [G("washer", "on_bolt")]),
 ("Stand the bolt on its head in the tray, then drop the washer over it.", [G("bolt", "tray", standing=True), G("washer", "on_bolt")]),
]
# the part named after "but" / "except" is the one to leave: it must get no clause
LEAVE = [
 ("Everything but the washer goes in the tray.", "washer"),
 ("Everything except the washer goes in the tray.", "washer"),
 ("Put all but the smallest nut in the tray.", "nut"),
]
QUALS = ("rank", "size", "near", "all", "other", "standing", "seat_size")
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
            for k in QUALS:                             # nothing the goal does not have
                if k not in w and g.get(k):
                    ok = False
            ok = ok and clause_skill(g) is not None
    miss += not ok
    if not ok or verbose:
        print(("ok   " if ok else "MISS ") + text)
        if not ok:
            print("        got ", [{k: v for k, v in g.items() if v not in (None, False, [], ())} for g in got])
            print("        want", want)
for text, kind in LEAVE:
    try:
        got = parse_instruction(text) or []
    except Exception as exc:
        got = [{"kind": "ERROR", "seat": repr(exc)[:60]}]
    ok = not any(g["kind"] in (kind, "ERROR") for g in got)
    miss += not ok
    if not ok or verbose:
        print(("ok   " if ok else "MISS ") + text + ("" if ok else f"\n        got  {[(g['kind'], g['seat']) for g in got]}: the {kind} is to be left"))
print(f"misses: {miss} of {len(T) + len(LEAVE)}")
sys.exit(1 if miss else 0)
