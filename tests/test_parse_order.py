"""Order markers (Eddie, 29 Nov): an ordered task counts nothing placed out of turn, so "but first", a late
"first", "last", "start / begin / finish / end with", "after", "once" must move the clause.
  python3 tests/test_parse_order.py [policy repo root] [-v]        (exit code 1 on any miss)"""
import os, sys
root = next((a for a in sys.argv[1:] if not a.startswith("-")), os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
from policy.parse import parse_instruction
T = [
 ("Put the bolt in its hole, but first seat the nut in its hex pocket.", [("nut", "pocket"), ("bolt", "hole")]),
 ("The nut goes in its pocket last; start with the bolt in its hole.", [("bolt", "hole"), ("nut", "pocket")]),
 ("Start with the washer in the tray, then put the bolt in its hole.", [("washer", "tray"), ("bolt", "hole")]),
 ("Put the nut in its pocket. But first, put the bolt in the tray.", [("bolt", "tray"), ("nut", "pocket")]),
 ("Begin with the bolt in its hole and finish with the nut in its pocket.", [("bolt", "hole"), ("nut", "pocket")]),
 ("Finish with the bolt in its hole; begin with the nut in its pocket.", [("nut", "pocket"), ("bolt", "hole")]),
 ("End with the washer in the tray. Start with the nut in its pocket.", [("nut", "pocket"), ("washer", "tray")]),
 ("The bolt goes in its hole last. The nut goes in its pocket first.", [("nut", "pocket"), ("bolt", "hole")]),
 ("Put the nut in its pocket last and the bolt in its hole first.", [("bolt", "hole"), ("nut", "pocket")]),
 ("Seat the bolt in its hole; first, though, put the washer in the tray.", [("washer", "tray"), ("bolt", "hole")]),
 ("Put the washer in the tray, the nut in its pocket and, last of all, the bolt in its hole.",
  [("washer", "tray"), ("nut", "pocket"), ("bolt", "hole")]),
 ("Last, put the bolt in the tray; first put the nut in the tray.", [("nut", "tray"), ("bolt", "tray")]),
 ("Put the bolt in its hole only after the nut is in its pocket.", [("nut", "pocket"), ("bolt", "hole")]),
 ("Once the nut is in its pocket, put the bolt in its hole.", [("nut", "pocket"), ("bolt", "hole")]),
 ("Put the bolt in its hole once the nut is in its pocket.", [("nut", "pocket"), ("bolt", "hole")]),
 ("The bolt goes in its hole second; the nut goes in its pocket first.", [("nut", "pocket"), ("bolt", "hole")]),
 ("Before anything else put the nut in its pocket; the bolt goes in its hole afterwards.", [("nut", "pocket"), ("bolt", "hole")]),
 ("First seat the nut in its hex pocket, then insert the bolt into its hole.", [("nut", "pocket"), ("bolt", "hole")]),
 ("Put the bolt in the tray. After that, put the nut in its pocket.", [("bolt", "tray"), ("nut", "pocket")]),
 ("Seat the nut first and the bolt second.", [("nut", "pocket"), ("bolt", "hole")]),
 ("Put the smaller bolt in its hole, but first put the larger bolt in the tray.", [("bolt", "tray"), ("bolt", "hole")]),
]
miss = 0
for text, want in T:
    try:
        got = [(c["kind"], c["seat"]) for c in (parse_instruction(text) or [])]
    except Exception as exc:
        got = [("ERROR", repr(exc)[:60])]
    ok = got == want
    miss += not ok
    if not ok or "-v" in sys.argv:
        print(("ok   " if ok else "MISS ") + text + ("" if ok else f"\n        got  {got}\n        want {want}"))
print(f"misses: {miss} of {len(T)}")
sys.exit(1 if miss else 0)
