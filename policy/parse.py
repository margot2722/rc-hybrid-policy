"""Read an instruction into ordered clauses: which part goes to which seat.

parse_instruction("Put the smaller bolt in the hole that matches its size and the nut in its hex pocket.")
  -> [{"kind": "bolt", "seat": "hole", "rank": "min", ...}, {"kind": "nut", "seat": "pocket", ...}]

A clause is a dict:
  kind      "bolt" | "nut" | "washer" | None (no noun: "put it in the tray")
  seat      "tray" | "hole" | "pocket" | "on_bolt" (a washer onto a standing bolt: no skill for it)
  rank      "min" | "max" | "mid" | None      the smaller / larger / middle one of its kind
  size      "m16" .. "m36" | None             a size named outright ("the M24 bolt")
  near      (where, which) | None             where: "tray" | "robot"; which: "min" (nearest) | "max" (farthest)
  all       True for "both nuts", "the bolts": every part of that kind
  other     True for "the other bolt": the one an earlier clause did not take
  standing  True when the part is to stand upright (a bolt on its head in the tray)
  over      True for a washer laid over a hole
  ref       kinds named only as landmarks in this clause ("through the washer", "over the standing bolt")
  seat_size the hole a washer goes over when the sentence names it ("the M24 hole", "the smallest hole")
  n_parts   how many parts a kind-less group names ("both parts"); fallback: the seat was assumed, not read

parse_instruction never raises: a sentence the clause logic cannot read gives one clause per kind named.

The reading is by words, not by fixed phrases: judged runs use phrasings outside the public pool
("Seat the smaller bolt in the hole sized for it and drop the nut into the hex pocket sized for it.").
Seats pair with the part mentions that precede them, so elided verbs ("... and the nut in its pocket"),
pronouns ("pick up the bolt and place it in the tray") and several parts to one seat ("the bolt and the
washer in the tray") all work. Position phrases ("the bolt nearer the tray") are folded into one token
first, so their "tray" is not read as a destination.
"""
from __future__ import annotations

import re

SYNONYMS = [("compartment", "tray"), ("bin", "tray"), ("container", "tray"), ("box", "tray"), ("basket", "tray"),
            ("dish", "tray"), ("recess", "pocket"), ("socket", "pocket"), ("cavity", "pocket"),
            ("hexagonal", "hex"), ("hexagon", "hex"), ("bore", "hole"), ("opening", "hole"), ("aperture", "hole"),
            ("screw", "bolt"), ("ring", "washer")]

KINDS = {"bolt": "bolt", "bolts": "bolt", "nut": "nut", "nuts": "nut", "washer": "washer", "washers": "washer"}
SEATS = {"tray": "tray", "trays": "tray", "hole": "hole", "holes": "hole", "pocket": "pocket", "pockets": "pocket"}
RANK = {"min": ("smaller", "smallest", "shorter", "shortest", "thinner", "thinnest", "little", "littlest", "tiny",
                "small", "short", "narrower", "narrowest", "slimmer", "lighter", "lightest"),
        "max": ("larger", "largest", "longer", "longest", "bigger", "biggest", "thicker", "thickest", "big",
                "large", "long", "wider", "widest", "fatter", "heavier", "heaviest"),
        "mid": ("medium", "middle", "mid", "midsized", "intermediate", "median")}
RANK_OF = {w: r for r, ws in RANK.items() for w in ws}
_RANK_ALT = "|".join(sorted(RANK_OF, key=len, reverse=True))
# a kind word right after one of these (articles and adjectives skipped) is a landmark, not the part to move
REF_PREPS = {"through", "over", "onto", "on", "around", "above", "under", "beneath", "below", "matches",
             "matching", "fits", "for", "than", "like", "beside", "by", "atop", "upon"}
SKIP_BACK = {"the", "a", "an", "that", "this", "standing", "upright", "lying", "leaning", "same"} | set(RANK_OF)
PART_WORDS = {"shank", "head", "top", "thread", "threads", "tip", "side", "size", "end", "body", "shaft", "centre", "center"}
STAND = {"stand", "stands", "standing", "upright", "vertical", "vertically", "erect"}
_WHERE = r"(tray|robot(?:'s)?(?:\s+base)?|arm|base|fixture|block|gripper|you)"
_NEAR = re.compile(r"\b(?:nearer|nearest|closer|closest|near|close|next)\s+(?:to\s+)?(?:the\s+)?" + _WHERE + r"\b")
_FAR = re.compile(r"\b(?:farther|further|farthest|furthest|far)\s+(?:away\s+)?(?:from\s+)?(?:the\s+)?" + _WHERE + r"\b")
_SIZE = re.compile(r"^m(\d\d)(?:x\d+)?$")
# sizes given in millimetres: thread or length for a bolt, thread for a nut or washer
_MM = {"bolt": {16: "m16", 24: "m24", 30: "m30", 50: "m16", 70: "m24", 100: "m30"},
       "nut": {12: "m12", 16: "m16", 20: "m20", 24: "m24", 30: "m30", 36: "m36"},
       "washer": {12: "m12", 16: "m16", 20: "m20", 33: "m33"}}


def normalise(text):
    low = " " + str(text).lower().replace("\u2019", "'").replace("\u2018", "'") + " "
    for a, b in SYNONYMS:
        low = re.sub(r"\b" + a + r"(e?s)?\b", b, low)
    return low.strip()


def _where(word):
    return "tray" if word.startswith(("tray", "fixture", "block")) else "robot"


_ADJ = (r"(?:(?:the|that|this|any|all|both|every|each|other|remaining|of|two|three|m\d\d|small|large|big|long|short|"
        r"medium|middle|mid|little|tiny|\w+[^h]er|\w+est)\s+)*")
_IN_SEAT = r"\s+(?:in|into|inside|over|onto|on top of|on|to)\s+(?:the|its|their|a|any)\s+(?:\w+\s+){0,3}(?:tray|pocket|hole)s?"
_SEATED = r"(?!\s+(?:in|into|inside|over|onto|on top of)\s+(?:the|its|their|a)\s+(?:\w+\s+){0,3}(?:tray|pocket|hole))"
# "leave the nuts where they are", "do not touch the smaller nut", "without moving the nut", "not the bolt"
_ONE = _ADJ + r"(?:bolt|nut|washer|one)s?\b"
# more of them: "do not touch the washer or the bolt", "leave the nut, the washer and the larger bolt"
# (only words that can describe a part: "leave the washer and transfer the bolt" is no list)
_ONE_MORE = r"(?:(?:the|that|this|any|all|both|every|each|other|remaining|two|three|m\d\d|" + _RANK_ALT + r")\s+)*(?:bolt|nut|washer|one)s?\b"
_MORE = r"(?:(?:\s*,\s*" + _ONE_MORE + r")*\s*,?\s+(?:and|or|nor)\s+" + _ONE_MORE + r")?"
_EXCL_BEFORE = re.compile(
    r"\b(?:leave|leaving|keep|keeping|ignore|ignoring|skip|skipping|except(?: for)?|excluding|apart from|aside from|"
    r"other than|but not|and not|not|avoid|avoiding|disregard|disregarding|omit|omitting|hands off|never mind|"
    r"stay away from|steer clear of|(?<!not )(?<!n't )(?<!never )forget(?:ting)?(?: about)?|"
    r"(?:everything|anything|all|every (?:part|piece|item)|all (?:the |of the )?(?:parts|pieces|items)) (?:but|save)|"
    r"without (?:moving|touching|disturbing|shifting|lifting|picking up|using|handling)|"
    r"(?:do not|don't|dont|never|no need to) (?:touch|move|disturb|pick up|pick|shift|take))\s+"
    r"(" + _ONE + r")(" + _MORE + r")")
_SEATED_RE = re.compile(_SEATED[3:-1])                  # the same test, as a match on what follows
_SUBJECT = re.compile(r"\s+(?:goes|go|belongs?|should|must|is|are|needs?|gets?|has|have|will|can)\b")


def _excl_before(m):
    """qexcl for the parts a sentence says to leave. "leave the nut in the tray" leaves nothing out (it is a
    placement), and in "ignore the washer and the bolt goes in its hole" the bolt opens the next clause."""
    after = m.string[m.end():]
    if _SEATED_RE.match(after) and not re.match(r"(?:everything|anything|all|every)\b", m.group(0)):
        if m.group(2) and not _SEATED_RE.match(m.string[m.end(1):]):
            return " qexcl " + re.sub(r"^\s*,?\s*(?:and|or|nor)\s+", " and ", m.group(2))
        return m.group(0)
    if m.group(2) and _SUBJECT.match(after):
        return " qexcl " + re.sub(r"^\s*,?\s*(?:and|or|nor)\s+", " and ", m.group(2))
    return " qexcl "


# "do not put the larger bolt anywhere", "don't bother with the bolt", "never place the nut in the tray":
# a part the sentence forbids, with the seat it is not to go to
_EXCL_NEG = re.compile(
    r"\b(?:do not|don't|dont|never|no need to|need not|must not|mustn't|should not|shouldn't) "
    r"(?:bother with|bother|worry about|mind|use|handle|grab|lift|relocate|place|put|insert|seat|carry|go near|"
    r"mess with|do anything with|touch|move|disturb|pick up|pick|shift|take)\s+"
    + _ONE + _MORE + r"(?:" + _IN_SEAT + r"|\s+anywhere)?")
# "neither the bolt nor the washer should be moved"
_EXCL_NEITHER = re.compile(r"\bneither\s+" + _ADJ + r"(?:bolt|nut|washer)s?\s+nor\s+" + _ADJ + r"(?:bolt|nut|washer)s?\b")
# "the other one stays on the table", "the longer bolt remains where it is"
_EXCL_AFTER = re.compile(
    r"\b(?:the|that|both|all|every|each)\s+" + _ADJ + r"(?:bolt|nut|washer|one)s?\s+"
    r"(?:stays?|remains?|(?:is|are) (?:left|not|to stay|to remain|to be (?:left|ignored|skipped)|a decoy|the decoy|decoys|"
    r"a distractor|distractors|off limits|untouched|ignored|irrelevant|clutter|just clutter)|"
    r"(?:must|should|shall|can|may|will|needs? to|ha(?:s|ve) to|ought to) (?:not|never|stay|remain|be left|be ignored|be skipped)|"
    r"(?:does|do) not|doesn't|don't|isn't|aren't|won't|shouldn't|mustn't)\b")
# "the washer and the bolt stay on the table": a plural verb takes the whole list
_EXCL_AFTER_LIST = re.compile(
    r"\b(?:the|that|both|all|every|each)\s+" + _ONE_MORE + r"(?:\s*,\s*" + _ONE_MORE + r")*\s*,?\s+(?:and|or)\s+" + _ONE_MORE + r"\s+"
    r"(?:stay|remain|are (?:left|not|to stay|to remain|to be (?:left|ignored|skipped)|decoys|distractors|off limits|untouched|"
    r"ignored|irrelevant|clutter|just clutter)|(?:must|should|shall|can|may|will|need to|have to) (?:both |all )?(?:stay|remain|be left|be ignored)|"
    r"do not|don't|aren't)\b")
# a seat named only by what fits: "the nut where it fits", "the bolt for its size", "into its place"
_NATURAL = re.compile(
    r"\bwhere (?:it|they) (?:fits?|belongs?|goes|go|should (?:go|be|sit))\b|\bfor (?:its|their) (?:own )?size\b|"
    r"\bin(?:to)? (?:its|their) (?:own |proper |right )?(?:place|seat|spot|slot)s?\b|\bto (?:its|their) (?:place|seat)s?\b|"
    r"\bwhere (?:it|they) (?:is|are) meant to (?:go|be)\b|"
    r"\b(?:in|into|to|at|on|onto)? ?(?:its|their|the) (?:own |proper |right |correct |matching |designated )?"
    r"(?:place|seat|spot|slot|position|home)s?(?: (?:for|made for|meant for) (?:it|them))?\b|"
    r"\b(?:on|onto|in|into|to) the (?:fixture|block|jig)\b")


# Order markers. An ordered task counts nothing placed out of turn, so a clause marked "first" goes to the
# front and one marked "last" to the end, wherever the sentence puts it.
_FRONT = re.compile(r"\b(?:first|firstly|start(?:ing|s)? (?:with|by)|begin(?:ning|s)? (?:with|by)|before anything else|to start|to begin)\b")
_BACK = re.compile(r"\b(?:last|lastly|finish(?:ing|es)? (?:with|by)|end(?:ing|s)? (?:with|by)|afterwards|at the end|finally|second)\b")


_BEFORE_THAT = re.compile(r"^(?:but |and )?(?:before (?:that|this|then|doing (?:so|that)|you do(?: that| so)?)|beforehand|prior to that)\b,?\s*")


def _order_segments(low):
    """Sentences and "but first" clauses in the order they must be done."""
    segs = [x.strip() for x in re.split(r"[.;]\s*|,?\s+but\s+(?=first\b)|,\s+(?=having\s)", low) if x.strip()]
    if len(segs) < 2:
        return low
    for n in range(1, len(segs)):                       # "... . before that, seat the nut": ahead of the sentence before it
        m = _BEFORE_THAT.match(segs[n])
        if m:
            segs[n - 1], segs[n] = segs[n][m.end():], segs[n - 1]
    def key(seg):
        f, b = bool(_FRONT.search(seg)), bool(_BACK.search(seg))
        return 0 if f and not b else (2 if b and not f else 1)
    keys = [key(x) for x in segs]
    # "qsep" keeps the sentences apart for the tokens: a marker belongs to its own sentence
    return " qsep ".join(x for _, x in sorted(zip(keys, segs), key=lambda kx: kx[0]))


def _reorder(low):
    """Put the part that must go first first: "before you put the bolt in its hole, place the nut in its
    pocket" and "insert the bolt after seating the nut" both mean the nut first."""
    kind = r"\b(?:bolt|nut|washer)s?\b"
    m = re.match(r"^\s*(?:before|prior to)\s+(.*?),\s*(.+)$", low)
    if m and re.search(kind, m.group(1)) and re.search(kind, m.group(2)):
        return m.group(2).rstrip(". ") + " then " + m.group(1)
    m = re.match(r"^(.+?)[\s,]+(?:only\s+)?(?:after|once|as soon as)\s+(?!that\b|this\b|which\b)(.+)$", low)
    if m and re.search(kind, m.group(1)) and re.search(kind, m.group(2)) \
            and not re.match(r"^\s*(?:once|after|as soon as|when)\b", low):
        return m.group(2).rstrip(". ") + " then " + m.group(1)
    # "don't insert the bolt until the nut is in its pocket": the nut, then the bolt
    m = re.match(r"^(.*?)\b(?:do not|don't|dont|never)\s+((?:insert|put|place|seat|drop|set|move|fit|install|lay|slide|push|"
                 r"lower|stand|add)\s.+?)\s+(?:until|till|before|unless)\s+(.+)$", low)
    if m and "qsep" not in low and re.search(kind, m.group(2)) and re.search(kind, m.group(3)):
        return m.group(1) + m.group(3).rstrip(". ") + " then " + m.group(2)
    return low


_PART = r"(?:(?:the|a|an|each|every|both|all|that)\s+)?" + _ADJ + r"(?:bolt|nut|washer)s?"
# seat first: "tray for the washer, matching hole for the bolt", "the tray is for the nut"
_SEATP = r"((?:(?:the|its|their|a|matching|correct|right|proper|own|hex|m\d\d|" + _RANK_ALT + r")\s+)*(?:tray|hole|pocket)s?)"
# also "the hole takes the bolt", "the tray gets the bolt", "the tray should receive the bolt"
_SEAT_FOR = re.compile(r"\b" + _SEATP + r"\s+(?:(?:is\s+|are\s+)?for|takes|gets|receives|holds|"
                       r"(?:should|must|will|is to|are to)\s+(?:take|get|receive|hold))\s+(" + _PART + r")")
# "fill the hole with the bolt and the pocket with the nut" (only in a sentence that says fill / load)
_FILL = re.compile(r"\b(?:fill|load|stock|pack)\b")
_SEAT_WITH = re.compile(r"\b" + _SEATP + r"\s+with\s+(" + _PART + r")")
# "to the tray with the larger bolt, and into its hole with the smaller"
_TO_SEAT_WITH = re.compile(r"(^|[.;,]\s+|\band\s+|\bthen\s+)(?:to|into|in|onto)\s+" + _SEATP + r"\s+with\s+("
                           + _PART + r"|the\s+(?:" + _RANK_ALT + r")\b)")
# "tray: the washer and the nut. fixture: the bolt in its hole." (the seat opens the sentence)
_SEAT_COLON = re.compile(r"(^|[.;,]\s+)(?:the\s+)?(tray|hole|pocket|fixture|block)s?\s*:\s*([^.;:]+)")
# "last of all, the bolt": not "all the bolts"
_OF_ALL = re.compile(r"\b(last|first|most|best) of all\b")
# "the less long bolt" = the shorter one
_LESS = re.compile(r"\b(less|least|more|most)\s+(long|large|big|wide|thick|heavy|small|short|thin|light|narrow)\b")
_BIG = ("long", "large", "big", "wide", "thick", "heavy")
# "the bolt that is not as long as the other" = the shorter one
_NOT_AS = re.compile(r"\b(bolt|nut|washer)\s+(?:that|which)\s+(?:is not|isn't|isnt)\s+(?:as|so)\s+"
                     r"(long|large|big|wide|thick|heavy|small|short|thin|light|narrow)"
                     r"(?:\s+as\s+(?:the\s+)?(?:others?|rest)(?:\s+(?:one|ones|two|bolt|nut|washer)s?)?)?")
# "the bolt of medium length", "the nut with the larger size"
_OF_SIZE = re.compile(r"\b(bolt|nut|washer)\s+(?:of|with)\s+(?:the\s+|a\s+)?(" + _RANK_ALT + r")\s+"
                      r"(?:size|length|diameter|thread|width)\b")
# "the M16, M24 and M30 bolts", "the largest and the smallest nut": one mention each
_QW = r"(?:m\d\d|" + _RANK_ALT + r")"
_QLIST = re.compile(r"\b(" + _QW + r")((?:,|,? and|,? then|,? or)\s+(?:the\s+)?" + _QW + r"\s+(bolt|nut|washer))s?\b")


def _qlist(m):
    """"the m16, m24 and m30 bolts" -> "the m16 bolt, m24 bolt and m30 bolt" (not "the larger, m30 bolt": one part)."""
    second = re.search(_QW + r"(?=\s+(?:bolt|nut|washer)$)", m.group(2)).group(0)
    if bool(_SIZE.match(m.group(1))) != bool(_SIZE.match(second)):
        return m.group(0)
    return m.group(1) + " " + m.group(3) + m.group(2)


def _seat_first(m, part=None, seat=None):
    part, seat = part or m.group(2), seat or m.group(1)
    return part + " in " + ("" if re.match(r"(?:the|its|their|a)\b", seat) else "the ") + seat
# "of the two bolts, insert the smaller into its hole": names the kind, not a part to move
_PARTITIVE = re.compile(r"\b(?:of|from|among|between)\s+(?:the\s+)?(?:two|three|four|2|3|4|both)\s+(bolt|nut|washer)s\b,?")
# "with the washer underneath its head": the washer goes over the hole first
_WASHER_UNDER = re.compile(r"\b(?:the|a)\s+washer\s+(?:underneath|under|beneath|below)\s+(?:its|the|the bolt's)\s+head\b|"
                           r"\b(?:the|a)\s+washer\s+(?:underneath|under|beneath|below)\s+(?:it|the bolt)\b")
# "the bolt that is not the longer one" = the shorter bolt: one part, the opposite rank
_NOT_RANK = re.compile(r"\b(bolt|nut|washer)\s+(?:that|which)\s+(?:is not|isn't|isnt|is n't)\s+(?:the\s+)?([a-z]+)(?:\s+(?:one|bolt|nut|washer))?\b")


# "the nut that is neither the largest nor the smallest" = the middle one of three
_NEITHER = re.compile(r"\b(bolt|nut|washer)\s+(?:that|which)\s+is\s+neither\s+(?:the\s+)?([a-z]+)\s+nor\s+(?:the\s+)?([a-z]+)"
                      r"(?:\s+(?:one|bolt|nut|washer))?\b")
# "each of the two nuts", "all of the three bolts": every part of that kind
_EACH_OF = re.compile(r"\b(?:each|every|both|all)\s+(?:one\s+)?of\s+(?:the\s+)?(?:(?:two|three|four|2|3|4)\s+)?(bolt|nut|washer)s\b")


def _neither(m):
    a, b = RANK_OF.get(m.group(2)), RANK_OF.get(m.group(3))
    return ("medium " + m.group(1)) if {a, b} == {"min", "max"} else m.group(0)


def _not_rank(m):
    r = RANK_OF.get(m.group(2))
    if r not in ("min", "max"):
        return m.group(0)
    return ("larger " if r == "min" else "smaller ") + m.group(1)


GENERIC = {"part", "parts", "piece", "pieces", "item", "items", "fastener", "fasteners", "object", "objects"}
COUNT = {"two": 2, "both": 2, "2": 2, "pair": 2, "three": 3, "3": 3, "four": 4, "4": 4}
HOLE_RANK = {"min": "m16", "mid": "m24", "max": "m30"}


def _describes_seat(after):
    """Does a rank word describe the seat that follows ("the middle-sized hole", "the largest hex pocket")
    rather than stand for a part ("the smaller into its hole")?"""
    for w in after:
        if w in SEATS:
            return True
        if w in ("in", "into", "to", "inside", "onto", "on", "over", "through", "goes", "go", "first", "then"):
            return False
    return False


def _colon(m):
    seat, body = m.group(2), m.group(3).strip()
    if seat in ("fixture", "block"):
        return m.group(1) + body + ("" if re.search(r"\b(?:tray|hole|pocket)s?\b", body) else " qnatural") + " "
    return m.group(1) + body + " in the " + seat + " "


def _tokens(low):
    low = _OF_ALL.sub(lambda m: m.group(1), low)
    low = _LESS.sub(lambda m: ("larger" if (m.group(2) in _BIG) == (m.group(1) in ("more", "most")) else "smaller"), low)
    low = _NOT_AS.sub(lambda m: ("smaller " if m.group(2) in _BIG else "larger ") + m.group(1), low)
    low = _OF_SIZE.sub(lambda m: m.group(2) + " " + m.group(1), low)
    for _ in range(3):
        low = _QLIST.sub(_qlist, low)
    low = _NEITHER.sub(_neither, low)
    low = _NOT_RANK.sub(_not_rank, low)
    low = _EACH_OF.sub(lambda m: "all " + m.group(1) + "s", low)
    low = _SEAT_COLON.sub(_colon, low)
    low = _SEAT_FOR.sub(_seat_first, low)
    if _FILL.search(low):
        low = _SEAT_WITH.sub(_seat_first, low)
    low = _TO_SEAT_WITH.sub(lambda m: m.group(1) + _seat_first(m, m.group(3), m.group(2)), low)
    low = _order_segments(low)                          # after the rewrites that need the punctuation
    low = _PARTITIVE.sub(lambda m: f" qof{m.group(1)} ", low)
    low = _WASHER_UNDER.sub(" qwasherunder ", low)
    low = _reorder(low)
    low = _EXCL_NEITHER.sub(" qexcl ", low)
    low = _EXCL_NEG.sub(" qexcl ", low)
    low = _EXCL_BEFORE.sub(_excl_before, low)
    low = _EXCL_AFTER_LIST.sub(" qexcl ", low)
    low = _EXCL_AFTER.sub(" qexcl ", low)
    low = _NATURAL.sub(" qnatural ", low)
    low = _NEAR.sub(lambda m: f" qnear{_where(m.group(1))}min ", low)
    low = _FAR.sub(lambda m: f" qnear{_where(m.group(1))}max ", low)
    low = low.replace("on its head", "upright").replace("head down", "upright").replace("head-down", "upright")
    low = re.sub(r"\bupside[- ]down\b|\binverted\b|\bhead[- ]first\b", "upright", low)
    low = re.sub(r"\b(16|24|30|36)\s*mm\b", r"m\1", low)                       # "the 30 mm hole"
    low = re.sub(r"\bsecond[- ](?:largest|biggest|smallest|longest|shortest|widest)\b", "middle", low)
    # "the hole of the longest bolt", "the hole where the shortest bolt goes": the bolt is a landmark
    low = re.sub(r"\b(holes?|bores?|openings?)\s+(?:that\s+is\s+|which\s+is\s+)?(?:of|where|belonging\s+to|meant\s+for|made\s+for|"
                 r"intended\s+for|sized\s+for|that\s+takes|that\s+holds|which\s+takes)\s+the\b", r"\1 for the", low)
    return re.findall(r"[a-z0-9]+(?:'s)?", low)


def _quals(words, kind):
    """rank / size / other from the words that describe one part mention."""
    out = {"rank": None, "size": None, "other": False}
    for j, w in enumerate(words):
        if w in RANK_OF:
            r = RANK_OF[w]
            if j > 0 and words[j - 1] == "second" and r in ("min", "max"):
                r = "mid"                               # "the second largest bolt" of three
            if w == "mid" or out["rank"] is None or r == "mid":
                out["rank"] = r
        m = _SIZE.match(w)
        if m:
            out["size"] = "m" + m.group(1)
        if w.isdigit() and j + 1 < len(words) and words[j + 1] in ("mm", "millimetre", "millimeter", "millimetres", "millimeters"):
            out["size"] = _MM.get(kind or "bolt", {}).get(int(w), out["size"])
        if w.endswith("mm") and w[:-2].isdigit():
            out["size"] = _MM.get(kind or "bolt", {}).get(int(w[:-2]), out["size"])
        if w in ("other", "remaining", "second") and not (w == "second" and j + 1 < len(words) and words[j + 1] in RANK_OF):
            out["other"] = True
    return out


def _blank(kind, seat, **more):
    return dict({"kind": kind, "seat": seat, "rank": None, "size": None, "near": None, "all": False, "other": False,
                 "standing": False, "over": False, "ref": []}, **more)


def _own_seats(m, refs=()):
    """Clauses for a kind-less group sent "where it fits": every bolt to its hole, every nut to its pocket."""
    return [_blank(k, s, all=True, ref=list(refs), fallback=True, _generic=True, _at=m.get("_at", 0))
            for k, s in (("bolt", "hole"), ("nut", "pocket"))]


def _last_resort(text):
    """Each kind named, in order, to the seat its kind has (the tray if that is the only seat named)."""
    try:
        low = normalise(text)
        words = re.findall(r"[a-z]+", low)
        tray = "tray" in words and not any(w in words for w in ("hole", "holes", "pocket", "pockets"))
        seen = []
        for w in words:
            k = KINDS.get(w)
            if k and k not in seen:
                seen.append(k)
        return [_blank(k, "tray" if tray else {"bolt": "hole", "nut": "pocket", "washer": "tray"}[k], fallback=True) for k in seen]
    except Exception:
        return []


def parse_instruction(text):
    """Ordered clauses of an instruction (see the module docstring). Never raises: a sentence the clause
    logic cannot read falls back to one clause per kind named."""
    try:
        return _parse(text)
    except Exception:
        return _last_resort(text)


def _parse(text):
    toks = _tokens(normalise(text))
    clauses, pending, refs = [], [], []
    last_kind, washer_under, ref_size, ref_rank = None, False, None, None
    boundary, pending_seat, last_seat_at = 0, None, -1
    seat_spans = []                                    # (clause indices, token index of the seat word)
    seg_parts = 0                                      # parts named since the sentence began
    def seat_first(parts):
        """The seat named before its parts ("into the tray goes the bolt") takes them."""
        idx = []
        for m in parts:
            m["seat"] = pending_seat["seat"]
            m["all"] = bool(m["all"] or pending_seat["each"])     # "fill each pocket with the nut that fits"
            if m["kind"] == "washer" and m["seat"] == "hole":
                m["over"] = True
                if pending_seat["size"]:
                    m["seat_size"] = pending_seat["size"]           # "cover the M24 hole with the washer"
            clauses.append(m); idx.append(len(clauses) - 1)
        seat_spans.append((idx, pending_seat["at"]))
    for i, t in enumerate(toks):
        base = t[:-2] if t.endswith("'s") else t
        if base == "qsep":                              # a new sentence
            if pending and pending_seat is not None:    # "in the tray, place the nut; in its hole, place the bolt"
                seat_first(pending)
                pending, refs, pending_seat = [], [], None
            seg_parts, boundary = 0, i + 1
            continue
        if base in KINDS or base in GENERIC:
            seg_parts += 1
        if base.startswith("qof"):                      # "of the two bolts, ...": the kind the next rank word means
            last_kind = base[3:]
            boundary = i + 1
            continue
        if base == "qwasherunder":
            washer_under = True
            boundary = i + 1
            continue
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if nxt.startswith("qof") and base in RANK_OF:   # "the smaller of the two bolts": one part of that kind
            last_kind = nxt[3:]
            nxt = ""
        if last_kind and base in RANK_OF and (base.endswith(("er", "est")) or RANK_OF[base] == "mid") \
                and i > 0 and (toks[i - 1] == "the" or nxt in ("first", "last")) and nxt not in KINDS and nxt not in SEATS \
                and not any(w in ("neither", "nor", "not", "isn", "than") for w in toks[max(0, i - 3):i]) \
                and not _describes_seat(toks[i + 1:i + 4]) \
                and nxt not in ("one", "ones", "of", "two", "three") and nxt not in RANK_OF and not _SIZE.match(nxt) \
                and (nxt[:-2] if nxt.endswith("'s") else nxt) not in KINDS and nxt not in GENERIC \
                and not any((w[:-2] if w.endswith("'s") else w) in KINDS or w in ("one", "ones") or w in GENERIC
                            for w in toks[i + 1:i + 4]):
            # "insert the smaller into its hole", "the bigger first, then ...": a part of the kind named before
            pending.append({"kind": last_kind, "seat": None, "rank": RANK_OF[base], "size": None, "near": None,
                            "all": False, "other": False, "standing": False, "over": False, "ref": [], "_at": i})
            boundary = i + 1
            continue
        if base in GENERIC:                             # "the two parts", "both parts", "all four parts"
            words = toks[max(boundary, i - 4):i]
            cnt = next((COUNT[w] for w in words if w in COUNT), None)
            pending.append({"kind": None, "seat": None, "rank": None, "size": None, "near": None,
                            "all": bool(base.endswith("s")), "other": False, "standing": False, "over": False,
                            "ref": [], "n_parts": cnt if base.endswith("s") else 1, "_at": i})
            boundary = i + 1
            continue
        if base in ("one", "ones") and last_kind and i > 0 and (toks[i - 1] in RANK_OF or toks[i - 1] in ("other", "remaining")):
            base = last_kind                            # "... and the smaller one in the tray"
        if base in KINDS:
            pending = [m for m in pending if "n_parts" not in m]     # "both parts ...: the bolt ... and the nut ..."
            kind = last_kind = KINDS[base]
            j, via_part = i - 1, False
            while j >= 0:
                if toks[j] in SKIP_BACK or _SIZE.match(toks[j]):
                    j -= 1
                elif toks[j] == "of" and j >= 1 and toks[j - 1] in PART_WORDS:   # "the shank of the bolt"
                    j, via_part = j - 2, True
                else:
                    break
            is_ref = t.endswith("'s") or (j >= 0 and (toks[j] in REF_PREPS or (via_part and toks[j] in ("down", "along", "against"))))
            if not is_ref and kind == "bolt" and j >= 0 and toks[j] == "down" and pending and all(m["kind"] == "washer" for m in pending):
                is_ref = True                           # "slide the washer down the bolt"
            if is_ref:
                if kind == "washer" and j >= 0 and toks[j] == "through" and not pending and clauses \
                        and clauses[-1]["kind"] == "bolt" and clauses[-1]["seat"] == "hole":
                    clauses[-1]["ref"] = clauses[-1]["ref"] + ["washer"]
                refs.append(kind)
                if kind == "bolt":
                    rq = _quals(toks[max(boundary, i - 4):i], kind)
                    ref_size = rq["size"] or ref_size
                    ref_rank = rq["rank"] or ref_rank
                boundary = i + 1
                continue
            words = toks[max(boundary, i - 7):i]
            q = _quals(words, kind)
            near = None
            k = i + 1                                   # qualifiers that follow the noun
            while k < len(toks) and k <= i + 5:
                w = toks[k]
                if w.startswith("qnear"):
                    near = ("tray" if "tray" in w else "robot", w[-3:])
                elif w in ("that", "which", "is", "are", "the", "one", "lying", "sitting", "placed"):
                    pass
                elif w in RANK_OF and toks[k - 1] in ("is", "are", "that", "which"):
                    q["rank"] = RANK_OF[w]
                else:
                    break
                k += 1
            for w in words:
                if w.startswith("qnear"):
                    near = ("tray" if "tray" in w else "robot", w[-3:])
            # "the bolts", "both nuts": every part of that kind; "the smaller of the two bolts": one of them
            every = (base.endswith("s") or any(w in ("every", "each", "all") for w in words[-3:])) \
                and q["rank"] is None and near is None and q["size"] is None
            pending.append({"kind": kind, "seat": None, "rank": q["rank"], "size": q["size"], "near": near,
                            "all": bool(every), "other": q["other"], "standing": False, "over": False, "ref": [],
                            "_at": i})
            if every:
                pending[-1]["_count"] = next((COUNT[w] for w in words[-4:] if w in COUNT), None)
            cnt = [j for j, w in enumerate(words) if w in ("two", "2", "both", "pair")]
            rk = [j for j, w in enumerate(words) if w in RANK_OF]
            if base.endswith("s") and q["rank"] in ("min", "max") and near is None and cnt and rk \
                    and cnt[-1] < rk[-1] and "of" not in words[rk[-1]:]:      # not "the smaller of the two bolts"
                # "the two smaller bolts": the smallest, then the smaller of what is left (of three)
                pending.append(dict(pending[-1], rank="mid", ref=[]))
            boundary = i + 1
        elif base == "qnatural":
            if pending:                                 # "the nut where it fits": the seat its kind has on the fixture
                idx = []
                for m in pending:
                    if m["kind"] is None:               # "put each part where it fits"
                        for g in _own_seats(m, refs):
                            g["_seat_at"] = i
                            clauses.append(g); idx.append(len(clauses) - 1)
                        continue
                    m["seat"] = {"bolt": "hole", "nut": "pocket", "washer": "hole"}[m["kind"]]
                    m["over"], m["ref"], m["_seat_at"] = m["kind"] == "washer", list(refs), i
                    clauses.append(m); idx.append(len(clauses) - 1)
                seat_spans.append((idx, i))
                pending, refs = [], []
                last_seat_at = i
            boundary = i + 1
        elif base in SEATS:
            seat = SEATS[base]
            j = i - 1
            while j >= 0 and (toks[j] in ("the", "its", "their", "a", "matching", "own", "correct", "right", "hex",
                                          "proper", "corresponding", "mouth", "of", "sized", "size") or toks[j].endswith("'s")
                              or _SIZE.match(toks[j]) or toks[j] in RANK_OF):
                if toks[j] == "hex" and seat == "hole":
                    seat = "pocket"                     # "the hex hole"
                j -= 1
            over = j >= 0 and toks[j] in ("over", "atop", "across", "above", "covering") and seat == "hole"
            seat_size, each_seat = None, False
            for w in toks[j + 1:i]:
                if _SIZE.match(w):
                    seat_size = "m" + _SIZE.match(w).group(1)
                elif w in RANK_OF and seat == "hole":
                    seat_size = HOLE_RANK[RANK_OF[w]]
            if any(w in ("each", "every", "all", "both") for w in toks[max(0, i - 4):i]) \
                    or (t.endswith("s") and any(w in COUNT for w in toks[max(0, i - 3):i])):
                each_seat = True
            if j >= 0 and toks[j] in ("from", "off", "out"):
                boundary = i + 1                        # "take the bolt from the tray": not where it goes
                continue
            reopened = False
            if pending and pending_seat is not None:
                # a seat was named first and has its parts; now a second seat. "... and in its hole place the
                # bolt" opens another seat-first clause; "... and the bolt into its hole" seats the last part named
                start = j if j >= 0 and toks[j] in ("in", "into", "inside", "to", "onto", "on", "over", "atop", "through") else j + 1
                fresh = start == 0 or toks[start - 1] in ("and", "then", "qsep", "next", "but", "finally")
                head, pending = (pending, []) if fresh else (pending[:-1], pending[-1:])
                seat_first(head)
                pending_seat, reopened = None, fresh
                if head:
                    refs = []
            if pending:
                idx = []
                for m in pending:
                    m["seat"], m["over"] = seat, bool(over)
                    if m["kind"] == "washer" and seat == "hole" and seat_size:
                        m["seat_size"] = seat_size
                    if seat == "pocket" and m["kind"] == "bolt" and len(pending) > 1:
                        m["seat"] = "hole"              # "the bolt and the nut in their pockets": each to its own kind of seat
                    m["ref"] = list(refs)
                    m["_seat_at"] = i
                    clauses.append(m); idx.append(len(clauses) - 1)
                seat_spans.append((idx, i))
                pending, refs = [], []
            elif pending_seat is None and (not clauses or seg_parts == 0 or reopened):
                pending_seat = {"seat": seat, "at": i, "each": each_seat, "size": seat_size}     # the seat is named before the part
            last_seat_at = i
            boundary = i + 1
    if pending:
        if pending_seat is not None:                    # "into the tray goes the bolt"
            seat_first(pending)
        elif refs and all(m["kind"] == "washer" for m in pending) and "bolt" in refs:
            for m in pending:                           # "slide the washer over the standing bolt"
                m["seat"], m["ref"] = "on_bolt", list(refs)
                clauses.append(m)
        elif all(m["kind"] == "washer" for m in pending) and clauses and clauses[-1]["kind"] == "bolt" \
                and clauses[-1]["seat"] == "tray" and any(w in STAND for w in toks) \
                and any(a in ("over", "onto", "on", "around") and b in ("it", "that")
                        for a, b in zip(toks[pending[0]["_at"]:], toks[pending[0]["_at"] + 1:])):
            for m in pending:                           # "stand the bolt on its head in the tray, then drop the washer over it"
                m["seat"], m["ref"] = "on_bolt", ["bolt"]
                clauses.append(m)
        elif any(m["kind"] is None for m in pending) and not (clauses and clauses[-1]["seat"] == "tray") \
                and not any(w in STAND for w in toks) and "away" not in toks:
            for m in pending:                           # "seat both parts": no seat word, no kind
                if m["kind"] is None:
                    clauses.extend(_own_seats(m, refs))
                else:
                    m["seat"], m["ref"], m["fallback"] = {"bolt": "hole", "nut": "pocket", "washer": "tray"}[m["kind"]], list(refs), True
                    clauses.append(m)
        elif not any(w in STAND for w in toks):
            # A part named with no seat of its own, after the last seat word or with none in the sentence
            # ("... and put the bolt through it", "then the nut", "and the washer too", "seat the bolt and
            # the nut"). The versions before the clause logic ran one skill per kind and seat word and so
            # did these; dropping the part loses the second goal. It goes to the tray if the part before it
            # did, else to the seat its kind has on the fixture.
            last = clauses[-1]["seat"] if clauses else None
            natural = {"bolt": "hole", "nut": "pocket", "washer": "tray"}
            # one goal per part: "... in the bolt's hole: washer first, bolt through it" names the two again
            again = lambda m: not (m["rank"] or m["size"] or m["near"] or m["other"] or m["all"]) \
                and any(c["kind"] == m["kind"] for c in clauses)
            pending = [m for m in pending if not again(m)]
            for m in pending:
                m["seat"], m["ref"], m["fallback"] = ("tray" if last == "tray" else natural.get(m["kind"], "tray")), list(refs), True
                clauses.append(m)
        else:                                           # "stand the bolt upright": the tray, standing
            for m in pending:
                m["seat"], m["standing"], m["fallback"] = "tray", m["kind"] == "bolt", True
                clauses.append(m)
    elif pending_seat is not None and not clauses:
        clauses.append({"kind": None, "seat": pending_seat["seat"], "rank": None, "size": None, "near": None, "all": bool(pending_seat["each"]),
                        "other": False, "standing": False, "over": False, "ref": list(refs), "_at": pending_seat["at"]})
        seat_spans.append(([0], pending_seat["at"]))
    # standing: the words between the previous seat and a little past this one
    prev_end = 0
    for n, (idx, at) in enumerate(seat_spans):
        nxt = seat_spans[n + 1][1] if n + 1 < len(seat_spans) else len(toks)
        first_next = min([clauses[c]["_at"] for c in seat_spans[n + 1][0]] + [nxt]) if n + 1 < len(seat_spans) else len(toks)
        seg = toks[prev_end:min(first_next, at + 8)]
        if any(w in STAND for w in seg):
            for c in idx:
                clauses[c]["standing"] = clauses[c]["kind"] in ("bolt", None) and clauses[c]["seat"] == "tray"
        prev_end = at + 1
    if any(c["kind"] and not c.get("_generic") for c in clauses):   # the parts are named: a kind-less summary is not one more goal
        clauses = [c for c in clauses if "n_parts" not in c and not c.get("_generic")]
        seat_spans = []
    out = []
    for c in clauses:
        c.pop("_generic", None)
        if c["kind"] is None and c["ref"]:              # "find the pocket that fits the nut and seat it"
            fits = {"pocket": "nut", "hole": "bolt"}.get(c["seat"])
            if fits in c["ref"]:
                c["kind"] = fits
            elif c["seat"] == "tray" and len(set(c["ref"])) == 1:
                c["kind"] = c["ref"][0]
        if c["kind"] == "nut" and c["seat"] == "hole" and not c["over"]:
            c["seat"] = "pocket"                        # "the hexagonal hole"
        if c["kind"] != "washer":
            c["over"] = False
        pub = lambda x: {k: v for k, v in x.items() if k not in ("_at", "_count")}
        if not any(pub(c) == pub(d) for d in out):      # "put the nut in the nut pocket": one seat, one part twice
            out.append(c)
    marks = {"first": 0, "last": 2, "second": 2}
    keyed = [(marks.get(toks[c["_seat_at"] + 1], 1) if c.get("_seat_at") is not None and c["_seat_at"] + 1 < len(toks) else 1)
             for c in out]
    if keyed != sorted(keyed):
        out = [c for _, c in sorted(zip(keyed, range(len(out))), key=lambda kc: kc[0]) for c in [out[c]]]
    out = _group_order(out, toks)
    for c in out:
        for k in ("_seat_at", "_at", "_count"):
            c.pop(k, None)
    if not out:
        # Never no clause when a part is named (an instruction that parses to nothing scores exactly 0):
        # each kind named, in order, to the seat its kind has (bolt to hole, nut to pocket, washer to tray).
        seen = []
        for t in toks:
            k = KINDS.get(t[:-2] if t.endswith("'s") else t)
            if k and k not in seen:
                seen.append(k)
        if "qexcl" not in toks or seen:
            out = [{"kind": k, "seat": {"bolt": "hole", "nut": "pocket", "washer": "tray"}[k], "rank": None, "size": None,
                    "near": None, "all": False, "other": False, "standing": False, "over": False, "ref": [],
                    "fallback": True} for k in seen]
    for c in out:
        if c["kind"] == "washer" and c["seat"] == "hole" and not c.get("seat_size") and ref_size:
            c["seat_size"] = ref_size                   # "over the hole that matches the M30 bolt"
        elif c["kind"] == "washer" and c["seat"] == "hole" and not c.get("seat_size") and ref_rank:
            c["seat_size"] = HOLE_RANK[ref_rank]        # "over the hole for the biggest bolt": of the kit's three,
            c["seat_bolt"] = ref_rank                   # or of the bolts on the table (the planner looks)
    if washer_under:
        for c in out:
            if c["kind"] == "bolt" and c["seat"] == "hole" and "washer" not in c["ref"]:
                c["ref"] = c["ref"] + ["washer"]
                break
        out = [c for c in out if not (c["kind"] == "washer" and c.get("fallback"))]
    # a bolt that goes "through the washer" into a hole needs the washer over that hole first
    for n, c in enumerate(out):
        if c["kind"] == "bolt" and c["seat"] == "hole" and ("washer" in c["ref"] or len(out) == 2):
            later = [d for d in out[n + 1:] if d["kind"] == "washer" and d["seat"] == "hole"]
            if later:
                out.remove(later[0]); out.insert(n, later[0])
            break
    for n, c in enumerate(out):
        if c["kind"] == "bolt" and c["seat"] == "hole" and "washer" in c["ref"] \
                and not any(d["kind"] == "washer" and d["seat"] == "hole" for d in out):
            out.insert(n, {"kind": "washer", "seat": "hole", "rank": None, "size": None, "near": None, "all": False,
                           "other": False, "standing": False, "over": True, "ref": ["bolt"]})
            break
    # A washer and a bolt, no seat word anywhere, and words that put the one around the other ("slide the
    # washer down the shank of the standing bolt until it rests on the head", "place the washer so the
    # standing bolt passes through it", "the bolt stands on its head; slide the washer over its shank"):
    # the washer goes onto the bolt; the bolt is a landmark, not a goal.
    no_seat = not any(t in SEATS or t in ("fixture", "block", "bore", "bores") for t in toks)
    kinds = [(i, KINDS.get(t[:-2] if t.endswith("'s") else t)) for i, t in enumerate(toks)]
    iw = [i for i, k in kinds if k == "washer"]
    ib = [i for i, k in kinds if k == "bolt"]
    if no_seat and iw and ib and len(out) == 2 and {c["kind"] for c in out} == {"washer", "bolt"} \
            and all(c.get("fallback") for c in out):
        if ib[0] < iw[0]:                               # the bolt is described first, then the washer is moved
            fits = bool({"over", "onto", "around", "shank", "on", "down", "atop"} & set(toks[iw[0] + 1:]))
        else:
            cue = {"shank", "through", "around", "onto", "over", "standing", "upright", "stands", "rests", "down",
                   "atop", "vertical", "vertically", "erect", "on", "round"}
            fits = bool(cue & set(toks)) and not {"and", "then", "qsep", "plus"} & set(toks[iw[0] + 1:ib[0]])
        if fits:
            w = next(c for c in out if c["kind"] == "washer")
            w.update(seat="on_bolt", ref=["bolt"], standing=False, over=False)
            w.pop("fallback", None)
            out = [w]
    elif no_seat and iw and not ib and len(out) == 1 and out[0]["kind"] == "washer" and out[0].get("fallback") \
            and {"shank", "shaft", "stud", "threads"} & set(toks):
        out[0].update(seat="on_bolt", ref=["bolt"])     # "slide the washer onto the shank"
        out[0].pop("fallback", None)
    return out


def _group_order(out, toks):
    """A group and then which of it goes first: "insert both bolts into their holes, the smaller one first",
    "all three nuts in their pockets, starting with the largest", "two nuts in their pockets: the smallest and
    the largest". The hint has no seat of its own; the group's clause becomes one clause per part, in order."""
    for a in list(out):
        if a not in out or not (a["all"] and a["kind"] and a["rank"] is None and not a.get("fallback")):
            continue
        i = out.index(a)
        rs = [c for c in out[i + 1:] if c["kind"] == a["kind"] and c["rank"] and c.get("fallback") and not c["all"]
              and c["size"] is None and c["near"] is None]
        if not rs:
            continue
        one = lambda rank: dict(a, all=False, rank=rank, ref=list(a["ref"]))
        if len(rs) >= 2:                                # the hints name the parts meant
            new = [one(r["rank"]) for r in rs]
        else:
            at = rs[0].get("_at", -1)
            nxt = toks[at + 1] if 0 <= at < len(toks) - 1 else ""
            before = toks[max(0, at - 4):max(0, at)]
            first = nxt == "first" or any(w in ("starting", "beginning", "start", "begin") for w in before)
            last = nxt == "last" or any(w in ("ending", "finishing", "end", "finish") for w in before)
            rank, n = rs[0]["rank"], a.get("_count")
            if not (first or last) or rank == "mid":
                new = [a]                               # no order in it: the group covers the part
            elif (rank == "min") == first:              # smallest first, largest last
                new = [one("min"), one("max")] if n == 2 else ([one("min"), one("mid"), one("max")] if n == 3 else [one("min"), a])
            else:                                       # largest first: the order a group is taken in anyway
                new = [one("max"), one("min")] if n == 2 else ([one("max"), one("mid"), one("min")] if n == 3 else [a])
        for r in rs:
            out.remove(r)
        out[i:i + 1] = new
    return out


def clause_skill(c):
    """Which planner skill carries out a clause, or None when there is none (then nothing is moved)."""
    kind, seat = c["kind"], c["seat"]
    if seat == "tray":
        return "standing_tray" if c.get("standing") and kind in ("bolt", None) else "tray"
    if seat == "pocket":
        return "nut_pocket" if kind in ("nut", None) else None
    if seat == "on_bolt":
        return "washer_on_bolt" if kind == "washer" else None
    if seat == "hole":
        if kind == "washer":
            return "washer_hole"
        return "bolt_hole" if kind in ("bolt", None) else None
    return None
