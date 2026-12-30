"""What a call shows, in one line for the Brill API's `explanation`, and whether to alert it.

The line follows the draft standard for bid explanations between robots
(https://brill.aalborgdata.dk/explanation-standard.html): ``<ranges> :: <readable text>``.
The ranges describe the bidder's whole hand after the call:

    S=0+,H=0+,D=0+,C=0+,HCP=1-13,Total=1-15,ART :: Artificial, any shape, 1-13 HCP

They are measured, not written by hand: each range holds the middle 98% of the hands that made
the call in that auction. BRL and Pidgin V3.1 bid 1,000,000 deals against themselves (dealer
North, random vulnerability); a Creole table names its auctions in "source".
lab/experiments/explain/disclosure.py builds the table and lists its fields.
Total = HCP + 1 for every card over four in a suit.
"""
from training.bridge.calls import DOUBLE, PASS, REDOUBLE
from emergent.deck import call_token

SUITS = "SHDC"
SUIT_COL = {0: 3, 1: 2, 2: 1, 3: 0}         # bid strain C D H S -> column in S H D C
UNLIMITED = {"hcp": 22, "total": 25}        # a top at or above this says nothing
NOTHING = "S=0+,H=0+,D=0+,C=0+,HCP=0+,Total=0+"


def _entry(table, calls, call):
    return table["calls"].get("-".join(map(call_token, calls)), {}).get(call_token(call))


def _span(lo, hi, top):
    return f"{lo}+" if hi >= top else f"{lo}" if lo == hi else f"{lo}-{hi}"


def _ranges(e):
    return ",".join([f"{s}={_span(*e[s], 7)}" for s in SUITS]
                    + [f"HCP={_span(*e['hcp'], UNLIMITED['hcp'])}",
                       f"Total={_span(*e['total'], UNLIMITED['total'])}"])


def _shown_by_side(table, calls, strain):
    """Has the side on turn already bid this suit with 4+ cards in it?"""
    for i in range(len(calls) - 2, -1, -2):
        if calls[i] < PASS and calls[i] % 5 == strain:
            e = _entry(table, calls[:i], calls[i])
            if e and e["suit"][1] >= 0.8:
                return True
    return False


def _suits_of_2nt(table, calls, e):
    """Suits a 2NT bidder holds 4+ long and has not shown yet (2NT over 1H can show hearts)."""
    shown = set()
    for i in range(len(calls) % 4, len(calls), 4):
        before = _entry(table, calls[:i], calls[i])
        shown |= {j for j in range(4) if before and before["four"][j] >= 0.75}
        if calls[i] < PASS and calls[i] % 5 < 4:
            shown.add(SUIT_COL[calls[i] % 5])
    return [s for j, s in enumerate(SUITS) if e["four"][j] >= 0.9 and j not in shown]


def _suit_text(share, suit):
    """"5+ !H", from the shares with 3+, 4+, 5+, 6+ cards."""
    for n, s in ((6, share[3]), (5, share[2]), (4, share[1]), (3, share[0])):
        if s >= 0.8:
            return f"{'' if s >= 0.95 else 'usually '}{n}+ !{suit}"
    return f"often 4+ !{suit}" if share[1] >= 0.5 else None


def explain(table, calls, call):
    """(explanation, alert) for `call` after `calls` (from the dealer)."""
    e = _entry(table, calls, call)
    if e is None:
        # A rare auction. The bidder's earlier call still describes the hand; it adds no text.
        for i in range(len(calls) - 4, -1, -4):
            earlier = _entry(table, calls[:i], calls[i])
            if earlier:
                return _ranges(earlier), False
        return NOTHING, False

    opening = all(c == PASS for c in calls)
    flags, words, alert = [], [], False
    if call == PASS:
        if any(c != PASS for c in calls[len(calls) % 4::4]):
            return _ranges(e), False                          # the hand is already described
        if len(calls) < 4 and e["hcp"][1] >= (14 if opening else 17):
            alert = True
            words.append("Can be an opening hand" if opening else "Can be a strong hand")
    elif call in (DOUBLE, REDOUBLE):
        words += [f"4+ !{s}" for s, four in zip(SUITS, e["four"]) if four >= 0.95]
    elif call == 9 and (long := _suits_of_2nt(table, calls, e)):     # 2NT with a suit: a raise, or two suits
        alert = True
        flags.append("ART")
        words += ["Artificial"] + [f"usually 4+ !{s}" for s in long]
    elif call % 5 == 4:
        flags.append("NAT")
        if e["bal"] >= 0.95:
            flags.append("BAL")
            words.append("Balanced")
        elif e["bal"] >= 0.7:
            words.append("Usually balanced")
        elif call < 10:                                       # 1NT, 2NT
            # Alert it where others play a balanced hand: as an opening, or with 20+ HCP possible.
            alert = opening or e["hcp"][1] >= 20
            if alert:
                flags.remove("NAT")
            words += (["Strong"] if e["hcp"][0] >= 15 else []) + ["often unbalanced"]
    else:
        col = SUIT_COL[call % 5]
        share = e["suit"]
        artificial = share[1] < 0.5 and share[0] < 0.8 and not _shown_by_side(table, calls, call % 5)
        if artificial:
            flags.append("ART")
            words.append("Artificial")
            others = [f"usually 4+ !{s}" for i, s in enumerate(SUITS) if i != col and e["four"][i] >= 0.75]
            words += others or (["any shape"] if all(e[s][0] <= 1 and e[s][1] >= 5 for s in SUITS) else [])
        else:
            if not (opening and share[0] < 0.95):             # neither, when it can be short
                flags.append("NAT")
            text = _suit_text(share, SUITS[col])
            words += [text] if text else []
        alert = artificial or (opening and (
            share[0] < 0.95                                   # can be short in the suit
            or call == 5                                      # 2C: strong for nearly everyone else
            or (call < 5 and e["weak"] >= 0.3)))              # one-level opening, often weak
    words.append(f"{_span(*e['hcp'], UNLIMITED['hcp'])} HCP")
    text = ", ".join(words)
    return f"{','.join([_ranges(e), *flags])} :: {text[0].upper()}{text[1:]}", alert
