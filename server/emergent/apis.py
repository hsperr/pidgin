"""The machine APIs, for other sites' tables to seat our bots.

- ``GET /apis/bbo.php`` — the BridgeBase robot (``u_bm/robot.php``) contract: same query
  (``pov d v n e s w h``, ``botstyle`` ignored) and the same ``<sc_bm><r type="bid" .../>``
  XML answer: ``<r type="bid" .../>`` during the auction, ``<r type="play" card=.../>``
  once ``h`` goes on with the cards played.
- ``GET /apis/brill/{,bid,lead,play}`` — Brill's Seat Robot API
  (https://brill.aalborgdata.dk/seat-api.html), BEN-compatible. Bidding and card play.

Both are stateless: each request carries the whole position and is answered from it
alone. ``model=<team>`` picks a team from models/teams.json (bidding and card play); with no
``model`` the default team answers (teams.default_team: Pidgin V4). ``model=<id>`` /
``play_model=<id>`` naming a checkpoint from models/models.json / models/play_models.json
still pick those single nets. Only four-seat bidding
models are served here. Dealer and vulnerability are real inputs to the net (the desks
fix dealer North, nobody vulnerable; the APIs do not).

Card play needs the full 52-card layout for the play engine's bookkeeping, but a seat
only knows its own hand, dummy and the cards played. Who played each card is recovered
from the trick rules, and the unseen cards are dealt at random (seeded by the request, and
respecting suits a seat showed out of). The net's input for the seat on turn reads only its
own hand, the face-up partner hand, and the played cards, so the filler never reaches it:
tests/test_apis.py checks that the chosen card does not change when the filler does.
"""

from __future__ import annotations

import hashlib
from xml.sax.saxutils import quoteattr

import numpy as np
from flask import Response, jsonify, request

from training.bridge.auction import AuctionState
from training.bridge.calls import DOUBLE, PASS, REDOUBLE
from emergent import __version__ as VERSION, bidbots, creole, disclose, engine, playbots, playpimc, teams
from emergent.deck import RANKS, SUITS, call_token, card_name, trick_best

SEATS = "NESW"
STRAINS = "CDHSN"                # bid index = (level - 1) * 5 + strain (cards are S H D C)


class ApiError(ValueError):
    """A malformed request: answered with HTTP 400 and {"error": ...}, never a guessed call."""


# Seat API systems (seat-api.html §3): the names we read, as card play V4's belief-net slots.
# Our own system is VieNNa (Pidgin V3.1's bidding); PIDGIN:OWN is the name Brill's round robin sends.
OUR_SYSTEMS = {"PIDGIN:VIENNA": playpimc.VIENNA, "PIDGIN:OWN": playpimc.VIENNA}
READ_SYSTEMS = {**OUR_SYSTEMS, "21GF-GIB": playpimc.TWO_OVER_ONE, "21GF": playpimc.TWO_OVER_ONE,
                "SAYC": playpimc.SAYC, "WBRIDGE5:OWN": playpimc.WBRIDGE5}
# Accepted but not read: the belief net learns each system's leads and signals with its bidding.
CARDINGS = [*READ_SYSTEMS, "UDCA", "STANDARD"]
SYSTEM_DEFAULTS = {"ourSystem": "PIDGIN:VIENNA", "theirSystem": "21GF-GIB",
                   "ourCarding": "PIDGIN:VIENNA", "theirCarding": "21GF-GIB"}
DEFAULT_SYSTEMS = (playpimc.VIENNA, playpimc.TWO_OVER_ONE)   # opponents unnamed: 2/1, most robots' system


# Creole bids any of its 33 registry systems (creole.SYSTEM_IDS, any case) for either side; the names
# above keep their meaning (ids 0-3 are the same systems), so PIDGIN:OWN is VieNNa, 21GF-GIB is 2/1.
CREOLE_SYSTEMS = {**READ_SYSTEMS, **{n.upper(): i for n, i in creole.ID.items()}}


def parse_systems(a, creole_team: bool = False) -> tuple[int, int]:
    """(our, their) system ids from ourSystem / theirSystem (defaults: VieNNa, 2/1). The card play V4
    teams take the belief-net slots; Creole (`creole_team`) takes every registry system for both.
    A name we do not list is an error, never a silent fallback (seat-api.html §3)."""
    ours, theirs = (CREOLE_SYSTEMS, CREOLE_SYSTEMS) if creole_team else (OUR_SYSTEMS, READ_SYSTEMS)
    cardings = [*CREOLE_SYSTEMS, "UDCA", "STANDARD"] if creole_team else CARDINGS
    for key, known in (("ourSystem", ours), ("theirSystem", theirs),
                       ("ourCarding", cardings), ("theirCarding", cardings)):
        name = a.get(key)
        if name and name.upper() not in known:
            raise ApiError(f"unsupported {key} {name!r}; supported: {', '.join(known)}")
    us = ours[(a.get("ourSystem") or SYSTEM_DEFAULTS["ourSystem"]).upper()]
    them = theirs[(a.get("theirSystem") or SYSTEM_DEFAULTS["theirSystem"]).upper()]
    return us, them


# ------------------------------------------------------------------ parsing

def parse_hand(text: str, name: str = "hand") -> list[int]:
    """``AKQ2.J54.T98.762`` (S.H.D.C; ``_`` accepted for ``.``) -> 13 card indices."""
    parts = (text or "").replace("_", ".").upper().split(".")
    if len(parts) != 4:
        raise ApiError(f"'{name}' must be four suits S.H.D.C separated by '.', got {text!r}")
    cards = []
    for s, run in enumerate(parts):
        for ch in run.replace("10", "T"):
            if ch not in RANKS:
                raise ApiError(f"'{name}' has an unknown rank {ch!r}")
            cards.append(s * 13 + RANKS.index(ch))
    if len(cards) != 13 or len(set(cards)) != 13:
        raise ApiError(f"'{name}' must hold 13 different cards, got {len(set(cards))}")
    return cards


def parse_card(token: str) -> int:
    t = token.upper()
    if len(t) != 2 or t[0] not in SUITS or t[1] not in RANKS:
        raise ApiError(f"bad card {token!r}: want suit S/H/D/C then rank AKQJT98765432")
    return SUITS.index(t[0]) * 13 + RANKS.index(t[1])


def parse_call(token: str) -> int:
    """Any common spelling of a call -> call index (0..34 bids, 35 P, 36 X, 37 XX)."""
    t = token.strip().upper()
    if t in ("--", "P", "PASS"):
        return PASS
    if t in ("DB", "X", "D", "DBL", "DOUBLE"):
        return DOUBLE
    if t in ("RD", "XX", "R", "RDBL", "REDOUBLE"):
        return REDOUBLE
    if t.endswith("NT"):
        t = t[:-1]
    if len(t) == 2 and t[0] in "1234567" and t[1] in STRAINS:
        return (int(t[0]) - 1) * 5 + STRAINS.index(t[1])
    raise ApiError(f"bad call {token!r}")


def parse_seat(text: str, name: str) -> int:
    t = (text or "").strip().upper()[:1]
    if t not in SEATS or not t:
        raise ApiError(f"'{name}' must be N, E, S or W")
    return SEATS.index(t)


def parse_vul(text: str) -> tuple[bool, bool]:
    t = (text or "").strip().upper()
    table = {"": (False, False), "NONE": (False, False), "-": (False, False), "O": (False, False),
             "NS": (True, False), "N": (True, False), "EW": (False, True), "E": (False, True),
             "ALL": (True, True), "BOTH": (True, True), "B": (True, True)}
    if t not in table:
        raise ApiError(f"bad vulnerability {text!r}: want None, NS, EW or All")
    return table[t]


def brill_calls(ctx: str) -> list[int]:
    """Brill ``ctx``: two-character tokens with no separator (``1S--2H``); the optional
    dash-separated form (``1S-P-2H``) is accepted too."""
    ctx = (ctx or "").strip()
    if len(ctx) % 2 == 0:
        try:
            return [parse_call(ctx[i:i + 2]) for i in range(0, len(ctx), 2)]
        except ApiError:
            pass
    return [parse_call(t) for t in ctx.split("-") if t]


def bid_token(call: int, dialect: str) -> str:
    if call == PASS:
        return "--" if dialect == "brill" else "P"
    if call == DOUBLE:
        return "Db" if dialect == "brill" else "X"
    if call == REDOUBLE:
        return "Rd" if dialect == "brill" else "XX"
    return f"{call // 5 + 1}{STRAINS[call % 5]}"


def check_auction(calls: list[int]) -> AuctionState:
    st = AuctionState.from_calls([])
    for i, c in enumerate(calls):
        if st.ended or not st.legal_mask()[c]:
            raise ApiError(f"call {i + 1} ({bid_token(c, 'bbo')}) is not legal in this auction")
        st = AuctionState.from_calls(calls[:i + 1])
    return st


# ------------------------------------------------------------------ bidding

def bid_model(model_id: str | None):
    models = engine.BID_MODELS
    mid = model_id or engine.default_bid_model()
    bot = models.get(mid)
    if bot is None:
        raise ApiError(f"unknown model {mid!r}; known: {', '.join(models)}")
    if bot.family != "fourseat":
        raise ApiError(f"model {mid!r} is not a four-seat bidding net")
    return mid, bot


def api_call(bot, hand: list[int], calls: list[int], dealer: int, vul: tuple[bool, bool]):
    """(call, [(call, prob), ...] best first) from `engine.choose_call`, after the checks."""
    if check_auction(calls).ended:
        raise ApiError("the auction is already over")
    bitmap = np.zeros(52, dtype=np.float32)
    bitmap[hand] = 1.0
    return engine.choose_call(bot, bitmap, calls, dealer, vul)


def meaning(model_id: str, calls: list[int], call: int) -> tuple[str, bool]:
    """Plain-English meaning of ``call`` after ``calls``, from the model's self-play corpus.

    The corpus was built with dealer North and nobody vulnerable, keyed by the calls from
    the dealer, so it describes the same position in the model's own self-play. Returns
    (text, alert): alert when the named suit is usually not held 4+ long (artificial).
    A table in format 2 (BRL, Pidgin V3.1 bidding) gives the standard line of disclose.py.
    """
    table = bidbots.corpus(model_id) or {}
    if table.get("format") == 2:
        return disclose.explain(table, calls, call)
    entry = (table.get("-".join(call_token(c) for c in calls)) or {}).get("calls", {}).get(call_token(call))
    if call == PASS:
        return ("", False) if not entry else (f"{entry['hcp'][0]:.0f}-{entry['hcp'][2]:.0f} HCP", False)
    if not entry:
        if call in (DOUBLE, REDOUBLE):
            return ("penalty" if call == DOUBLE else "to play", False)
        return ("natural", False)
    lo, hi = entry["hcp"][0], entry["hcp"][2]
    parts = [f"{lo:.0f}-{hi:.0f} HCP"]
    alert = False
    if entry.get("suit"):
        four, five, six = entry["suit_len"]
        suit = {"S": "spades", "H": "hearts", "D": "diamonds", "C": "clubs"}[entry["suit"]]
        if six >= 0.8:
            parts.insert(0, f"6+ {suit}")
        elif five >= 0.8:
            parts.insert(0, f"5+ {suit}")
        elif four >= 0.8:
            parts.insert(0, f"4+ {suit}")
        elif four >= 0.5:
            parts.insert(0, f"usually 4+ {suit}")
        else:
            parts.insert(0, f"artificial, {suit} not promised")
            alert = True
    elif call % 5 == 4 and call < PASS:
        if entry.get("bal", 1) < 0.5:
            parts.append("strong, any shape")
            alert = True                       # not the standard balanced notrump
        else:
            parts.append("balanced")
    if call == DOUBLE:
        parts.insert(0, "penalty/values")
    return ", ".join(parts), alert


def team_meaning(team, systems, calls: list[int], call: int) -> tuple[str, bool]:
    """`meaning` for a team: Creole's call is explained in the system it was told to bid."""
    if team.systems:
        return disclose.explain(creole.corpus(systems[0]), calls, call)
    return meaning(getattr(team.bid, "id", ""), calls, call)


# ------------------------------------------------------------------ card play

def play_model(model_id: str | None):
    models = engine.PLAY_MODELS
    if not models:
        raise ApiError("no card-play model is loaded")
    mid = model_id or engine.default_play_model()
    if mid not in models:
        raise ApiError(f"unknown play model {mid!r}; known: {', '.join(models)}")
    return mid, models[mid]


def trick_seats(played: list[int], leader: int, trump: int) -> tuple[list[int], int]:
    """Seat that played each card (from the trick rules), and the seat on turn now.
    ``trump`` in card order S H D C, 4 = notrump."""
    seats, turn = [], leader
    for i, card in enumerate(played):
        seats.append(turn)
        if i % 4 == 3:
            turn = (turn + 1 + trick_best(played[i - 3:i + 1], trump)) % 4
        else:
            turn = (turn + 1) % 4
    return seats, turn


def fill_owners(known: dict[int, int], need: dict[int, int], voids: dict[int, set],
                seed: int) -> np.ndarray:
    """52 owners: ``known`` card->seat, the rest dealt to hidden seats (``need`` counts),
    avoiding suits a seat showed out of. Only the play engine's bookkeeping reads these."""
    free = [c for c in range(52) if c not in known]
    rng = np.random.default_rng(seed)
    for attempt in range(200):
        order = rng.permutation(free).tolist()
        owners = np.full(52, -1, dtype=np.int64)
        for c, s in known.items():
            owners[c] = s
        left = dict(need)
        ok = True
        # most constrained seats first
        for card in sorted(order, key=lambda c: -sum(c // 13 in voids.get(s, ()) for s in left)):
            options = [s for s, k in left.items() if k and (attempt >= 100 or card // 13 not in voids.get(s, ()))]
            if not options:
                ok = False
                break
            s = options[int(rng.integers(len(options)))]
            owners[card] = s
            left[s] -= 1
        if ok:
            return owners
    raise ApiError("could not place the unseen cards consistently with the play so far")


def api_card(bot, *, seat: int, hand: list[int], dummy: list[int] | None, played: list[int],
             calls: list[int], dealer: int, vul: tuple[bool, bool],
             search: bool | None = None, systems: tuple[int, int] = DEFAULT_SYSTEMS):
    """(card, [(card, prob), ...]) for the card this seat owes (dummy's when declarer asks).

    The position is rebuilt from what this seat sees, then `engine.choose_card` picks,
    as for /table: search per engine.CONFIG unless ``search`` says otherwise; the
    probabilities are the plain net's, for context. The search never reads the
    filled-in hidden hands: it samples its own layouts from what this seat can see.
    Deterministic: the search is seeded by that view (see below) and never cut by the clock.
    ``systems``: (this seat's side, the opponents') bidding systems, for card play V4's belief net."""
    check_auction(calls)
    contract = playbots.contract_from_calls(calls, dealer)
    if contract is None:
        raise ApiError("the auction was passed out: there is no play")
    declarer = contract["declarer"]
    dummy_seat = (declarer + 2) % 4
    leader = (declarer + 1) % 4
    if len(set(played)) != len(played):
        raise ApiError("'played' repeats a card")
    if len(played) >= 52:
        raise ApiError("all 52 cards are already played")
    seats, turn = trick_seats(played, leader, int(contract["trump"]))
    if turn != seat and not (seat == declarer and turn == dummy_seat):
        raise ApiError(f"it is {SEATS[turn]}'s card, not {SEATS[seat]}'s "
                       f"(declarer {SEATS[declarer]}, {len(played)} cards played)")
    if seat == dummy_seat:
        raise ApiError("dummy is never asked: declarer plays dummy's cards")
    if played and dummy is None:
        raise ApiError("'dummy' is required once the opening lead is made")

    known = {c: seat for c in hand}
    if dummy is not None and played:
        for c in dummy:
            if c in known:
                raise ApiError("'hand' and 'dummy' share a card")
            known[c] = dummy_seat
    voids: dict[int, set] = {}
    for i, (card, who) in enumerate(zip(played, seats)):
        if card in known and known[card] != who:
            raise ApiError(f"{card_name(card)} was played by {SEATS[who]} but belongs to "
                           f"{SEATS[known[card]]}")
        known[card] = who
        start = i - i % 4
        if i % 4 and card // 13 != played[start] // 13:
            voids.setdefault(who, set()).add(played[start] // 13)
    count = {s: sum(1 for w in known.values() if w == s) for s in range(4)}
    if any(k > 13 for k in count.values()):
        raise ApiError("a seat holds more than 13 cards")
    need = {s: 13 - count[s] for s in range(4) if 13 - count[s] > 0}
    # The seed is the position as this seat sees it, with seats counted from this seat:
    # the same position gets the same card, and so does the whole deal turned round the
    # table. The board number and the seat names stay out of it on purpose.
    view = (sorted(hand), sorted(dummy) if dummy is not None and played else [], played, calls,
            (dealer - seat) % 4, (vul[seat % 2], vul[1 - seat % 2]))
    seed = int(hashlib.sha256(repr(view).encode()).hexdigest()[:8], 16)
    owners = fill_owners(known, need, voids, seed)

    game = {"owners": owners, "calls": list(calls), "dealer": dealer, "synthetic": False,
            "trump": int(contract["trump"]), "declarer": declarer, "level": int(contract["level"]),
            "doubled": int(contract["doubled"]), "vul_ns": vul[0], "vul_ew": vul[1],
            "played": list(played), "bench_dd": None}
    c = playbots.contracts_of(game)
    batch = playbots.batch_of(game, c)
    if int(batch.to_play()[0]) != turn:
        raise ApiError("internal: play engine disagrees about whose turn it is")
    token = playpimc.SYSTEMS.set(systems)
    try:
        return engine.choose_card(bot, c, batch, search, seed=seed)
    finally:
        playpimc.SYSTEMS.reset(token)


# ------------------------------------------------------------------ routes

def checkpoints() -> dict[str, dict[str, str]]:
    """Each served team's weight files: they name the exact nets behind `version`."""
    return {tid: {k: m[k] for k in ("bid", "play") if k in m} for tid, m in teams.MANIFEST.items()}


def error(message: str, code: int = 400):
    return jsonify(error=message), code


BRILL_ORIGIN = "*"


def register(app):
    @app.after_request
    def allow_brill_origin(resp):
        """Brill's daily-event page calls /apis/brill from its own origin in the browser
        (plain GETs, no pre-flight). Only that origin may read the answers."""
        if request.path.startswith("/apis/brill"):
            resp.headers["Access-Control-Allow-Origin"] = BRILL_ORIGIN
        return resp

    @app.get("/apis/bbo.php")
    def api_bbo():
        """robot.php: ``h`` is the auction, then (once it is over) the cards played, all joined
        by ``-`` (``...-4h-p-p-p-H9``). A call is answered ``<r type="bid" .../>``, a card
        ``<r type="play" card="HJ"/>``. As at a table, only what ``pov`` can see is read: its
        own hand, dummy once the lead is down, and the history. When dummy is on turn the
        declarer is asked (``pov`` = declarer); ``pov`` = dummy is answered the same way."""
        a = request.args
        try:
            pov = parse_seat(a.get("pov", ""), "pov")
            dealer = parse_seat(a.get("d", ""), "d")
            vul = parse_vul(a.get("v", "-"))
            tokens = [t for t in a.get("h", "").strip().split("-") if t]
            calls, played = [], []
            for t in tokens:
                is_card = len(t) == 2 and t[0].upper() in SUITS and t[1].upper() in RANKS
                if is_card:
                    played.append(parse_card(t))
                elif played:
                    raise ApiError(f"call {t!r} after the play began")
                else:
                    calls.append(parse_call(t))
            st = check_auction(calls)
            if played and not st.ended:
                raise ApiError("cards in 'h' before the auction is over")
            if not st.ended:
                if (dealer + len(calls)) % 4 != pov:
                    raise ApiError(f"it is {SEATS[(dealer + len(calls)) % 4]}'s call, not {SEATS[pov]}'s")
                hand = parse_hand(a.get("nesw"[pov], ""), "nesw"[pov])
                team = brill_team(a)
                if team is not None:
                    bitmap = np.zeros(52, dtype=np.float32)
                    bitmap[hand] = 1.0
                    systems = parse_systems(a, True) if team.systems else None
                    call, _ = teams.team_call(team, bitmap, calls, dealer, vul, systems)
                    mid = team.id
                    text, _alert = team_meaning(team, systems, calls, call)
                else:
                    mid, bot = bid_model(a.get("model"))
                    call, _ = api_call(bot, hand, calls, dealer, vul)
                    text, _alert = meaning(mid, calls, call)
                answer = f'<r type="bid" bid="{bid_token(call, "bbo")}" meaning={quoteattr(text)}/>'
            else:
                contract = playbots.contract_from_calls(calls, dealer)
                if contract is None:
                    raise ApiError("the auction was passed out: there is no play")
                declarer = contract["declarer"]
                dummy_seat = (declarer + 2) % 4
                seat = declarer if pov == dummy_seat else pov
                hand = parse_hand(a.get("nesw"[seat], ""), "nesw"[seat])
                dummy = None
                if played:
                    other = declarer if seat == dummy_seat else dummy_seat
                    dummy = parse_hand(a.get("nesw"[other], ""), "nesw"[other])
                team = brill_team(a)
                if team is not None:
                    mid, bot = team.id, team.play
                else:
                    mid, bot = play_model(a.get("play_model"))
                extra = {"systems": parse_systems(a, True)} if team is not None and team.systems else {}
                card, _ = api_card(bot, seat=seat, hand=hand, dummy=dummy, played=played,
                                   calls=calls, dealer=dealer, vul=vul, **extra)
                answer = f'<r type="play" card="{card_name(card)}"/>'
        except ApiError as exc:
            body = f'<?xml version="1.0" encoding="UTF-8"?>\n<sc_bm error={quoteattr(str(exc))}/>\n'
            return Response(body, status=400, mimetype="text/xml")
        attrs = " ".join(f"{k}={quoteattr(a.get(k, ''))}" for k in ("pov", "d", "v", "n", "s", "e", "w", "h"))
        body = (f'<?xml version="1.0" encoding="UTF-8"?>\n<sc_bm {attrs} o="" bm="n" ac="n" rc="0" '
                f'c="n" model={quoteattr(mid)}>\n  {answer}\n</sc_bm>\n')
        return Response(body, mimetype="text/xml")

    @app.get("/")
    @app.get("/apis/brill")
    @app.get("/apis/brill/")
    def api_brill_root():
        return jsonify(ok=True, api="Brill Seat Robot API (BEN-compatible)", version=VERSION,
                       checkpoints=checkpoints(),
                       models=list(teams.MANIFEST), default_model=teams.default_team(),
                       bid_models=list(engine.BID_MODELS), play_models=list(engine.PLAY_MODELS),
                       endpoints=["/apis/brill/bid", "/apis/brill/lead", "/apis/brill/play"],
                       playsSystems=list(OUR_SYSTEMS), readsSystems=list(READ_SYSTEMS), cardings=CARDINGS,
                       creoleSystems=list(CREOLE_SYSTEMS),
                       defaults=SYSTEM_DEFAULTS)

    @app.get("/health")
    def health():
        return jsonify(ok=True, version=VERSION, checkpoints=checkpoints())

    def brill_team(a):
        """The team `model` (or `model_id`) names, or the default team; None: the single models
        (a checkpoint `model`, or a `play_model` with no `model`)."""
        mid = a.get("model") or a.get("model_id")
        if mid in teams.MANIFEST:
            return teams.get(mid)
        if mid is None and not a.get("play_model") and teams.default_team():
            return teams.get(teams.default_team())
        if a.get("model_id"):
            raise ApiError(f"unknown model_id {mid!r}; known: {', '.join(teams.MANIFEST)}")
        return None

    def brill_common(a):
        seat = parse_seat(a.get("seat", ""), "seat")
        dealer = parse_seat(a.get("dealer", ""), "dealer")
        if "hand" not in a:
            raise ApiError("Missing 'hand' parameter")
        if "ctx" not in a:
            raise ApiError("Missing 'ctx' parameter")
        hand = parse_hand(a.get("hand", ""))
        vul = parse_vul(a.get("vul", ""))
        calls = brill_calls(a.get("ctx", ""))
        return seat, dealer, hand, vul, calls

    @app.get("/apis/brill/bid")
    def api_brill_bid():
        try:
            seat, dealer, hand, vul, calls = brill_common(request.args)
            if (dealer + len(calls)) % 4 != seat:
                raise ApiError(f"seat {SEATS[seat]} disagrees with dealer + ctx "
                               f"({SEATS[(dealer + len(calls)) % 4]} is to call)")
            team = brill_team(request.args)
            # read by Creole only; the other bidding nets read none (but a bad name is still a 400)
            systems = parse_systems(request.args, team is not None and team.systems)
            if team is not None:
                if check_auction(calls).ended:
                    raise ApiError("the auction is already over")
                bitmap = np.zeros(52, dtype=np.float32)
                bitmap[hand] = 1.0
                call, top = teams.team_call(team, bitmap, calls, dealer, vul, systems)
                text, alert = team_meaning(team, systems, calls, call)
                mid = team.id
            else:
                mid, bot = bid_model(request.args.get("model"))
                call, top = api_call(bot, hand, calls, dealer, vul)
                text, alert = meaning(mid, calls, call)
        except ApiError as exc:
            return error(str(exc))
        return jsonify(bid=bid_token(call, "brill"), alert=alert, explanation=text,
                       candidates=[{"bid": bid_token(c, "brill"), "score": round(p, 4)} for c, p in top],
                       model=mid)

    def brill_card(lead: bool):
        a = request.args
        try:
            seat, dealer, hand, vul, calls = brill_common(a)
            played_text = "" if lead else a.get("played", "")
            if len(played_text) % 2:
                raise ApiError("'played' must be two-character cards (SA, H7, ...)")
            played = [parse_card(played_text[i:i + 2]) for i in range(0, len(played_text), 2)]
            if lead and a.get("played"):
                raise ApiError("/lead is for the opening lead; use /play once a card is down")
            if not lead and not played:
                raise ApiError("/play needs 'played'; the opening lead is /lead")
            dummy = parse_hand(a["dummy"], "dummy") if a.get("dummy") else None
            team = brill_team(a)
            if team is not None:
                mid, bot = team.id, team.play
            else:
                mid, bot = play_model(a.get("play_model"))
            systems = parse_systems(a, team is not None and team.systems)
            if team is not None and team.system is not None and (a.get("ourSystem") or "").upper() != "PIDGIN:VIENNA":
                systems = (team.system, systems[1])     # PIDGIN:OWN (or none) = the team's own system
            card, top = api_card(bot, seat=seat, hand=hand, dummy=dummy, played=played,
                                 calls=calls, dealer=dealer, vul=vul, systems=systems)
        except ApiError as exc:
            return error(str(exc))
        return jsonify(card=card_name(card), model=mid,
                       candidates=[{"card": card_name(c), "score": round(p, 4)} for c, p in top])

    @app.get("/apis/brill/lead")
    def api_brill_lead():
        return brill_card(lead=True)

    @app.get("/apis/brill/play")
    def api_brill_play():
        return brill_card(lead=False)
