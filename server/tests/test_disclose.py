"""What /bid says about its calls: BRL and VieNNa (Pidgin V3.1 bidding) in the standard line.

    python3 -m pytest -q tests/test_disclose.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from emergent import apis, bidbots, disclose, engine, server  # noqa: E402

VALUE = r"\d+(-\d+|\+)?"
LINE = re.compile(rf"S={VALUE},H={VALUE},D={VALUE},C={VALUE},HCP={VALUE},Total={VALUE}"
                  r"(,NAT|,ART|,BAL)*( :: [^:]+)?")
TABLES = ["brl_fsp", "pidginv3_1_bid_s20000"]


@pytest.fixture(scope="module")
def client():
    server.create_app()
    return server.app.test_client()


def ask(client, model, hand, ctx=""):
    seat = "NESW"[len(ctx) // 2 % 4]
    r = client.get("/apis/brill/bid", query_string={
        "model": model, "seat": seat, "dealer": "N", "vul": "None", "ctx": ctx, "hand": hand})
    assert r.status_code == 200, r.json
    return r.json


@pytest.mark.parametrize("hand,bid", [
    ("9765.T85.J62.J42", "1C"), ("K765.QT85.62.J42", "1C"), ("K765.AKQT85.62.4", "1C"),
    ("KQ5.AKT8.A62.Q74", "--")])
def test_brl_openings_are_alerted(client, hand, bid):
    r = ask(client, "BRL", hand)
    assert (r["bid"], r["alert"]) == (bid, True)
    assert "natural" not in r["explanation"].lower()
    assert ("ART" in r["explanation"]) == (bid == "1C")


def test_vienna_openings(client):
    one_club = ask(client, "PidginV3.1", "A65.K85.62.AKJ42")
    assert one_club["bid"] == "1C" and not one_club["alert"] and "NAT" in one_club["explanation"]


@pytest.mark.parametrize("model_id", TABLES)
def test_every_line_is_in_the_format(client, model_id):
    table = bidbots.corpus(model_id)
    names = {apis.call_token(c): c for c in range(38)}
    for key, entries in table["calls"].items():
        calls = [names[t] for t in key.split("-")] if key else []
        for name in entries:
            text, alert = disclose.explain(table, calls, names[name])
            assert LINE.fullmatch(text), (key, name, text)
            assert len(text) <= 300 and isinstance(alert, bool)
            assert "ART" not in text or alert


def test_a_rare_auction_keeps_what_the_bidder_showed():
    e = {"S": [0, 5], "H": [5, 8], "D": [0, 6], "C": [0, 6], "hcp": [11, 17], "total": [12, 19],
         "four": [0, 1, 0, 0], "bal": 0.3, "weak": 0.0, "suit": [1, 1, 1, 0.3]}
    table = {"calls": {"": {"1H": e}}}
    shown = "S=0-5,H=5+,D=0-6,C=0-6,HCP=11-17,Total=12-19"
    assert disclose.explain(table, [2, 35, 5, 35], 12) == (shown, False)
    assert disclose.explain(table, [2], 36) == (disclose.NOTHING, False)


def test_2nt_that_shows_a_suit_is_artificial():
    e = {"S": [1, 5], "H": [4, 6], "D": [1, 4], "C": [1, 4], "hcp": [11, 21], "total": [11, 21],
         "four": [0.2, 0.99, 0.3, 0.3], "bal": 0.8, "weak": 0.0}
    text, alert = disclose.explain({"calls": {"1H-P": {"2NT": e}}}, [2, 35], 9)
    assert alert and text.endswith(",ART :: Artificial, usually 4+ !H, 11-21 HCP")
