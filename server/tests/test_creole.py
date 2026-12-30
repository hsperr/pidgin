"""Creole at the table: its bidding system (family -> dialect) is picked on the bots line and told to the nets.

    python3 -m pytest -q tests/test_creole.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from emergent import server, creole, disclose, playpimc, teams  # noqa: E402

RESEARCH = {"brl_fsp", "brl_sl", "D75", "e2b", "E46", "E49B", "E28", "hi3_lo", "hi52k"}


@pytest.fixture(scope="module")
def client():
    server.create_app()
    if "Creole" not in teams.available():
        pytest.skip("Creole weights are not in server/models (scripts/export_creole.py)")
    return server.app.test_client()


def test_the_offered_systems():
    offered = [n for _, ds in creole.FAMILIES for n, _ in ds]
    assert len(offered) == len(set(offered)) == len(creole.SYSTEM_IDS) - len(RESEARCH)
    assert set(offered) | RESEARCH == set(creole.SYSTEM_IDS)
    defaults = {f: ds[0][0] for f, ds in creole.FAMILIES}
    assert defaults["2/1 GF"] == "gib_bbo" and creole.DEFAULT_SYSTEM == "VieNNa" and defaults["SAYC"] == "SAYC"
    assert creole.label_of("ep_acol") == "Acol · EPBot Acol" and creole.label_of("VieNNa") == "VieNNa"


def test_the_call_follows_the_system(client):
    bot = teams.get("Creole").bid
    hand = np.zeros(52, dtype=np.float32)
    for c in ("SA", "SQ", "S5", "HK", "HJ", "H4", "DQ", "D8", "D5", "D3", "CA", "C9", "C2"):
        hand["SHDC".index(c[0]) * 13 + "AKQJT98765432".index(c[1])] = 1          # 16 HCP, 3-3-4-3
    legal = [True] * 36 + [False, False]

    def call(system):
        token = playpimc.SYSTEMS.set((creole.ID[system],) * 2)
        try:
            return bot.decide(hand, [], 0, (False, False), legal)["pick"]
        finally:
            playpimc.SYSTEMS.reset(token)
    assert call("gib_bbo") == 4                    # 1NT: 15-17
    assert call("ep_acol") != 4                    # Acol's 1NT is 12-14


def test_hidden_cards_do_not_change_the_call():
    import torch
    bot = teams.get("Creole").bid if "Creole" in teams.MANIFEST and "Creole" in teams.available() else None
    if bot is None:
        pytest.skip("no Creole weights")
    rng = np.random.default_rng(3)
    owner = rng.permutation(np.repeat(np.arange(4), 13))
    calls = [0, 35]                        # North 1C, East pass: South (seat 2) to call
    seat = 2
    c = torch.full((creole.W,), -1, dtype=torch.long)
    c[:2] = torch.tensor(calls)
    c[2] = 35
    out = []
    for own in (torch.as_tensor(owner), creole.filled_owner(owner == seat, seat)):
        d = creole.board(own, 0, False, False, c, 3, torch.full((52,), -1, dtype=torch.long), None, seat)
        out.append(creole.pick(bot.net, d, 2, seat, card=False))
    assert torch.equal(out[0], out[1])


def test_brill_api_takes_every_creole_system(client, monkeypatch):
    """Creole on the Brill API: ourSystem / theirSystem take all 33 registry names (any case) and the
    Brill names (21GF-GIB = 2/1); the other teams still take only theirs."""
    from tests.test_apis import deal, hand_text
    seen = []
    for cls, meth in ((creole.CreoleBidBot, "decide"), (creole.CreolePlayBot, "choose_card")):
        real = getattr(cls, meth)

        def spy(self, *a, _real=real, **k):
            seen.append(playpimc.SYSTEMS.get())
            return _real(self, *a, **k)
        monkeypatch.setattr(cls, meth, spy)
    h = deal(3)
    bid = {"seat": "N", "dealer": "N", "vul": "None", "ctx": "", "hand": hand_text(h[0]), "model_id": "Creole"}
    lead = {"seat": "E", "dealer": "N", "vul": "None", "ctx": "1C------", "hand": hand_text(h[1]),
            "model_id": "Creole"}
    for q in (bid, lead):
        seen.clear()
        for ours, theirs in (("21GF-GIB", "SAYC"), ("ep_acol", "EP_PREC"), (None, None)):
            sy = {k: v for k, v in (("ourSystem", ours), ("theirSystem", theirs)) if v}
            r = client.get(f"/apis/brill/{'bid' if q is bid else 'lead'}", query_string={**q, **sy})
            assert r.status_code == 200, r.json
        assert seen == [(playpimc.TWO_OVER_ONE, playpimc.SAYC), (creole.ID["ep_acol"], creole.ID["ep_prec"]),
                        (playpimc.VIENNA, playpimc.TWO_OVER_ONE)]
    assert client.get("/apis/brill/bid", query_string={**bid, "ourSystem": "nope"}).status_code == 400
    assert client.get("/apis/brill/bid", query_string={**bid, "model_id": "PidginV4",
                                                       "ourSystem": "ep_acol"}).status_code == 400
    assert "EP_ACOL" in client.get("/apis/brill/").json["creoleSystems"]


def test_brill_bid_explains_the_call_in_our_system(client):
    """The line is the one of ourSystem; a system without a table says nothing, in the same format."""
    q = {"seat": "S", "dealer": "N", "vul": "None", "ctx": "1N--", "hand": "32.KQ954.J843.72", "model_id": "Creole"}
    r = client.get("/apis/brill/bid", query_string={**q, "ourSystem": "2/1"}).json
    assert r["bid"] == "2D" and r["alert"] and "ART" in r["explanation"] and "4+ !H" in r["explanation"], r
    r = client.get("/apis/brill/bid", query_string={**q, "ourSystem": "D75"}).json
    assert (r["explanation"], r["alert"]) == (disclose.NOTHING, False)


def test_every_offered_system_has_a_table():
    line = lambda system, call: disclose.explain(creole.corpus(creole.ID[system]), [], call)
    for system in creole.OFFERED:
        for call in (0, 4, 7):                         # 1C, 1NT, 2H
            assert line(system, call)[0] != disclose.NOTHING, (system, call)
    assert line("ep_prec", 0)[1] and "HCP=16+" in line("ep_prec", 0)[0] and not line("SAYC", 0)[1]
    assert "HCP=12-14" in line("ep_acol", 4)[0] and "HCP=15-17" in line("SAYC", 4)[0]
    assert "H=5+" in line("VieNNa", 7)[0]              # Creole opens it with five, Pidgin with six
    assert line("brl_fsp", 0)[1]
    assert line("ep_wj", 0)[1] and "NAT" not in line("ep_wj", 0)[0]      # Polish club: can be short
