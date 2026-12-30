"""Creole: one joint net bids any of 33 bidding systems; a system-aware belief net + PIMC plays the cards.

Bidding: the Creole joint net (a causal transformer over the board's events, 29M parameters) is told the
bidding system of its own side and of the opponents and picks a call greedily.
Card play: the m2 belief net (the card play V4 belief net retrained on all 33 systems) gives every hidden
card's owner, PIMC solves the drawn layouts (playpimc.py), and the joint net's card head breaks ties
among PIMC-equal cards, where card play V4 asks card play V3.

Systems are ids into SYSTEM_IDS (the trainer's registry, append-only). Ids 0-3 are card play V4's
belief-net slots, so `playpimc.SYSTEMS` carries both: (our side's system, the opponents' system),
relative to the seat on turn. The table sets it per game; the Brill API per request.

`scripts/export_creole.py` writes the two weight files this module loads (docs/creole.md).
"""
from __future__ import annotations

import functools
import json
import math
import os
import threading

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from emergent import playpimc
from emergent.beliefbatch import E, IN_DIM, N_ACT, W, build
from emergent.deck import N_CALLS

# ------------------------------------------------------------------ systems

# The trainer's system registry, in id order. Rows of the joint net's system embeddings and the m2
# belief net's one-hots; a last row/slot past these means "unknown".
SYSTEM_IDS = [
    "VieNNa", "SAYC", "2/1", "wb5", "gib_bbo",
    "brl_fsp", "brl_sl", "D75", "e2b", "E46", "E49B", "E28", "ep_21gf", "ep_sayc", "ep_acol", "ep_wj", "ep_prec",
    "ep_gib", "ep_wb5", "ep_ben", "hi3_lo", "hi52k",
    "ep_robo-sayc", "ep_shark-sayc", "ep_qplus-21gf", "ep_ben-21gf", "ep_gib-21gf", "ep_lia-21gf", "ep_meadowlark",
    "ep_ben-ucbc", "ep_wbridge5-21gf", "ep_bluechip-sayc", "ep_brill",
]
ID = {n: i for i, n in enumerate(SYSTEM_IDS)}
N_SYS = len(SYSTEM_IDS)

# What the table offers: families, each with its dialects (registry name, label); the first is the
# family's default. Research systems (brl_fsp, D75, ...) are not offered.
FAMILIES = [
    ("2/1 GF", [("gib_bbo", "GIB / BBO"), ("2/1", "BEN 2/1"), ("ep_21gf", "EPBot 2/1"), ("ep_gib", "EPBot GIB"),
                ("ep_gib-21gf", "EPBot GIB 2/1"), ("ep_ben-21gf", "EPBot BEN 2/1"), ("ep_lia-21gf", "EPBot Lia 2/1"),
                ("ep_qplus-21gf", "EPBot Q-Plus 2/1"), ("ep_wbridge5-21gf", "EPBot WBridge5 2/1"),
                ("ep_brill", "EPBot Brill")]),
    ("SAYC", [("SAYC", "SAYC"), ("ep_sayc", "EPBot SAYC"), ("ep_ben", "EPBot BEN SAYC"),
              ("ep_wb5", "EPBot WBridge5 SAYC"), ("ep_robo-sayc", "EPBot Robo SAYC"),
              ("ep_shark-sayc", "EPBot Shark SAYC"), ("ep_bluechip-sayc", "EPBot Blue Chip SAYC"),
              ("ep_meadowlark", "EPBot Meadowlark")]),
    ("VieNNa", [("VieNNa", "VieNNa")]),
    ("Acol", [("ep_acol", "EPBot Acol")]),
    ("Polish Club", [("ep_wj", "EPBot WJ")]),
    ("Precision", [("ep_prec", "EPBot Precision")]),
    ("UCBC", [("ep_ben-ucbc", "EPBot BEN UCBC")]),
    ("WBridge5", [("wb5", "WBridge5")]),
]
DEFAULT_SYSTEM = "VieNNa"            # a fresh Creole table; each family's own default is its first dialect
OFFERED = {name: fam for fam, ds in FAMILIES for name, _ in ds}


def family_of(name: str) -> str:
    return OFFERED[name]


def label_of(name: str) -> str:
    fam = OFFERED[name]
    dl = dict(next(ds for f, ds in FAMILIES if f == fam))[name]
    return fam if dl == fam else f"{fam} · {dl}"


CORPUS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "corpus_creole")
NO_CORPUS = {"format": 2, "calls": {}}


@functools.lru_cache(maxsize=None)
def corpus(system: int) -> dict:
    """What each call of `system` shows (disclose.py), read on the system's first request; an empty
    table for a research system that has none."""
    name = SYSTEM_IDS[system]
    path = (os.path.join(os.path.dirname(CORPUS_DIR), "corpus_brl_fsp.json") if name == "brl_fsp"     # BRL's own
            else os.path.join(CORPUS_DIR, name.replace("/", "_") + ".json"))
    if not os.path.exists(path):
        return NO_CORPUS
    with open(path) as fh:
        return json.load(fh)


def catalog() -> list[dict]:
    """The families and dialects for the page."""
    return [{"family": f, "dialects": [{"id": n, "label": dl} for n, dl in ds]} for f, ds in FAMILIES]


# ------------------------------------------------------------------ joint net (inference copy of the trainer's)

OWN, DUMMY, CTX, PLAYED, CUR, US, THERM, BEATS = 0, 52, 104, 135, 343, 551, 596, 1220
STRAIN = CTX + 19
N_CARD_F = 1 + 1 + 4 + 4 + 12 + 1 + 1
SUIT = torch.arange(52) // 13
TRUMP_OF_STRAIN = torch.tensor([3, 2, 1, 0])
assert BEATS + 52 == IN_DIM


def card_feats(x):
    M = x.shape[0]
    strain = x[:, STRAIN:STRAIN + 5]
    trump_suit = (strain[:, :4] * TRUMP_OF_STRAIN).sum(-1) + 4 * (strain[:, :4].sum(-1) == 0)
    is_trump = (SUIT == trump_suit[:, None]).to(x.dtype)
    return torch.cat([x[:, OWN:OWN + 52, None], x[:, DUMMY:DUMMY + 52, None],
                      x[:, PLAYED:CUR].reshape(M, 4, 52).transpose(1, 2), x[:, CUR:US].reshape(M, 4, 52).transpose(1, 2),
                      x[:, THERM:BEATS].reshape(M, 12, 52).transpose(1, 2), x[:, BEATS:BEATS + 52, None],
                      is_trump[..., None]], -1)


class Attn(nn.Module):
    def __init__(self, d, heads, causal):
        super().__init__()
        self.h, self.causal = heads, causal
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, z):
        N, T, D = z.shape
        q, k, v = self.qkv(z).view(N, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal and T > 1)
        return self.o(y.transpose(1, 2).reshape(N, T, D))


class Block(nn.Module):
    def __init__(self, d, heads, causal):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attn(d, heads, causal)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, z):
        z = z + self.attn(self.ln1(z))
        return z + self.mlp(self.ln2(z))


class JointNet(nn.Module):
    """The policy part of the trainer's JointNet2: calls 0..37, then cards at 38 + card."""

    def __init__(self, d_model, n_layers, n_heads, card_dim, card_layers, n_systems):
        super().__init__()
        d, dc, dh = d_model, card_dim, 64
        self.inp = nn.Linear(IN_DIM, d)
        self.tok, self.who, self.pos = nn.Embedding(N_ACT + 1, d), nn.Embedding(5, d), nn.Embedding(E, d)
        self.sys_us, self.sys_them = nn.Embedding(n_systems, d), nn.Embedding(n_systems, d)
        self.core = nn.ModuleList(Block(d, n_heads, causal=True) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d)
        self.card_id, self.card_in, self.card_ctx = nn.Embedding(52, dc), nn.Linear(N_CARD_F, dc), nn.Linear(d, dc)
        self.card_enc = nn.ModuleList(Block(dc, 4, causal=False) for _ in range(card_layers))
        self.card_ln = nn.LayerNorm(dc)
        self.query, self.key = nn.Linear(d, dh), nn.Linear(dc, dh)
        self.call = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 38))

    def policy_at(self, x, prev_ev, prev_rel, sys, k, card):
        """Logits (90,) at step k of one viewer's sequence (x (T,IN_DIM)); `card`: the viewer picks a card there."""
        T = k + 1
        z = (self.inp(x[None, :T].float()) + self.tok(prev_ev[None, :T]) + self.who(prev_rel[None, :T])
             + self.pos(torch.arange(T)) + (self.sys_us(sys[0]) + self.sys_them(sys[1]))[None, None])
        for blk in self.core:
            z = blk(z)
        h = self.ln(z[0, k])
        out = torch.full((N_ACT,), -1e9)
        out[:38] = self.call(h)
        if card:
            xs = x[k].float()[None]
            c = self.card_in(card_feats(xs)) + self.card_id.weight + self.card_ctx(h[None])[:, None]
            for blk in self.card_enc:
                c = blk(c)
            key = self.key(self.card_ln(c))
            out[38:] = torch.einsum("md,mkd->mk", self.query(h[None]), key)[0] / math.sqrt(key.shape[-1])
        return out


def load_joint(path):
    st = torch.load(path, map_location="cpu", weights_only=True)
    a = st["args"]
    net = JointNet(a["d_model"], a["n_layers"], a["n_heads"], a["card_dim"], a["card_layers"], N_SYS + 1)
    net.load_state_dict(st["net"])
    return net.eval()


def sys_pair(viewer_side_us: bool):
    """(sys_ns, sys_ew) from playpimc.SYSTEMS, which is relative to the seat on turn."""
    us, them = playpimc.SYSTEMS.get()
    return (us, them) if viewer_side_us else (them, us)


def pick(net, d, k, view, card):
    """Masked logits at step k for viewer `view` of board dict d (the trainer's match.pick_actions)."""
    b = build(d)
    r = view
    out = net.policy_at(b["x"][r], b["prev_ev"][r], b["prev_rel"][r], b["sys"][r], k, card)
    return out.masked_fill(~b["legal"][r, k], -1e9)


def board(owner, dealer, vns, vew, calls, n_calls, cards, con, seat):
    us, them = playpimc.SYSTEMS.get()
    ns, ew = (us, them) if seat % 2 == 0 else (them, us)
    d = dict(owner=owner[None], dealer=torch.tensor([dealer]), vul_ns=torch.tensor([bool(vns)]),
             vul_ew=torch.tensor([bool(vew)]), calls=calls[None], n_calls=torch.tensor([n_calls]),
             cards=cards[None], score_ns=torch.zeros(1), sys_ns=torch.tensor([ns]), sys_ew=torch.tensor([ew]))
    for key in ("declarer", "level", "strain", "doubled"):
        d[key] = torch.tensor([-1 if con is None else int(con[key])])
    return d


def filled_owner(hand, seat):
    """52 owners: `hand` (52 bits) at `seat`, the other 39 cards dealt round the other seats. The net reads
    only the seat's own cards, so any count-consistent fill gives the same call."""
    hand = np.asarray(hand).astype(bool)
    owner = np.empty(52, dtype=np.int64)
    owner[hand] = seat
    others = [(seat + i) % 4 for i in (1, 2, 3)]
    owner[~hand] = np.repeat(others, 13)
    return torch.as_tensor(owner)


class CreoleBidBot:
    """Bids with the Creole joint net, in the systems `playpimc.SYSTEMS` names. Greedy, like the trainer."""

    family = "creole"
    doubles = redouble = True
    final_only = False

    def __init__(self, path):
        self.net = load_joint(path)
        self.lock = threading.Lock()
        self.info = "Creole joint net: told both sides' bidding systems · policy only"

    @torch.no_grad()
    def decide(self, hand, calls, dealer, vul, legal):
        n = len(calls)
        seat = (dealer + n) % 4
        hand = np.asarray(hand).reshape(-1)[:52]
        if n >= W - 1:                     # the net's window is full: pass
            probs = [0.0] * N_CALLS
            probs[35] = 1.0
            return {"policy": probs, "q": None, "pick": 35}
        c = torch.full((W,), -1, dtype=torch.long)
        c[:n] = torch.tensor(calls, dtype=torch.long)
        c[n] = 35                          # placeholder in the slot being decided
        d = board(filled_owner(hand, seat), dealer, vul[0], vul[1], c, n + 1,
                  torch.full((52,), -1, dtype=torch.long), None, seat)
        with self.lock:
            logits = pick(self.net, d, n, seat, card=False)[:N_CALLS]
        logits = logits.masked_fill(~torch.tensor(legal[:N_CALLS]), -torch.inf)
        probs = torch.softmax(logits, -1)
        return {"policy": probs.tolist(), "q": None, "pick": int(probs.argmax())}

    def view(self, game, legal):
        dealer, vul = game.get("dealer", 0), game.get("vul", (False, False))
        seat = (dealer + len(game["calls"])) % 4
        d = self.decide(game["bitmaps"][seat], game["calls"], dealer, vul, legal)
        return {"primary": "policy", "q": None, "policy": d["policy"], "pick": d["pick"], "input": None,
                "heads": None}


@torch.no_grad()
def joint_card_logits(net, contracts, batch) -> torch.Tensor:
    """Full (52,) masked card logits from the joint net's card head at `batch`."""
    c = contracts
    t = batch.t
    seat = int(batch.to_play()[0])
    decl = int(c.declarer[0])
    view = decl if seat == (decl + 2) % 4 else seat
    owner = c.owner[0].long()
    hold = (owner == seat) & batch.unplayed[0]
    cards = torch.full((52,), -1, dtype=torch.long)
    cards[:t] = batch.history[0, :t]
    cards[t] = int(hold.float().argmax())
    calls = torch.where(c.calls[0] < 38, c.calls[0], -1)
    calls = F.pad(calls, (0, max(0, W - len(calls))), value=-1)[:W]
    nc = int(c.n_calls[0])
    trump = int(c.trump[0])
    con = {"declarer": decl, "level": int(c.level[0]), "strain": playpimc.TRUMP_OF_STRAIN.index(trump),
           "doubled": int(c.doubled[0])}
    d = board(owner, int(c.dealer[0]), c.vul_ns[0], c.vul_ew[0], calls, nc, cards, con, view)
    return pick(net, d, nc + t, view, card=True)[38:]


@torch.no_grad()
def joint_card(net, contracts, batch):
    """The joint net's card at `batch` (the trainer's match.play_view + pick_actions)."""
    return int(joint_card_logits(net, contracts, batch).argmax())


# ------------------------------------------------------------------ m2 belief + card play

N_PLAY = 7                      # the trainer's play styles; slot 7 = unknown
PTOK = (0, N_PLAY)              # (our side: card play V3.2 style, the opponents: unknown), as in the lab runs
STATE_DIM = IN_DIM + playpimc.AUC_DIM + 2 * (N_SYS + 1) + 2 * (N_PLAY + 1)


class MultiBelief(nn.Module):
    def __init__(self, d, blocks, h):
        super().__init__()
        self.core = playpimc.GLUMLP(STATE_DIM, d, blocks, h)
        self.belief = nn.Linear(d, 208)

    def forward(self, s):
        return self.belief(self.core(s)).view(-1, 52, 4)


def load_belief(path):
    st = torch.load(path, map_location="cpu", weights_only=True)
    c = st["cfg"]
    net = MultiBelief(c["width"], c["blocks"], c["hidden"])
    net.load_state_dict(st["net"])
    return net.eval()


@torch.no_grad()
def belief(net, bd, hist, nxt, ctrl):
    """(52, 4) owner probabilities from `ctrl`'s view (seats counted from ctrl)."""
    tt = bd.tensors(hist, nxt)
    b = build(tt)
    b.update(playpimc.aux_feats(tt, b))
    k = bd.nc + len(hist)
    us, them = b["sys"][ctrl].tolist()
    oh = lambda i, n: F.one_hot(torch.tensor(i), n).float()
    s = torch.cat([b["x"][ctrl, k].float(), b["auc"][ctrl, k], oh(us, N_SYS + 1), oh(them, N_SYS + 1),
                   oh(PTOK[0], N_PLAY + 1), oh(PTOK[1], N_PLAY + 1)], -1)[None]
    logits = net(s)
    m = playpimc.masked_belief(logits.view(1, 1, 52, 4), b["lead_out"][ctrl:ctrl + 1, k:k + 1],
                               b["dummy_rel"][ctrl:ctrl + 1])
    return m[0, 0].softmax(-1)


class CreolePlayBot(playpimc.PimcPlayBot):
    """Card play: m2 belief + PIMC, the joint net's card head breaking ties."""

    def __init__(self, path, joint):
        self.net = load_belief(path)
        self.joint = joint                 # a CreoleBidBot: its net's card head
        self.tie = None
        self.lock = threading.Lock()

    def belief(self, bd, hist, nxt, ctrl):
        return belief(self.net, bd, hist, nxt, ctrl)

    def tiebreak(self, contracts, batch, search, seed):
        with self.joint.lock:
            return joint_card(self.joint.net, contracts, batch)

    def card_logits(self, contracts, batch):
        with self.joint.lock:
            return joint_card_logits(self.joint.net, contracts, batch)
