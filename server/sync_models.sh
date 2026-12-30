#!/usr/bin/env bash
# Copy the latest snapshots from the lab (~/code/bridge/lab) into models/.
#
#   ./sync_models.sh          # then ./deploy.sh
#
# The net classes come from ../training (this repo); only weights are copied.
set -euo pipefail
SRC="${SRC:-$HOME/code/bridge/lab}"
cd "$(dirname "$0")"

echo "==> teaching rules (the /table rule-of-thumb card) from $SRC/experiments/teaching_D"
mkdir -p emergent/teaching
cp "$SRC/experiments/teaching_D/situations.py" "$SRC/experiments/teaching_D/rules.json" emergent/teaching/

echo "==> snapshots"
copy_ck() {  # copy_ck <checkpoint> <name>: actor weights only, no critic
  python3 - "$1" "models/$2" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
ck.pop("critic", None)
torch.save(ck, sys.argv[2])
print(f"   {sys.argv[2]}  step {ck.get('step')}")
PY
}
copy() { copy_ck "$SRC/runs/$1" "$2"; }   # copy <run>/<file> <name>, from the lab
copy E46_brlstyle_league_l1.0_40k/ckpt_step40000.pt E46_s40k.pt   # +0.89 IMP/board vs E28 s50k

echo "==> bidding snapshots from this repo's runs/ (the light-opening runs)"
PUBLIC=${PUBLIC:-$(cd .. && pwd)}
copy_ck "$PUBLIC/runs/box_pull/g_s2o_hi/3/ckpt_step60000.pt" hi3_s60k.pt          # +0.35 vs D, light openings
copy_ck "$PUBLIC/runs/exp_20260930/g_s2o_hi3_lo/ckpt_step28000.pt" lo_s28k.pt     # light-opening penalty

copy brl_opponent/mix_ben/ckpt_step20000.pt pidginv3_1_bid_s20000.pt   # Pidgin V3.1 (docs/pidgin_v3_1.md)

echo "==> belief net for the bidding search (emergent/bidsearch.py): float16, no system head"
BELIEF=${BELIEF:-$SRC/experiments/belief_multi/runs/r2/last.pt}
python3 - "$BELIEF" models/belief_r2.pt <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
torch.save({"net": {k: v.half() for k, v in ck["net"].items() if not k.startswith("sys_head")},
            "d": ck["args"]["d"], "layers": ck["args"]["layers"],
            "n_sys": ck["net"]["sys_head.weight"].shape[0] // 2, "step": ck["step"],
            "source": sys.argv[1]}, sys.argv[2])
print(f"   {sys.argv[2]}  step {ck['step']}")
PY

echo "==> card play V2 (emergent/playdmc.py): one copy of the shared net, float32"
DMC=${DMC:-$SRC/runs/douzero_play/deploy/run6_avg5_36-38k.pt}
python3 - "$DMC" models/play_run6_s36-38k.pt <<'PY'
import sys, torch
from emergent import playdmc
torch.save(playdmc.slim(torch.load(sys.argv[1], map_location="cpu", weights_only=False)), sys.argv[2])
print(f"   {sys.argv[2]}  from {sys.argv[1]}")
PY

# Card play V3 (docs/card_play.md): run18_branch_leads step 4000, already in the server format
# (lab/experiments/ranking/cardnets/to_server.py cut its 208 oracle input columns).
cp "$SRC/runs/ranking/ship/play_run18_s4000.pt" models/play_run18_s4000.pt
echo "   models/play_run18_s4000.pt"

echo "==> /bench analysis (frozen copies of ../tools)"
cp "$PUBLIC/tools/weakspots.py" "$PUBLIC/tools/simplicity.py" emergent/analysis/

echo "==> card play desk"
copy play_E48_wideleagueH/last.pt play_E48_wideleagueH.pt  # +0.33 IMP/board over league E
copy play_E48_leagueE/last.pt play_E48_leagueE.pt   # +6.03 IMP/board over random
# The frozen benchmark: its auctions come with real dd_tricks, so /play can show a
# board the E48 numbers were actually measured on. 4 MB; the page reads the first
# PLAY_BENCH_LIMIT rows (4000 by default).
cp "$SRC/data/play/bench_100k.npz" models/bench_100k.npz
python3 -c "import json;print('   models/play_models.json:', [m['id'] for m in json.load(open('models/play_models.json'))])"

# models/corpus_<id>.json ("what this call meant") is built offline, not copied here:
#   python selfplay.py CKPT selfplay.npz 1000000       # dealer North, no vul, greedy self-play
#   python corpus.py selfplay.npz models/corpus_<id>.json 200 8
# For the standard line (emergent/disclose.py: BRL and Pidgin V3.1 bidding):
#   python selfplay_served.py <id> selfplay.npz 1000000
#   python disclosure.py selfplay.npz models/corpus_<id>.json
# Creole has one table per bidding system (2/1 -> 2_1.json), here and in the creole repo:
#   python creole_tables.py [SYSTEM ...]
# The scripts live in lab/experiments/explain/.
