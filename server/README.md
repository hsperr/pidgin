# Pidgin server

This Flask app serves the Pidgin bridge bots to other programs' tables. It has no web pages.

| Path | What it does |
|---|---|
| `/` or `/apis/brill/` | The server's `version`, the served teams (`models`) and each team's weight files (`checkpoints`). |
| `/health` | `version` and `checkpoints` only. |
| `/apis/brill/bid`, `/lead`, `/play` | The stateless Brill Seat Robot API. |
| `/apis/bbo.php` | The BBO robot API. |

`version` is `__version__` in `emergent/__init__.py`; raise it with every change to what the bots answer.

## Run from the repository root

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m pip install -r server/requirements.txt
scripts/get_models.sh
scripts/serve.sh
```

Then `curl http://127.0.0.1:8787/`. `scripts/get_models.sh` downloads released weights from Hugging Face into `server/models/`; it requires network access. Set `PORT=8080` before `scripts/serve.sh` to use another port. The model classes live in `training/`; the server uses that code when it loads the weights.

For a container, run these commands from the repository root after downloading the weights:

```bash
docker build -f server/Dockerfile -t pidgin-brill .
docker run --rm -p 8080:8080 pidgin-brill
curl http://localhost:8080/apis/brill/
```

## Use a bot through the Brill API

The API is stateless: each request includes the acting seat's hand, dealer, vulnerability, and auction. Card-play requests also include the played cards and dummy's hand once dummy is visible. A successful bid request returns JSON with `bid`, `candidates`, `explanation`, and `model`; a play request returns `card`, `candidates`, and `model`. Invalid positions return HTTP 400 with an `error` field.

The `model` parameter selects a complete team for `/bid`, `/lead`, and `/play`:

| Public team ID | Bidding | Card play |
|---|---|---|
| `PidginV1` | Pidgin V1 bidding model | Pidgin V1 card-play model with search |
| `PidginV2` | Pidgin V2 bidding model with search | Pidgin card play V2, no search |
| `PidginV3.1` | Pidgin V3.1 bidding model, no bidding search | Pidgin card play V2, no search |
| `BRL` | External BRL bidding baseline | Pidgin card play V2, no search |

`name` and `label` in `models/teams.json` describe a team to readers; the APIs use the ID.

These IDs are listed at `/apis/brill/`. The internal weight filenames are recorded in `models/teams.json` and described in [Serving](../docs/serving.md). A Brill or BBO request without `model` is answered by the `PidginV3.2` team, bidding and card play (`BRILL_DEFAULT_MODEL` picks another team). The BBO endpoint `/apis/bbo.php` takes `model=<team>` too. A checkpoint `model`, or a `play_model` without `model`, still selects single nets. Specify `model` when comparing teams so the result is unambiguous.

For example, ask Pidgin V1 to bid from North on a new auction:

```bash
curl -G 'http://127.0.0.1:8787/apis/brill/bid' \
  --data-urlencode 'model=PidginV1' \
  --data-urlencode 'seat=N' --data-urlencode 'dealer=N' \
  --data-urlencode 'vul=None' --data-urlencode 'ctx=' \
  --data-urlencode 'hand=AKQJ.T98.765.432'
```

`ctx` contains two-character calls from the dealer (`1S--2H` means 1♠, pass, 2♥); the API also accepts dash-separated calls such as `1S-P-2H`. Card-play requests use `/apis/brill/lead` before the opening lead and `/apis/brill/play` afterward; `played` is a string of suit-rank pairs such as `H7HQ`. See the [Brill Seat Robot API specification](https://brill.aalborgdata.dk/seat-api.html) for the full request format. The BBO-compatible endpoint is `/apis/bbo.php`; see `emergent/apis.py` for its accepted parameters.

### Bid explanations

For `BRL` and the teams that bid with Pidgin V3.1 (`PidginV3.1`, `PidginV3.2`, `PidginV4`; the VieNNa system), `explanation` is one line in the [draft standard for bid explanations](https://brill.aalborgdata.dk/explanation-standard.html): ranges for the whole hand, then a short text for people.

```
S=1+,H=1-6,D=0-6,C=0-6,HCP=1-13,Total=1-14,ART :: Artificial, any shape, 1-13 HCP
```

The ranges come from 1,000,000 self-play deals with mixed vulnerability, and hold the middle 98% of the hands that made the call. `alert` is true for artificial calls, openings that can be short in the suit, a natural 2C opening, a 2NT that shows a suit, a 1NT or 2NT that is often unbalanced and strong, and a Pass that can be a strong hand. In an auction too rare to measure, the line repeats the ranges of the bidder's previous call, or `0+` everywhere, without a text or an alert. `emergent/disclose.py` writes the line; `sync_models.sh` shows how to build its table.

`Creole` sends the same line, measured per bidding system: the table is the one of `ourSystem`, in `models/corpus_creole/`, measured on the auctions of EPBot (the `ep_*` systems and `gib_bbo`), of Creole itself, or of both (`source` in the table). `brl_fsp` uses BRL's table. A research system without a table gets `0+` everywhere and no text.

## Models and deployment

`models/teams.json` maps public team IDs to weights and search choices. `models/models.json` and `models/play_models.json` list single nets that `model=<id>` and `play_model=<id>` can name; entries with missing files are skipped. Weight filenames and checkpoint IDs stay as they are because the manifests and APIs use them; use public team names when describing behavior to readers.

`server/deploy.sh` ships the app to a configured Linux host and restarts its systemd service. Set `DEPLOY_HOST=user@host` or put it in the ignored `server/.deploy.env`, then run `server/deploy.sh` from the repository root. It requires every manifest weight and the bidding belief model. The host's nginx and systemd configuration lives outside this repository.

A team loads on first use and stays loaded. On a small host, set `PIDGIN_TEAMS` (comma-separated team IDs, for example `PIDGIN_TEAMS=Creole`) in the systemd unit's environment: only those teams are served, and the first one answers requests that name no model. Measured on a Mac after one Brill API board: Creole alone 945 MB RSS; Creole, PidginV4 and BRL 1,409 MB.

For implementation details, start with `emergent/apis.py` (bot APIs), `emergent/teams.py` (teams) and `emergent/engine.py` (model choices and search).
