# chess-anti-engine
A Python/PyTorch self-play training loop for a transformer chess model that trains primarily vs Stockfish ("anti-engine" style). Production uses the compact LC0 `lc0_1858` policy encoding (the legacy AlphaZero-style 4672 space remains supported for old shards/checkpoints).

## Status: how close is this to a self-improving pipeline?
The core **self-improving loop is working end-to-end**:
1) generate games (`selfplay`) using MCTS + the current network vs Stockfish
2) write positions into a replay buffer
3) train the network with a step budget derived from ingested positions
4) repeat for N outer iterations, checkpointing along the way

It also includes several spec-critical stabilizers:
- compact LC0 `lc0_1858` policy encoding in production (+ legal-move masking); legacy `az_4672` import/conversion paths retained
- soft-target losses for Stockfish WDL + MultiPV-derived soft policy targets
- adaptive Stockfish difficulty PID controller (including the allowed WDL regret)
- opening diversification: optional opening book (`.bin` / `.pgn` / `.pgn.zip`) and/or random-start plies
- AlphaZero/LC0-style temperature sampling from MCTS visits, with optional linear decay schedule
- ONNX export + parity smoke test

Evaluation and experiment tooling (see `docs/eval_protocol.md` for the full
protocol and staged screening criteria):
- `scripts/arena_standard.py` — standardized paired-opening arena with
  pentanomial Elo + CI, JSONL result log (matched_sims / matched_time)
- `scripts/build_audit_set.py` + `scripts/audit_targets.py` — frozen
  deep-Stockfish audit set and a direct target-quality scorer (expected
  deep-SF regret per phase/source; WDL Brier/ECE)
- `scripts/probe_policy_targets.py`, `scripts/retarget_retrain.py` — replay
  target diagnostics and offline SF-target retuning (sparse MultiPV labels)
- flag-gated, default-off research bets (enable by overriding the flag in a
  copy of the production config): dynamic board-relation attention bias,
  soft-policy ablation, sparse SF-policy CE, volatility-aware Gumbel search

Production uses `v2_threats` input planes (175 planes). The server implements
manifests, worker version checks and quotas; inspect the current implementation
before treating an old roadmap item as missing.

See [development](docs/development.md) for setup and validation,
[experiment navigation](docs/experiments/README.md) for prior results, and
[project guidance](CLAUDE.md) for agent instructions. `docs/archive/future_ideas.md` preserves
dated proposals rather than current deployment instructions.

See [toolchain entry points](docs/toolchains.md) and [branch lifecycle](docs/branch_lifecycle.md) for development and production adoption.
See [search and encode paths](docs/search_and_encode_paths.md) for the map of every search driver and encoder and the plan to consolidate them.
See [simple self-play RL loop](docs/simple_rl_loop.md) for the generation-by-generation collect / train / arena driver.

## Setup

Development and CI use the committed lock on Linux x86-64 / Python 3.13:

```bash
uv sync --locked --extra dev --extra cpu
. .venv/bin/activate
```

Use `--extra cu130` in place of `--extra cpu` for the CUDA development profile.
See [development](docs/development.md) for the uv version, platform scope, updates
and validation. Create this environment in a fresh worktree when jobs are live.

Ordinary package installs (without the development lock):
- UCI engine only: `pip install ".[match]"` — see [install and verify](docs/install.md)
- trainer/tune machine: `pip install -e ".[server]"` (same as `.[train,tune,server]`)
- worker/client machine: `pip install -e ".[client]"` (alias `.[worker]`)

## Quickstart: single-trial run (selfplay + train loop, no PBT)
You must point at a Stockfish binary. `--mode train` runs a single trial through the same distributed selfplay pipeline as tune mode, but without population-based hyperparameter search — one worker process, no population search, no exploits.

```bash
python -m chess_anti_engine.run \
  --mode train \
  --stockfish-path /path/to/stockfish \
  --iterations 10
```

Outputs:
- checkpoints: `--work-dir` (default `runs/`)
- tensorboard logs: `<work_dir>/tb`

## Quickstart: YAML config
`run.py` does a two-pass parse so YAML provides defaults and CLI overrides them.

1) Copy and edit `configs/default.yaml` (at minimum set `stockfish.path`).
2) Run:

```bash
python -m chess_anti_engine.run --config configs/default.yaml --mode train
```

## Ray Tune harness (PBT / GPBT search)
`--mode tune` adds population-based training on top of the same distributed pipeline. The production config `configs/pbt2_small.yaml` uses GPBT-pairwise by default.

```bash
python -m chess_anti_engine.run \
  --config configs/default.yaml \
  --mode tune \
  --num-samples 8
```

## Managing a long training run
`scripts/train.sh` is a thin wrapper around `chess_anti_engine.run --mode tune` that tracks a PID file, collects stdout to `/tmp/chess_training.log`, and cleans up Ray workers on stop.

```bash
./scripts/train.sh start | stop | restart | status | log
```

Override the config with `TRAIN_CONFIG=configs/other.yaml ./scripts/train.sh start`.

**Graceful pause before a restart.** `python3 scripts/graceful_restart.py` creates `pause.txt` in the tune dir so each active trial finishes its current iteration before holding. Useful when you want to restart PBT without orphaning mid-iteration trials.

**Salvage: warm-start fresh trials from past checkpoints.** When a PBT run has regressed or you want to rebase on an earlier high-water-mark checkpoint, export a salvage pool (top-N trials' `trainer.pt` + `pid_state.json` + replay shards) and restart pointing at it:

```bash
./scripts/train.sh salvage-export --top-n 3           # → data/salvage/<run>_<ts>/
./scripts/train.sh salvage-restart data/salvage_iter37 # stop + start pointing at pool
```

`salvage-restart` defaults to restoring the donor PID state and full trainer state while keeping the GPBT-sampled LR. Flip with `--no-pid`, `--no-optimizer`, `--reinit-volatility`, `--donor-config`. The pool seeds each fresh trial once at startup; past that point it plays no role in training.

## Opening diversification
In YAML:
- `selfplay.opening_book_path`: path to `.bin` (polyglot), `.pgn`, or `.pgn.zip` / `.zip`
- `selfplay.random_start_plies`: play N random legal half-moves from startpos

Example (Stockfish official book): set `opening_book_path` to `2moves_v2.pgn.zip`.

## Temperature schedule (LC0-ish)
By default, the YAML config uses a simple LC0-like linear decay:
- start at `temperature=1.0`
- start decaying at move 20 over 60 moves
- clamp at `temperature_endgame=0.6`

Knobs:
- `selfplay.temperature`
- `selfplay.temperature_decay_start_move`
- `selfplay.temperature_decay_moves`
- `selfplay.temperature_endgame`

## Distributed pipeline (server + trainer + many workers)
This repo supports a simple server/client setup:
- the **trainer** (Ray Tune trainable) trains continuously by ingesting uploaded selfplay shards from disk and publishes the latest model
- the **HTTP server** serves the latest model + opening book and accepts shard uploads
- many **workers** run selfplay locally vs Stockfish and upload shards back

### Install
On the server/trainer machine:
```bash
pip install -e ".[train,server]"
```
On worker machines:
```bash
pip install -e ".[worker]"
```

### 1) Create upload users
The upload endpoint uses HTTP Basic auth (username/password) backed by `server/users.json`.

```bash
python -m chess_anti_engine.server.manage_users --users-db server/users.json add alice
```

### 2) Run the trainer
Use `scripts/train.sh` to drive the Ray Tune trainable (see *Operations* above for full CLI). The trainable watches the server inbox for `*.npz` shards, trains, and publishes:
- `server/publish/latest_model.pt`
- `server/publish/manifest.json`

### 3) Run the HTTP server
```bash
python -m chess_anti_engine.server.run_server \
  --server-root server \
  --host 0.0.0.0 \
  --port 45453
```

### 4) Run a worker
Workers poll the manifest, download the latest model (and opening book if advertised), generate selfplay, and upload shards.
By default, workers use the server-provided `recommended_worker` settings so volunteers usually don’t need to set any MCTS/SF strength knobs.
The project server is intended to control **Stockfish nodes/MultiPV and MCTS simulations** to keep the training distribution consistent.
The main local throughput knobs a volunteer can set are:
- `--device cpu|cuda`
- `--sf-workers N` to use more local Stockfish subprocesses/CPU cores
- number of worker processes via `python -m chess_anti_engine.worker_pool --workers N ...`
- `--auto-tune` only adjusts `games_per_batch` inside one worker process

> **Transport.** The worker sends HTTP Basic credentials on every request, and the
> manifest it trusts for the model checkpoint's sha256 travels the same connection. So
> a worker **refuses to start** against a remote `http://` URL: an on-path attacker
> could take a reusable credential and swap the checkpoint it authenticates, together.
> Use `https://` (terminate TLS at a reverse proxy — the server does not do it itself).
> Loopback is exempt, so a server on the same machine needs nothing.
>
> On a LAN you control and do not want to put a certificate on, pass
> `--allow-cleartext-http` to every worker command below and use the `http://HOST:45453`
> form. It is an explicit override, not a default, because it is a real exposure on any
> network you do not physically control:
>
> ```bash
> python -m chess_anti_engine.worker \
>   --server-url http://SERVER_HOST:45453 \
>   --username alice \
>   --stockfish-path /path/to/stockfish \
>   --allow-cleartext-http
> ```
>
> (Equivalently `allow_cleartext_http: true` in `worker.yaml` — it must be a real
> boolean; the quoted string `"true"` is refused rather than guessed at.)

```bash
python -m chess_anti_engine.worker \
  --server-url https://SERVER_HOST \
  --username alice \
  --stockfish-path /path/to/stockfish

# Or: download Stockfish from the server (if published in the manifest)
python -m chess_anti_engine.worker \
  --server-url https://SERVER_HOST \
  --username alice \
  --stockfish-from-server

# Optional: allow self-update from a server-published wheel
# (If the server blocks this worker as too old, the worker will fetch /v1/update_info to find the wheel.)
python -m chess_anti_engine.worker \
  --server-url https://SERVER_HOST \
  --username alice \
  --stockfish-from-server \
  --self-update

# Same idea, shorter aliases:
python -m chess_anti_engine.worker \
  --server-url https://SERVER_HOST \
  --username alice \
  --binaries \
  --update

# Optional: calibrate once, then future runs reuse <work_dir>/worker.yaml
python -m chess_anti_engine.worker \
  --server-url https://SERVER_HOST \
  --username alice \
  --stockfish-path /path/to/stockfish \
  --calibrate

# Optional: continuously auto-tune games_per_batch (throughput only)
python -m chess_anti_engine.worker \
  --server-url https://SERVER_HOST \
  --username alice \
  --stockfish-path /path/to/stockfish \
  --sf-workers 4 \
  --auto-tune

# Or: launch multiple worker processes from one machine
python -m chess_anti_engine.worker_pool \
  --workers 4 \
  --pool-work-dir worker_pool \
  --server-url https://SERVER_HOST \
  --username alice \
  --binaries \
  --update

# If you omit --trial-id, the server assigns each worker process to a trial automatically.
# Current policy is simple sticky lease balancing by active worker count.
# The pool also shares one cache directory across child workers so models/books/binaries
# are downloaded once and reused safely.

# By default, the worker writes <work_dir>/worker.yaml and stores the password there.
# Opt out with:
#   --no-save-config
#   --no-save-password
python -m chess_anti_engine.worker --help | grep save

# Debug only: override server-managed strength knobs (not recommended)
# Requires an explicit env var:
#   CHESS_ANTI_ENGINE_DEBUG_OVERRIDES=1
python -m chess_anti_engine.worker --help | grep allow-overrides
```

Notes:
- Workers can now optionally pull Stockfish from the server with `--stockfish-from-server` / `--binaries` if it is published in the manifest.
- Worker self-update from a published wheel is optional via `--self-update` / `--update`.
- `worker_pool` is a thin launcher for multiple normal workers and forwards worker flags like `--update`, `--binaries`, `--device`, and `--sf-workers` to each child.
- Worker installs do not need TensorBoard or pytest; `pip install -e ".[worker]"` is intended to be the lightweight client path.
- Server-side moderation can be done by disabling a user: `manage_users disable alice`.
- Invalid shard uploads are quarantined under `server/quarantine/invalid/` (and the server returns HTTP 200 with `rejected=true` so workers don’t retry forever).
- `server/publish/manifest.json` includes `recommended_worker` settings and (if configured) `opening_book.sha256` so workers refresh cached books when they change.

## Run tests
```bash
python scripts/validate.py cpu
```
