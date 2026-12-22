# Development

Shared project constraints are in [CLAUDE.md](../CLAUDE.md). This page covers local
setup and verification; [operations](operations.md) covers an existing live run.

## Environment and commands

Use standard, GIL-enabled Python 3.13 for development and CI, with a current patch
release. `.python-version` is the shared version selector. Install the uv version
specified by `tool.uv.required-version` in `pyproject.toml` (currently 0.12.10), then
create the locked CPU development environment in a fresh worktree:

```bash
uv sync --locked --extra dev --extra cpu
. .venv/bin/activate
```

The `dev` extra supplies the server, training, tuning, ONNX and test dependencies.
`uv.lock` records their complete resolved dependency graph and wheel hashes;
`--locked` fails if the project requirements and lock disagree. CI uses the same
command. The lock targets Linux x86-64 with Python 3.13, our development/CI platform.
Other platforms and older workers retain the ordinary package installation path,
such as `python -m pip install -e '.[worker]'`; those installs do not use this lock.
Build dependencies are constrained in `pyproject.toml`, and native sources, headers
and build flags participate in uv's build cache key.

Use a separate checkout/environment for each accelerator or native build variant:
editable installations share the checkout's in-place extensions. Avoid syncing an
environment or rebuilding extensions used by active jobs. After activating, use
`python` directly (or `uv run --no-sync`) so a later command cannot silently resync
away the selected extras.

The package's older Python floor is retained for existing workers; it is not the
recommended development interpreter. Python 3.14 needs separate dependency work:
the pinned NumPy 2.2.6 and Zarr 2's Numcodecs 0.15.1 have no CPython 3.14 wheels.
The July 2026 experiment in the [historical ledger](experiment_ledger.md) tested
**free-threaded** 3.14, which additionally lacked compatible Ray and project native
extensions. Its failure does not rule out a newer standard Python interpreter.

An interpreter upgrade requires a fresh environment and native-extension rebuild.
Exercise checkpoint restoration and Ray in disposable state before moving an existing
run; pickled runtime state and compiled artifacts are not an interpreter migration
contract. Changing the development default does not migrate running jobs.

For CUDA development on the RTX 5090, replace `--extra cpu` with `--extra cu130`.
These extras are mutually exclusive in uv and select the official PyTorch index
explicitly. Generic dependencies still come from PyPI. CI checks the installed Torch
variant as well. This follows [uv's PyTorch integration](https://docs.astral.sh/uv/guides/integration/pytorch/).

To update a dependency, change its constraint if pinned, run
`uv lock --upgrade-package PACKAGE`, sync the relevant profile with `--locked`, and
validate the affected paths. Commit the lock with the change. A broad `uv lock
--upgrade` is an intentional dependency upgrade, not a routine setup step. The weekly
lint canary starts from the lock and deliberately upgrades its selected tools outside
it; a canary result is not evidence that the locked environment changed.

Validate Torch upgrades in a separate environment with model/loss/optimizer tests and
an actual GPU forward/backward and compiled-inference check. Existing AOT packages and
compiled caches are version-specific; rebuild and validate them before production adopts
a different Torch build. Installing a candidate does not upgrade a running process.

From the repository root:

```bash
python -m pytest tests/test_param_count.py       # example focused CPU check
python scripts/validate.py cpu                  # ordinary CI suite, GPU hidden
python scripts/validate.py capped               # worker tests preserve the local cap
./scripts/lint.sh tests/test_param_count.py      # focused static feedback
python scripts/validate.py lint                 # same whole-repo gate as CI
```

`scripts/lint.sh` gives CI's result only from CI's environment: basedpyright reads
the installed packages' types, and a different torch or numpy both adds findings and
hides real ones. To lint a worktree exactly as CI does, without touching any shared
environment:

```bash
# once per machine (and after uv.lock changes): the locked lint environment, outside every checkout
UV_PROJECT_ENVIRONMENT="$LINT_VENV_DIR" uv sync --locked --extra dev --extra cpu --no-install-project
# once per worktree (and after .c/.h changes): basedpyright cannot resolve an unbuilt extension
"$LINT_VENV_DIR/bin/python" setup.py build_ext --inplace
CAE_LINT_VENV="$LINT_VENV_DIR" ./scripts/lint.sh        # bare: whole repo, judge by exit code
```

`LINT_VENV_DIR` is any directory outside the checkout. With `CAE_LINT_VENV` set,
`lint.sh` takes ruff, basedpyright and vulture from that environment and points
basedpyright at its interpreter; unset, it uses the checkout's `.venv`, else `PATH`.
Its first line states the interpreter and torch version it used, and it warns when
that torch is not the one `pyproject.toml` pins. The extensions built this way carry
the lint interpreter's ABI tag and sit beside any built for the test interpreter.

`tests/conftest.py` caps torch at two threads by default. The terminal summary reports
the regime, including under `-q`. Use `CAE_TEST_THREADS=auto` only on a dedicated
runner or during a confirmed pause with no competing work; an explicit thread count
is also supported. Invalid values retain the cap. In CI YAML, quote string values.

`tests/conftest.py` also hides the GPU by default: it sets `CUDA_VISIBLE_DEVICES=""`
before anything can initialise CUDA, overriding a non-empty value, unless
`CAE_TEST_GPU=1` is set. Hiding is not enough under a CUDA torch build on WSL2: the
first CPU `backward()` still opens `/dev/dxg`, and a GPU job's guard treats that as
holding the GPU. So on a host with `/dev/dxg`, pytest **refuses to start under a CUDA
torch build** (exit 4) unless `CAE_TEST_ALLOW_CUDA_BUILD=1` (or `CAE_TEST_GPU=1`) is
set. Use either override only when no GPU job is running. Beside a GPU job, run the
suite with the CPU build, the locked lint/CI environment
(`"$LINT_VENV_DIR/bin/python" -m pytest`). The torch build and the GPU regime are the
session's first lines; the summary also says whether the process opened `/dev/dxg`
(the controller process only: under xdist the workers are not checked).

`validate.py cpu` spreads the suite across `pytest-xdist` processes when the thread
setting is `auto`, as in CI, and stays in one process under the default cap. Override
with `--workers N` or `CAE_TEST_WORKERS`. Files are the unit of distribution, so a
test may share state with its own file but not with another.
Each xdist worker gets one compute thread, so `CAE_TEST_THREADS=auto` starts one
process per core: keep it for stopped-training windows.

A test file that starts processes, uses signals or asserts on live threads is
routed by `tests/conftest.py` to a second, one-process phase, reported in
`cpu-serial.xml`. That is most of the suite's time, so parallelism mainly helps
the pure-computation files.

CI runs the CPU suite as parallel jobs: `validate.py cpu --shard K/N` runs both
phases on the test files of shard K only. Every selected `test_*.py`/`*_test.py`
under `tests/` belongs to exactly one shard. `tests/ci_file_durations.json` (measured
seconds per file and phase) balances the shards and sizes a scoped run; a file it
does not list is still assigned, at the median. Regenerate it from the uploaded
`cpu-test-results-shard-*` artifacts with `python scripts/ci_file_durations.py <dir>...`
when the shards drift apart, using only full-suite runs (a push to `main`): a scoped
run uploads timings for part of the suite. The required `test` check is a final job
that fails unless every shard passed.

On a pull request, CI runs only the test files the change can affect. The change
set is the PR's merge commit diffed against its first parent; a HEAD that is not a
two-parent merge, a push build or any git failure runs everything. Two rules decide,
and a test file that either rule finds unaffected is skipped:

- `scripts/test_impact.py` builds a static map of the tree on every run: imports
  anywhere in a file (lazy ones included), repository modules and files named in
  string literals (`python -m chess_anti_engine.x`, `scripts/foo.sh`,
  `_fake_engine.py`), and directories a file reads by name or walks from its
  `__file__` or lists with `git ls-files`. `python -m pkg` also reaches
  `pkg/__main__.py`, and every test depends on what its `conftest.py` imports. A test
  file runs when it changed or when anything it reaches changed, followed
  transitively; a change under `docs/` or to a top-level `*.md` reaches only the
  files that read it, including those that read the whole checkout. Its module docstring lists the approximations.
  Anything it cannot follow runs everything: `.github/`, build and dependency
  files, C sources, configs and data, non-Python files under the source
  directories, any `conftest.py`, `tests/serial_phase.py`, `tests/__init__.py`,
  `scripts/validate.py` and `scripts/test_impact.py`.
- The older script-only rule skips script-only test files. A script-only file names
  an existing `scripts/` module (`scripts.X`, `from scripts import X`, or an
  `X.py`/`X.sh` file name) and never mentions `chess_anti_engine`. Files that read
  `docs/`, `tests/` or a top-level `*.md`, or that scan `scripts/`, never count as
  script-only. It applies only when every changed path is a top-level
  `scripts/*.py`/`*.sh`, a `tests/test_*.py`, something under `docs/`, or a top-level
  `*.md`. A script-only file still runs when it changed, or when a script or test
  file it references changed, followed transitively; any quoted script or test name
  counts as a reference, so dynamic imports are followed too.

CI's `classify` job runs `validate.py cpu --plan`, which needs only the standard
library. It prints whether the run is scoped, how many test files it selected, the
shard count and a digest of the selection. A scoped run gets one more shard (at most
10) only while that shortens the predicted longest shard by more than
`SHARD_SETUP_SECONDS`, and none once the longest fits `SCOPED_SHARD_TARGET_SECONDS`,
so a small change occupies fewer runners and waits less behind other runs; the whole
suite always gets 10. Each shard recomputes the selection with `--expect-scope
DIGEST` and fails without running anything when its digest differs from the plan's;
a shard left with no file passes without starting pytest. If planning fails, the 10
shards fall back to the script-only rule alone, as before planning existed. A scoped
run skips the gate's check that the serial phase ran tests somewhere, since a
selection may hold no serial file. Every push to `main`, and "Run workflow" on any
branch, runs the whole suite: a dependency the map misses shows up there.

A few slow test files run on a pull request only when it touches them directly
(`MAIN_ONLY_TESTS` in `scripts/validate.py`): when it changes the file itself, a source
file the test imports or names, a package those imports execute, or what its
`conftest.py` imports. A directory the test reads does not count, and neither does a
file under `docs/` or a top-level `*.md`. For a test that starts the engine as a
subprocess, only the entry point it names is direct, not the modules the engine
runs. Otherwise they run only in the full suite on `main`, so a break that only they
would catch shows up after the merge. A push run on `main` is never cancelled once it
started; a newer merge only replaces one still waiting, so during a burst of merges the
run in progress finishes and then the newest merge runs. A pull request whose change
the map refuses runs them like everything else, and `--changed-vs` skips them locally the same way.
Each entry needs a record of catching almost nothing on pull requests; the comment
above the list gives the evidence the current entries were picked on.

Locally, nothing is skipped unless you pass `--changed-vs REF`, which compares
against the merge base with REF and also counts uncommitted and untracked files.
`python scripts/validate.py cpu --plan --changed-vs REF` prints whether CI would scope
the run, how many test files it would select and on how many shards; the summary on
stderr gives the reason.
`validate.py` decides once and hands pytest the list of files to skip through
`CAE_DESELECT_LIST`; a missing or unreadable list skips nothing.

The shared validator prints the interpreter, Torch build, requested thread count,
native backend, elapsed time and failing command. Test suites print their 20 slowest
phases and write per-test JUnit timings/results to `artifacts/validation/<suite>.xml`.
Use `--report-dir PATH` to retain a comparison run separately; the default replaces
the previous report for that suite. CI uploads these reports even when tests fail.
Compare runs with the same thread count and compiler-cache conditions before claiming
a speedup. CPU suites hide GPUs even in a CUDA
environment; `--require-cpu-wheel` additionally verifies CI's actual dependency variant.
Each test invocation owns a temporary compilation cache, so it neither consumes nor
modifies live worker artifacts. Compiler jobs are limited to one. On Linux, validation
defaults to `/usr/bin/c++` rather than a newer compiler shadowing it on `PATH`; an
explicit `CXX` is respected and reported. A custom compiler still needs a compatible
C++ runtime. Native builds and Python dependencies alone do not establish that pairing.
The `capped` suite always uses two threads, including when CI inherits `auto`, and
checks the cap after in-process worker tests. Direct pytest retains its permissive
thread-setting aliases; the validator accepts a positive count or `auto`.

The PEXT suite needs a separate checkout built with `CFLAGS=-mbmi2`:

```bash
CFLAGS=-mbmi2 uv sync --locked --extra dev --extra cpu
. .venv/bin/activate
python scripts/validate.py pext
```

The validator checks native freshness and the actual backend before pytest; it never
rebuilds an extension while another process may be using it. Keep the same `CFLAGS`
on later syncs of that checkout. CI covers both the portable magic build and this
PEXT build. Both local and CI lint run `scripts/lint.sh`, including vulture.

## Runtime upgrade smokes

Run these explicitly when qualifying Python, Torch or Ray changes, after budgeting
resources alongside existing work:

```bash
python scripts/runtime_smoke.py ray --report /tmp/deepfin-ray-smoke.json
# In the CUDA profile, with available GPU capacity:
python scripts/runtime_smoke.py gpu --report /tmp/deepfin-gpu-smoke.json
```

The Ray check starts its own disposable one-CPU, zero-GPU local cluster, restores a
persisted Tuner and continues a checkpoint. The GPU check uses a tiny project model
for BF16 backward, fused AdamW, model/optimizer roundtrip and compiled/eager parity.
Its default allocator fraction is 0.08, with two CPU threads and one compiler worker;
the fraction neither reserves memory nor guarantees safety beside a live workload.
Both commands report the failing stage and exit nonzero on failure. They are opt-in,
not part of ordinary pytest. For a basic CUDA multiprocessing diagnostic, the existing
`scripts/cuda_sanity_check.py` remains available.

These synthetic checks qualify the exercised runtime paths. They do not prove that
an existing live Ray directory, production checkpoint or compiled artifact migrates;
validate a copied artifact separately before adopting an upgrade.

Scripts that import the package need installation or `PYTHONPATH=.`. CLI modes are
`train`, `tune` and `salvage`. `--mode train` is a single distributed trial, including
the server and worker, not a separate local selfplay implementation. Use
`scripts/train.sh` and the operations procedure to manage an existing production run.

## Validation by change scope

- Documentation and instruction changes: inspect links, commands, discovery paths and
  consistency against source. Run relevant tests only if the change affects them.
- Behavior changes: exercise the changed behavior and a meaningful failure case.
  Prefer deterministic tests in encoding, replay, MCTS and target construction.
  Exact chess answers and serialization contracts are useful; source spelling,
  historical commentary and copies of implementation algebra usually are not.
  Prefer the observable contract, and consolidate older guards when a behavioral
  test supersedes them. Protocol-only UCI tests run eagerly; an explicit compiled
  handshake/search smoke remains in the ordinary CPU suite.
- Distributed/selfplay wiring: include `tests/test_e2e_smoke.py`; for a search-only
  change the `-k gumbel_selfplay_smoke` selection exercises the real chain.
- Code changes: run focused checks while iterating, then the whole-repo
  `./scripts/lint.sh` gate once on the final candidate. Expand to the ordinary CI suite
  when impact crosses components; select slow tests for the paths that need them.

The lint script includes ruff, basedpyright and other checks. Only explicit paths
narrow basedpyright; `--changed` still uses its whole-repo scope. Address introduced
findings. If a failure is environmental or already present on the base, establish and
report that evidence rather than weakening a rule or changing unrelated code.
Basedpyright suppressions use `# pyright: ignore[reportRuleName]`, not mypy rule names.

## Native extensions

Normal installs build portable extensions. For deployment on the production host,
`python scripts/build_production_extensions.py` forces a native/LTO rebuild using the
validated GCC 15 compiler (`CAE_GCC15_CC` can select it). Rebuild after relevant C or
header changes: incremental dependency detection can miss headers. Keep distributed
wheels portable unless all target CPUs are known to match. Building a file does not
replace an extension already loaded in a running process. Run the build with the
venv's python (`.venv/bin/python scripts/build_production_extensions.py`), not a
system `python3`: an extension built against the system numpy (1.26) fails to import
under the venv's numpy 2.x.

## Code and evidence map

| Task | Starting points |
| --- | --- |
| Input/history and policy indices | `chess_anti_engine/encoding/`, `moves/`, `moves/torch_maps.py` |
| Network, target and loss semantics | `chess_anti_engine/model/`, `chess_anti_engine/train/`, [model heads](model_heads.md) |
| Search and game generation | `mcts/`, `selfplay/`, `stockfish/` under `chess_anti_engine/` |
| Ingest, replay and distributed config | `replay/`, `server/`, `worker.py`, `tune/` under `chess_anti_engine/` |
| UCI and NNUE work | `chess_anti_engine/uci/`, [NNUE design](nnue_native_eval.md), [incremental evaluation](nnue_incremental.md) |
| Offline generation and training | `scripts/generate_bootstrap.py`, `scripts/offline_replay_epoch.py` |
| Prior experiments and measurements | [Experiment navigation](experiments/README.md), [loop audit](rl_loop_audit.md) |

Use checkpoint architecture metadata for comparisons and the resolved YAML for current
values; tablebase settings are covered [below](#tablebases).

Overlay storage optimization and reuse boundaries are documented in [overlay qualification reuse](overlay_qualification_reuse.md).

## Tablebases

Rule for anyone designing a new launch (owner instruction): give the tablebases to
every engine and label path that can probe them — our search and selfplay,
Stockfish, lc0/Ceres/BT4 references, label generation, arenas and engine checks. The
code does not do this for you: several scripts default to no tablebases (below).

- **Scope.** The rule applies when a launch is designed. A registered experiment,
  and any chain compared against banked results, keeps the tablebase settings its
  record states. Changing them within a chain is a data-affecting change: record it,
  as a new arm or an amendment, never as a silent fix to a launch command.
- **Off.** Otherwise run without tablebases (`--eval-no-syzygy`, an omitted
  `--syzygy`) only as an explicitly authorized, labelled control, never by default
  and never as a stand-in for the enabled reference. Unit and CPU smoke tests, which CI runs without the
  tables, may use the small `data/syzygy_3-4man` set or none.
- **Production pair**: `data/syzygy_3-4-5:data/syzygy_6` in the main checkout.
  Pass it as absolute paths; `python3 -m chess_anti_engine.utils.syzygy` prints the
  resolved pair from any worktree (`SYZYGY_DIRS` and `default_syzygy_path()` in
  `chess_anti_engine/utils/syzygy.py`; `$CAE_SYZYGY_PATH` overrides). The names
  lie: `syzygy_3-4-5` holds 3–6-man WDL and 3–5-man DTZ, `syzygy_6` holds only the
  6-man DTZ, and `syzygy_3-4-5-6` is an alias of `syzygy_3-4-5` with no 6-man DTZ. Count `.rtbw`/`.rtbz` files, not names.
- **Two keys**: `syzygy_path` and `stockfish_syzygy_path` can intentionally differ.
  `configs/pbt2_small.yaml` on `main` leaves `stockfish_syzygy_path` empty, so
  Stockfish gets `syzygy_path`, the full pair (every consumer reads
  `stockfish_syzygy_path or syzygy_path`). When a config does give Stockfish a
  separate path, its ordinary curriculum search uses that, and non-adjudicated
  play-through roots with at most six pieces and no castling rights switch to
  `syzygy_path` (`selfplay/stockfish_turn.py`). Read the resolved YAML for what a
  run uses.
- **A path is not evidence**: Stockfish accepts a directory with no tables and prints
  only `Found 0 WDL and 0 DTZ`. Check with `require_tablebases()` or the engine's
  loaded-table line and keep that line with the run settings. Zero hits in one
  search does not show probing was off.
- **Opt-in flags**: `scripts/arena_standard.py --syzygy` and
  `scripts/simple_rl_loop.py --syzygy` default to none, so pass the pair. Strict
  arena adjudication needs WDL and DTZ; see the [evaluation protocol](eval_protocol.md).
- **Cursed wins and the halfmove clock** (`syzygy_outcome_mode`, default
  `rule50_v1` since 2026-12-01, owner decision for TCEC-style rules): in-play
  adjudication, label rescoring and the in-search `SyzygyProbe` all apply one
  rule, `tablebase.rule50_status_from_wdl` inside `rule50_match_status`. A cursed
  win / blessed loss is a draw. A win or loss is decisive only at a reset halfmove
  clock; at a positive clock it is unresolved, so adjudication plays on, rescoring
  skips that position and the search keeps the net's value. The legacy
  `theoretical_wdl` mode (cursed wins decisive, clock ignored) stays available.
  The UCI engine's leaf probe (not selfplay) also decides a positive-clock win
  or loss by its DTZ: a 50-move draw at any history, the win or loss itself
  only when the leaf's history since the zeroing move is known and
  repetition-free ([prober](tablebase_prober.md), "UCI leaf probe"). The strict
  route's probe under `--draw-rule threefold` reads only the draw side: such a
  leaf with `|dtz| + clock >= 101` gets the draw value, never a solved status
  ([strict TB](selfplay_strict_tb.md)).
  Shards record the rule in `ShardMeta.syzygy_outcome_mode`; `None` means a shard
  from before the field, which used `theoretical_wdl` when tablebases were on.
- **Rule-aware result rescore** (`syzygy_rescore_mode`, default `last_wdl`; opt-in
  `rule_aware`, #1596; enabling it is an owner decision because it changes labels):
  finalize keeps a result the board ended by rule (genuine threefold, clock 100,
  mate, stalemate, insufficient material) and otherwise takes the EARLIEST position
  the `rule50_match_status` rule decides, with the natural outcome read under the
  game's `draw_rule` (`claimable_outcome.outcome_for_rule`; off the strict route
  that is always `threefold`, never the claimable rule), on `syzygy_rescore_path`
  (default `syzygy_path`), which may be a larger table set than the worker played
  with. `syzygy_rescore_path` REPLACES `syzygy_path` as the rescore's table set
  rather than adding to it, so a larger set lists the 3–6-man directories too
  (for example the production pair followed by the 7-man directories). It adds no
  rule. The shard stamp becomes `<syzygy_outcome_mode>+rule_aware`.
  - The loader refuses a yaml that writes `syzygy_rescore_path` without
    `rule_aware`, `rule_aware` without any table path, and `rule_aware` on the
    strict route. Before any game, `play_batch` refuses a `rule_aware` table set
    with a missing directory, a directory holding no table python-chess loads, a
    table with only one of its `.rtbw`/`.rtbz` files, or a table whose captures
    or promotions reach another table the set lacks (directories taken together;
    `utils.syzygy.require_complete_table_set`, via
    `tablebase.require_rule_aware_tables`). The rule needs both probes, and a
    probe resolves captures (one man fewer) and follows promotions (the same
    number of men), so a WDL-only table (common in 7-man installs, and in an
    alias directory with more WDL than DTZ), 7-man directories listed without
    the 3–6-man ones, or part of a 7-man set would otherwise be skipped silently.
    The worker log names the table set; simple_rl/finite provenance records it
    per game (`tablebase_rescore_tables`).
  - Before enabling, run the same check on every worker host, on the table set
    the trial will use (the production pair, or `syzygy_rescore_path`):
    `python3 -c 'from chess_anti_engine.utils.syzygy import require_complete_table_set as r; r("<path>", what="syzygy_path")'`.
    It prints nothing when the set is complete and raises with the reason
    otherwise; both documented layouts of the production pair pass it. Do not use `tables_missing_a_half` and
    `tables_missing_dependencies` alone for this: they return `[]` for a
    directory that does not exist. The check reads file names only, so a
    truncated or corrupt table still passes it.
  - Both keys are restart-only, like `syzygy_outcome_mode`: a live edit is
    skipped with a warning and applies at the next trial restart or resume.
    While `rule_aware` reads `syzygy_path` as its table set (no
    `syzygy_rescore_path`), a live `syzygy_path` edit is skipped the same way,
    and the rest of that save applies.
  - Workers on code older than these keys ignore them and keep producing plain
    `<syzygy_outcome_mode>` shards. Upgrade every worker before enabling, and
    check the `tb_rescore_rule_aware_*` outcome keys per worker.
  - To turn it off: write `syzygy_rescore_mode: last_wdl`, DELETE the
    `syzygy_rescore_path` line, and restart. The deleted line's old value stays in
    the trial config (the overlay never removes a key); under `last_wdl` it is
    inert and logged once, and it applies again if `rule_aware` is re-enabled
    without writing a new path. Keeping the path line while writing `last_wdl`
    is rejected as a whole reload. Write `last_wdl`, do not delete the mode line:
    the deleted line keeps `rule_aware`, and if `syzygy_path` was blanked in the
    same save the restart then refuses to start until `last_wdl` is written.
  - `scripts/tb_rescore_games.py` runs the same function offline over banked game
    logs. It needs `--draw-rule`, the rule the games were played under; simple_rl
    rows do not record it, so pass the collect's `manifest.json` as
    `--collect-manifest` and the script refuses a mismatch. It also refuses
    `--tables` with a missing directory or one holding no table python-chess
    loads, a table without both its WDL and DTZ files, or a set missing another
    table its tables reach.

## Grok wrapper artifact directories

`scripts/grok_fix.sh` and `scripts/grok_review.sh` require Python 3 in addition to
Bash, Git, the existing Unix tools, GNU `timeout`, `setsid` and the authenticated
Grok CLI. Both run Grok in its own process group and kill that group when Grok
exits or times out.
Their shared `grok_artifact_dir.py` allocator uses only the Python standard library
and requires POSIX descriptor-relative operations with `O_NOFOLLOW`/`O_DIRECTORY`
(the supported Linux environment). It does not install or import project packages.

Artifact parents remain `${GROK_FIX_OUT:-${TMPDIR:-/tmp}/grok_fix}` and
`${GROK_REVIEW_OUT:-${TMPDIR:-/tmp}/grok_review}`. Relative overrides and spaces are
supported. Each call retains a distinct private-access-0700 run with its prompt and
raw output. Review snapshots, downloaded archives, diffs and untracked-file lists
are created inside that run, not independently under `TMPDIR`; the existing exit
trap removes these ephemeral inputs while retaining the prompt and raw output.
Fix worktrees and their existing branch/validation lifecycle are unchanged.

Allocation refuses symlinks in every parent component, foreign-owned ancestry,
and group/other-writable ancestry unless it is a root/effective-UID-owned sticky
directory with independently admitted descendants. The final artifact parent must
belong to the effective UID and must not be group/other writable; an existing
owner-controlled 0755 parent is valid. Missing components are created privately
and exclusively, and a creation collision is revalidated rather than repaired.
Unsafe, symlinked, foreign-owned or writable legacy roots fail explicitly with no
fallback: choose a safe override or arrange a separate authorized migration. The
allocator never chmods, chowns, deletes or migrates a pre-existing path. A caller
umask that prevents private access 0700 on a new run causes failure without widening modes;
wrappers already set umask 077. Failed allocation can leave newly created private
components for the owner to inspect.
An admitted parent with SGID (for example, owner-controlled mode 02755) may pass
SGID to its new run (mode 02700). This inherited bit is retained; group/other
access remains zero. Other unexpected special bits are refused. This preserves
filesystem group inheritance, not a change to the artifact-sharing policy.

This is a boundary against other UIDs replacing artifact paths. Returning paths
for later shell consumers relies on trusted owners preserving admitted ancestry;
it does not protect against the same UID, root, or a trusted owner changing modes.
The review snapshot remains working-copy isolation, not a security sandbox, and
this change does not address prompt injection or authorize running a model.

## Bend branch

The Bend engine track (`native/bend_engine/`, its `bend-*` CI workflows,
`tests/test_bend_*.py`, `docs/bend_*.md` and its experiment records and evidence)
is not on `main`. It continues on the long-lived `bend` branch of this repository
until it is ready for its own repository; `main` carries the Python package and
its C extensions only.

- To work on Bend, branch from `origin/bend` and open the PR against `bend`.
- `bend` stays current by merging `main` into it periodically. The first merge
  after Bend left `main` would, done as a plain `git merge`, silently delete Bend's
  files from `bend`; use `scripts/sync_bend_with_main.sh` on `bend`, which merges
  and keeps Bend's copies (procedure in `native/bend_engine/README.md` there).
- Tag `pre-slim-20261113` is the last `main` that still carried Bend.
