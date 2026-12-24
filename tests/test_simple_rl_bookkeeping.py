"""Bookkeeping moved out of the GPU's way changes when bytes are read, never what is recorded or trained on.

Each collect process banks its own shards' statistics and the seal folds them (``collect._bank_row_stats``); the learn
step's older rows and the presentation ledger are read during the collect (``read_ahead.ReadAhead``). Every result is
compared with ``==`` against the path that reads everything itself.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import multiprocessing.connection
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.moves import COMPACT_POLICY_SIZE
from chess_anti_engine.replay import shard as shard_mod
from chess_anti_engine.replay.sample import ReplaySample
from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl import learn, read_ahead
from chess_anti_engine.simple_rl.common import input_ref
from chess_anti_engine.simple_rl.learn import TrainSettings
from chess_anti_engine.simple_rl.read_ahead import ReadAhead

SETTINGS = TrainSettings(presentations=2, holdout_frac=0.25)


def _sample(rng: np.random.Generator, *, root: bool) -> ReplaySample:
    support = rng.choice(COMPACT_POLICY_SIZE, size=20, replace=False)

    def row(values: Any, fill: float = 0.0) -> np.ndarray:
        out = np.full(COMPACT_POLICY_SIZE, fill, dtype=np.float32)
        out[support] = values
        return out

    s = ReplaySample(x=rng.standard_normal((175, 8, 8)).astype(np.float32), policy_target=row(rng.dirichlet(np.ones(20))),
                     wdl_target=int(rng.integers(0, 3)), legal_mask=(row(1.0) > 0).astype(np.uint8))
    if root:
        s.root_log_prior, s.root_child_q = row(np.log(rng.dirichlet(np.ones(20)))), row(rng.uniform(-1, 1, 20))
        s.root_child_visits = row(rng.integers(0, 3000, 20), -1.0)
        s.root_net_value, s.root_survivor_q, s.root_node_q = (float(v) for v in rng.uniform(-1, 1, 3))
        s.root_net_wdl = rng.dirichlet(np.ones(3)).astype(np.float32)
        s.root_start_visits, s.search_budget = int(rng.integers(0, 5000)), int(rng.choice([16, 100]))
    return s


def _shard(shards: Path, i: int, rng: np.random.Generator, *, game: int, n: int = 12, root: bool = True,
           without: tuple[str, ...] = ()) -> Path:
    path = shards / f"shard_{i:05d}.zarr"
    arrays = shard_mod.samples_to_arrays([_sample(rng, root=root) for _ in range(n)])
    arrays["has_policy"] = (rng.uniform(size=n) < 0.5).astype(np.uint8)
    shard_mod.save_local_shard_arrays(path, arrs={k: v for k, v in arrays.items() if k not in without})
    np.savez(path.with_name(f"shard_{i:05d}.meta.npz"), game_id=game + np.arange(n, dtype=np.int64) // 3,
             ply_index=np.arange(n, dtype=np.int32), x_hash=np.arange(n, dtype=np.uint64))
    return path


def _seal_collect(run: Path, g: int) -> None:
    collect = run / f"gen_{g:04d}" / "collect"
    (collect / "manifest.json").write_text(json.dumps(
        {"stage": "collect", "outputs": {"shards": input_ref(collect / "shards")}}))


def _present(run: Path, g: int, *, times: int = 1) -> None:
    """Seal generation ``g``'s training phase: it presented the trainable rows of ``g`` and the one before."""
    train = run / f"gen_{g:04d}" / "train"
    train.mkdir(exist_ok=True)
    ids = [(pg, r) for pg in (g - 1, g) if pg > 0
           for r in np.flatnonzero(~learn.holdout_mask(learn._generation_meta(run, pg), SETTINGS.holdout_frac))]
    gen, row = np.asarray(ids * times).T
    np.savez(train / learn.PRESENTED, gen=gen, row=row, sl_end=np.asarray(10 * g * times))
    (train / "manifest.json").write_text(json.dumps(
        {"stage": "train", "outputs": {"presented": input_ref(train / learn.PRESENTED)}}))


@pytest.fixture
def run(tmp_path: Path) -> Path:
    """Four collected generations, three of them trained: what the learn step of generation 4 finds."""
    for g in range(1, 5):
        shards = tmp_path / f"gen_{g:04d}" / "collect" / "shards"
        shards.mkdir(parents=True)
        for i in range(2):
            _shard(shards, i, np.random.default_rng([g, i]), game=1000 * g + 100 * i)
        _seal_collect(tmp_path, g)
        if g < 4:
            _present(tmp_path, g)
    return tmp_path


def _read(run: Path) -> ReadAhead:
    """The reading thread's work, finished."""
    ahead = ReadAhead(run, 4, SETTINGS)
    ahead.start()
    ahead._wait()
    return ahead


def _same(a: dict[str, Any], b: dict[str, Any]) -> None:
    assert list(a) == list(b)
    for k in a:
        va, vb = np.asarray(a[k]), np.asarray(b[k])
        assert (va.dtype, va.shape, va.tobytes()) == (vb.dtype, vb.shape, vb.tobytes()), k


def _assert_same_inputs(run: Path, ahead: ReadAhead) -> None:
    want, got = learn.load_window(run, 4, SETTINGS), learn.load_window(run, 4, SETTINGS, ahead=ahead)
    for i in (0, 1):
        _same(want[i], got[i])  # pyright: ignore[reportArgumentType] - the two row sets
    assert want[2] == got[2] == [3, 4]
    assert want[3].tobytes() == got[3].tobytes()
    counts, cursor = learn.presentation_counts(run, before_generation=4)
    ahead_counts, ahead_cursor = ahead.presentation_counts()
    assert cursor == ahead_cursor
    _same({str(g): c for g, c in counts.items()}, {str(g): c for g, c in ahead_counts.items()})
    # The phase presents generations 3 and 4 once more: only the others' histograms may be taken as they were read.
    for g in (3, 4):
        counts.setdefault(g, np.zeros(24, dtype=np.int64))[:] += 1
    where: dict[str, Any] = {"holdout_frac": SETTINGS.holdout_frac, "through_generation": 4, "presentations": 2}
    assert json.dumps(learn.presentation_histograms(run, counts, **where)) == json.dumps(
        learn.presentation_histograms(run, counts, known=ahead.histograms({3, 4}), **where))


def test_the_learn_step_gets_the_same_inputs_and_reads_only_the_new_generation(
        run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _read(run) as ahead:
        assert sorted(ahead.histograms({3, 4})) == [1, 2]
        _assert_same_inputs(run, ahead)
    ahead = _read(run)
    read: list[str] = []
    real = collect_mod.read_shard_fields   # gather_rows' one shard read (lean: the window's fields only)
    monkeypatch.setattr(collect_mod, "read_shard_fields", lambda p, *a: read.append(str(p)) or real(p, *a))
    learn.load_window(run, 4, SETTINGS, ahead=ahead)
    assert len(read) == 2
    assert all("gen_0004" in p for p in read)
    ahead.presentation_counts()
    assert "rows of generations [3], ledger used;" in ahead.report()


def test_what_changed_after_it_was_read_is_read_again(run: Path) -> None:
    ahead = _read(run)
    shards = run / "gen_0003" / "collect" / "shards"
    _shard(shards, 1, np.random.default_rng(99), game=7000)  # other rows, sealed again
    _seal_collect(run, 3)
    _present(run, 3, times=2)
    assert ahead.histograms({3, 4}) == {}
    _assert_same_inputs(run, ahead)
    assert "rows of generations [] (read again: [3]), ledger read again;" in ahead.report()


def test_a_shard_sidecar_rewritten_after_the_read_is_read_again(run: Path) -> None:
    ahead = _read(run)
    sidecar = sorted((run / "gen_0002" / "collect" / "shards").glob("shard_*.meta.npz"))[0]
    sidecar.write_bytes(sidecar.read_bytes())
    os.utime(sidecar, ns=(1, 1))  # the same bytes, another file: what a later write would leave
    assert ahead.histograms(set()) == {}
    assert ahead.presentation_counts()[1] == learn.presentation_counts(run, before_generation=4)[1]
    assert "ledger read again" in ahead.report()


def test_rows_that_do_not_match_their_seal_are_refused_by_the_learn_step(run: Path) -> None:
    _shard(run / "gen_0003" / "collect" / "shards", 1, np.random.default_rng(99), game=7000)
    ahead = _read(run)
    with pytest.raises(ValueError, match=r"gen_0003.*shards"):
        learn.load_window(run, 4, SETTINGS, ahead=ahead)


def test_a_failed_read_is_reported_and_raised_by_the_learn_step(run: Path, capsys: pytest.CaptureFixture[str]) -> None:
    np.savez(run / "gen_0002" / "train" / learn.PRESENTED, gen=[], row=[], sl_end=0)
    ahead = _read(run)
    assert "read_ledger ahead failed (ValueError" in capsys.readouterr().err
    with pytest.raises(ValueError, match=r"gen_0002.*presented\.npz"):
        ahead.presentation_counts()


def test_the_low_memory_setting_reads_only_the_ledger_ahead(run: Path) -> None:
    ahead = ReadAhead(run, 4, TrainSettings(presentations=2, holdout_frac=0.25, pack_window=True))
    ahead.start()
    assert ahead.take_rows() == {}
    assert sorted(ahead.histograms(set())) == [1, 2, 3]


def test_leaving_the_block_stops_the_reading(run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ahead = ReadAhead(run, 4, SETTINGS)
    read: list[Path] = []
    real = read_ahead.load_shard

    def stopped_during_the_first_shard(shard: Path, keys: Any) -> Any:
        read.append(shard)
        ahead._stop.set()
        return real(shard, keys)

    monkeypatch.setattr(read_ahead, "load_shard", stopped_during_the_first_shard)

    def collect_interrupted() -> None:
        with ahead:
            ahead.start()
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        collect_interrupted()
    assert ahead._thread is not None
    assert not ahead._thread.is_alive()
    assert len(read) <= 1
    assert ahead._ledger is None


def test_a_learn_step_it_was_not_started_for_is_refused(run: Path) -> None:
    ahead = ReadAhead(run, 4, SETTINGS)
    ahead.check(run, 4, SETTINGS)
    for other in ((run, 3, SETTINGS), (run.parent, 4, SETTINGS), (run, 4, TrainSettings(presentations=2))):
        with pytest.raises(ValueError, match="not for this learn step"):
            ahead.check(*other)


# ---- the collect's statistics --------------------------------------------------------------------------------------

def _proc(root: Path, p: int, shards: list[bool], *, without: tuple[str, ...] = ()) -> Path:
    """A finished collect process's directory: one committed shard per entry (with or without root statistics)."""
    d = root / f"{p:02d}"
    (d / "shards").mkdir(parents=True)
    for i, has_root in enumerate(shards):
        rng = np.random.default_rng([p, i])
        path = _shard(d / "shards", i, rng, game=100 * p + 10 * i, n=9 + i, root=has_root, without=without)
        collect_mod._commit_path(d / "shards", i).write_text(json.dumps({"zarr_sha256": collect_mod.sha256_tree(path)}))
    (d / collect_mod.GAMES).write_text("")
    collect_mod._bank_row_stats(d, len(shards))
    return d


def _merged(root: Path, procs: list[Path]) -> Path:
    gen = root / "collect"
    gen.mkdir()
    collect_mod._merge_procs(gen, procs)
    return gen


def _numbers(stats: dict[str, Any]) -> str:
    return json.dumps(stats, sort_keys=True)  # repr of every float, NaN included: equal text is equal bits


def test_the_folded_statistics_are_the_seals_own_bit_for_bit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    procs = [_proc(tmp_path, p, [True, True]) for p in range(3)]
    gen = _merged(tmp_path, procs)
    want, meta = collect_mod.stream_generation_row_stats(gen)
    assert want["policy"]["kl_target_prior"] > 0
    assert len(want["rows_by_search_budget"]) == 2
    banked = collect_mod._banked_row_stats(procs)
    assert len(banked) == 6
    assert None not in banked
    monkeypatch.setattr(collect_mod, "shard_row_stats", lambda *_a, **_k: pytest.fail("the seal read a shard"))
    got, got_meta = collect_mod.stream_generation_row_stats(gen, banked=banked)
    assert _numbers(got) == _numbers(want)
    _same(meta, got_meta)


@pytest.mark.parametrize("chunk", [1, 4, 10**9])
def test_folding_chunks_in_order_equals_adding_them_in_order(tmp_path: Path, chunk: int) -> None:
    gen = _merged(tmp_path, [_proc(tmp_path, 0, [True, True, False])])
    arrays, _ = collect_mod.load_generation_rows(gen, keys=collect_mod.GENERATION_STATS_KEYS)
    one = collect_mod.PolicyStatsAccumulator()
    for start, n in ((0, 9), (9, 10), (19, 11)):  # the three shards' rows
        for a in range(start, start + n, chunk):
            one.add({k: v[a:min(a + chunk, start + n)] for k, v in arrays.items() if not k.startswith("_")})
    got, _ = collect_mod.stream_generation_row_stats(gen, chunk_rows=chunk)
    assert _numbers(got["policy"]) == _numbers(one.result())


def test_a_shard_lacking_a_field_is_counted_over_the_generations_fields(tmp_path: Path) -> None:
    """Its searched rows count as zeros in that field's mean, which only the whole generation's field list can tell."""
    procs = [_proc(tmp_path, 0, [True]), _proc(tmp_path, 1, [False, True], without=("root_net_value", "has_root_net_value"))]
    gen = _merged(tmp_path, procs)
    want, _ = collect_mod.stream_generation_row_stats(gen)
    banked = collect_mod._banked_row_stats(procs)
    assert ["root_net_value" in r["fields"] for r in banked if r is not None] == [True, False, False]
    got, _ = collect_mod.stream_generation_row_stats(gen, banked=banked)
    assert _numbers(got) == _numbers(want)


def test_statistics_of_other_bytes_or_none_are_not_used(tmp_path: Path) -> None:
    procs = [_proc(tmp_path, p, [True]) for p in range(4)]
    (procs[0] / collect_mod.ROW_STATS).unlink()                    # killed after done.json
    (procs[1] / collect_mod.ROW_STATS).write_text('[{"zarr_sha')   # torn
    commit = collect_mod._commit_path(procs[2] / "shards", 0)
    commit.write_text(json.dumps({"zarr_sha256": "0" * 64}))       # of another shard
    banked = collect_mod._banked_row_stats(procs)
    assert [r is None for r in banked] == [True, True, True, False]
    gen = _merged(tmp_path, procs)
    assert _numbers(collect_mod.stream_generation_row_stats(gen, banked=banked)[0]) == _numbers(
        collect_mod.stream_generation_row_stats(gen)[0])
    with pytest.raises(ValueError, match="3 banked shard statistics for 4 shards"):
        collect_mod.stream_generation_row_stats(gen, banked=banked[:3])


def test_a_failure_to_save_the_statistics_does_not_fail_the_process(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from chess_anti_engine.simple_rl.collect import CollectSettings
    from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint

    def full(*_a: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(collect_mod, "_bank_row_stats", full)
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    book = tmp_path / "train.jsonl"
    book.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": f"{chess.STARTING_FEN} | {m}"}) + "\n"
                            for i, m in enumerate(("e2e4 e7e5", "d2d4 d7d5"))))
    gen = tmp_path / "run" / "gen_0001" / "collect"
    stats = collect_mod.collect_generation(
        gen_dir=gen, generation=1, checkpoint=save_tiny_checkpoint(tmp_path / "net.pt"), train_jsonl=book,
        settings=CollectSettings(games=2, concurrency=2, sims=8, max_plies=8, book_mix=(1.0,), collect_procs=1))
    out = capsys.readouterr()
    assert "its shard statistics were not saved (OSError" in out.err
    assert "the seal reads the statistics of" in out.out
    assert stats["games"] == 2


def test_the_driver_never_waits_for_no_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The last child ends between two looks at its exit code: the driver slept 5 s on an empty list."""
    waited: list[list[int]] = []

    class Child:
        pid = None  # nothing to signal
        sentinel = 7

        def __init__(self) -> None:
            self.codes = iter([None, 0, 0, 0])

        def start(self) -> None:
            return None

        @property
        def exitcode(self) -> int | None:
            return next(self.codes)

    monkeypatch.setattr(multiprocessing, "get_context", lambda _m: SimpleNamespace(Process=lambda **_k: Child()))
    monkeypatch.setattr(multiprocessing.connection, "wait", lambda s, **_k: waited.append(list(s)) or list(s))
    (tmp_path / collect_mod.PROC_DONE).write_text('{"proc": 0}')
    spec = SimpleNamespace(proc=0, proc_dir=tmp_path, settings=SimpleNamespace(collect_procs=2, forward_form="module"))
    assert collect_mod._run_procs([spec]) == [{"proc": 0}]  # pyright: ignore[reportArgumentType]
    assert waited == [[7]]


# ---- whole runs (tiny net, two collect processes) --------------------------------------------------------------------

def test_a_run_is_the_same_with_and_without_the_bookkeeping_moved(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import torch

    from scripts import simple_rl_loop
    from scripts.simple_rl_collect_gates import content_digest
    from tests.simple_rl_helpers import quiet_stockfish
    from tests.test_simple_rl_resume import _VOLATILE, _argv, _setup, _weights

    openings, config = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)  # a name spawned processes can import
    real_take = ReadAhead.take_rows
    taken: list[tuple[int, list[int]]] = []

    def take(self: ReadAhead) -> Any:
        rows = real_take(self)
        taken.append((self.generation, sorted(rows)))
        return rows

    monkeypatch.setattr(ReadAhead, "take_rows", take)

    def play(name: str) -> Path:
        out = tmp_path / name
        assert simple_rl_loop.main([*_argv(out, openings, config), "--collect-procs", "2", "--concurrency", "2"]) == 0
        return out

    moved = play("moved")
    assert taken == [(1, []), (2, [1])]
    assert "the seal reads the statistics" not in capsys.readouterr().out
    monkeypatch.setattr(ReadAhead, "start", lambda self: None)
    monkeypatch.setattr(collect_mod, "_banked_row_stats", lambda dirs: [None for d in dirs for _ in (d / "shards").glob("*.zarr")])
    today = play("today")
    assert taken[2:] == [(1, []), (2, [])]
    assert "the seal reads the statistics" in capsys.readouterr().out

    def clock(key: str) -> bool:
        """The trainer's timings (``bwd_s``, ``batch_prefetch_wait_s``, ...), not ``sf_shape_*_given_s``."""
        return key.endswith("_s") and "_given_" not in key

    def plain(value: Any, root: Path) -> Any:
        """A record without its clocks and without digests of files that hold one."""
        if isinstance(value, dict):
            return {k: plain(v, root) for k, v in value.items()
                    if k not in _VOLATILE | {"sha256", "games_sha256", "written_unix", "tt_stats"} and not clock(k)}
        if isinstance(value, list):
            return [plain(v, root) for v in value]
        return value.replace(str(root), "RUN") if isinstance(value, str) else value

    for g in (1, 2):
        for record in ("collect/stats.json", "collect/manifest.json", "train/metrics.json", "train/manifest.json"):
            a, b = (plain(json.loads((r / f"gen_{g:04d}" / record).read_text()), r) for r in (moved, today))
            assert _numbers(a) == _numbers(b), (g, record)
        a, b = (content_digest(r / f"gen_{g:04d}" / "collect") for r in (moved, today))
        assert (a["content_sha256"], a["games_sha256"]) == (b["content_sha256"], b["games_sha256"])
        pa, pb = (dict(np.load(r / f"gen_{g:04d}" / "train" / learn.PRESENTED)) for r in (moved, today))
        _same(pa, pb)
    assert (moved / learn.LEDGER).read_bytes() == (today / learn.LEDGER).read_bytes()
    wa, wb = _weights(moved), _weights(today)
    assert wa.keys() == wb.keys()
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
