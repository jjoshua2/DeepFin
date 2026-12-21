"""The collect's row statistics over each row's support equal the dense formula they replace.

``PolicyStatsAccumulator.add`` used to take entropy, KL and top-1 in float64 over all P = 1858 policy columns of every
row; it now takes them over each row's support (nonzero target entries, and the prior's support
``root_child_visits >= 0``). ``DenseReference`` below is the dense accumulator as it was (origin/main before this
change, verbatim but for its name). Counts and top-1 must agree exactly; a mean may differ only in its last bits
(the additions inside a row run in another order). On 24 real shards of four VO generations every chunk's sums
agreed to 2 ulps (largest relative difference 3.6e-16) and every generation mean bit for bit (see the PR). The arrays
a collect process writes give the same record held in memory as read back from disk.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.replay.shard import samples_to_arrays, save_local_shard_arrays
from chess_anti_engine.simple_rl import collect as collect_mod
from tests.test_simple_rl_root_stats import _sample

P = 1858
ULPS = 4  # the bound on a mean's difference, in units in the last place of the reference value

# ---- the dense accumulator as it was -------------------------------------------------------------------------------

def _entropy(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log(np.where(p > 0, p, 1.0)), 0.0)
    return -(p * logp).sum(axis=-1)


class DenseReference:
    """Pooled running sums for the dense ``policy_stats``, fed one row chunk at a time.

    Every output is a pooled mean, share or count over the generation's rows
    (sums and counts are accumulated; nothing is a mean of chunk means), so the
    result equals ``policy_stats`` on the concatenated rows up to float summation
    order, while memory is bounded by the chunk. A key is "present" if any chunk
    carried it (the concatenated arrays zero-fill a field a shard lacks)."""

    _VALUE_KEYS = ("root_net_value", "root_survivor_q", "root_node_q")

    def __init__(self) -> None:
        self.n_policy = 0
        self.target_entropy_sum = 0.0
        self.n_root = 0
        self.n_rows = 0
        self.present: set[str] = set()
        self.value_sum = dict.fromkeys((*self._VALUE_KEYS, "gap"), 0.0)
        self.value_n = dict.fromkeys((*self._VALUE_KEYS, "gap"), 0)
        self.sv_sum = 0.0
        self.sv_reused = 0
        self.n_width = 0
        self.support_sum = 0
        self.visited_sum = 0
        self.n_prelude = 0
        self.prelude_sum = 0
        self.n_pol_root = 0
        self.prior_entropy_sum = 0.0
        self.kl_sum = 0.0
        self.top1 = 0

    def add(self, arrays: dict[str, np.ndarray]) -> None:
        target = np.asarray(arrays["policy_target"], dtype=np.float64)
        target = target / np.maximum(target.sum(axis=1, keepdims=True), 1e-30)
        n = len(target)
        self.n_rows += n
        self.present.update(k for k in (*self._VALUE_KEYS, "root_start_visits") if k in arrays)
        policy_rows = np.asarray(arrays.get("has_policy", np.ones(n)), dtype=bool)
        if policy_rows.any():
            self.target_entropy_sum += float(_entropy(target[policy_rows]).sum())
        self.n_policy += int(policy_rows.sum())
        has = np.asarray(arrays.get("has_root_log_prior", np.zeros(n)), dtype=bool)
        self.n_root += int(has.sum())
        if not has.any():
            return
        for name in self._VALUE_KEYS:
            if name in arrays:
                vals = np.asarray(arrays[name], dtype=np.float64)[has]
                ok = ~np.isnan(vals)
                self.value_sum[name] += float(vals[ok].sum())
                self.value_n[name] += int(ok.sum())
        if "root_survivor_q" in arrays and "root_node_q" in arrays:
            gap = (np.asarray(arrays["root_survivor_q"], np.float64)[has]
                   - np.asarray(arrays["root_node_q"], np.float64)[has])
            ok = ~np.isnan(gap)
            self.value_sum["gap"] += float(gap[ok].sum())
            self.value_n["gap"] += int(ok.sum())
        if "root_start_visits" in arrays:
            sv = np.asarray(arrays["root_start_visits"], dtype=np.float64)[has]
            self.sv_sum += float(sv.sum())
            self.sv_reused += int((sv > 0).sum())
        if "root_child_visits" in arrays:
            # Root width over FULL rows, the observation `root_full_width` must
            # move: with it on every searched child has a visit (visited ==
            # support). Fast plies skip round 0, so they are left out.
            rcv = np.asarray(arrays["root_child_visits"])[has & policy_rows]
            self.n_width += int(rcv.shape[0])
            self.support_sum += int((rcv >= 0).sum())
            self.visited_sum += int((rcv > 0).sum())
        if "root_prelude_visits" in arrays:
            # root_full_width's round 0, over FULL rows (fast plies skip it).
            pre = has & policy_rows & np.asarray(arrays.get("has_root_prelude_visits", np.ones(n)), dtype=bool)
            self.n_prelude += int(pre.sum())
            self.prelude_sum += int(np.asarray(arrays["root_prelude_visits"])[pre].sum())
        has &= policy_rows
        if not has.any():
            return
        support = np.asarray(arrays["root_child_visits"])[has] >= 0
        logp = np.where(support, np.asarray(arrays["root_log_prior"], dtype=np.float64)[has], -np.inf)
        logp = logp - logp.max(axis=1, keepdims=True)
        prior = np.where(support, np.exp(logp), 0.0)
        prior /= prior.sum(axis=1, keepdims=True)
        t = target[has]
        with np.errstate(divide="ignore", invalid="ignore"):
            kl = np.where(t > 0, t * (np.log(np.where(t > 0, t, 1.0)) - np.log(np.where(prior > 0, prior, 1e-300))), 0.0).sum(axis=1)
        self.n_pol_root += int(has.sum())
        self.prior_entropy_sum += float(_entropy(prior).sum())
        self.kl_sum += float(kl.sum())
        self.top1 += int((t.argmax(axis=1) == prior.argmax(axis=1)).sum())

    def state(self) -> dict[str, Any]:
        """Every running sum, as JSON keeps it (a Python float survives JSON bit for bit)."""
        return {k: sorted(v) if isinstance(v, set) else v for k, v in vars(self).items()}

    def merge(self, state: dict[str, Any]) -> None:
        """Add another accumulator's ``state``. Merging chunks' states in order gives the very bits that adding the
        chunks in order gives: ``add`` adds one number to each sum, and a chunk's own sum is that number."""
        for k, v in vars(self).items():
            if isinstance(v, set):
                v.update(state[k])
            elif isinstance(v, dict):
                for name in v:
                    v[name] += state[k][name]
            else:
                setattr(self, k, v + state[k])

    def result(self) -> dict[str, float]:
        out: dict[str, float] = {
            "target_entropy": self.target_entropy_sum / self.n_policy if self.n_policy else math.nan,
            "policy_rows": self.n_policy,
            "root_stats_rows": self.n_root,
            # Exact root shortcuts (solved / tablebase / single-move / #1410's pruned-draw
            # fallback) carry no statistics; their value target falls back (learn.py).
            "rows_without_root_stats": self.n_rows - self.n_root,
        }
        # Value diagnostics over every searched row; policy diagnostics (below)
        # over policy rows only -- a fast ply's stored target is masked.
        if not self.n_root:
            return out
        for name in self._VALUE_KEYS:
            if name in self.present:    # nanmean: the mean of the non-NaN values, NaN if none
                out[f"mean_{name}"] = self.value_sum[name] / self.value_n[name] if self.value_n[name] else math.nan
        if {"root_survivor_q", "root_node_q"} <= self.present:
            out["mean_survivor_minus_node_q"] = (self.value_sum["gap"] / self.value_n["gap"]
                                                 if self.value_n["gap"] else math.nan)
        if "root_start_visits" in self.present:
            out.update(mean_root_start_visits=self.sv_sum / self.n_root, reused_root_share=self.sv_reused / self.n_root)
        if self.n_width:
            out.update(mean_root_support_children=self.support_sum / self.n_width,
                       mean_root_visited_children=self.visited_sum / self.n_width)
        if self.n_prelude:
            out["mean_root_prelude_visits"] = self.prelude_sum / self.n_prelude
        if not self.n_pol_root:
            return out
        out.update(prior_entropy=self.prior_entropy_sum / self.n_pol_root, kl_target_prior=self.kl_sum / self.n_pol_root,
                   top1_agreement=self.top1 / self.n_pol_root)
        return out


# ---- rows -----------------------------------------------------------------------------------------------------------

def _rows(rng: np.random.Generator, n: int, *, off_support_target: bool = False) -> dict[str, np.ndarray]:
    """``n`` rows shaped like a collect's: a random support per row (1 to 60 legal columns), a float16 target on part
    of it, a float32 log prior on it (-1 visits elsewhere); some rows without policy, some without root statistics,
    interleaved, so a wrong row index cannot go unseen. Ties in the target and the prior, for top-1's first column."""
    target = np.zeros((n, P), dtype=np.float16)
    log_prior = np.zeros((n, P), dtype=np.float32)
    visits = np.full((n, P), -1.0, dtype=np.float32)
    for i in range(n):
        k = int(rng.integers(1, 61))
        support = np.sort(rng.choice(P, size=k, replace=False))
        visits[i, support] = rng.integers(0, 400, k)
        log_prior[i, support] = np.log(rng.dirichlet(np.ones(k))).astype(np.float32)
        hit = support[rng.random(k) < 0.6] if k > 1 else support
        if hit.size == 0:
            hit = support[:1]
        target[i, hit] = rng.dirichlet(np.ones(hit.size)).astype(np.float16)
        if i % 7 == 3 and hit.size > 1:      # a tie at the target's maximum
            target[i, hit[-1]] = target[i, hit].max()
        if i % 11 == 5 and k > 1:            # a tie at the prior's maximum
            log_prior[i, support[-1]] = log_prior[i, support].max()
        if off_support_target and i % 5 == 0:  # target mass where the prior has no support: the 1e-300 floor
            target[i, int(np.setdiff1d(np.arange(P), support)[0])] = np.float16(0.01)
    policy = (rng.random(n) > 0.15).astype(np.uint8)
    root = (rng.random(n) > 0.2).astype(np.uint8)
    return {"policy_target": target, "has_policy": policy, "root_log_prior": log_prior, "has_root_log_prior": root,
            "root_child_visits": visits, "has_root_child_visits": root.copy(),
            "root_net_value": rng.uniform(-1, 1, n).astype(np.float32),
            "root_survivor_q": rng.uniform(-1, 1, n).astype(np.float32),
            "root_node_q": rng.uniform(-1, 1, n).astype(np.float32),
            "root_start_visits": rng.integers(0, 50, n).astype(np.int32),
            "root_prelude_visits": rng.integers(0, 60, n).astype(np.int32), "has_root_prelude_visits": root.copy()}


def _both(arrays: dict[str, np.ndarray], chunk: int) -> tuple[Any, Any]:
    new, old = collect_mod.PolicyStatsAccumulator(), DenseReference()
    n = len(arrays["policy_target"])
    for a in range(0, n, chunk):
        part = {k: v[a:a + chunk] for k, v in arrays.items()}
        new.add(part)
        old.add(part)
    return new, old


def _assert_close(new: Any, old: Any) -> float:
    """Every running sum and count of ``new`` equals ``old``'s: integers exactly, floats to ``ULPS`` units in the last
    place, NaN as NaN. Returns the largest relative difference of a float."""
    worst = 0.0
    got, want = new.state(), old.state()
    assert set(got) == set(want)
    for k, w in want.items():
        g = got[k]
        for name, wv, gv in ([(k, w, g)] if not isinstance(w, dict) else [(f"{k}.{j}", w[j], g[j]) for j in w]):
            if isinstance(wv, float):
                if math.isnan(wv):
                    assert math.isnan(gv), name
                    continue
                assert abs(gv - wv) <= ULPS * math.ulp(wv), (name, gv, wv)
                worst = max(worst, abs(gv - wv) / max(abs(wv), 1e-300))
            else:
                assert gv == wv, (name, gv, wv)
    res_new, res_old = new.result(), old.result()
    assert set(res_new) == set(res_old)
    for k, w in res_old.items():
        if isinstance(w, float) and not math.isnan(w):
            assert abs(res_new[k] - w) <= ULPS * math.ulp(w), (k, res_new[k], w)
        elif isinstance(w, float):
            assert math.isnan(res_new[k]), k
        else:
            assert res_new[k] == w, k
    return worst


@pytest.mark.parametrize("chunk", [1, 37, 8192])
@pytest.mark.parametrize("off_support_target", [False, True])
def test_the_support_formula_equals_the_dense_one(chunk: int, off_support_target: bool) -> None:
    arrays = _rows(np.random.default_rng(11), 300, off_support_target=off_support_target)
    new, old = _both(arrays, chunk)
    assert old.n_pol_root > 150
    assert old.top1 > 0
    assert old.kl_sum > 0
    _assert_close(new, old)


def test_top1_reads_the_first_column_of_a_tied_maximum() -> None:
    """Rows whose target or prior maximum is tied: the dense argmax takes the first column of the tie."""
    arrays = _rows(np.random.default_rng(5), 80)
    arrays["has_policy"][:] = 1
    arrays["has_root_log_prior"][:] = 1
    for i in range(80):  # the prior's two best columns tie and the target's best is the SECOND of them
        cols = np.flatnonzero(arrays["root_child_visits"][i] >= 0)
        if cols.size < 2:
            continue
        arrays["root_log_prior"][i, cols[:2]] = 0.0
        arrays["policy_target"][i, cols] = 0
        arrays["policy_target"][i, cols[:2]] = np.float16(0.5) if i % 2 else np.float16(0.25)
        arrays["policy_target"][i, cols[1]] = np.float16(0.5)
    new, old = _both(arrays, 8192)
    assert 0 < old.top1 < old.n_pol_root
    _assert_close(new, old)


def test_rows_with_no_target_or_no_prior_follow_the_dense_formula() -> None:
    """A policy row whose target is all zero (its top-1 is column 0, outside its support), a row whose prior has no
    support (NaN prior: the sums go NaN, top-1 reads column 0), and a row whose only target mass is off support."""
    rng = np.random.default_rng(3)
    arrays = _rows(rng, 12)
    arrays["has_policy"][:] = 1
    arrays["has_root_log_prior"][:] = 1
    arrays["policy_target"][2] = 0                      # no target; its prior's best column is its first legal one
    first = int(np.flatnonzero(arrays["root_child_visits"][2] >= 0)[0])
    assert first != 0
    arrays["root_log_prior"][2, first] = 0.0
    arrays["policy_target"][4] = 0
    arrays["policy_target"][4, 0] = np.float16(1.0)     # column 0, off support (unless drawn)
    arrays["root_child_visits"][4, 0] = -1
    new, old = _both(arrays, 8192)
    _assert_close(new, old)
    arrays["root_child_visits"][7] = -1                 # no prior support
    new, old = _both(arrays, 8192)
    assert math.isnan(old.prior_entropy_sum)
    _assert_close(new, old)


def test_chunks_without_root_or_policy_rows() -> None:
    arrays = _rows(np.random.default_rng(9), 40)
    for name, value in (("has_root_log_prior", 0), ("has_policy", 0)):
        a = {k: v.copy() for k, v in arrays.items()}
        a[name][:] = value
        _assert_close(*_both(a, 16))
    empty = {k: v[:0] for k, v in arrays.items()}
    _assert_close(*_both(empty, 8192))
    _assert_close(*_both({"policy_target": arrays["policy_target"]}, 8192))  # a shard without root fields


# ---- held in memory or read back: the same record -------------------------------------------------------------------

def _written(tmp_path: Path, root: bool, n: int = 13) -> tuple[Path, dict[str, np.ndarray]]:
    rng = np.random.default_rng(n)
    arrs = samples_to_arrays([_sample(rng, with_root=root and i % 4 != 1) for i in range(n)])
    arrs["has_policy"][::5] = 0
    shard = tmp_path / f"shard_{n:05d}.zarr"
    save_local_shard_arrays(shard, arrs=arrs)
    return shard, arrs


@pytest.mark.parametrize("root", [True, False])
def test_the_record_from_memory_is_the_record_read_back(tmp_path: Path, root: bool) -> None:
    shard, arrs = _written(tmp_path, root)
    held = {k: arrs[k] for k in collect_mod.GENERATION_STATS_KEYS if k in arrs}
    got = collect_mod.written_row_stats(shard, held, chunk_rows=4)
    want = collect_mod.shard_row_stats(shard, collect_mod._stats_fields(shard), chunk_rows=4)
    assert json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True)  # equal text: equal bits
    # the writer drops an optional field no row carries: the record lists the shard's fields, not the held ones
    assert got["fields"] == collect_mod._stats_fields(shard)
    assert ("root_log_prior" in got["fields"]) is root


def test_arrays_that_are_not_the_written_ones_are_refused(tmp_path: Path) -> None:
    shard, arrs = _written(tmp_path, True)
    held = {k: arrs[k] for k in collect_mod.GENERATION_STATS_KEYS if k in arrs}
    with pytest.raises(ValueError, match="not the ones written"):
        collect_mod.written_row_stats(shard, {**held, "policy_target": held["policy_target"][:-1]})
    with pytest.raises(ValueError, match="not the ones written"):
        collect_mod.written_row_stats(shard, {**held, "root_log_prior": held["root_log_prior"].astype(np.float64)})


def test_the_bank_counts_held_arrays_and_reads_back_the_rest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Shard 0 was written by an earlier attempt (read back), shard 1 counted during play, shard 2 held: one record
    each, the same as reading all three back."""
    proc = tmp_path / "00"
    (proc / "shards").mkdir(parents=True)
    held: list[dict[str, np.ndarray]] = []
    for i in range(3):
        shard, arrs = _written(proc / "shards", True, n=9 + i)
        shard.rename(proc / "shards" / f"shard_{i:05d}.zarr")
        collect_mod._commit_path(proc / "shards", i).write_text(json.dumps(
            {"zarr_sha256": collect_mod.sha256_tree(proc / "shards" / f"shard_{i:05d}.zarr")}))
        held.append({k: arrs[k] for k in collect_mod.GENERATION_STATS_KEYS if k in arrs})
    during_play = collect_mod.written_row_stats(proc / "shards" / "shard_00001.zarr", held[1])
    collect_mod._bank_row_stats(proc, 3)
    want = (proc / collect_mod.ROW_STATS).read_text()
    read: list[str] = []
    real = collect_mod.shard_row_stats

    def counted(shard: Path, fields: Any, **kw: Any) -> Any:
        read.append(shard.name)
        return real(shard, fields, **kw)

    monkeypatch.setattr(collect_mod, "shard_row_stats", counted)
    collect_mod._bank_row_stats(proc, 3, {1: during_play}, {2: held[2]})
    assert read == ["shard_00000.zarr"]
    assert (proc / collect_mod.ROW_STATS).read_text() == want


def test_a_collect_process_banks_from_memory_what_a_read_back_gives(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real (tiny, CPU) collect process with several shards: the shards written during play are counted at once,
    the last one after done.json, none is read back, and every banked record is the one a read-back gives, bit for
    bit."""
    import chess

    from chess_anti_engine.simple_rl.collect import CollectSettings
    from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint

    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    real_bank, real_read = collect_mod._bank_row_stats, collect_mod.shard_row_stats
    seen: dict[str, Any] = {}

    def bank(proc_dir: Path, shards: int, written: Any = None, held: Any = None) -> None:
        reads: list[str] = []

        def read(shard: Path, fields: Any, **kw: Any) -> Any:
            reads.append(shard.name)
            return real_read(shard, fields, **kw)

        monkeypatch.setattr(collect_mod, "shard_row_stats", read)
        real_bank(proc_dir, shards, written, held)
        monkeypatch.setattr(collect_mod, "shard_row_stats", real_read)
        assert (proc_dir / collect_mod.PROC_DONE).is_file()  # counted after done.json
        paths = [proc_dir / "shards" / f"shard_{i:05d}.zarr" for i in range(shards)]
        seen.update(shards=shards, reads=reads, written=sorted(written or {}), held=sorted(held or {}),
                    banked=json.loads((proc_dir / collect_mod.ROW_STATS).read_text()),
                    disk=[real_read(p, collect_mod._stats_fields(p)) for p in paths])

    monkeypatch.setattr(collect_mod, "_bank_row_stats", bank)
    book = tmp_path / "train.jsonl"
    book.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": f"{chess.STARTING_FEN} | {m}"}) + "\n"
                            for i, m in enumerate(("e2e4 e7e5", "d2d4 d7d5", "c2c4 e7e5", "g1f3 d7d5"))))
    collect_mod.collect_generation(
        gen_dir=tmp_path / "run" / "gen_0001" / "collect", generation=1,
        checkpoint=save_tiny_checkpoint(tmp_path / "net.pt"), train_jsonl=book,
        settings=CollectSettings(games=4, concurrency=2, sims=8, max_plies=10, book_mix=(1.0,), collect_procs=1,
                                 rows_per_shard=25))
    n = seen["shards"]
    assert n >= 2
    assert seen["reads"] == []
    assert seen["written"] == list(range(n - 1))  # the shards written during play: counted at once
    assert seen["held"] == [n - 1]                  # the last one, written after play: counted after done.json
    assert any(r["chunks"] and r["chunks"][0]["n_pol_root"] for r in seen["banked"])
    for banked, disk in zip(seen["banked"], seen["disk"], strict=True):
        banked.pop("zarr_sha256")
        assert json.dumps(banked, sort_keys=True) == json.dumps(disk, sort_keys=True)
