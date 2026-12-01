"""The plan-ordered compressed sibling store (``simple_rl/sibling_store.py`` and ``sibling_store_build.py``,
``--plan-store``).

Covered:
- oracle: through the real ``train_generation``, every child input, dq and min-visits value the term reads, at every
  step and on the hold-out probe, is byte-equal to what the raw sidecar (``materialise``) gives for the same pairs,
  and the trained weights are bit-identical;
- the trainer refuses a store built for another plan (seed), another --sibling-rows, a partial store, a changed
  file, another unit and a multi-generation phase;
- the reader refuses one call's pairs spanning two updates;
- the CLI's --plan-store mode writes a store and refuses missing or misplaced flags;
- the pre-launch probe (scripts/sibling_store_probe.py) builds the term on the store from the run's flags: share
  mode refuses a visible GPU and measures both gradient norms, the per-batch spread and w to 2 significant figures;
  steps mode records the consumer's own per-step counters;
- a phase killed after a snapshot resumes on the store into the uninterrupted phase: the same child bytes per term
  call and bit-identical weights.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl import sibling as sib
from chess_anti_engine.simple_rl import sibling_store as store_mod
from chess_anti_engine.simple_rl.sibling_store_build import build_plan_store
from chess_anti_engine.simple_rl.collect import CollectSettings, collect_generation
from chess_anti_engine.simple_rl.learn import TrainSettings, train_generation
from tests.simple_rl_helpers import QuietStockfish, save_tiny_checkpoint

SEED, BATCH, ROWS, HOLDOUT = 7, 32, 8, 0.25


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    tmp = tmp_path_factory.mktemp("sibling_store")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(collect_mod, "_open_stockfish", lambda _s: QuietStockfish([0.0, 1.0, 0.0]))
        ckpt = save_tiny_checkpoint(tmp / "model.pt", seed=5)
        openings = tmp / "train.jsonl"
        lines = ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | e2e4 e7e5",
                 "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | d2d4 d7d5 c2c4",
                 "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | g1f3",
                 "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | c2c4 g8f6"]
        openings.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": ln}) + "\n"
                                    for i, ln in enumerate(lines)))
        settings = CollectSettings(games=8, concurrency=8, sims=32, topk=4, max_plies=40, seed=9, book_mix=(1.0,))
        run_dir = tmp / "run"
        collect = run_dir / "gen_0001" / "collect"
        collect_generation(gen_dir=collect, generation=1, checkpoint=ckpt, train_jsonl=openings, settings=settings)
    side = tmp / "raw"
    sib.materialise(collect, side / "gen_0001", k=2, min_visits=2, seed=3, holdout_frac=HOLDOUT, log=lambda _m: None)
    store = tmp / "store"
    build_plan_store(collect, store / "gen_0001", generation=1, batch_size=BATCH, run_seed=SEED, rows=ROWS,
                               k=2, min_visits=2, pair_seed=3, holdout_frac=HOLDOUT, log=lambda _m: None)
    return {"tmp": tmp, "run": run_dir, "collect": collect, "ckpt": ckpt, "raw": side, "store": store}


def _settings(**kw: Any) -> TrainSettings:
    base: dict[str, Any] = {"device": "cpu", "batch_size": BATCH, "holdout_frac": HOLDOUT, "seed": SEED, "lr": 1e-3,
                            "mirror_prob": 0.0, "probe_rows": 16, "w_sibling": 1.0, "sibling_rows": ROWS}
    return TrainSettings(**{**base, **kw})


def _fresh_run(run: dict[str, Path], name: str) -> Path:
    d = run["tmp"] / name
    (d / "gen_0001").mkdir(parents=True)
    shutil.copytree(run["collect"], d / "gen_0001" / "collect", copy_function=shutil.copy2)
    return d


def _train(run: dict[str, Path], name: str, sibling_dir: Path, **kw: Any) -> dict[str, Any]:
    return train_generation(run_dir=_fresh_run(run, name), generation=1, init_checkpoint=run["ckpt"],
                            prev_trainer_checkpoint=None, settings=_settings(sibling_dir=str(sibling_dir), **kw))


def test_store_is_byte_equal_to_the_raw_sidecar_through_the_trainer(run: dict[str, Path],
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, list[tuple[bytes, bytes, bytes, bytes]]] = {"raw": [], "store": []}
    which = {"arm": "raw"}
    real = sib.SiblingTerm._tensors

    def spy(self: sib.SiblingTerm, ids: np.ndarray) -> Any:
        xa, xb = self.pairs.child_inputs(ids)   # float16, as stored
        assert xa.dtype == xb.dtype == np.float16
        seen[which["arm"]].append((xa.tobytes(), xb.tobytes(), self.pairs.dq[ids].tobytes(),
                                   self.pairs.min_visits[ids].tobytes()))
        return real(self, ids)

    monkeypatch.setattr(sib.SiblingTerm, "_tensors", spy)
    s_raw = _train(run, "oracle_raw", run["raw"])
    which["arm"] = "store"
    s_store = _train(run, "oracle_store", run["store"])
    assert s_store["sibling"]["sidecars"]["source"] == store_mod.PLAN_STORE_KIND
    assert "source" not in s_raw["sibling"]["sidecars"]
    # Every chunk of every step, then the probe before and after: same calls, same bytes.
    assert len(seen["raw"]) == len(seen["store"]) > s_raw["updates"] >= 3
    for i, (a, b) in enumerate(zip(seen["raw"], seen["store"], strict=True)):
        assert a == b, f"call {i} differs"
    assert s_raw["sibling"]["pairs"] == s_store["sibling"]["pairs"] > 0
    assert s_raw["sibling"]["per_step"] == s_store["sibling"]["per_step"]
    assert s_raw["sibling"]["probe_after"] == s_store["sibling"]["probe_after"]
    assert s_raw["sibling"]["probe_after"]["pairs"] > 0
    assert s_raw["sibling"]["train_rows_with_pairs"] == s_store["sibling"]["train_rows_with_pairs"] > ROWS
    ma = torch.load(run["tmp"] / "oracle_raw" / "gen_0001" / "train" / "model.pt", weights_only=False)["model"]
    mb = torch.load(run["tmp"] / "oracle_store" / "gen_0001" / "train" / "model.pt", weights_only=False)["model"]
    for k in ma:
        assert torch.equal(ma[k], mb[k]), k
    man = json.loads((run["store"] / "gen_0001" / sib.SIDECAR_MANIFEST).read_text())
    assert man["complete"]
    assert man["totals"]["blob_bytes"] < man["totals"]["raw_child_bytes"]
    assert man["totals"]["pairs_trained"] == s_store["sibling"]["pairs"]


def _store(run: dict[str, Path], name: str, **kw: Any) -> Path:
    out = run["tmp"] / name
    args: dict[str, Any] = {"generation": 1, "batch_size": BATCH, "run_seed": SEED, "rows": ROWS, "k": 2,
                            "min_visits": 2, "pair_seed": 3, "holdout_frac": HOLDOUT, "log": lambda _m: None}
    build_plan_store(run["collect"], out / "gen_0001", **{**args, **kw})
    return out


def test_a_store_built_for_another_plan_is_refused(run: dict[str, Path]) -> None:
    other = _store(run, "store_seed8", run_seed=SEED + 1)
    with pytest.raises(ValueError, match="realised plan"):
        _train(run, "refuse_seed", other)
    with pytest.raises(ValueError, match="realised plan"):
        _train(run, "refuse_batch", run["store"], batch_size=BATCH * 2)


def test_a_store_for_other_rows_partial_changed_or_another_unit_is_refused(run: dict[str, Path]) -> None:
    with pytest.raises(ValueError, match="--sibling-rows"):
        _train(run, "refuse_rows", run["store"], sibling_rows=ROWS + 1)
    partial = _store(run, "store_partial", max_updates=1)
    with pytest.raises(ValueError, match="partial store"):
        _train(run, "refuse_partial", partial)
    changed = run["tmp"] / "store_changed"
    shutil.copytree(run["store"], changed)
    blob = changed / "gen_0001" / store_mod.BLOBS
    data = bytearray(blob.read_bytes())
    data[len(data) // 2] ^= 0xFF
    blob.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="sha256"):
        _train(run, "refuse_changed", changed)
    with pytest.raises(ValueError, match="unit"):
        _train(run, "refuse_unit", run["store"], sibling_unit="roots", sibling_loss="order",
               sibling_order_margin=0.0556, sibling_order_min_dq=0.0203)
    with pytest.raises(ValueError, match="one generation"):
        store_mod.load_plan_store(run["store"], run_dir=run["run"], gens=[1, 2], generation=1,
                                  row_ids=np.zeros((0, 2), np.int64), batches=[], holdout_frac=HOLDOUT, rows=ROWS,
                                  unit="pairs")


def test_the_reader_refuses_pairs_spanning_two_updates(run: dict[str, Path]) -> None:
    pairs = store_mod.PlanStorePairs(
        blobs=run["store"] / "gen_0001" / store_mod.BLOBS, chunk_start=np.asarray([0, 3, 5, 6]),
        blob_offsets=np.zeros(4, np.int64), dq=np.zeros(6, np.float32), min_visits=np.zeros(6, np.float32),
        holdout=np.zeros(6, bool), gen=np.ones(6, np.int32), row_start=np.zeros(1, np.int64),
        row_count=np.zeros(1, np.int64), probe=np.asarray([5]), record={}, train_rows_with_pairs=0)
    with pytest.raises(RuntimeError, match="span"):
        pairs.child_inputs(np.asarray([2, 3]))


def test_cli_plan_store_mode(run: dict[str, Path]) -> None:
    from scripts.simple_rl_sibling_pairs import main

    out = run["tmp"] / "cli_store" / "gen_0001"
    base = ["--collect", str(run["collect"]), "--seed", "3", "--holdout-frac", str(HOLDOUT)]
    with pytest.raises(SystemExit):
        main([*base, "--out", str(out), "--plan-store", "--generation", "1", "--batch-size", str(BATCH)])
    with pytest.raises(SystemExit):
        main([*base, "--out", str(out), "--run-seed", str(SEED)])   # a plan-store flag without --plan-store
    assert not out.exists()
    assert main([*base, "--out", str(out), "--plan-store", "--generation", "1", "--batch-size", str(BATCH),
                 "--run-seed", str(SEED), "--sibling-rows", str(ROWS)]) == 0
    built = json.loads((out / sib.SIDECAR_MANIFEST).read_text())
    ref = json.loads((run["store"] / "gen_0001" / sib.SIDECAR_MANIFEST).read_text())
    assert built["files"] == ref["files"]   # deterministic: the same plan gives the same bytes


def _probe_flags(run: dict[str, Path], w: float) -> list[str]:
    return ["--openings-dir", str(run["tmp"]), "--device", "cpu", "--batch-size", str(BATCH), "--holdout-frac",
            str(HOLDOUT), "--seed", str(SEED), "--lr", "1e-3", "--mirror-prob", "0", "--probe-rows", "16",
            "--w-sibling", str(w), "--sibling-rows", str(ROWS), "--sibling-dir", str(run["store"])]


def test_probe_share_and_steps_build_the_term_on_the_store(run: dict[str, Path],
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.sibling_store_probe import main, two_sig

    out = run["tmp"] / "probe" / "share.json"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(SystemExit, match="CPU only"):   # share refuses a visible GPU
        main(["share", str(out), "2", str(run["ckpt"]), str(run["run"]), "--", *_probe_flags(run, 1.0)])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert main(["share", str(out), "3", str(run["ckpt"]), str(run["run"]), "--", *_probe_flags(run, 1.0)]) == 0
    res = json.loads(out.read_text())
    assert len(res["batches"]) == 3
    assert all(b["grad_norm_root_wdl"] > 0 for b in res["batches"])
    assert any(b["grad_norm_term_w1"] > 0 and b["term_step"][0] > 0 for b in res["batches"])
    ratio = res["pooled_grad_norm_root_wdl"] / res["pooled_grad_norm_term_w1"]
    assert res["w_unrounded"] == pytest.approx(ratio)
    assert res["w"] == two_sig(ratio) > 0   # 2 significant figures, not an integer
    assert res["per_batch_ratio"]["n"] >= 1
    assert res["per_batch_ratio"]["min"] <= res["per_batch_ratio"]["median"] <= res["per_batch_ratio"]["max"]
    assert res["store"]["source"] == store_mod.PLAN_STORE_KIND
    mods = set(res["repo_modules"])
    assert {"chess_anti_engine/simple_rl/learn.py", "chess_anti_engine/simple_rl/sibling_store.py",
            "chess_anti_engine/train/trainer.py"} <= mods
    assert two_sig(1234.0) == 1200.0
    assert two_sig(0.0042) == 0.0042
    assert two_sig(0.0) == 0.0
    with pytest.raises(SystemExit, match="w = 1"):
        main(["share", str(out.with_name("w2.json")), "1", str(run["ckpt"]), str(run["run"]), "--",
              *_probe_flags(run, 2.0)])
    steps_out = run["tmp"] / "probe" / "steps.json"
    assert main(["steps", str(steps_out), "2", str(run["ckpt"]), str(run["run"]), "--", *_probe_flags(run, 3.0)]) == 0
    lines = [json.loads(x) for x in steps_out.with_suffix(".jsonl").read_text().splitlines()]
    assert [x["update"] for x in lines] == [1, 2]
    assert all(x["term_w"] == 3.0 for x in lines)   # the consumer's own w, not the flag's echo
    assert sum(x["term_step"][0] for x in lines) > 0
    assert json.loads(steps_out.read_text())["verdict"] == "PASS"


class Killed(Exception):
    pass


def test_a_store_phase_killed_after_a_snapshot_resumes_into_the_uninterrupted_phase(
        run: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl import learn as learn_mod

    calls: list[tuple[bytes, ...]] = []
    real_tensors = sib.SiblingTerm._tensors

    def spy(self: sib.SiblingTerm, ids: np.ndarray) -> Any:
        xa, xb = self.pairs.child_inputs(ids)
        calls.append((ids.tobytes(), xa.tobytes(), xb.tobytes(), self.pairs.dq[ids].tobytes()))
        return real_tensors(self, ids)

    monkeypatch.setattr(sib.SiblingTerm, "_tensors", spy)
    snap = 3
    straight = _train(run, "resume_straight", run["store"], snapshot_updates=(snap,))
    assert straight["updates"] > snap
    whole = list(calls)
    calls.clear()
    real_write = learn_mod.write_snapshot

    def die(**kw: Any) -> Any:
        rec = real_write(**kw)
        if kw["update"] == snap:
            raise Killed
        return rec

    monkeypatch.setattr(learn_mod, "write_snapshot", die)
    killed_dir = _fresh_run(run, "resume_killed")
    settings = _settings(sibling_dir=str(run["store"]), snapshot_updates=(snap,))
    with pytest.raises(Killed):
        train_generation(run_dir=killed_dir, generation=1, init_checkpoint=run["ckpt"], prev_trainer_checkpoint=None,
                         settings=settings)
    first = list(calls)
    calls.clear()
    monkeypatch.setattr(learn_mod, "write_snapshot", real_write)
    done = train_generation(run_dir=killed_dir, generation=1, init_checkpoint=run["ckpt"], prev_trainer_checkpoint=None,
                            settings=settings)
    second = list(calls)
    assert done["resumed_from_snapshot"] == snap
    # Each process first scores the probe (same calls); after it, the killed run's steps 1..3 then the resumed run's
    # steps 4..U and the probe after are exactly the uninterrupted run's calls, byte for byte.
    n_train = json.loads((run["store"] / "gen_0001" / sib.SIDECAR_MANIFEST).read_text())["totals"]["pairs_trained"]
    is_probe = [int(np.frombuffer(c[0], np.int64).min()) >= n_train for c in whole]
    n_probe = is_probe.index(False)   # the probe-before calls come first, then the steps
    assert n_probe > 0
    assert len(first) > n_probe   # the killed process trained steps 1..3 before it died
    assert second[:n_probe] == whole[:n_probe]
    assert first + second[n_probe:] == whole
    for key in ("pairs", "per_step", "steps", "probe_before", "probe_after"):
        assert done["sibling"][key] == straight["sibling"][key], key
    wa = torch.load(killed_dir / "gen_0001" / "train" / "model.pt", weights_only=False)["model"]
    wb = torch.load(run["tmp"] / "resume_straight" / "gen_0001" / "train" / "model.pt", weights_only=False)["model"]
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k
