"""simple_rl ``mirror_rule``: rows with castling rights are not mirrored.

A left-right flip of a row whose castling planes are set puts the king on
d1/d8 with castling rights -- a position that cannot occur. Under the default
``no_castling_rights`` such a row is presented unmirrored (its mirror coin is
still drawn, so every other row's decision and the RNG stream are the legacy
ones); ``all`` is the legacy rule and reproduces the old batches byte for byte.
The rule is a recorded setting: it is in the train manifest, in the snapshot
resume key and in the run-config pin, so a resume under the other rule is
refused.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding.encode import encode_position
from chess_anti_engine.moves.encode import COMPACT_POLICY_SIZE
from chess_anti_engine.replay.augment import (
    MIRROR_RULE_ARRAY_KEY,
    MIRROR_RULES,
    batch_mirror_rule,
    castling_rights_rows,
    maybe_mirror_batch_arrays,
    maybe_mirror_samples,
    mirror_x,
)
from chess_anti_engine.replay.buffer import ReplaySample
from chess_anti_engine.replay.shard import samples_to_arrays
from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.learn import TRAIN_KEYS, ScheduledSampler, TrainSettings, build_trainer, plan_batches
from tests.simple_rl_helpers import tiny_model_config

WITH_RIGHTS = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1",          # one right per side, black to move
    "4k2r/8/8/8/8/8/8/4K3 w k - 0 1",              # only the side NOT to move has a right
    "r3k3/8/8/8/8/8/8/4K2R w K - 0 1",             # only the side to move has a right
)
WITHOUT_RIGHTS = (
    "r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1",           # castling-shaped, rights gone
    "8/8/4k3/8/8/4K3/8/8 b - - 0 1",
    "rnbq1bnr/ppppkppp/8/4p3/4P3/8/PPPPKPPP/RNBQ1BNR w - - 2 3",
)
FENS = WITH_RIGHTS + WITHOUT_RIGHTS


def _fen_samples(fens: tuple[str, ...], *, seed: int, encoding: str | None = None) -> list[ReplaySample]:
    rng = np.random.default_rng(seed)
    out = []
    for fen in fens:
        legal = np.zeros(COMPACT_POLICY_SIZE, dtype=np.uint8)
        support = rng.choice(COMPACT_POLICY_SIZE, size=12, replace=False)
        legal[support] = 1
        target = np.zeros(COMPACT_POLICY_SIZE, dtype=np.float32)
        target[support] = rng.dirichlet(np.ones(12))
        x = encode_position(chess.Board(fen), input_extra_features="v2_threats", input_history_encoding=encoding)
        out.append(ReplaySample(x=x, policy_target=target, wdl_target=int(rng.integers(0, 3)), legal_mask=legal,
                                is_network_turn=True, is_selfplay=True,
                                search_wdl=rng.dirichlet(np.ones(3)).astype(np.float32)))
    return out


def _fen_arrays(fens: tuple[str, ...], *, seed: int, encoding: str | None = None) -> dict[str, np.ndarray]:
    arrs = samples_to_arrays(_fen_samples(fens, seed=seed, encoding=encoding))
    return {k: v for k, v in arrs.items() if k in TRAIN_KEYS or k.startswith("_")}


@pytest.mark.parametrize("encoding", [None, "lc0_root", "lc0_root_legacy_meta"])
def test_castling_rights_are_read_off_the_encoded_planes(encoding: str | None) -> None:
    x = np.stack([encode_position(chess.Board(f), input_extra_features="v2_threats",
                                  input_history_encoding=encoding) for f in FENS])
    assert x.shape[1:] == (175, 8, 8)
    want = np.array([chess.Board(f).castling_rights != 0 for f in FENS])
    assert want.tolist() == [True] * len(WITH_RIGHTS) + [False] * len(WITHOUT_RIGHTS)
    np.testing.assert_array_equal(castling_rights_rows(x, input_history_encoding=encoding), want)
    with pytest.raises(ValueError, match="castling planes"):
        castling_rights_rows(x[:, :90], input_history_encoding=encoding)  # unreadable is never "none"


def test_no_castling_rights_rule_never_mirrors_a_castling_row_and_keeps_the_coins() -> None:
    arrs = _fen_arrays(FENS, seed=1)
    has = castling_rights_rows(arrs["x"])
    for prob in (1.0, 0.5):
        rng_all, rng_new = np.random.default_rng(9), np.random.default_rng(9)
        legacy = maybe_mirror_batch_arrays(arrs, rng=rng_all, prob=prob, rule="all")
        new = maybe_mirror_batch_arrays({**arrs, MIRROR_RULE_ARRAY_KEY: "no_castling_rights"}, rng=rng_new,
                                        prob=prob, rule="no_castling_rights")
        assert rng_all.bit_generator.state == rng_new.bit_generator.state  # one coin per row either way
        for k in ("x", "policy_target", "legal_mask"):
            np.testing.assert_array_equal(new[k][has], arrs[k][has], err_msg=k)       # castling rows untouched
            np.testing.assert_array_equal(new[k][~has], legacy[k][~has], err_msg=k)   # the rest: the legacy result
    # prob 1 under the legacy rule really does flip the castling rows (the guard above is not vacuous)
    legacy = maybe_mirror_batch_arrays(arrs, rng=np.random.default_rng(9), prob=1.0, rule="all")
    for i in np.flatnonzero(has):
        np.testing.assert_array_equal(legacy["x"][i], mirror_x(arrs["x"][i]))
        assert not np.array_equal(legacy["x"][i], arrs["x"][i])
    with pytest.raises(ValueError, match="mirror_rule"):
        maybe_mirror_batch_arrays(arrs, rng=np.random.default_rng(0), prob=0.5, rule="none")


def test_the_sample_list_path_follows_the_same_rule() -> None:
    samples = _fen_samples(FENS, seed=2)
    rng_all, rng_new = np.random.default_rng(4), np.random.default_rng(4)
    legacy = maybe_mirror_samples(samples, rng=rng_all, prob=1.0, rule="all")
    new = maybe_mirror_samples(samples, rng=rng_new, prob=1.0, rule="no_castling_rights")
    assert rng_all.bit_generator.state == rng_new.bit_generator.state
    for s, a, b, fen in zip(samples, legacy, new, FENS, strict=True):
        if fen in WITH_RIGHTS:
            assert b is s
            assert not np.array_equal(a.x, s.x)
        else:
            np.testing.assert_array_equal(b.x, a.x)
            np.testing.assert_array_equal(b.policy_target, a.policy_target)


def _served_batches(settings: TrainSettings, rows: dict[str, np.ndarray], *, batch: int) -> list[dict[str, Any]]:
    """Every host batch the Trainer builds for one exact-once phase (rows + mirror)."""
    trainer = build_trainer(tiny_model_config(), settings, log_dir=None)
    n = int(rows["x"].shape[0])
    batches, _ = plan_batches(n, batch_size=batch, sl_frac=0.0, sl_available=0, rng=np.random.default_rng(11))
    sampler = ScheduledSampler(rows, batches, rng=np.random.default_rng(11 ^ 0x5A5A), mirror_rule=settings.mirror_rule)
    out = [trainer._sample_batch_host(sampler, batch_size=batch, mirror_prob=trainer.mirror_prob)
           for _ in batches]
    assert sampler.cursor == len(batches)
    return out


def _legacy_fixture_rows() -> dict[str, np.ndarray]:
    from tests.test_simple_rl_accum_steps import _arrays

    fen = _fen_arrays(FENS * 3, seed=5)
    rnd = _arrays(19, seed=6)
    return {k: np.concatenate([fen[k], rnd[k]]) for k in fen if not k.startswith("_")}


def _digest(batches: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for b in batches:
        for k in sorted(b):
            a = np.ascontiguousarray(np.asarray(b[k]))
            h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode())
            h.update(a.tobytes())
    return h.hexdigest()


# Measured on origin/main ff6395cf0 (before mirror_rule existed) with the same
# fixture, sampler seed and TrainSettings(device="cpu", mirror_prob=0.5).
LEGACY_DIGEST = "bb675bb082cdef8bb08b6c3d2bf0536b2342ad6c13febe4046e6e11eb01f6fea"


def test_all_reproduces_the_legacy_batches_byte_for_byte() -> None:
    rows = _legacy_fixture_rows()
    batches = _served_batches(TrainSettings(device="cpu", mirror_prob=0.5, mirror_rule="all"), rows, batch=8)
    assert _digest(batches) == LEGACY_DIGEST
    new = _served_batches(TrainSettings(device="cpu", mirror_prob=0.5), rows, batch=8)
    assert _digest(new) != LEGACY_DIGEST   # the default is the new rule, and it changes castling rows only


def test_the_trainer_built_from_settings_applies_the_rule() -> None:
    """Through build_trainer and the Trainer's own batch path (the production consumer)."""
    rows = _fen_arrays(FENS * 2, seed=7)
    has = castling_rights_rows(rows["x"])
    assert TrainSettings().mirror_rule == "no_castling_rights"
    for rule in MIRROR_RULES:
        settings = TrainSettings(device="cpu", mirror_prob=1.0, mirror_rule=rule)
        got = _served_batches(settings, rows, batch=len(FENS) * 2)
        assert len(got) == 1
        # the legacy rule is the untagged batch; the new rule tags it for the Trainer's batch path
        assert got[0].get(MIRROR_RULE_ARRAY_KEY) == (None if rule == "all" else rule)
        x = np.asarray(got[0]["x"])
        # the batch order is shuffled: find each stored row in it, flipped or not
        flipped = np.array([any(np.array_equal(xb, mirror_x(xr)) and not np.array_equal(xb, xr) for xb in x)
                            for xr in rows["x"]])
        unflipped = np.array([any(np.array_equal(xb, xr) for xb in x) for xr in rows["x"]])
        if rule == "all":
            assert flipped.all()
        else:
            np.testing.assert_array_equal(unflipped, has)
            np.testing.assert_array_equal(flipped, ~has)
    with pytest.raises(ValueError, match="mirror_rule"):
        TrainSettings(mirror_rule="castling").validate()


def test_an_untagged_batch_keeps_the_legacy_rule_and_a_conflict_is_refused() -> None:
    """The production distributed trainer serves untagged batches: unchanged. A tag that
    contradicts an explicitly requested rule is refused, never silently resolved."""
    arrs = _fen_arrays(FENS, seed=3)
    assert batch_mirror_rule(arrs) == "all"
    tagged: dict[str, Any] = {**arrs, MIRROR_RULE_ARRAY_KEY: "no_castling_rights"}
    assert batch_mirror_rule(tagged) == "no_castling_rights"
    has = castling_rights_rows(arrs["x"])
    out = maybe_mirror_batch_arrays(tagged, rng=np.random.default_rng(1), prob=1.0)
    np.testing.assert_array_equal(out["x"][has], arrs["x"][has])
    with pytest.raises(ValueError, match="carries mirror rule"):
        maybe_mirror_batch_arrays(tagged, rng=np.random.default_rng(1), prob=1.0, rule="all")
    with pytest.raises(ValueError, match="mirror_rule"):
        batch_mirror_rule({**arrs, MIRROR_RULE_ARRAY_KEY: "bogus"})
    # an untagged batch under the new rule is refused, never mirrored under the legacy rule
    with pytest.raises(ValueError, match="no _mirror_rule tag"):
        maybe_mirror_batch_arrays(arrs, rng=np.random.default_rng(1), prob=1.0, rule="no_castling_rights")


def _key(tmp_path: Path, settings: TrainSettings) -> str:
    return learn.snapshot_resume_key(settings=settings, generation=1, init_checkpoint=tmp_path / "init.pt",
                                     prev_trainer_checkpoint=None, run_dir=tmp_path, gens=[1],
                                     probe_path=tmp_path / "probe.npz",
                                     batches=[(np.arange(4), np.zeros(0, np.int64))])


def test_snapshot_resume_key_refuses_the_other_rule(tmp_path: Path) -> None:
    for name in ("init.pt", "probe.npz"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "gen_0001" / "collect").mkdir(parents=True)
    (tmp_path / "gen_0001" / "collect" / "manifest.json").write_text("{}")
    real_asdict = learn.asdict

    def old_asdict(obj: Any) -> dict[str, Any]:   # the settings as code before mirror_rule wrote them
        d = real_asdict(obj)
        del d["mirror_rule"]
        return d

    base = TrainSettings(device="cpu")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(learn, "asdict", old_asdict)
        old = _key(tmp_path, base)
    legacy = dataclasses.replace(base, mirror_rule="all")
    assert _key(tmp_path, legacy) == old            # a phase begun on older code resumes under "all"
    assert _key(tmp_path, base) != old              # ... and is refused under the new default
    assert _key(tmp_path, base) != _key(tmp_path, legacy)


def test_run_config_pin_refuses_a_resume_under_the_other_rule(tmp_path: Path) -> None:
    from scripts import simple_rl_loop as loop

    run = tmp_path / "run"
    run.mkdir()
    argv = ["run", "--run-dir", str(run), "--openings-dir", str(tmp_path), "--generations", "1", "--random-init"]
    a = loop.parser().parse_args(argv)
    assert a.mirror_rule == "no_castling_rights"
    loop.check_run_config(a, run)
    stored = json.loads((run / "run_config.json").read_text())
    assert stored["settings"]["mirror_rule"] == "no_castling_rights"
    stored["settings"].pop("mirror_rule")           # a run pinned before the flag existed
    (run / "run_config.json").write_text(json.dumps(stored))
    with pytest.raises(SystemExit, match="mirror_rule"):
        loop.check_run_config(a, run)
    loop.check_run_config(loop.parser().parse_args([*argv, "--mirror-rule", "all"]), run)   # legacy: accepted
    assert loop.train_settings(loop.parser().parse_args([*argv, "--mirror-rule", "all"]), run).mirror_rule == "all"


@pytest.mark.parametrize("with_replacement", [False, True])
def test_the_train_manifest_records_the_rule_and_the_rows_it_kept(tmp_path: Path, with_replacement: bool) -> None:
    from chess_anti_engine.replay.shard import save_local_shard_arrays
    from chess_anti_engine.simple_rl.learn import train_generation
    from tests.simple_rl_helpers import save_tiny_checkpoint

    run = tmp_path / "run"
    (run / "gen_0000").mkdir(parents=True)
    save_tiny_checkpoint(run / "gen_0000" / "model.pt", seed=0)
    shard_dir = run / "gen_0001" / "collect" / "shards"
    shard_dir.mkdir(parents=True)
    fens = FENS * 4
    n = len(fens)
    save_local_shard_arrays(shard_dir / "shard_00000.zarr", arrs=samples_to_arrays(_fen_samples(fens, seed=8)))
    np.savez(shard_dir / "shard_00000.meta.npz", game_id=np.arange(n, dtype=np.int64) + 1000,
             ply_index=np.arange(n, dtype=np.int32), opening_id=np.asarray(["o"] * n),
             tb_policy_override=np.zeros(n, dtype=bool), x_hash=np.arange(n, dtype=np.uint64))
    (shard_dir.parent / "manifest.json").write_text("{}")
    extra: dict[str, Any] = {"sample_with_replacement": True, "updates": 2} if with_replacement else {}
    settings = TrainSettings(device="cpu", batch_size=8, holdout_frac=0.0, seed=3, lr=1e-4, **extra)
    summary = train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                               prev_trainer_checkpoint=None, settings=settings)
    manifest = json.loads((run / "gen_0001" / "train" / "manifest.json").read_text())
    assert manifest["config"]["settings"]["mirror_rule"] == "no_castling_rights"
    assert manifest["config"]["realised"]["mirror_rule"] == "no_castling_rights"   # read off the sampler
    m = summary["mirror"]
    assert m["rule"] == "no_castling_rights"
    assert m["counted_over"] == ("window" if with_replacement else "presented")
    assert m["rows"] == n
    assert m["castling_rights_rows"] == 4 * len(WITH_RIGHTS)
    assert m["eligible_rows"] == 4 * len(WITHOUT_RIGHTS)
    assert m["expected_mirrored_share"] == pytest.approx(0.5 * len(WITHOUT_RIGHTS) / len(FENS))
    if not with_replacement:
        assert summary["presentation_histograms"]["1"]["histogram"] == {"1": n}   # every row presented exactly once


@pytest.mark.parametrize("with_replacement", [False, True])
@pytest.mark.parametrize("rule", MIRROR_RULES)
def test_train_generation_never_feeds_the_model_a_mirrored_castling_row(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rule: str, with_replacement: bool) -> None:
    """The outermost observation: the inputs the model is actually called with during a
    whole ``train_generation`` phase (mirror_prob 1). Under the new rule no input is the
    flip of a row with castling rights while rows without rights are flipped; under the
    legacy rule the castling rows are flipped too."""
    import torch

    from chess_anti_engine.replay.shard import save_local_shard_arrays
    from chess_anti_engine.simple_rl.learn import train_generation
    from tests.simple_rl_helpers import save_tiny_checkpoint

    run = tmp_path / "run"
    (run / "gen_0000").mkdir(parents=True)
    save_tiny_checkpoint(run / "gen_0000" / "model.pt", seed=0)
    shard_dir = run / "gen_0001" / "collect" / "shards"
    shard_dir.mkdir(parents=True)
    fens = FENS * 2
    n = len(fens)
    stored = _fen_samples(fens, seed=9)
    save_local_shard_arrays(shard_dir / "shard_00000.zarr", arrs=samples_to_arrays(stored))
    np.savez(shard_dir / "shard_00000.meta.npz", game_id=np.arange(n, dtype=np.int64) + 1000,
             ply_index=np.arange(n, dtype=np.int32), opening_id=np.asarray(["o"] * n),
             tb_policy_override=np.zeros(n, dtype=bool), x_hash=np.arange(n, dtype=np.uint64))
    (shard_dir.parent / "manifest.json").write_text("{}")
    seen: list[np.ndarray] = []
    real_build = learn.build_trainer

    def build(*a: Any, **kw: Any) -> Any:
        trainer = real_build(*a, **kw)

        def grab(_module: Any, args: Any) -> None:
            if torch.is_grad_enabled():   # training forwards only (held-out / probe run under no_grad)
                seen.append(args[0].detach().float().cpu().numpy().copy())

        trainer.model.register_forward_pre_hook(grab)
        return trainer

    monkeypatch.setattr(learn, "build_trainer", build)
    # with replacement: the WindowSampler path, 6 draws of 8 from the window
    extra: dict[str, Any] = {"sample_with_replacement": True, "updates": 6} if with_replacement else {}
    settings = TrainSettings(device="cpu", batch_size=8, holdout_frac=0.0, seed=3, lr=1e-4, mirror_prob=1.0,
                             mirror_rule=rule, **extra)
    summary = train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                               prev_trainer_checkpoint=None, settings=settings)
    assert summary["mirror"]["served_batches_by_rule"] == {rule: 6 if with_replacement else -(-n // 8)}
    assert seen, "the model was never called in training"
    inputs = np.concatenate(seen)
    assert inputs.shape[0] == (48 if with_replacement else n)   # exact-once: every stored row fed once

    def fed(target: np.ndarray) -> bool:   # rows are stored float16: compare at that precision
        t = np.asarray(target).astype(np.float16).astype(np.float32)
        return any(np.array_equal(row, t) for row in inputs)

    flipped_castling = [fed(mirror_x(s.x).astype(np.float32)) for s, f in zip(stored, fens, strict=True)
                        if f in WITH_RIGHTS]
    flipped_plain = [fed(mirror_x(s.x).astype(np.float32)) for s, f in zip(stored, fens, strict=True)
                     if f in WITHOUT_RIGHTS]
    if with_replacement:   # random draws: not every row is fed, but at prob 1 every fed eligible row is flipped
        assert any(flipped_plain)
        assert not any(fed(s.x) for s, f in zip(stored, fens, strict=True) if f in WITHOUT_RIGHTS)
        if rule == "all":
            assert any(flipped_castling)
        else:
            assert not any(flipped_castling)
        return
    assert all(flipped_plain)
    if rule == "all":
        assert all(flipped_castling)
    else:
        assert not any(flipped_castling)
        assert all(fed(s.x.astype(np.float32)) for s, f in zip(stored, fens, strict=True) if f in WITH_RIGHTS)


def test_a_phase_whose_batches_lost_the_tag_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """What was served, not what the sampler was told: if the batches reach the Trainer untagged
    (here: the tagging step disabled), the phase raises instead of sealing a legacy-mirrored phase."""
    from chess_anti_engine.replay.shard import save_local_shard_arrays
    from chess_anti_engine.simple_rl.learn import train_generation
    from tests.simple_rl_helpers import save_tiny_checkpoint

    run = tmp_path / "run"
    (run / "gen_0000").mkdir(parents=True)
    save_tiny_checkpoint(run / "gen_0000" / "model.pt", seed=0)
    shard_dir = run / "gen_0001" / "collect" / "shards"
    shard_dir.mkdir(parents=True)
    n = len(FENS)
    save_local_shard_arrays(shard_dir / "shard_00000.zarr", arrs=samples_to_arrays(_fen_samples(FENS, seed=10)))
    np.savez(shard_dir / "shard_00000.meta.npz", game_id=np.arange(n, dtype=np.int64) + 1000,
             ply_index=np.arange(n, dtype=np.int32), opening_id=np.asarray(["o"] * n),
             tb_policy_override=np.zeros(n, dtype=bool), x_hash=np.arange(n, dtype=np.uint64))
    (shard_dir.parent / "manifest.json").write_text("{}")
    monkeypatch.setattr(learn, "with_mirror_rule", lambda batch, rule: batch)
    with pytest.raises(RuntimeError, match="served batches carried"):
        train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                         prev_trainer_checkpoint=None,
                         settings=TrainSettings(device="cpu", batch_size=8, holdout_frac=0.0, seed=3, lr=1e-4))
    assert not (run / "gen_0001" / "train" / "manifest.json").exists()   # never sealed
