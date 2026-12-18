"""simple_rl learn step: the auxiliary-target weights (soft / future / moves-left) and policy-surprise weighting.

Every setting here is default-off, so each test asks the repo's standing question of it: does a value that was
accepted change the production path (the batch ``compute_loss`` receives, the loss kwargs it is called with, the
weights the phase writes), and does the default change nothing.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.learn import (
    KEY_EXCLUDED,
    KEY_NEUTRAL_DEFAULTS,
    LEVER_OFF_SETTINGS,
    TrainSettings,
    load_window,
    policy_surprise_weights,
    policy_target_prior_kl,
    recorded_settings,
    soft_policy_target,
    train_generation,
    trainer_kwargs,
)
from tests.simple_rl_helpers import save_tiny_checkpoint, tiny_model

WIDTH = 40


def _settings(**kw: Any) -> TrainSettings:
    base: dict[str, Any] = {"device": "cpu", "batch_size": 8, "holdout_frac": 0.0, "seed": 7, "lr": 1e-3,
                            "mirror_prob": 0.0}
    return TrainSettings(**{**base, **kw})


# ---------------------------------------------------------------------------
# numpy: the surprise weights and the derived soft target
# ---------------------------------------------------------------------------

def _stat_rows(n: int, seed: int) -> dict[str, np.ndarray]:
    """Rows with a stored target and a stored root prior on a 10-move support (no torch, no shard)."""
    rng = np.random.default_rng(seed)
    target = np.zeros((n, WIDTH), np.float32)
    log_prior = np.zeros((n, WIDTH), np.float32)
    visits = np.full((n, WIDTH), -1.0, np.float32)
    for i in range(n):
        support = rng.choice(WIDTH, size=10, replace=False)
        target[i, support] = rng.dirichlet(np.ones(10))
        log_prior[i, support] = np.log(rng.dirichlet(np.ones(10)))
        visits[i, support] = rng.integers(0, 5, size=10)
    return {"x": np.zeros((n, 1), np.float32), "policy_target": target, "root_log_prior": log_prior,
            "root_child_visits": visits, "has_root_log_prior": np.ones(n, np.uint8),
            "has_policy": np.ones(n, np.uint8), "is_network_turn": np.ones(n, bool)}


def _ids(*gens: tuple[int, int]) -> np.ndarray:
    return np.concatenate([np.stack([np.full(n, g, np.int64), np.arange(n, dtype=np.int64)], axis=1) for g, n in gens])


def _concat(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def _kl(rows: dict[str, np.ndarray], i: int) -> float:
    s = rows["root_child_visits"][i] >= 0
    p = np.exp(rows["root_log_prior"][i][s].astype(np.float64))
    p /= p.sum()
    t = rows["policy_target"][i][s].astype(np.float64)
    t /= t.sum()
    return float(sum(a * (np.log(a) - np.log(b)) for a, b in zip(t, p, strict=True) if a > 0))


def test_kl_is_target_to_prior_not_the_reverse() -> None:
    rows = _stat_rows(6, seed=1)
    got = policy_target_prior_kl(rows, np.arange(6))
    forward = np.asarray([_kl(rows, i) for i in range(6)])
    np.testing.assert_allclose(got, forward, rtol=1e-9)
    # the stored priority_policy_kl direction, KL(prior || target), is a different number on these rows
    s = rows["root_child_visits"][0] >= 0
    p = np.exp(rows["root_log_prior"][0][s].astype(np.float64))
    p /= p.sum()
    t = rows["policy_target"][0][s].astype(np.float64)
    reverse = float((p * (np.log(p) - np.log(t / t.sum()))).sum())
    assert abs(reverse - got[0]) > 1e-3


def test_weights_follow_the_formula_with_mean_one_per_collected_generation() -> None:
    a, b = _stat_rows(30, seed=2), _stat_rows(50, seed=3)
    b["root_log_prior"] = (b["root_log_prior"] * 3).astype(np.float32)  # another KL scale in generation 2
    rows, ids = _concat(a, b), _ids((1, 30), (2, 50))
    w, rec = policy_surprise_weights(rows, ids, 0.5)
    kl = np.asarray([_kl(rows, i) for i in range(80)])
    assert kl[:30].mean() != pytest.approx(kl[30:].mean(), rel=0.2)  # the fixture's generations really differ
    for sl, g in ((slice(0, 30), "1"), (slice(30, 80), "2")):
        np.testing.assert_allclose(w[sl], 0.5 + 0.5 * kl[sl] / kl[sl].mean(), rtol=1e-5)
        assert float(w[sl].astype(np.float64).mean()) == pytest.approx(1.0, abs=1e-6)
        r = rec["generations"][g]
        assert r["weight"]["mean"] == pytest.approx(1.0, abs=1e-6)
        assert r["weight"]["min"] < 0.9 < 1.1 < r["weight"]["max"]
        assert r["weight"]["min"] <= r["weight"]["p50"] <= r["weight"]["p99"] <= r["weight"]["max"]
        assert r["mean_kl"] == pytest.approx(kl[sl].mean())
    # A window-wide mean would give generation 1 a mean far from 1.
    window = 0.5 + 0.5 * kl / kl.mean()
    assert abs(window[:30].mean() - 1.0) > 0.05
    assert rec["direction"].startswith("KL(stored policy_target || stored root prior)")


def test_a_rows_weight_is_the_same_in_every_window_and_row_order() -> None:
    a, b = _stat_rows(30, seed=2), _stat_rows(50, seed=3)
    both, _ = policy_surprise_weights(_concat(a, b), _ids((1, 30), (2, 50)), 0.5)
    alone, _ = policy_surprise_weights(b, _ids((2, 50)), 0.5)       # generation 2's first presentation
    later, _ = policy_surprise_weights(_concat(b, _stat_rows(20, seed=4)), _ids((2, 50), (3, 20)), 0.5)
    np.testing.assert_array_equal(both[30:], alone)
    np.testing.assert_array_equal(later[:50], alone)
    perm = np.random.default_rng(0).permutation(50)
    shuffled, _ = policy_surprise_weights({k: v[perm] for k, v in b.items()}, _ids((2, 50))[perm], 0.5)
    np.testing.assert_allclose(shuffled, alone[perm], rtol=1e-6)


def test_zero_kl_rows_missing_priors_and_a_zero_mean_generation() -> None:
    rows = _stat_rows(12, seed=5)
    for i in (0, 1):  # target == prior: KL 0
        s = rows["root_child_visits"][i] >= 0
        rows["root_log_prior"][i][s] = np.log(rows["policy_target"][i][s])
    rows["has_root_log_prior"][2] = 0   # a solved root: no statistics stored
    rows["has_policy"][3] = 0           # a value-only row
    w, rec = policy_surprise_weights(rows, _ids((1, 12)), 0.25)
    np.testing.assert_allclose(w[:2], 0.75, atol=1e-5)
    assert w[2] == 1.0
    assert w[3] == 1.0
    used = np.asarray([i for i in range(12) if i not in (2, 3)])
    assert float(w[used].astype(np.float64).mean()) == pytest.approx(1.0, abs=1e-6)
    r = rec["generations"]["1"]
    assert (r["policy_rows"], r["weighted_rows"], r["policy_rows_without_prior"]) == (11, 10, 1)
    assert r["zero_kl_rows"] == 2
    assert r["all_one"] is False
    flat = _stat_rows(8, seed=6)
    for i in range(8):
        s = flat["root_child_visits"][i] >= 0
        flat["root_log_prior"][i][s] = np.log(flat["policy_target"][i][s])
    w0, rec0 = policy_surprise_weights(flat, _ids((1, 8)), 1.0)
    np.testing.assert_array_equal(w0, np.ones(8, np.float32))
    assert rec0["generations"]["1"]["all_one"] is True


def test_rows_that_cannot_be_weighted_are_refused() -> None:
    rows = _stat_rows(8, seed=7)
    with pytest.raises(ValueError, match=r"carry no .*root_log_prior"):
        policy_surprise_weights({k: v for k, v in rows.items() if not k.startswith("root_")
                                 and k != "has_root_log_prior"}, _ids((1, 8)), 0.5)
    old = dict(rows, has_root_log_prior=np.concatenate([np.ones(4, np.uint8), np.zeros(4, np.uint8)]))
    with pytest.raises(ValueError, match="no policy row of generation 2"):   # an older generation in the window
        policy_surprise_weights(old, _ids((1, 4), (2, 4)), 0.5)
    off = _stat_rows(4, seed=8)
    outside = int(np.flatnonzero(off["root_child_visits"][0] < 0)[0])
    off["policy_target"][0, outside] = 0.1
    with pytest.raises(ValueError, match="outside the stored root support"):
        policy_surprise_weights(off, _ids((1, 4)), 0.5)


def test_derived_soft_target_is_collections_temperature_arithmetic() -> None:
    from chess_anti_engine.selfplay.temperature import apply_policy_temperature

    rows = _stat_rows(5, seed=9)
    for temp in (2.0, 4.0, 1.0):
        got = soft_policy_target(rows["policy_target"], temp)
        want = np.stack([apply_policy_temperature(r, temp) for r in rows["policy_target"]])
        np.testing.assert_allclose(got, want, atol=1e-6)
        np.testing.assert_allclose(got.sum(axis=1), 1.0, atol=1e-9)
        assert (got[rows["policy_target"] == 0] == 0).all()
    assert not np.allclose(soft_policy_target(rows["policy_target"], 2.0), soft_policy_target(rows["policy_target"], 4.0))


def test_small_temperatures_keep_a_normalised_soft_target_as_collection_does() -> None:
    from chess_anti_engine.selfplay.temperature import apply_policy_temperature

    rows = _stat_rows(5, seed=9)
    rows["policy_target"][0] = 0.0
    rows["policy_target"][0, :3] = (0.4, 0.35, 0.25)   # the review's example row
    for temp in (0.001, 0.0005):                       # every plain power underflows to 0 at these
        assert float(np.power(0.4, 1.0 / temp)) == 0.0
        got = soft_policy_target(rows["policy_target"], temp)
        want = np.stack([apply_policy_temperature(r, temp) for r in rows["policy_target"]])
        np.testing.assert_allclose(got, want, atol=1e-6)
        np.testing.assert_allclose(got.sum(axis=1), 1.0, atol=1e-9)
        assert got[0, 0] == pytest.approx(1.0)         # the row's maximum keeps its mass
        info = learn.derive_soft_targets(dict(rows), temp)
        assert info["rows"] == 5


def test_soft_rows_are_exactly_the_policy_rows_and_a_massless_derived_row_is_refused() -> None:
    rows = _stat_rows(6, seed=10)
    rows["has_policy"][2] = 0            # a value-only (fast playout-cap) row
    rows["policy_target"][2] = 0.0
    info = learn.derive_soft_targets(rows, 4.0)
    np.testing.assert_array_equal(rows["has_policy_soft"], rows["has_policy"])
    assert not rows["policy_soft_target"][2].any()
    assert (rows["policy_soft_target"][[0, 1, 3, 4, 5]].astype(np.float64).sum(axis=1) > 0.99).all()
    assert (info["rows"], info["main_policy_rows"]) == (5, 5)
    cover = learn.check_aux_targets(rows, _ids((1, 6)), _settings(w_soft=1.0))
    assert cover is not None
    assert (cover["1"]["soft_rows"], cover["1"]["policy_rows"], cover["1"]["network_turn_rows"]) == (5, 5, 6)
    # a soft flag on a row without a main policy target is caught by the coverage check
    with pytest.raises(RuntimeError, match="must cover exactly the policy rows"):
        learn.check_aux_targets(dict(rows, has_policy_soft=np.ones(6, np.uint8)), _ids((1, 6)), _settings(w_soft=1.0))
    # a policy row whose stored target has no mass cannot train the term: refused, not counted as covered
    empty = _stat_rows(6, seed=10)
    empty["policy_target"][1] = 0.0
    with pytest.raises(ValueError, match="sums to 0"):
        learn.derive_soft_targets(empty, 4.0)


def _future_rows(n: int, seed: int) -> dict[str, np.ndarray]:
    rows = _stat_rows(n, seed)
    rows["future_policy_target"] = rows["policy_target"].copy()
    rows["has_future"] = np.ones(n, np.uint8)
    rows["future_legal_mask"] = (rows["root_child_visits"] >= 0).astype(np.uint8)
    rows["has_future_legal_mask"] = np.ones(n, np.uint8)
    return rows


def test_a_generation_without_a_future_target_is_refused() -> None:
    rows, ids = _future_rows(8, seed=11), _ids((1, 4), (2, 4))
    rows["has_future"][7] = 0
    rows["has_future_legal_mask"][6] = 0
    cover = learn.check_aux_targets(rows, ids, _settings(w_future=0.15))
    assert cover is not None
    assert (cover["1"]["future_rows"], cover["1"]["future_rows_with_legal_mask"]) == (4, 4)
    assert (cover["2"]["future_rows"], cover["2"]["future_rows_with_legal_mask"]) == (3, 2)
    rows["has_future"][4:] = 0           # generation 2 (older shards in the window) carries none
    with pytest.raises(ValueError, match="no row of generation 2 carries a future-policy target"):
        learn.check_aux_targets(rows, ids, _settings(w_future=0.15))
    assert learn.check_aux_targets(rows, ids, _settings()) is None      # off: nothing checked


def test_a_future_target_on_a_row_without_a_main_policy_target_is_refused() -> None:
    rows, ids = _future_rows(8, seed=12), _ids((1, 8))
    rows["has_policy"][3] = 0            # has_future stays 1 on it
    with pytest.raises(ValueError, match="1 rows carry a future-policy target without a main policy target"):
        learn.check_aux_targets(rows, ids, _settings(w_future=0.15))
    rows["has_future"][3] = 0
    cover = learn.check_aux_targets(rows, ids, _settings(w_future=0.15))
    assert cover is not None
    assert cover["1"]["future_rows"] == 7


def test_one_hot_targets_are_counted_with_their_weights_and_the_cap_clips_without_renormalising() -> None:
    rows = _stat_rows(40, seed=13)
    s = np.flatnonzero(rows["root_child_visits"][0] >= 0)
    rows["policy_target"][0] = 0.0
    rows["policy_target"][0, s[0]] = 1.0     # a tablebase-corrected row: one-hot target, the search's prior kept
    rows["root_log_prior"][0, s] = np.log(np.asarray([1e-6] + [(1 - 1e-6) / 9] * 9)).astype(np.float32)
    w, rec = policy_surprise_weights(rows, _ids((1, 40)), 0.5)
    kl = np.asarray([_kl(rows, i) for i in range(40)])
    assert kl[0] == pytest.approx(-np.log(1e-6), rel=1e-4)      # KL of a one-hot target = -log prior(move)
    gen = rec["generations"]["1"]
    assert gen["one_hot"]["rows"] == 1
    assert gen["one_hot"]["weight_mean"] == gen["one_hot"]["weight_max"] == pytest.approx(float(w[0]))
    assert float(w[0]) == pytest.approx(0.5 + 0.5 * kl[0] / kl.mean(), rel=1e-5)
    assert gen["weight_max"] == gen["weight"]["max"] == float(w.max()) == float(w[0])
    assert "cap" not in rec
    assert not {"capped_rows", "weight_uncapped_max"} & set(gen)
    none = policy_surprise_weights(_stat_rows(10, seed=14), _ids((1, 10)), 0.5)[1]["generations"]["1"]["one_hot"]
    assert none == {"rows": 0, "weight_mean": None, "weight_max": None}
    # cap 0 is the uncapped path exactly; a cap clips and leaves every other weight alone
    same, _ = policy_surprise_weights(rows, _ids((1, 40)), 0.5, 0.0)
    np.testing.assert_array_equal(same, w)
    capped, crec = policy_surprise_weights(rows, _ids((1, 40)), 0.5, 1.5)
    over = w > 1.5
    assert 0 < int(over.sum()) < 40
    np.testing.assert_array_equal(capped[~over], w[~over])
    assert (capped[over] == np.float32(1.5)).all()
    cgen = crec["generations"]["1"]
    assert crec["cap"] == 1.5
    assert cgen["capped_rows"] == int(over.sum())
    assert cgen["weight_uncapped_max"] == float(w.max())
    assert cgen["weight_max"] == 1.5
    assert cgen["weight_mean_policy_rows"] == pytest.approx(float(capped.astype(np.float64).mean()))
    assert cgen["weight_mean_policy_rows"] < 1.0 - 1e-3


# ---------------------------------------------------------------------------
# settings: refusals, records, pins
# ---------------------------------------------------------------------------

def test_settings_refuse_what_the_levers_cannot_honour() -> None:
    for name in ("w_soft", "w_future", "w_moves_left"):
        with pytest.raises(ValueError, match=name):
            _settings(**{name: -0.1}).validate()
        with pytest.raises(ValueError, match="sl_mix_frac"):
            _settings(**{name: 0.5}, sl_mix_frac=0.25, sl_mix_dir="x").validate()
    for temp in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="soft_policy_temp"):
            _settings(w_soft=1.0, soft_policy_temp=temp).validate()
    with pytest.raises(ValueError, match="would be ignored"):
        _settings(soft_policy_temp=4.0).validate()
    with pytest.raises(ValueError, match="accum_steps"):
        _settings(w_future=0.1, accum_steps=2).validate()
    for mix in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="policy_surprise_mix"):
            _settings(policy_surprise_mix=mix).validate()
    with pytest.raises(ValueError, match="would be ignored"):
        _settings(policy_surprise_mix=0.5, w_policy=0.0).validate()
    with pytest.raises(ValueError, match="sl_mix_frac"):
        _settings(policy_surprise_mix=0.5, sl_mix_frac=0.25, sl_mix_dir="x").validate()
    with pytest.raises(ValueError, match="trunk_grad_probe"):
        _settings(trunk_grad_probe=True, sample_with_replacement=True).validate()
    # The soft target and the surprise KL read the STORED target; these two settings rewrite the main term's.
    for lever in ({"w_soft": 1.0}, {"w_future": 0.15}, {"w_moves_left": 0.02}, {"policy_surprise_mix": 0.5}):
        for rewrite in ({"policy_prior_mix": 0.5}, {"policy_target_temp": 1.5}):
            with pytest.raises(ValueError, match="derived from the stored policy target"):
                _settings(**lever, **rewrite).validate()
    for cap in (0.5, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="policy_surprise_cap"):
            _settings(policy_surprise_mix=0.5, policy_surprise_cap=cap).validate()
    with pytest.raises(ValueError, match="would be ignored"):
        _settings(policy_surprise_cap=4.0).validate()
    _settings(w_soft=1.0, soft_policy_temp=4.0, w_future=0.15, w_moves_left=0.02, policy_surprise_mix=1.0,
              policy_surprise_cap=4.0, trunk_grad_probe=True).validate()


def test_off_values_are_left_out_of_every_record_so_older_manifests_round_trip() -> None:
    default = recorded_settings(_settings())
    assert not set(LEVER_OFF_SETTINGS) & set(default)
    # A manifest sealed before the fields existed (no lever key) builds the same settings and records itself.
    assert recorded_settings(TrainSettings(**default)) == default
    on = _settings(w_soft=1.0, soft_policy_temp=4.0, w_future=0.15, policy_surprise_mix=0.5)
    rec = recorded_settings(on)
    assert {k: rec[k] for k in ("w_soft", "soft_policy_temp", "w_future", "policy_surprise_mix")} == {
        "w_soft": 1.0, "soft_policy_temp": 4.0, "w_future": 0.15, "policy_surprise_mix": 0.5}
    assert "w_moves_left" not in rec
    assert TrainSettings(**rec) == on
    assert recorded_settings(TrainSettings(**rec)) == rec
    # The defaults ARE the off values, and the resume key drops exactly them.
    assert {k: getattr(TrainSettings(), k) for k in LEVER_OFF_SETTINGS} == LEVER_OFF_SETTINGS
    assert {k: KEY_NEUTRAL_DEFAULTS[k] for k in LEVER_OFF_SETTINGS if k != "trunk_grad_probe"} == {
        k: v for k, v in LEVER_OFF_SETTINGS.items() if k != "trunk_grad_probe"}
    assert "trunk_grad_probe" in KEY_EXCLUDED


def test_the_trainer_is_built_with_the_configured_auxiliary_weights() -> None:
    off = trainer_kwargs(_settings())
    assert (off["w_soft"], off["w_future"], off["w_moves_left"]) == (0.0, 0.0, 0.0)
    on = trainer_kwargs(_settings(w_soft=0.7, w_future=0.15, w_moves_left=0.02))
    assert (on["w_soft"], on["w_future"], on["w_moves_left"]) == (0.7, 0.15, 0.02)
    assert {k: v for k, v in on.items() if k not in ("w_soft", "w_future", "w_moves_left")} == {
        k: v for k, v in off.items() if k not in ("w_soft", "w_future", "w_moves_left")}


def test_a_model_without_the_head_is_refused() -> None:
    from chess_anti_engine.model.tiny import TinyNet

    net = TinyNet(175)
    learn.refuse_missing_aux_heads(net, _settings())
    for name, head in (("w_soft", "policy_soft"), ("w_future", "policy_future"), ("w_moves_left", "moves_left")):
        with pytest.raises(ValueError, match=f"no {head} head"):
            learn.refuse_missing_aux_heads(net, _settings(**{name: 0.5}))
    learn.refuse_missing_aux_heads(tiny_model(), _settings(w_soft=1.0, w_future=0.1, w_moves_left=0.1))


# ---------------------------------------------------------------------------
# compute_loss: the per-row weight reaches the main policy term only
# ---------------------------------------------------------------------------

def test_the_row_weight_multiplies_the_main_policy_term_only() -> None:
    from chess_anti_engine.replay.dataset import collate_arrays
    from chess_anti_engine.replay.shard import samples_to_arrays
    from chess_anti_engine.train.losses import compute_loss
    from tests.test_simple_rl_learn import _rows

    arrays = samples_to_arrays(_rows(6, marker=0.0, seed=3)[0])
    # batch mean 7/6, not 1: a loss that renormalised the weights within the batch would give other gradients
    weight = np.asarray([0.25, 0.5, 1.0, 1.25, 1.5, 2.5], np.float32)
    model = tiny_model()
    kw: dict[str, Any] = {"w_policy": 1.0, "w_wdl": 1.0, "w_soft": 0.0, "w_future": 0.0, "w_sf_move": 0.0, "w_sf_eval": 0.0,
          "w_categorical": 0.0, "w_volatility": 0.0, "w_moves_left": 0.0}

    def run(extra: dict[str, np.ndarray]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        batch = collate_arrays({**arrays, **extra}, device="cpu")
        out = model(batch["x"])
        out["policy_own"].retain_grad()
        losses = compute_loss(out, batch, **kw)
        losses["policy_ce"].backward()
        grad = out["policy_own"].grad
        assert grad is not None
        return losses, grad.detach().clone()

    plain, g_plain = run({})
    ones, g_ones = run({"policy_row_weight": np.ones(6, np.float32)})
    weighted, g_w = run({"policy_row_weight": weight})
    assert torch.equal(plain["policy_ce"], ones["policy_ce"])
    assert torch.equal(g_plain, g_ones)
    # each row's policy gradient is its unweighted gradient times its weight (collate carried the weight in)
    torch.testing.assert_close(g_w, g_plain * torch.from_numpy(weight)[:, None], rtol=1e-5, atol=1e-9)
    assert not torch.allclose(weighted["policy_ce"], plain["policy_ce"])
    for key in ("wdl_ce", "soft_policy_ce", "future_policy_ce", "moves_left", "wdl_onehot_ce"):
        assert torch.equal(weighted[key], plain[key]), key
    assert float(weighted["total"]) == pytest.approx(float(weighted["policy_ce"]) + float(weighted["wdl_ce"]), rel=1e-6)


# ---------------------------------------------------------------------------
# the phase, on rows a real collect wrote
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def collected(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One driver run (collect + default train of generation 1) on the tiny net; arms retrain copies of it."""
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _setup
    from tests.test_simple_rl_snapshots_arms import _argv

    root = tmp_path_factory.mktemp("aux_surprise")
    with pytest.MonkeyPatch.context() as mp:
        openings, model_config = _setup(root, mp)
        run = root / "run"
        argv = _argv(run, openings, model_config)
        assert simple_rl_loop.main(argv) == 0
    return {"run": run, "argv": argv, "root": root}


def _arm(collected: dict[str, Any], tmp_path: Path, name: str = "arm") -> Path:
    run = tmp_path / name
    shutil.copytree(collected["run"], run)
    return run


class _Kill(BaseException):
    """A scripted kill no ``except Exception`` in the training path can swallow."""


def _spy(monkeypatch: pytest.MonkeyPatch, *, fail_at: int | None = None) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    from chess_anti_engine.train import trainer as trainer_mod

    seen: list[tuple[dict[str, Any], dict[str, Any]]] = []
    real = trainer_mod.compute_loss

    def spy(*args: Any, **kwargs: Any) -> Any:
        batch = kwargs["batch"] if "batch" in kwargs else next(a for a in args if isinstance(a, dict) and "wdl_t" in a)
        if fail_at is not None and len(seen) == fail_at:
            raise _Kill
        seen.append((dict(batch), dict(kwargs)))
        return real(*args, **kwargs)

    monkeypatch.setattr(trainer_mod, "compute_loss", spy)
    return seen


def _train(run: Path, **kw: Any) -> dict[str, Any]:
    return train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                            prev_trainer_checkpoint=None, settings=_settings(**kw))


def _weights(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=True)["model"]


def _head_moved(run: Path, head: str) -> bool:
    before, after = _weights(run / "gen_0000" / "model.pt"), _weights(run / "gen_0001" / "train" / "model.pt")
    keys = [k for k in before if k.startswith(f"{head}.") or f".{head}." in k]
    assert keys, f"no {head} parameters in the checkpoint"
    return any(not torch.equal(before[k], after[k]) for k in keys)


def _manifest(run: Path) -> dict[str, Any]:
    return json.loads((run / "gen_0001" / "train" / "manifest.json").read_text())


AUX_BATCH_KEYS = ("policy_soft_t", "has_policy_soft", "future_policy_t", "has_future", "future_legal_mask",
                  "moves_left", "policy_row_weight")


def test_the_default_phase_loads_nothing_new_trains_no_aux_head_and_records_nothing_new(
        collected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _spy(monkeypatch)
    run = _arm(collected, tmp_path)
    summary = _train(run)
    assert seen
    for batch, kwargs in seen:
        assert not set(AUX_BATCH_KEYS) & set(batch)
        assert (kwargs["w_soft"], kwargs["w_future"], kwargs["w_moves_left"]) == (0.0, 0.0, 0.0)
    for head in ("policy_soft", "policy_future", "moves_left"):
        assert not _head_moved(run, head), head
    assert not {"aux_targets", "policy_surprise", "trunk_grad_probe"} & set(summary)
    assert set(summary["losses"]) <= {"loss", "policy_loss", "wdl_loss", "blended_wdl_loss"}
    assert not set(LEVER_OFF_SETTINGS) & set(_manifest(run)["config"]["settings"])


def test_derived_soft_target_at_2_equals_the_soft_field_collection_stored(collected: dict[str, Any]) -> None:
    from chess_anti_engine.replay.shard import load_shard_arrays
    from chess_anti_engine.simple_rl.collect import generation_shards

    checked = 0
    for shard in generation_shards(collected["run"] / "gen_0001" / "collect"):
        arrays, _ = load_shard_arrays(shard, lazy=False, validate=True)
        has = np.asarray(arrays["has_policy_soft"], dtype=bool)
        assert np.array_equal(has, np.asarray(arrays["has_policy"], dtype=bool))  # soft rows are the policy rows
        stored = np.asarray(arrays["policy_soft_target"], dtype=np.float64)[has]
        main = np.asarray(arrays["policy_target"])[has]
        # float16 storage of both fields is the only difference
        np.testing.assert_allclose(soft_policy_target(main, 2.0), stored, atol=2e-3)
        assert not np.allclose(soft_policy_target(main, 4.0), stored, atol=2e-3)
        checked += int(has.sum())
    assert checked > 20


def test_w_soft_trains_the_soft_head_on_the_target_derived_at_the_configured_temperature(
        collected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = _arm(collected, tmp_path, "base")
    base_summary = _train(base)
    seen = _spy(monkeypatch)
    run = _arm(collected, tmp_path)
    summary = _train(run, w_soft=1.0, soft_policy_temp=4.0)
    assert seen
    for batch, kwargs in seen:
        assert kwargs["w_soft"] == 1.0
        assert kwargs["w_future"] == 0.0
        assert torch.equal(batch["has_policy_soft"], batch["has_policy"])
        want = soft_policy_target(batch["policy_t"].numpy(), 4.0)
        np.testing.assert_allclose(batch["policy_soft_t"].numpy(), want, atol=2e-3)
        assert not np.allclose(batch["policy_soft_t"].numpy(), soft_policy_target(batch["policy_t"].numpy(), 2.0),
                               atol=2e-3)
        assert "future_policy_t" not in batch
    assert _head_moved(run, "policy_soft")
    assert not _head_moved(run, "policy_future")
    assert summary["losses"]["loss"] != base_summary["losses"]["loss"]
    assert summary["losses"]["soft_policy_loss"] > 0
    rec = summary["aux_targets"]
    assert rec["realised_weights"] == {"w_soft": 1.0, "w_future": 0.0, "w_moves_left": 0.0, "w_short_value": 0.0}
    assert rec["losses"] == {"soft_policy_loss": summary["losses"]["soft_policy_loss"]}
    assert rec["soft_target"]["temperature"] == 4.0
    assert rec["rows"]["1"]["soft_rows"] == rec["rows"]["1"]["policy_rows"] > 0
    assert rec["head_param_l2_start"]["policy_soft"]["l2"] > 0
    assert rec["head_param_l2_end"]["policy_soft"]["l2"] != rec["head_param_l2_start"]["policy_soft"]["l2"]
    settings = _manifest(run)["config"]["settings"]
    assert (settings["w_soft"], settings["soft_policy_temp"]) == (1.0, 4.0)
    assert "w_future" not in settings


def test_w_future_and_w_moves_left_train_their_heads_on_the_stored_targets(
        collected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _spy(monkeypatch)
    run = _arm(collected, tmp_path)
    summary = _train(run, w_future=0.15, w_moves_left=0.02)
    assert seen
    future_rows = 0
    for batch, kwargs in seen:
        assert (kwargs["w_soft"], kwargs["w_future"], kwargs["w_moves_left"]) == (0.0, 0.15, 0.02)
        assert {"future_policy_t", "has_future", "future_legal_mask", "has_future_legal_mask", "moves_left",
                "has_moves_left"} <= set(batch)
        assert "policy_soft_t" not in batch
        future_rows += int(batch["has_future"].sum())
        assert bool((batch["has_future"] <= batch["has_policy"]).all())  # a subset of the main policy rows
    assert _head_moved(run, "policy_future")
    assert _head_moved(run, "moves_left")
    assert not _head_moved(run, "policy_soft")
    rec = summary["aux_targets"]
    assert rec["realised_weights"] == {"w_soft": 0.0, "w_future": 0.15, "w_moves_left": 0.02, "w_short_value": 0.0}
    assert 0 < rec["rows"]["1"]["future_rows"] == future_rows < rec["rows"]["1"]["policy_rows"]
    assert rec["rows"]["1"]["moves_left_rows"] == rec["rows"]["1"]["network_turn_rows"]
    assert set(rec["losses"]) == {"future_policy_loss", "moves_left_loss"}
    assert summary["losses"]["future_policy_loss"] > 0
    assert set(rec["head_param_l2_start"]) == {"policy_future", "moves_left"}


def test_rows_that_never_stored_the_target_are_refused_and_soft_still_derives(tmp_path: Path) -> None:
    from tests.test_simple_rl_learn import _write_generation

    run = tmp_path / "old"
    (run / "gen_0000").mkdir(parents=True)
    save_tiny_checkpoint(run / "gen_0000" / "model.pt")
    _write_generation(run, 1, 40)  # rows with a policy target and nothing else: no root statistics, no aux fields
    for kw, pattern in (({"w_future": 0.15}, "w_future"), ({"w_moves_left": 0.02}, "w_moves_left"),
                        ({"policy_surprise_mix": 0.5}, "policy_surprise_mix")):
        with pytest.raises(ValueError, match=pattern):
            _train(run, **kw)
        assert not (run / "gen_0001" / "train" / "manifest.json").exists()
    summary = _train(run, w_soft=1.0)  # derived from the stored main target: no stored soft field needed
    assert summary["aux_targets"]["rows"]["1"]["soft_rows"] == 40
    assert _head_moved(run, "policy_soft")


def test_surprise_weights_reach_the_loss_normalised_per_generation_not_per_batch(
        collected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _spy(monkeypatch)
    run = _arm(collected, tmp_path)
    summary = _train(run, policy_surprise_mix=0.5)
    rows, _holdout, _gens, ids = load_window(run, 1, _settings(policy_surprise_mix=0.5))
    want, _ = policy_surprise_weights(rows, ids, 0.5)
    got = torch.cat([b["policy_row_weight"] for b, _ in seen]).numpy()
    assert got.size == want.size > 16
    np.testing.assert_allclose(np.sort(got), np.sort(want), rtol=1e-6)   # every row presented once, with its weight
    policy = torch.cat([b["has_policy"] for b, _ in seen]).numpy() > 0
    assert float(got[policy].astype(np.float64).mean()) == pytest.approx(1.0, abs=1e-5)
    assert got.min() >= 0.5 - 1e-6
    assert got.max() > 1.1
    # generation mean, not batch mean: the batches' own means are not all 1
    batch_means = [float(b["policy_row_weight"][b["has_policy"] > 0].double().mean()) for b, _ in seen
                   if bool((b["has_policy"] > 0).any())]
    assert max(abs(m - 1.0) for m in batch_means) > 1e-3
    rec = summary["policy_surprise"]
    assert rec["mix"] == 0.5
    gen = rec["generations"]["1"]
    assert gen["weight"]["mean"] == pytest.approx(1.0, abs=1e-5)
    assert set(gen["weight"]) == {"mean", "min", "max", "p50", "p99"}
    assert gen["weight"]["min"] < gen["weight"]["max"]
    assert rec["presented"]["1"]["weight_mean_policy_rows"] == pytest.approx(1.0, abs=1e-5)
    assert rec["presented"]["1"]["rows"] == got.size
    assert _manifest(run)["config"]["settings"]["policy_surprise_mix"] == 0.5
    assert _manifest(run)["summary"]["policy_surprise"]["generations"]["1"]["weight"] == gen["weight"]


def test_the_surprise_cap_reaches_the_loss_and_is_recorded(
        collected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows, _holdout, _gens, ids = load_window(collected["run"], 1, _settings(policy_surprise_mix=0.5))
    uncapped, _ = policy_surprise_weights(rows, ids, 0.5)
    cap = float(np.sort(uncapped)[-4]) if float(np.sort(uncapped)[-4]) >= 1.0 else 1.0   # clips the largest few
    over = int((uncapped > cap).sum())
    assert over > 0
    seen = _spy(monkeypatch)
    run = _arm(collected, tmp_path)
    summary = _train(run, policy_surprise_mix=0.5, policy_surprise_cap=cap)
    got = torch.cat([b["policy_row_weight"] for b, _ in seen]).numpy()
    np.testing.assert_allclose(np.sort(got), np.sort(np.minimum(uncapped, np.float32(cap))), rtol=1e-6)
    assert float(got.max()) == pytest.approx(cap)
    rec = summary["policy_surprise"]
    assert rec["cap"] == pytest.approx(cap)
    assert rec["generations"]["1"]["capped_rows"] == over
    assert rec["generations"]["1"]["weight_uncapped_max"] == pytest.approx(float(uncapped.max()))
    assert rec["presented"]["1"]["weight_mean_policy_rows"] < 1.0
    assert _manifest(run)["config"]["settings"]["policy_surprise_cap"] == pytest.approx(cap)


def test_surprise_weighting_changes_the_update_and_touches_no_aux_head(
        collected: dict[str, Any], tmp_path: Path) -> None:
    base, run = _arm(collected, tmp_path, "base"), _arm(collected, tmp_path)
    base_summary = _train(base)
    summary = _train(run, policy_surprise_mix=0.5)
    a, b = _weights(base / "gen_0001" / "train" / "model.pt"), _weights(run / "gen_0001" / "train" / "model.pt")
    assert any(not torch.equal(a[k], b[k]) for k in a)
    assert summary["losses"]["policy_loss"] != base_summary["losses"]["policy_loss"]
    for head in ("policy_soft", "policy_future", "moves_left"):
        assert not _head_moved(run, head), head


def test_a_resumed_phase_presents_the_same_weights_and_ends_on_the_same_model(
        collected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kw: dict[str, Any] = {"policy_surprise_mix": 0.5, "w_soft": 1.0, "snapshot_updates": (2,)}
    whole = _arm(collected, tmp_path, "whole")
    with pytest.MonkeyPatch.context() as mp:
        full = _spy(mp)
        _train(whole, **kw)
    assert len(full) > 4
    run = _arm(collected, tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        _spy(mp, fail_at=3)  # killed in the update after the snapshot at 2
        with pytest.raises(_Kill):
            _train(run, **kw)
    assert not (run / "gen_0001" / "train" / "manifest.json").exists()
    rest = _spy(monkeypatch)
    summary = _train(run, **kw)
    assert summary["resumed_from_snapshot"] == 2
    assert len(rest) == len(full) - 2
    for (got, _), (want, _) in zip(rest, full[2:], strict=True):
        assert torch.equal(got["policy_row_weight"], want["policy_row_weight"])
        assert torch.equal(got["policy_soft_t"], want["policy_soft_t"])
    a, b = _weights(whole / "gen_0001" / "train" / "model.pt"), _weights(run / "gen_0001" / "train" / "model.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert summary["policy_surprise"]["generations"] == _manifest(whole)["summary"]["policy_surprise"]["generations"]


def test_a_resume_under_another_lever_value_restarts_the_phase(
        collected: dict[str, Any], tmp_path: Path) -> None:
    kw: dict[str, Any] = {"policy_surprise_mix": 0.5, "w_soft": 1.0, "soft_policy_temp": 4.0, "snapshot_updates": (2,)}
    killed = _arm(collected, tmp_path, "killed")
    with pytest.MonkeyPatch.context() as mp:
        _spy(mp, fail_at=3)  # killed in the update after the snapshot at 2
        with pytest.raises(_Kill):
            _train(killed, **kw)
    assert not (killed / "gen_0001" / "train" / "manifest.json").exists()
    changes: list[tuple[str, dict[str, Any], int | None]] = [
        ("same", {}, 2),                                  # control: the snapshot IS resumable under the same settings
        ("mix", {"policy_surprise_mix": 0.25}, None),
        ("cap", {"policy_surprise_cap": 1.0}, None),
        ("soft", {"w_soft": 0.5}, None),
        ("temp", {"soft_policy_temp": 2.0}, None),
        ("future", {"w_future": 0.15}, None),
        ("moves", {"w_moves_left": 0.02}, None)]
    updates = None
    for name, change, want in changes:
        run = tmp_path / name
        shutil.copytree(killed, run)
        with pytest.MonkeyPatch.context() as mp:
            seen = _spy(mp)
            summary = _train(run, **{**kw, **change})
        assert summary["resumed_from_snapshot"] == want, name
        if want is not None:
            updates = len(seen) + want
        else:   # every update of the phase ran again, from update 0
            assert len(seen) == updates, name


def _same(a: Any, b: Any) -> bool:
    """Deep bit-equality of two loaded checkpoints (tensors by ``torch.equal``, arrays, containers, scalars)."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


@pytest.mark.parametrize(("label", "kw", "terms"), [
    ("plain", {}, {"policy", "wdl"}),
    ("levers", {"w_soft": 1.0, "w_future": 0.15, "policy_surprise_mix": 0.5},
     {"policy", "soft_policy", "future_policy", "wdl"})])
def test_the_gradient_probe_reports_every_active_term_and_leaves_training_bit_identical(
        collected: dict[str, Any], tmp_path: Path, label: str, kw: dict[str, Any], terms: set[str]) -> None:
    from chess_anti_engine.simple_rl import weight_average as wavg

    plain, run = _arm(collected, tmp_path, "plain"), _arm(collected, tmp_path)
    kw = {**kw, "weight_average": "ema"}
    plain_summary = _train(plain, **kw)
    summary = _train(run, **kw, trunk_grad_probe=True)
    # The WHOLE checkpoint: model, optimizer and scheduler state, step, clip state and torch's RNG state
    # (model.pt), the averaged weights that play (model_avg.pt) and the carried average (weight_average_state.pt).
    for name in ("model.pt", wavg.AVERAGE_MODEL_FILE, wavg.AVERAGE_STATE_FILE):
        a = torch.load(plain / "gen_0001" / "train" / name, map_location="cpu", weights_only=False)
        b = torch.load(run / "gen_0001" / "train" / name, map_location="cpu", weights_only=False)
        assert _same(a, b), (label, name)
        if name == "model.pt":
            assert {"model", "opt", "scheduler", "step", "torch_rng"} <= set(a)
            assert a["opt"], "the optimizer state compared is empty"
    assert summary["losses"] == plain_summary["losses"]
    assert summary["weight_average"]["sha256"] == plain_summary["weight_average"]["sha256"]
    for when in ("before", "after"):
        probe = summary["trunk_grad_probe"][when]
        assert set(probe["terms"]) == terms
        assert probe["shared_tensors"] > 0
        assert all(t["grad_norm"] > 0 for t in probe["terms"].values())
        assert sum(t["share"] for t in probe["terms"].values()) == pytest.approx(1.0)
        if "future_policy" in terms:
            assert probe["terms"]["future_policy"]["weight"] == 0.15
        # the surprise weights as the loss's INPUT batch carried them: present exactly when the lever is on
        if "policy_surprise_mix" in kw:
            gen = summary["policy_surprise"]["generations"]["1"]["weight"]
            seen_w = probe["policy_row_weight"]
            assert set(seen_w) == {"min", "max"}
            assert gen["min"] - 1e-6 <= seen_w["min"] < seen_w["max"] <= gen["max"] + 1e-6
        else:
            assert "policy_row_weight" not in probe
    assert _manifest(run)["config"]["settings"]["trunk_grad_probe"] is True   # recorded by the phase that ran it
    assert "trunk_grad_probe" not in _manifest(plain)["config"]["settings"]
    assert "trunk_grad_probe" not in _manifest(plain)["summary"]


def test_driver_flags_reach_the_train_settings_and_are_pinned(collected: dict[str, Any], tmp_path: Path) -> None:
    from scripts import simple_rl_loop

    run = _arm(collected, tmp_path)
    argv = [str(run) if a == str(collected["run"]) else a for a in collected["argv"]]
    flags = ["--w-soft", "1.0", "--soft-policy-temp", "4", "--w-future", "0.15", "--w-moves-left", "0.02",
             "--policy-surprise-mix", "0.5", "--policy-surprise-cap", "6", "--trunk-grad-probe"]
    a = simple_rl_loop.parser().parse_args([*argv, *flags])
    s = simple_rl_loop.train_settings(a, run)
    assert (s.w_soft, s.soft_policy_temp, s.w_future, s.w_moves_left, s.policy_surprise_mix, s.policy_surprise_cap,
            s.trunk_grad_probe) == (1.0, 4.0, 0.15, 0.02, 0.5, 6.0, True)
    d = simple_rl_loop.train_settings(simple_rl_loop.parser().parse_args(argv), run)
    assert {k: getattr(d, k) for k in LEVER_OFF_SETTINGS} == LEVER_OFF_SETTINGS
    # the run was pinned at the defaults; the observation-only probe is not pinned at all
    cfg_path = run / "run_config.json"
    cfg = json.loads(cfg_path.read_text())
    pinned = {k: cfg["settings"][k] for k in ("w_soft", "soft_policy_temp", "w_future", "w_moves_left",
                                              "policy_surprise_mix", "policy_surprise_cap")}
    assert pinned == {k: LEVER_OFF_SETTINGS[k] for k in pinned}
    assert "trunk_grad_probe" not in cfg["settings"]
    for flag, key in (("--w-soft", "w_soft"), ("--policy-surprise-mix", "policy_surprise_mix")):
        with pytest.raises(SystemExit, match=key):
            simple_rl_loop.main([*argv, flag, "0.5"])
    for key in pinned:   # a run pinned before the flags existed resumes at the defaults
        del cfg["settings"][key]
    cfg_path.write_text(json.dumps(cfg))
    assert simple_rl_loop.main(argv) == 0
    assert simple_rl_loop.main([*argv, "--trunk-grad-probe"]) == 0
