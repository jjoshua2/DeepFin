"""--pack-window-rows end to end: whole simple_rl_loop runs on the production encoding train, summarise and seal
exactly as the unpacked runs do (#1802 review: the summary once refused the packed window after training)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from chess_anti_engine.simple_rl import learn as learn_mod
from chess_anti_engine.simple_rl.collect import generation_shards, shard_row_meta
from scripts import simple_rl_loop
from tests.test_simple_rl_resume import Killed, _setup

_SUMMARY = ("losses", "heldout_before", "heldout_after", "probe_vs_previous", "window_rows", "end_step", "mirror",
            "updates", "drawn_rows")


def _production(tmp: Path, mp: pytest.MonkeyPatch) -> tuple[Path, Path]:
    openings, model_config = _setup(tmp, mp)
    cfg = json.loads(model_config.read_text())
    cfg.update(input_history_encoding="lc0_root_legacy_meta", input_extra_features="v2_threats")
    model_config.write_text(json.dumps(cfg))
    return openings, model_config


def _argv(run: Path, openings: Path, model_config: Path, gens: int, *extra: str) -> list[str]:
    return ["run", "--run-dir", str(run), "--openings-dir", str(openings), "--random-init",
            "--model-config", str(model_config), "--generations", str(gens), "--games", "4", "--concurrency", "4",
            "--sims", "8", "--max-plies", "30", "--rows-per-shard", "6", "--book-mix", "1.0",
            "--batch-size", "8", "--lr", "1e-3", "--holdout-frac", "0.25", "--optimizer-state", "continue",
            "--presentations", "1", "--no-eval", "--seed", "77", "--mirror-prob", "0.5", *extra]


def _weights(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=True)["model"]


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _summary(train: Path) -> dict[str, Any]:
    return json.loads((train / "metrics.json").read_text())["summary"]


@pytest.mark.parametrize("rule", ["all", "no_castling_rights"])
def test_a_packed_run_trains_and_seals_exactly_as_the_unpacked_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rule: str) -> None:
    openings, model_config = _production(tmp_path, monkeypatch)
    plain, packed = tmp_path / "plain", tmp_path / "packed"
    assert simple_rl_loop.main(_argv(plain, openings, model_config, 2, "--mirror-rule", rule)) == 0
    assert simple_rl_loop.main(_argv(packed, openings, model_config, 2, "--mirror-rule", rule,
                                     "--pack-window-rows")) == 0
    # The windows include a shard whose games are all held out (a valid, empty train selection).
    all_held = [s for g in (1, 2) for s in generation_shards(plain / f"gen_{g:04d}" / "collect")
                if learn_mod.holdout_mask(shard_row_meta(s), 0.25).all()]
    assert all_held
    for g in (1, 2):
        a, b = plain / f"gen_{g:04d}" / "train", packed / f"gen_{g:04d}" / "train"
        assert (b / "manifest.json").is_file()   # sealed
        assert _same(_weights(a / "model.pt"), _weights(b / "model.pt"))
        sa, sb = _summary(a), _summary(b)
        assert {k: sa.get(k) for k in _SUMMARY} == {k: sb.get(k) for k in _SUMMARY}
        assert sa["mirror"]["rule"] == rule
        assert sa["mirror"]["castling_rights_rows"] > 0
        assert (sa["window_packed"], sb["window_packed"]) == (False, True)
        assert sb["window_train_bytes"] < sa["window_train_bytes"] / 3
        assert (a / "presented.npz").read_bytes() == (b / "presented.npz").read_bytes()


def test_a_phase_killed_unpacked_resumes_packed_from_its_snapshot(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Switching packing on mid-phase is the out-of-memory recovery: neither the run config nor the snapshot
    resume key holds the flag, and the resumed phase is the uninterrupted unpacked one."""
    openings, model_config = _production(tmp_path, monkeypatch)
    straight = tmp_path / "straight"
    assert simple_rl_loop.main(_argv(straight, openings, model_config, 1)) == 0
    updates = int(_summary(straight / "gen_0001" / "train")["updates"])
    assert updates >= 3
    k1, k2 = 1, updates - 1
    killed = tmp_path / "killed"
    argv = _argv(killed, openings, model_config, 1, "--snapshot-updates", f"{k1},{k2}")
    real = learn_mod.write_snapshot

    def die_after_first(**kw: Any) -> Any:
        rec = real(**kw)
        if kw["update"] == k1:
            raise Killed
        return rec

    monkeypatch.setattr(learn_mod, "write_snapshot", die_after_first)
    with pytest.raises(Killed):
        simple_rl_loop.main(argv)
    monkeypatch.setattr(learn_mod, "write_snapshot", real)
    assert simple_rl_loop.main([*argv, "--pack-window-rows"]) == 0
    train = killed / "gen_0001" / "train"
    s = _summary(train)
    assert s["resumed_from_snapshot"] == k1
    assert s["window_packed"] is True
    assert _same(_weights(train / "model.pt"), _weights(straight / "gen_0001" / "train" / "model.pt"))
    assert (train / "presented.npz").read_bytes() == (straight / "gen_0001" / "train" / "presented.npz").read_bytes()


def test_the_flag_is_not_pinned() -> None:
    """Memory only, like sibling_chunk_pairs: not in the resume key (the key itself is checked against main's in
    tests/test_simple_rl_sibling_chunked.py) and not in the run config, so packing can be switched on mid-run."""
    assert "pack_window" in learn_mod.KEY_EXCLUDED
    assert "pack_window_rows" in simple_rl_loop.RUN_CONFIG_EXEMPT
    assert "pack_window_rows" not in simple_rl_loop.ADDED_SINCE_PINNING
