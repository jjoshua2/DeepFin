"""Two values of the production template, followed to the consumer that uses them.

* Stockfish gets the FULL production Syzygy pair (``syzygy_path``), on every
  root: ``stockfish_syzygy_path`` is empty, and the value the worker's selfplay
  hands the engine (``_sf_syzygy_path_for_slot``) is the pair for an opening root
  and for a <= 6-piece root alike. The pair itself is the resolver's
  ``SYZYGY_DIRS`` (``python3 -m chess_anti_engine.utils.syzygy``), compared by
  relative suffix so no machine path is written here.
* No AOT package directory: the broker is launched without ``--aot-dir``.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.selfplay.stockfish_turn import _sf_syzygy_path_for_slot
from chess_anti_engine.tune import distributed_runtime as dr
from chess_anti_engine.utils.config_yaml import flatten_run_config_defaults, load_yaml_file
from chess_anti_engine.utils.syzygy import SEPARATOR, SYZYGY_DIRS
from chess_anti_engine.worker import WorkerSession
from tests.test_reco_coverage import _bare_session, _reco_from

_PRODUCTION_YAML = Path(__file__).resolve().parents[1] / "configs" / "pbt2_small.yaml"


def _flat() -> dict[str, Any]:
    return flatten_run_config_defaults(load_yaml_file(_PRODUCTION_YAML))


def _slot_state(game: Any, *, pieces: int, adj_roll: int) -> Any:
    return SimpleNamespace(
        game=game,
        cboards=[SimpleNamespace(occ_white=(1 << pieces) - 1, occ_black=0, castling=0)],
        tb_adj_roll_arr=[adj_roll],
    )


def test_stockfish_gets_the_full_production_pair_on_every_root() -> None:
    flat = _flat()
    pair = str(flat["syzygy_path"])
    parts = pair.split(SEPARATOR)
    assert len(parts) == len(SYZYGY_DIRS)
    for part, rel in zip(parts, SYZYGY_DIRS, strict=True):
        assert part.endswith("/" + rel), (part, rel)
    assert not flat.get("stockfish_syzygy_path")  # empty: Stockfish inherits syzygy_path
    reco = _reco_from({k: flat[k] for k in ("syzygy_path", "stockfish_syzygy_path", "syzygy_adjudicate")
                       if k in flat})
    cfgs, _sf_args = WorkerSession._build_selfplay_configs(_bare_session(), reco)
    game = cfgs["game"]
    assert game.syzygy_path == pair
    for pieces, adj_roll in ((32, 0), (7, 1), (6, 1), (6, 0), (5, 0)):
        assert _sf_syzygy_path_for_slot(_slot_state(game, pieces=pieces, adj_roll=adj_roll), 0) == pair


def test_the_broker_is_launched_without_aot_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flat = _flat()
    assert flat.get("distributed_inference_aot_dir", "") == ""
    assert dr._aot_dirs_configured(flat) == {}
    seen: list[list[str]] = []

    def fake_spawn(*, cmd: list[str], **_kw: Any) -> Any:
        seen.append(list(cmd))
        return SimpleNamespace(pid=0)

    monkeypatch.setattr(dr, "_spawn_with_reap", fake_spawn)
    # Machine paths in the template are redirected: the launch creates its cache directory.
    config = {**flat, "distributed_server_root": str(tmp_path / "srv"),
              "distributed_worker_shared_cache_dir": str(tmp_path / "cache")}
    dr._launch_inference_broker(config=config, trial_id="t", publish_dir=tmp_path / "pub",
                                trial_dir=tmp_path / "trial")
    assert len(seen) == 1
    assert "--aot-dir" not in seen[0]
    # The guard is not vacuous: the same launch with the old value carries it.
    dr._launch_inference_broker(config={**config, "distributed_inference_aot_dir": "data/aot_models_512"},
                                trial_id="t", publish_dir=tmp_path / "pub", trial_dir=tmp_path / "trial")
    assert seen[1][seen[1].index("--aot-dir") + 1] == "data/aot_models_512"
