"""`GumbelConfig.q_spread_floor` (#1582): the floor on the completed-Q spread
that the min-max rescale divides by.

The default 1e-8 is the legacy epsilon and must stay bit-identical; a larger
floor F compresses spreads below F. Every test observes a search (or the
transform) change; none reads source text.
"""
from __future__ import annotations

import dataclasses
import hashlib
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.ext_check import MCTS_TREE_EXT, REQUIRED_SYMBOLS
from chess_anti_engine.mcts import gumbel_c
from chess_anti_engine.mcts.gumbel import (
    DEFAULT_Q_SPREAD_FLOOR,
    GumbelConfig,
    _completed_q_transform,
    validate_gumbel_config,
)
from tests._python_gumbel_reference import run_gumbel_root_many
from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
from chess_anti_engine.moves import move_to_index

_W = np.array([1, 3, 3, 5, 9, 0], np.float32)


class SoftMaterialEval:
    """Side-to-move material through a WIDE tanh, so Q spreads are a few
    hundredths: a floor of 0.05 binds, 1e-8 does not. Flat policy;
    deterministic and batch-invariant."""

    def evaluate_encoded(self, x: Any, relations: Any = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        x = np.asarray(x, dtype=np.float32)
        n = x.shape[0]
        cnt = x[:, :12].reshape(n, 12, 64).sum(-1)
        v = np.tanh(((cnt[:, :6] * _W).sum(1) - (cnt[:, 6:12] * _W).sum(1)) / 300.0)
        return np.zeros((n, 4672), np.float32), np.stack([v * 3, np.zeros(n), -v * 3], 1).astype(np.float32)


class SaturatedEval:
    """A decided position: the side ahead in material sees a W logit of
    14 + jitter * hash(planes, salt), the side behind the mirror. Every Q is
    within ~1e-6 of +-1, and the jitter (seeded by ``salt``) decides the
    residual differences."""

    def __init__(self, jitter: float, salt: int = 0) -> None:
        self.jitter = float(jitter)
        self.salt = bytes([int(salt)])

    def evaluate_encoded(self, x: Any, relations: Any = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        x = np.asarray(x, dtype=np.float32)
        n = x.shape[0]
        cnt = x[:, :12].reshape(n, 12, 64).sum(-1)
        ahead = (cnt[:, :6] * _W).sum(1) > (cnt[:, 6:12] * _W).sum(1)
        wdl = np.zeros((n, 3), np.float32)
        flat = x.reshape(n, -1)
        for i in range(n):
            h = int.from_bytes(hashlib.sha256(flat[i].tobytes() + self.salt).digest()[:4], "little") / 2**32
            s = 14.0 + self.jitter * h
            wdl[i] = (s, 0.0, -s) if ahead[i] else (-s, 0.0, s)
        return np.zeros((n, 4672), np.float32), wdl


_DECIDED_FENS = (
    "8/8/8/4k3/8/8/8/QQ2K3 w - - 0 1",
    "8/8/3k4/8/8/8/8/QQ2K3 w - - 0 1",
    "8/8/4k3/8/8/8/8/Q1R1K3 w - - 0 1",
)


def _cfg(floor: float, sims: int = 64) -> GumbelConfig:
    return GumbelConfig(simulations=sims, topk=16, temperature=0.0, add_noise=False, q_spread_floor=floor)


# Quiet middlegame, nothing forcing at depth 1 (the halving-parity harness's
# position: tests/test_gumbel_c_python_halving_parity.py).
_QUIET = "r1bq1rk1/pp2ppbp/2np1np1/8/2PNP3/2N1B3/PP2BPPP/R2Q1RK1 b - - 0 9"


def _wdl_logits_for_q(q: float) -> tuple[float, float, float]:
    draw = 0.02
    win = (1.0 - draw + q) / 2.0
    return (float(np.log(win)), float(np.log(draw)), float(np.log(1.0 - draw - win)))


def _c_halving_survivor(floor: float, child_q: tuple[float, float], cand_prior: tuple[float, float],
                        root_q: float) -> tuple[int, int]:
    """One sequential-halving round (2 candidates, 2 sims) through the real C
    state machine, with the trailing args built by gumbel_c itself. Returns
    (C survivor, gumbel.py's survivor recomputed from the C tree's state)."""
    from chess_anti_engine.encoding._lc0_ext import CBoard
    from chess_anti_engine.encoding.encode import input_plane_count
    from chess_anti_engine.mcts._mcts_tree import MCTSTree

    cfg = dataclasses.replace(GumbelConfig(temperature=0.0, add_noise=False), simulations=2, topk=2,
                              q_spread_floor=floor)
    board = chess.Board(_QUIET)
    cb = CBoard.from_board(board)
    legal = cb.legal_move_indices().astype(np.int32, copy=False)
    pri = np.zeros(4672, dtype=np.float64)
    pri[legal] = (1.0 - sum(cand_prior)) / float(legal.size - 2)
    pri[int(legal[0])], pri[int(legal[1])] = cand_prior
    cands = [int(legal[0]), int(legal[1])]
    tree = MCTSTree()
    rid = tree.add_root(1, float(root_q))
    tree.expand(rid, legal, pri[legal])
    enc = np.zeros((64, input_plane_count(cfg.input_extra_features), 8, 8), dtype=np.float32)
    n = tree.start_gumbel_sims(
        [cb], np.array([rid], dtype=np.int32), [cands], [np.zeros(4672)], [pri], np.array([2], dtype=np.int32),
        np.array([root_q]), float(cfg.c_scale), float(cfg.c_visit), float(cfg.c_puct), float(cfg.fpu_reduction),
        bool(cfg.full_tree), enc,
        *gumbel_c._start_gumbel_trailing_args(cfg=cfg, vloss_weight=0, target_batch=1, vloss_mode=0, rel_buf=None),
    )
    wanted = [-q for q in child_q]   # leaf POV at depth 1
    fed = 0
    while n is not None:
        k = int(n)
        wdl = np.array([_wdl_logits_for_q(wanted[fed + i]) for i in range(k)], dtype=np.float32)
        fed += k
        n = tree.continue_gumbel_sims(np.zeros((k, 4672), dtype=np.float32), wdl)
    survivor = int(tree.get_gumbel_remaining()[0][0])
    actions, visits, qs = tree.get_children_q(rid, 0.0)
    by = {int(a): (float(v), float(q)) for a, v, q in zip(actions, visits, qs)}
    vis = np.array([by.get(int(a), (0.0, 0.0))[0] for a in legal])
    qv = np.array([by.get(int(a), (0.0, 0.0))[1] for a in legal])
    sig = _completed_q_transform(actions=legal, priors=pri[legal], visits=vis, qvalues=qv, raw_value=root_q,
                                 cfg=cfg, root=True)
    score = {int(a): float(np.log(pri[int(a)]) + s) for a, s in zip(legal, sig) if int(a) in cands}
    return survivor, max(score, key=lambda a: score[a])


def test_the_c_root_halving_applies_the_floor_exactly_like_the_reference() -> None:
    """The C/Python differential at the C root site (gss_score_and_halve).

    The prior favours candidate 0 by log(0.45/0.02) = 3.1 logits; candidate 1
    is better by 0.001 in Q. At 1e-8 that 0.001 is stretched to the full
    q_scale (5.1 logits) and decides; at 0.05 it is worth 0.1 logits and the
    prior decides. C and gumbel.py's formula must agree at both floors, and the
    two floors must disagree (else this discriminates nothing).
    """
    scenario = {"child_q": (0.950, 0.951), "cand_prior": (0.45, 0.02), "root_q": 0.95}
    legacy = _c_halving_survivor(DEFAULT_Q_SPREAD_FLOOR, **scenario)  # pyright: ignore[reportArgumentType]
    floored = _c_halving_survivor(0.05, **scenario)  # pyright: ignore[reportArgumentType]
    assert legacy[0] == legacy[1]
    assert floored[0] == floored[1]
    assert legacy[0] != floored[0]


@pytest.mark.parametrize("floor", [DEFAULT_Q_SPREAD_FLOOR, 0.05])
def test_full_search_c_and_python_reference_agree_under_the_floor(floor: float) -> None:
    """Whole-search differential on a history-free root (with game history the
    paths differ on the #1581 twofold rule, which the Python reference lacks on
    main): the floor must not break the agreement."""
    board = chess.Board("6nk/8/8/8/8/Q7/8/1R5K b - - 0 1")
    c_probs, _a, c_vals = run_gumbel_root_many_c(
        None, [board], device="cpu", rng=np.random.default_rng(0), cfg=_cfg(floor),
        evaluator=SoftMaterialEval(), vloss_weight=0,
    )[:3]
    py_probs, _pa, py_vals, _ = run_gumbel_root_many(
        None, [board], device="cpu", rng=np.random.default_rng(0), cfg=_cfg(floor), evaluator=SoftMaterialEval(),
    )
    np.testing.assert_allclose(c_probs[0], py_probs[0], atol=1e-5)
    assert c_vals[0] == pytest.approx(py_vals[0], abs=1e-6)


def test_the_transform_divides_by_the_floor_only_below_it() -> None:
    kw: dict[str, Any] = {
        "actions": [0, 1, 2], "priors": np.full(3, 1 / 3), "visits": np.array([4.0, 4.0, 4.0]), "raw_value": 0.0,
    }
    tiny = np.array([0.999999, 1.0, 0.9999995])
    wide = np.array([0.2, 0.5, 0.3])
    base, floored = _cfg(DEFAULT_Q_SPREAD_FLOOR), _cfg(0.02)
    a = _completed_q_transform(qvalues=tiny, cfg=base, **kw)
    b = _completed_q_transform(qvalues=tiny, cfg=floored, **kw)
    assert np.ptp(a) == pytest.approx(np.ptp(_completed_q_transform(qvalues=wide, cfg=base, **kw)))
    assert np.ptp(b) == pytest.approx(np.ptp(a) * 1e-6 / 0.02)
    # A spread above the floor is untouched.
    np.testing.assert_array_equal(
        _completed_q_transform(qvalues=wide, cfg=base, **kw), _completed_q_transform(qvalues=wide, cfg=floored, **kw),
    )


def _decided_roots() -> list[tuple[chess.Board, int]]:
    roots = []
    for fen in _DECIDED_FENS:
        b = chess.Board(fen)
        for k, mv in enumerate(sorted(b.legal_moves, key=lambda m: m.uci())):
            if k % 3 == 0:
                roots.append((b, int(move_to_index(mv, b))))
    return roots


def _moves(floor: float, salt: int) -> list[int]:
    """The move played at every decided root (prior ~0.9 on one quiet winning
    move), for one jitter seed."""
    out = []
    for b, pi in _decided_roots():
        pol = np.zeros((1, 4672), np.float32)
        pol[0, pi] = 6.0
        out.append(int(run_gumbel_root_many_c(
            None, [b], device="cpu", rng=np.random.default_rng(0), cfg=_cfg(floor, sims=256),
            evaluator=SaturatedEval(1.0, salt), pre_pol_logits=pol,
            pre_wdl_logits=np.array([[14.0, 0.0, -14.0]], np.float32), vloss_weight=1,
        )[1][0]))
    return out


def test_in_a_decided_position_the_floor_makes_the_move_less_seed_dependent() -> None:
    """Every move wins, so which one is played should not depend on Q noise of
    order 1e-6. Count roots whose move changes with the jitter SEED alone.

    Measured on these 33 roots: 9 at 1e-8, 5 at 0.02 (and 5 for every floor in
    0.005..0.05). The floor does not reach zero: the rest is tie-breaking in the
    descent that grows into genuine Q differences (stalemate lines), which a
    floor must not erase.
    """
    def seed_dependent(floor: float) -> int:
        runs = [_moves(floor, salt) for salt in (0, 1, 2)]
        return sum(len(set(col)) > 1 for col in zip(*runs))

    legacy, floored = seed_dependent(DEFAULT_Q_SPREAD_FLOOR), seed_dependent(0.02)
    assert floored < legacy, (legacy, floored)


def test_the_trailing_args_carry_the_floor_and_the_build_must_take_it() -> None:
    kw: dict[str, Any] = {"vloss_weight": 1, "target_batch": 0, "vloss_mode": 0, "rel_buf": None}
    base = gumbel_c._start_gumbel_trailing_args(cfg=GumbelConfig(), **kw)
    assert len(base) == 13
    assert base[-1] == DEFAULT_Q_SPREAD_FLOOR
    floored = gumbel_c._start_gumbel_trailing_args(cfg=_cfg(0.02), **kw)
    assert floored == (*base[:-1], 0.02)
    assert "GSS_Q_SPREAD_FLOOR_ARG" in REQUIRED_SYMBOLS[MCTS_TREE_EXT]


def test_an_out_of_band_floor_is_refused() -> None:
    for bad in (0.0, -1e-3, 2.5):
        with pytest.raises(ValueError, match="q_spread_floor"):
            validate_gumbel_config(dataclasses.replace(GumbelConfig(), q_spread_floor=bad), where="t")
    with pytest.raises(ValueError, match="q_spread_floor"):
        run_gumbel_root_many_c(
            None, [chess.Board()], device="cpu", rng=np.random.default_rng(0), cfg=_cfg(0.0),
            evaluator=SoftMaterialEval(), vloss_weight=1,
        )


# --- config surfaces ---------------------------------------------------------------


def test_selfplay_and_collect_reach_the_config(tmp_path: Any) -> None:
    import scripts.simple_rl_loop as loop
    from chess_anti_engine.selfplay.config import GameConfig, SearchConfig
    from chess_anti_engine.selfplay.network_turn import build_selfplay_gumbel_config
    from chess_anti_engine.simple_rl.collect import CollectSettings, build_configs, validate_settings

    cfg = build_selfplay_gumbel_config(search=SearchConfig(gumbel_q_spread_floor=0.02), game=GameConfig(),
                                       simulations=64)
    assert cfg.q_spread_floor == 0.02
    argv = ["collect", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path), "--generation", "1",
            "--q-spread-floor", "0.02"]
    settings = loop.collect_settings(loop.parser().parse_args(argv))
    validate_settings(settings)
    arch = {"input_history_encoding": "lc0_root_legacy_meta", "input_extra_features": "v2_threats"}
    assert build_configs(settings, arch, tmp_path / "s.txt")["search"].gumbel_q_spread_floor == 0.02
    with pytest.raises(ValueError, match="q_spread_floor"):
        validate_settings(dataclasses.replace(CollectSettings(games=1), q_spread_floor=0.0))


def test_arena_override_reaches_the_played_move() -> None:
    from chess_anti_engine.selfplay.match import pick_moves_for_boards
    from scripts.arena_standard import apply_search_overrides, resolve_search_shape

    side = apply_search_overrides(resolve_search_shape("training"), spec="q_spread_floor=0.02")
    assert side.realized_gumbel()["q_spread_floor"] == 0.02
    class _Pinned(SaturatedEval):
        """SaturatedEval whose policy keeps the root's quiet move on top."""

        def __init__(self, pi: int) -> None:
            super().__init__(1.0)
            self.pi = pi

        def evaluate_encoded(self, x: Any, relations: Any = None) -> tuple[np.ndarray, np.ndarray]:
            p, w = super().evaluate_encoded(x, relations)
            p[:, self.pi] = 6.0
            return p, w

    played: dict[float, list[int]] = {}
    for floor in (DEFAULT_Q_SPREAD_FLOOR, 0.02):
        moves = []
        for b, pi in _decided_roots():
            pol = np.zeros((1, 4672), np.float32)
            pol[0, pi] = 6.0

            a = pick_moves_for_boards(
                None, [b], device="cpu", rng=np.random.default_rng(0), mcts_type="gumbel",  # pyright: ignore[reportArgumentType]
                mcts_simulations=256, temperature=0.0, gumbel_add_noise=False,
                gumbel_overrides={"q_spread_floor": floor, "topk": 16}, gumbel_vloss_weight=1,
                evaluator=_Pinned(pi),
            )[0]
            moves.append(int(a))
        played[floor] = moves
    # The two sides differ ONLY in the override, so a different move somewhere
    # is the override reaching the played move.
    assert played[DEFAULT_Q_SPREAD_FLOOR] != played[0.02]


def test_uci_option_reaches_the_live_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import chess_anti_engine.uci.search as uci_search
    from chess_anti_engine.uci.protocol import parse_command
    from tests.test_uci_search_options import _make_engine, _setoption

    seen: list[float] = []
    real = uci_search.run_gumbel_root_many_c

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(float(kwargs["cfg"].q_spread_floor))
        return real(*args, **kwargs)

    monkeypatch.setattr(uci_search, "run_gumbel_root_many_c", spy)
    engine = _make_engine()
    try:
        assert engine._worker.realized_search_values()["q_spread_floor"] == DEFAULT_Q_SPREAD_FLOOR
        _setoption(engine, "setoption name QSpreadFloor value 0.02")
        assert engine._worker.realized_search_values()["q_spread_floor"] == 0.02
        assert engine._worker._cfg.q_spread_floor == 0.02
        _setoption(engine, "setoption name QSpreadFloor value 0")
        assert engine._worker._cfg.q_spread_floor == 0.02   # refused, kept
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go nodes 64"))
        engine._wait_for_search()
        assert seen
        assert set(seen) == {0.02}
    finally:
        engine._worker.close()


def test_root_parallel_halving_mirror_applies_the_floor() -> None:
    """`QSpreadFloor` is live on the rpg path, whose root halving is a Python
    mirror of gss_score_and_halve. Same scenario as the C differential: the
    0.001 Q edge decides at 1e-8, the 3.1-logit prior edge at 0.05."""
    from chess_anti_engine.uci.root_parallel_gumbel import RootParallelGumbelConfig, RootParallelGumbelPool

    actions = np.array([10, 20], dtype=np.int64)

    class _Tree:
        @staticmethod
        def get_children_q(_root_id: int, _default_q: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return actions.copy(), np.array([1, 1], dtype=np.int32), np.array([0.950, 0.951])

    class _State:
        pass

    def survivor(floor: float) -> int:
        st: Any = _State()
        st.tree, st.root_id, st.root_q_init = _Tree(), 0, 0.95
        st.pri = np.zeros(4672)
        st.pri[10], st.pri[20] = 0.45, 0.02
        pool: Any = object.__new__(RootParallelGumbelPool)
        pool._cfg = RootParallelGumbelConfig(n_groups=1)
        pool._gcfg = GumbelConfig(add_noise=False, temperature=0.0, q_spread_floor=floor)
        return pool._score_and_halve(st, [10, 20], {10: 0.0, 20: 0.0})[0]

    assert survivor(DEFAULT_Q_SPREAD_FLOOR) == 20
    assert survivor(0.05) == 10
