"""C-only search options must be refused wherever they could be dropped.

``full_tree=False`` changes the C descent to PUCT. The pure-Python search that
could not implement it was removed with the Python route (restore commit
1eb529ca, docs/archive/python_reference_route.md); its guard and the
measurement that showed it ignoring the knob went with it. What stays is the
production side: the C really acts on the knob (policy and played action),
and the eval boundaries that bank a realized shape refuse it.

The selected simulation counts are empirical controls, not depth thresholds.
C policy divergence is non-monotonic: sequential halving can produce the same
root policy despite different descent below the root.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts import gumbel as gumbel_mod
from chess_anti_engine.mcts import gumbel_c as gumbel_c_mod
from chess_anti_engine.mcts.gumbel import (
    C_ONLY_GUMBEL_KNOBS,
    PY_ONLY_GUMBEL_KNOBS,
    GumbelConfig,
    c_only_knobs_set,
    validate_gumbel_config,
)
from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
from chess_anti_engine.moves import POLICY_ENCODING_AZ_4672, POLICY_SIZE


class _HashEvaluator:
    """A deterministic pure function of the ENCODED position.

    Not a random generator: two searches over the same tree must see the same
    logits for the same node, or the paths would differ for a reason that has
    nothing to do with the knob under test. Keyed on the encoded planes, so a
    transposition also evaluates identically.
    """

    def evaluate_encoded(
        self, x: np.ndarray, relations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del relations
        xs = np.asarray(x, dtype=np.float32)
        n = int(xs.shape[0])
        pol = np.empty((n, 1858), dtype=np.float32)
        wdl = np.empty((n, 3), dtype=np.float32)
        for i in range(n):
            digest = hashlib.blake2b(xs[i].tobytes(), digest_size=8).digest()
            rng = np.random.default_rng(int.from_bytes(digest, "little"))
            pol[i] = rng.standard_normal(1858, dtype=np.float32) * 2.0
            wdl[i] = rng.standard_normal(3, dtype=np.float32) * 2.0
        return pol, wdl


def _attribute_reads(module, attr: str) -> set[str]:
    """Every ``<expr>.attr`` LOAD in ``module``'s source, as receiver strings.

    Parsed, not grepped. A text search over the module answers a different
    question: this file's own prose names ``cfg.full_tree`` while explaining
    that nothing reads it, and a docstring is not a read. The AST sees code.
    """
    tree = ast.parse(inspect.getsource(module))
    return {
        ast.unparse(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr == attr
        and isinstance(node.ctx, ast.Load)
    }


def _cfg(**kw: object) -> GumbelConfig:
  # `replace` rather than a `**kw` spread into the constructor: the spread
  # erases every field's declared type into the dict's value type, which is the
  # same defect `scripts/audit_targets.py` records at its own PLAY row.
    base = GumbelConfig(simulations=32, topk=4, add_noise=False, temperature=0.0)
    return dataclasses.replace(base, **kw)


def _search(fn, cfg: GumbelConfig) -> tuple[np.ndarray, int]:
    """One board, one fixed RNG stream, one evaluator: only ``cfg`` varies."""
    out = fn(
        None, [chess.Board()], device="cpu",
        rng=np.random.default_rng(7), cfg=cfg, evaluator=_HashEvaluator(),
    )
    return np.asarray(out[0][0]), int(out[1][0])


# --- the set, and how membership was decided ---------------------------------


def test_the_set_holds_real_fields_and_does_not_overlap_its_mirror() -> None:
    fields = set(GumbelConfig.__dataclass_fields__)
    assert fields >= C_ONLY_GUMBEL_KNOBS
    assert not (C_ONLY_GUMBEL_KNOBS & PY_ONLY_GUMBEL_KNOBS)
    assert sorted(C_ONLY_GUMBEL_KNOBS) == ["full_tree"]


def test_membership_is_read_off_the_two_paths_source_not_off_the_name() -> None:
    """The classification method the declaration's comment claims, executed.

    A comment saying "the C reads it, the Python does not" is the kind of claim
    that rots into a comment about a field that grew a consumer. This asserts
    both halves against the shipped source, so wiring ``full_tree`` into
    ``mcts/gumbel.py`` fails HERE and forces the set to be re-derived.
    """
    assert "cfg" in _attribute_reads(gumbel_c_mod, "full_tree")
  # The Python module's only `.full_tree` reads are the guard's own generic
  # `getattr(base/cfg, name)`, which the AST records under no receiver at all.
    assert _attribute_reads(gumbel_mod, "full_tree") == set()


# --- MEASURED: which path acts on it -----------------------------------------


# C policy controls span both widths and several simulation counts because
# divergence is non-monotonic; a single count does not establish a threshold.
_DIVERGING = [(1024, 4), (1152, 4), (896, 8), (1024, 8), (1152, 8), (1536, 8)]

# Where the descent swap reaches the PLAYED MOVE, not just the stored target.
_ACTION_CHANGING = [(3072, 4), (4096, 4)]



@pytest.mark.parametrize(("sims", "topk"), _DIVERGING)
def test_the_c_path_really_reads_it(sims: int, topk: int) -> None:
    """POSITIVE CONTROL. Without this the guard could be guarding a null.

    ``full_tree=False`` swaps the C descent to PUCT, which changes the returned
    policy -- the stored TRAINING TARGET -- even where it leaves the played
    action alone, so "the move did not change" is not evidence the knob is
    inert. (It does reach the move too; see the next test.)
    """
    on = _search(run_gumbel_root_many_c, _cfg(simulations=sims, topk=topk))
    off = _search(
        run_gumbel_root_many_c, _cfg(simulations=sims, topk=topk, full_tree=False),
    )
    assert np.abs(on[0] - off[0]).sum() > 1e-3


@pytest.mark.parametrize(("sims", "topk"), _ACTION_CHANGING)
def test_the_c_path_reads_it_all_the_way_to_the_played_move(
    sims: int, topk: int,
) -> None:
    """The strongest form of the positive control: a DIFFERENT MOVE.

    At most diverging points only the returned policy moves, which is already
    consequential (it is the stored training target). At these two the played
    action changes as well, so the knob is not merely reshaping a target the
    search then ignores.
    """
    on = _search(run_gumbel_root_many_c, _cfg(simulations=sims, topk=topk))
    off = _search(
        run_gumbel_root_many_c, _cfg(simulations=sims, topk=topk, full_tree=False),
    )
    assert on[1] != off[1]


# --- the dispatch guard ------------------------------------------------------


def test_production_selfplay_has_no_route_to_the_knob_at_all() -> None:
    """Default selfplay uses full-tree search. The one search field that can turn
    it off is a simple-RL collect setting (``CollectSettings.full_tree``,
    tests/test_simple_rl_collect_interior_rule.py): it is no yaml key and is never
    published to a worker, so production selfplay has no route to it."""
    from chess_anti_engine.selfplay.config import GameConfig, SearchConfig
    from chess_anti_engine.selfplay.network_turn import build_selfplay_gumbel_config
    from tests.test_reco_coverage import _reco_from
    from tests.test_selfplay_gumbel_batching_plumbing import (
        _INTENTIONALLY_NOT_CONFIGURABLE,
        _realized_search,
    )

    cfg = build_selfplay_gumbel_config(
        search=SearchConfig(), game=GameConfig(), simulations=8,
    )
    assert cfg.full_tree is True
    assert c_only_knobs_set(cfg) == ()
    assert [f for f in SearchConfig.__dataclass_fields__ if "full_tree" in f] == ["gumbel_full_tree"]
    # exempt from publishing (checked from both sides in the plumbing test), and
    # not sent: what a worker builds from the production publisher keeps it on
    assert "gumbel_full_tree" in _INTENTIONALLY_NOT_CONFIGURABLE
    assert not [k for k in _reco_from({}) if "full_tree" in k]
    assert _realized_search({}).gumbel_full_tree is True


def test_the_c_path_still_accepts_it() -> None:
    """The C capability is NOT withdrawn -- only the instruments refuse it.

    A caller that constructs the config itself and knows which path it is on
    keeps the PUCT descent. Deleting this test's counterpart in the code
    (making ``run_gumbel_root_many_c`` refuse too) would turn the guard into a
    feature removal nobody asked for.
    """
    probs, action = _search(run_gumbel_root_many_c, _cfg(full_tree=False))
    assert probs.shape == (POLICY_SIZE,)
    assert 0 <= action < POLICY_SIZE


def test_a_value_the_c_would_silently_coerce_is_refused_too() -> None:
    """``full_tree=2`` runs the DEFAULT search under a record naming 2.

    ``bool(2.0)`` is True, so the C reads it as the shipped descent while
    ``realized_gumbel()`` banks ``2.0``. Accepted, silently coerced, recorded as
    something nothing ran -- so the comparison is strict rather than sharing the
    consumer's ``bool()``.
    """
    from scripts.arena_standard import apply_search_overrides

    assert c_only_knobs_set(_cfg(full_tree=2)) == ("full_tree",)
    with pytest.raises(SystemExit, match="full_tree"):
        apply_search_overrides(_play_side(), spec="full_tree=2")


def test_a_string_typed_knob_at_its_default_is_not_an_offender(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plain ``==`` ahead of the float coercion, exercised on a real field.

    Both shipped sets hold numeric fields, so nothing today reaches the
    equality arm. ``policy_encoding`` is a genuine ``str`` field of the same
    dataclass, so pointing the set at it is the cheapest faithful stand-in for
    the future C-only knob that is an enum. Without the early return
    ``float("lc0_1858")`` raises, the fallback calls it an offender, and EVERY
    config in the repo -- including the default -- fails the guard at a value
    nobody changed.
    """
    monkeypatch.setattr(
        gumbel_mod, "C_ONLY_GUMBEL_KNOBS", frozenset({"policy_encoding"}),
    )
    assert c_only_knobs_set(GumbelConfig()) == ()
    validate_gumbel_config(GumbelConfig(), where="test")
  # ...and it still fires when the string genuinely differs.
    assert c_only_knobs_set(_cfg(policy_encoding=POLICY_ENCODING_AZ_4672)) == (
        "policy_encoding",
    )


def test_an_int_too_wide_for_a_float_is_refused_not_propagated() -> None:
    """``float(10**400)`` raises ``OverflowError``, not ``ValueError``.

    Both catch sites matter and neither used to name it: the shared comparison
    would have propagated it out of ``assert_python_path_can_run``, and
    ``validate_gumbel_config``'s own finiteness loop would have propagated it
    out of a function whose CLI callers wrap ``ValueError`` alone -- so an
    operator would have got a raw traceback from inside the guard against raw
    tracebacks.
    """
    huge = 10 ** 400
    assert c_only_knobs_set(_cfg(full_tree=huge)) == ("full_tree",)
    with pytest.raises(ValueError, match="full_tree"):
        validate_gumbel_config(_cfg(full_tree=huge), where="test")
  # The finiteness loop's own site: a numeric field, so it reaches that loop
  # rather than the C-only comparison.
    with pytest.raises(ValueError, match=r"c_scale|halving_div"):
        validate_gumbel_config(_cfg(c_scale=huge, halving_div=1), where="test")


def test_a_value_float_cannot_read_is_an_offender_on_both_knob_sets() -> None:
    """The comparison is now SHARED with ``python_only_knobs_set``.

    Before this PR that helper called ``float()`` bare, so a non-numeric knob
    left the guard as a ``TypeError`` naming ``float`` and not the knob -- and
    ``validate_gumbel_config``'s callers only wrap ``ValueError``, so at an eval
    boundary it would have surfaced as a raw traceback. Sharing one comparison
    is the point; this pins that the sharing did not lose the PY_ONLY side.
    """
    from chess_anti_engine.mcts.gumbel import python_only_knobs_set

    assert c_only_knobs_set(_cfg(full_tree="yes")) == ("full_tree",)
    assert python_only_knobs_set(_cfg(volatility_q_scale="yes")) == (
        "volatility_q_scale",
    )
    with pytest.raises(ValueError, match="full_tree"):
        validate_gumbel_config(_cfg(full_tree="yes"), where="test")


@pytest.mark.parametrize("value", [True, 1, 1.0])
def test_the_default_passes_the_c_path(value: object) -> None:
    """NEGATIVE CONTROL, including the float the CLI parser produces.

    ``--cand-gumbel full_tree=1`` arrives as ``1.0``, not ``True``, and both
    float to the same number as the default -- so an explicit request for the
    shipped search is accepted however it is spelled, rather than refused on a
    type.
    """
    cfg = _cfg(full_tree=value)
    assert c_only_knobs_set(cfg) == ()
    validate_gumbel_config(cfg, where="test")
    probs, action = _search(run_gumbel_root_many_c, cfg)
    assert probs.shape == (POLICY_SIZE,)
    assert 0 <= action < POLICY_SIZE


# --- the eval boundaries that BANK a realized shape --------------------------


def _play_side():
    from scripts.arena_standard import resolve_search_shape

    return resolve_search_shape("play")


def test_the_arena_override_path_refuses_it() -> None:
    """THE finding: ``--cand-gumbel full_tree=0``.

    Driven through ``apply_search_overrides``, the function ``main()`` parses
    ``--cand-gumbel`` / ``--ref-gumbel`` with, before any checkpoint is loaded.
    """
    from scripts.arena_standard import apply_search_overrides

    with pytest.raises(SystemExit) as exc:
        apply_search_overrides(_play_side(), spec="full_tree=0")
    message = str(exc.value)
    assert "full_tree" in message
    assert "C-path only" in message
  # The per-knob tail from `_C_ONLY_KNOB_DETAIL`, which is what tells the
  # operator their arm would run an UNTUNABLE PUCT descent rather than just
  # "a knob two paths disagree about". Pinned so moving it into the table did
  # not quietly drop it from the message.
    assert "PUCT" in message
    assert "INERT_GUMBEL_KNOBS" in message


def test_the_check_is_on_the_side_constructor_not_the_override_parser() -> None:
    """Placement, pinned -- same reason as the ``policy_temp`` sibling.

    ``apply_search_overrides`` would have covered the two call sites in
    ``main()`` and let a resolved shape or a programmatic caller
    (``scripts/elo_vs_sims.py``) walk past.
    """
    from scripts.arena_standard import SideSearch

    with pytest.raises(SystemExit, match="full_tree"):
        SideSearch(
            shape="training", source="not the CLI",
            gumbel={"full_tree": 0.0}, vloss_weight=1, target_batch=0,
        )


def test_the_audit_targets_override_path_refuses_it() -> None:
    from scripts.audit_targets import parse_gumbel_overrides

    with pytest.raises(SystemExit, match="full_tree"):
        parse_gumbel_overrides(["full_tree=0"])


def test_the_default_spelled_explicitly_is_accepted_and_banked() -> None:
    """NEGATIVE CONTROL for the three refusals above.

    ``full_tree=1`` describes the search BOTH paths run, so banking it is
    truthful and refusing it would be the guard over-firing.
    """
    from scripts.arena_standard import apply_search_overrides
    from scripts.audit_targets import parse_gumbel_overrides

    side = apply_search_overrides(_play_side(), spec="full_tree=1")
    assert side.realized_gumbel()["full_tree"] == 1.0
    assert parse_gumbel_overrides(["full_tree=1"]) == (("full_tree", 1.0),)


def test_what_the_record_would_have_said_without_the_refusal() -> None:
    """WHY refusing beats letting the dispatch sort it out.

    Built the way ``apply_search_overrides`` used to, bypassing the constructor
    check: ``realized_gumbel()`` -- the dict ``as_record()`` banks into the
    JSONL and ``describe()`` prints at startup -- reports ``full_tree: 0.0`` as
    this side's REALIZED search. The record is written at shape-resolution
    time, before ``_HAS_GUMBEL_C`` or ``volatility_search_enabled`` has decided
    which of the two searches it names.
    """
    from scripts.arena_standard import SideSearch

    side = SideSearch.__new__(SideSearch)
    for key, value in {
        "shape": "play", "source": "counterfactual", "gumbel": {"full_tree": 0.0},
        "vloss_weight": 3, "target_batch": 0, "tree_reuse": "cold",
    }.items():
        object.__setattr__(side, key, value)

    assert side.realized_gumbel()["full_tree"] == 0.0
    assert side.as_record()["gumbel"]["full_tree"] == 0.0


def test_the_inert_set_refusal_this_one_backs_up_is_still_there() -> None:
    """``full_tree=False`` un-inerts the knobs the same parser refuses.

    ``INERT_GUMBEL_KNOBS`` is justified by ``full_tree=True`` making the PUCT
    descent unreachable, and the refusal message says so. An accepted
    ``full_tree=0`` would falsify that message two branches away in the same
    parser -- and hand the operator a PUCT descent pinned at ``GumbelConfig``'s
    own untuned defaults, since the tuned ``PLAY_PUCT_DEFAULTS`` are not what a
    bare ``GumbelConfig`` carries.
    """
    from chess_anti_engine.mcts.gumbel import (
        INERT_GUMBEL_KNOBS,
        PLAY_PUCT_DEFAULTS,
    )
    from scripts.arena_standard import apply_search_overrides

    for knob in sorted(INERT_GUMBEL_KNOBS):
        with pytest.raises(SystemExit, match="full_tree"):
            apply_search_overrides(_play_side(), spec=f"{knob}=1.0")

    base = GumbelConfig()
    assert base.c_puct != PLAY_PUCT_DEFAULTS["c_puct"]
    assert base.fpu_reduction != PLAY_PUCT_DEFAULTS["fpu_reduction"]


# --- policy_encoding: a carried field, not a knob ----------------------------


def test_the_search_does_not_read_policy_encoding() -> None:
    """The declaration's comment, executed on the search.

    ``GumbelConfig.policy_encoding`` is threaded from the checkpoint by
    ``pick_moves_for_boards`` and ``uci.__main__._build_engine`` and is read
    back only by ``eval.puzzles``, as the fallback source for writing the same
    field onto a ``replace``. The policy WIDTH is inferred from the array by
    ``policy_batch_to_full_if_needed``, which takes no encoding argument, so
    moving this field cannot move a search.

    Behavioural, not a grep: a grep would pass the day somebody reads it
    through ``getattr(cfg, "policy_encoding")``.
    """
    default = _search(run_gumbel_root_many_c, _cfg())
    other = _search(run_gumbel_root_many_c, _cfg(policy_encoding=POLICY_ENCODING_AZ_4672))
    assert np.array_equal(default[0], other[0])
    assert default[1] == other[1]


def test_the_only_production_reader_of_policy_encoding_is_still_the_one_named() -> None:
    """Pins the map the declaration's comment records.

    Not "nothing reads it" -- ``eval.puzzles.run_puzzle_eval`` does, and that
    read is why the field is documented rather than deleted.

    The scan covers the FIVE modules the comment's map names: the two search
    paths, plus the two writers and the one reader. An earlier revision scanned
    only the two search modules while claiming "if a second consumer appears,
    this fails" -- which was false for a consumer appearing in any of the other
    three, i.e. in exactly the modules the map is about.

    ``uci/__main__.py`` and ``selfplay/match.py`` come back with NO attribute
    reads at all: they read the checkpoint's encoding through
    ``getattr(model, "policy_encoding", ...)``, which is a call and not an
    attribute node, and then write it onto the config. That is the map's
    "writers" row, asserted below by the keyword they pass.
    """
    from chess_anti_engine.eval import puzzles as puzzles_mod
    from chess_anti_engine.selfplay import match as match_mod
    from chess_anti_engine.uci import __main__ as uci_main_mod

    assert "gumbel_cfg.policy_encoding" in inspect.getsource(
        puzzles_mod.run_puzzle_eval,
    )
    assert "policy_encoding=policy_encoding" in inspect.getsource(
        match_mod.pick_moves_for_boards,
    )
  # `gumbel_cfg` is the SOLE receiver, and only in `puzzles`. Anything else --
  # a `cfg.policy_encoding` in either search path, or a second consumer in a
  # writer module -- lands here as a new receiver and fails.
    expected = {
        gumbel_mod: set(),
        gumbel_c_mod: set(),
        match_mod: set(),
        uci_main_mod: set(),
        puzzles_mod: {"gumbel_cfg"},
    }
    for module, receivers in expected.items():
        assert _attribute_reads(module, "policy_encoding") == receivers, module.__name__
        assert 'getattr(cfg, "policy_encoding"' not in inspect.getsource(module)
