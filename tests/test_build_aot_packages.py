"""Non-GPU unit tests for scripts/build_aot_packages.py pure helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from chess_anti_engine.inference import _COMPILED_BATCH_BUCKETS
from chess_anti_engine.moves import POLICY_SIZE
from scripts.build_aot_packages import (
    _compare_bucket,
    _real_position_batch,
    _softmax,
    build_arg_parser,
    format_summary_line,
    package_filename,
    package_path,
    parse_buckets_arg,
    plan_build_buckets,
    required_broker_buckets,
    select_buckets,
)


def test_package_filename_and_path() -> None:
    assert package_filename(24) == "chess_b24.pt2"
    assert package_path("data/aot", 128) == Path("data/aot/chess_b128.pt2")


def test_parse_buckets_arg_ok() -> None:
    assert parse_buckets_arg("1, 6 ,24,128") == (1, 6, 24, 128)


@pytest.mark.parametrize("bad", ["", "  ,  ", "1,foo", "1,-4", "0"])
def test_parse_buckets_arg_rejects(bad: str) -> None:
    with pytest.raises(ValueError, match=r"bucket|empty|positive"):
        parse_buckets_arg(bad)


def test_select_buckets_filters_by_max_batch() -> None:
    # allow_incomplete: this asserts the max_batch FILTER, not coverage, and the
    # hand-picked ladder deliberately omits broker sizes (16, 32) below the cap.
    sel = select_buckets(
        max_batch=64, buckets=[1, 6, 24, 64, 128, 4096], allow_incomplete=True
    )
    assert sel == (1, 6, 24, 64)


def test_select_buckets_default_source_nonempty() -> None:
    sel = select_buckets(max_batch=4096)
    assert sel
    assert all(b <= 4096 for b in sel)
    assert len(set(sel)) == len(sel)


def test_select_buckets_default_covers_every_bucket_the_broker_loads() -> None:
    """The default ladder must be the one SlotBroker actually loads.

    This is the regression that shipped on 2026-08-15: the default was
    ``_BATCH_BUCKETS``, which omitted six ``_COMPILED_BATCH_BUCKETS`` sizes
    (680, 1020, 1190, 1792, 2336, 2720). ``load_aot_packages`` skips missing
    files silently and ``should_use_aot_forward`` is an exact-key match, so the
    build produced a directory that ran EAGER for ~71% of forwards with no
    warning anywhere. A non-emptiness check cannot see that; a coverage check
    can.
    """
    sel = set(select_buckets(max_batch=4096))
    required = {int(b) for b in _COMPILED_BATCH_BUCKETS if int(b) <= 4096}
    assert required <= sel, f"default ladder omits broker buckets: {sorted(required - sel)}"


def test_required_broker_buckets_respects_max_batch() -> None:
    assert set(required_broker_buckets(512)) == {
        int(b) for b in _COMPILED_BATCH_BUCKETS if int(b) <= 512
    }
    assert all(b <= 512 for b in required_broker_buckets(512))


def test_select_buckets_rejects_a_ladder_missing_a_broker_bucket() -> None:
    """An explicit --buckets that drops a broker size must fail loud."""
    partial = [b for b in _COMPILED_BATCH_BUCKETS if int(b) != 1190]
    with pytest.raises(ValueError, match=r"1190"):
        select_buckets(max_batch=4096, buckets=partial)


def test_allow_incomplete_permits_a_partial_ladder() -> None:
    """The escape hatch works, and returns exactly what was asked for."""
    partial = [b for b in _COMPILED_BATCH_BUCKETS if int(b) != 1190]
    sel = select_buckets(max_batch=4096, buckets=partial, allow_incomplete=True)
    assert 1190 not in sel
    assert set(sel) == {int(b) for b in partial}


def test_coverage_check_is_scoped_by_max_batch() -> None:
    """A small-max_batch build is not asked for buckets above the cap.

    Otherwise the guard would make every capped build impossible.
    """
    sel = select_buckets(
        max_batch=128,
        buckets=[int(b) for b in _COMPILED_BATCH_BUCKETS if int(b) <= 128],
    )
    assert set(sel) == {int(b) for b in _COMPILED_BATCH_BUCKETS if int(b) <= 128}


def test_select_buckets_rejects_bad_max_batch() -> None:
    with pytest.raises(ValueError, match="max-batch must be positive"):
        select_buckets(max_batch=0, buckets=[1, 2])


def test_select_buckets_rejects_all_filtered() -> None:
    with pytest.raises(ValueError, match="no buckets"):
        select_buckets(max_batch=1, buckets=[6, 24])


def test_plan_build_buckets_resume_skips_existing(tmp_path: Path) -> None:
    (tmp_path / "chess_b6.pt2").write_bytes(b"x")
    to_build, skipped = plan_build_buckets([1, 6, 24], tmp_path, resume=True)
    assert to_build == [1, 24]
    assert skipped == [6]


def test_plan_build_buckets_no_resume_rebuilds(tmp_path: Path) -> None:
    (tmp_path / "chess_b6.pt2").write_bytes(b"x")
    to_build, skipped = plan_build_buckets([1, 6], tmp_path, resume=False)
    assert to_build == [1, 6]
    assert skipped == []


def test_format_summary_line() -> None:
    line = format_summary_line(
        built=3, skipped=1, verified=4, failed=0, out_dir="data/aot_models_512",
    )
    assert line == (
        "aot_build: built=3 skipped=1 verified=4 failed=0 out=data/aot_models_512"
    )


def test_arg_parser_defaults() -> None:
    args = build_arg_parser().parse_args(["--checkpoint", "x.pt"])
    assert args.config == Path("configs/pbt2_small.yaml")
    assert args.out_dir == Path("data/aot_models_512")
    assert args.max_batch == 4096
    assert args.tv_ratio_max == pytest.approx(2.0)
    assert args.argmax_min == pytest.approx(0.90)
    assert not args.verify
    assert not args.resume


def test_arg_parser_requires_checkpoint() -> None:
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args([])


def test_softmax_is_stable_and_normalized() -> None:
    # Large magnitudes (incl. a masked-slot sentinel) must not overflow.
    logits = np.array([[0.0, 1.0, -1e30], [1e6, 1e6 - 1.0, -1e6]], dtype=np.float32)
    p = _softmax(logits)
    assert np.allclose(p.sum(axis=-1), 1.0)
    assert np.all(np.isfinite(p))
    assert p[0, 2] == pytest.approx(0.0, abs=1e-12)  # sentinel -> ~0
    assert p[0, 1] > p[0, 0]  # order preserved


def _wdl(*rows: list[float]) -> np.ndarray:
    return np.array(rows, dtype=np.float32)


def test_compare_bucket_pass_on_near_identical() -> None:
    # ⚑ The control is the reference EXACTLY, which is the documented CPU
    # regime (`eager_batch_shape_control` is bitwise identical from n=2 to
    # n=128) and the case `_floor`'s `lo > 0.0` degeneracy escape covers. It
    # used to be `pol + 1e-3` — a uniform shift, so the softmax is unchanged and
    # the empirical floor is ~1.9e-8 rather than exactly 0. That is NOT covered
    # by the escape, and `_FLOOR_DIVERGENCE_MAX` then reads x60159 and FAILS
    # this healthy package. See the session report: the escape is exact-equality
    # only, so a near-degenerate control is a false-FAIL path.
    pol = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]], dtype=np.float32)
    wdl = _wdl([1.0, 0.0, -1.0], [0.0, 1.0, 0.0])
    ok, detail, matches, rows = _compare_bucket(
        aot_pol=pol + 1e-3, aot_wdl=wdl + 1e-3, ref_pol=pol, ref_wdl=wdl,
        ctl_pol=pol.copy(), ctl_wdl=wdl.copy(),
        tv_ratio_max=1.5,
    )
    assert ok, detail
    assert (matches, rows) == (2, 2)


def test_compare_bucket_reports_a_collapsed_argmax_for_the_caller_to_gate() -> None:
    """A broken package (wrong/unfilled constants) -> argmax collapses.

    ⚑ ``_compare_bucket`` no longer gates on argmax — ``verify_packages`` does,
    on rows POOLED across trials, because per-trial the criterion is a coin flip
    at small buckets. So this asserts the COUNTS it hands back, which is the
    thing the caller's verdict is computed from.

    ⚑ `tv_ratio_max=1e9` NO LONGER DISARMS THE WHOLE COMPARISON, and the old
    version of this test asserted that it did. The row-exceedance arm is a count
    gated at zero in units of the package's own floor and is deliberately
    independent of that knob, so a package this wrong still fails — on
    `pol_rows_over=2`, not on argmax. Proving "argmax is not gated" therefore
    needs the other direction as well: a package whose argmax moves on EVERY row
    while its probabilities stay inside the floor must PASS.
    """
    ref_pol = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0]], dtype=np.float32)
    aot_pol = np.array([[0.0, 0.0, 5.0], [5.0, 0.0, 0.0]], dtype=np.float32)
    wdl = _wdl([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    ok, detail, matches, rows = _compare_bucket(
        aot_pol=aot_pol, aot_wdl=wdl, ref_pol=ref_pol, ref_wdl=wdl,
        ctl_pol=ref_pol, ctl_wdl=wdl,
        tv_ratio_max=1e9,  # ratio arms disarmed; the count arm is not
    )
    assert (matches, rows) == (0, 2), "every row's argmax moved"
    assert not ok, detail
    assert "pol_rows_over=2" in detail, (
        f"the verdict must come from the row-exceedance count, not from argmax: {detail}"
    )

    # ⚑ THE DIRECTION THAT PROVES THE ABSENCE OF AN ARGMAX GATE. Two rows whose
    # top two logits are exactly tied; the package breaks the tie the other way,
    # so argmax moves on 2/2 rows while the probability difference is ~1e-5 —
    # far under the bf16 floor. A gate with any argmax term would fail this.
    rng = np.random.default_rng(5)
    tied_ref = rng.normal(0, 4.0, size=(2, 64)).astype(np.float32)
    tied_ref[:, 0] = tied_ref[:, 1] = tied_ref.max(axis=1) + 1.0
    tied_aot = tied_ref.copy()
    tied_aot[:, 1] += np.float32(1e-4)
    tied_wdl = rng.normal(0, 1.0, size=(2, 3)).astype(np.float32)
    ok_tied, detail_tied, m_tied, n_tied = _compare_bucket(
        aot_pol=tied_aot, aot_wdl=tied_wdl.copy(), ref_pol=tied_ref,
        ref_wdl=tied_wdl, ctl_pol=tied_ref.copy(), ctl_wdl=tied_wdl.copy(),
        tv_ratio_max=1.5,
    )
    assert (m_tied, n_tied) == (0, 2), "premise: the argmax moved on every row"
    assert ok_tied, (
        f"_compare_bucket failed a package whose only defect is a broken tie, "
        f"so it is gating on argmax after all: {detail_tied}"
    )


def test_compare_bucket_fails_on_wdl_drift() -> None:
    """⚑ wdl is the ONLY value head MCTS consumes, so it needs its own arm."""
    pol = np.array([[2.0, 1.0, 0.0]], dtype=np.float32)
    ref_wdl = _wdl([4.0, 0.0, 0.0])
    aot_wdl = _wdl([0.0, 4.0, 0.0])  # flipped -> large prob delta
    ok, detail, _, _ = _compare_bucket(
        aot_pol=pol, aot_wdl=aot_wdl, ref_pol=pol, ref_wdl=ref_wdl,
        # Exact, not `ref_wdl + 1e-3`: a uniform shift leaves the softmax alone,
        # so the empirical WDL floor is ~1e-9 and the bucket then fails on
        # FLOOR-DIVERGENCE — which would make this test pass with the wdl arm
        # deleted.
        ctl_pol=pol.copy(), ctl_wdl=ref_wdl.copy(),
        tv_ratio_max=1.5,
    )
    assert not ok, detail
    assert "FLOOR-DIVERGENCE" not in detail, detail
    assert "wdl_mean=x0.00" not in detail, (
        f"the wdl ratio arm did not move, so this says nothing about it: {detail}"
    )


# ---------------------------------------------------------------------------
# Verify-time input encoding (audit E2)
# ---------------------------------------------------------------------------

# configs/pbt2_small.yaml:70-71 — what the deployed model is built for.
_PROD_HISTORY = "lc0_root_legacy_meta"
_PROD_EXTRA = "v2_threats"


def test_real_position_batch_honours_the_history_encoding() -> None:
    """The history keyword must reach the encoder, not be accepted and dropped.

    Mutation guard: delete ``input_history_encoding=...`` from the
    ``encode_positions_batch`` call inside ``_real_position_batch`` and both
    arms below become the legacy layout, so this test goes red. The plane COUNT
    is identical either way (112 + n_extra), which is exactly why the buffer
    shape, the package signature and the verify comparison could all succeed on
    the wrong content (encoding audit E2 measured 98/175 planes differing).
    """
    prod = _real_position_batch(
        8, input_extra_features=_PROD_EXTRA,
        input_history_encoding=_PROD_HISTORY, seed=11,
    )
    legacy = _real_position_batch(
        8, input_extra_features=_PROD_EXTRA,
        input_history_encoding="legacy", seed=11,
    )
    assert prod.shape == legacy.shape == (8, 175, 8, 8)
    assert not np.array_equal(prod, legacy)
    # Same boards, same feature version: the difference is the history layout,
    # and it is broad (not one stray plane).
    differing = int(np.sum(np.any(prod != legacy, axis=(0, 2, 3))))
    assert differing > 50, f"only {differing} planes differ — layouts too close"


def _stub_heads(xt: torch.Tensor, w: torch.Tensor) -> dict:
    """Outputs that depend on the bound weight ``w`` (64 per-feature gains).

    They must: verify's rebind-tracking probe (issue #420) perturbs the declared
    constants and requires the package to follow, and refuses a model whose
    outputs do not move at all.
    """
    g = torch.Generator().manual_seed(0)
    proj_p = torch.randn(64, POLICY_SIZE, generator=g)
    proj_w = torch.randn(64, 3, generator=g)
    feat = xt.reshape(int(xt.shape[0]), -1)[:, :64].float() * w.float()
    return {"policy": (feat @ proj_p) * 0.25, "wdl": (feat @ proj_w) * 0.25}


class _StubPackage:
    """Stands in for a loaded AOTInductor package; computes from what it was bound."""

    def __init__(self, out: dict | None = None) -> None:
        self._out = out
        self._w = torch.ones(64, dtype=torch.bfloat16)  # build-time constant
        self.rebinds: list[tuple[dict, bool]] = []
        self.fed: list[torch.Tensor] = []

    def get_constant_fqns(self) -> list[str]:
        return ["w"]

    def load_constants(self, constants: dict, *, check_full_update: bool = True) -> None:
        self.rebinds.append((constants, check_full_update))
        if "w" in constants:
            self._w = constants["w"].detach().clone()

    def __call__(self, xt: torch.Tensor) -> dict:
        self.fed.append(xt)
        return _stub_heads(xt, self._w) if self._out is None else self._out


class _StubModel(torch.nn.Module):
    """A model that declares production's encoding and records what it is fed."""

    def __init__(self) -> None:
        super().__init__()
        # bf16 like production's reference model, so the payload cast is exact.
        self.w = torch.nn.Parameter(torch.ones(64, dtype=torch.bfloat16))
        self.input_history_encoding = _PROD_HISTORY
        self.input_extra_features = _PROD_EXTRA
        self.policy_encoding = "lc0_1858"
        self.seen: list[torch.Tensor] = []

    def forward(self, xt: torch.Tensor) -> dict:
        self.seen.append(xt)
        return _stub_heads(xt, self.w)


@pytest.mark.parametrize("coverage_error", [False, True])
@pytest.mark.parametrize(
    ("override", "check_full"), [(None, True), ("1", True), ("0", False), (" OFF ", False)],
)
def test_verify_packages_uses_runtime_constant_coverage_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    coverage_error: bool, override: str | None, check_full: bool,
) -> None:
    """A runtime-rejected rebind must not pass verification by default."""
    import scripts.build_aot_packages as MOD

    if override is None:
        monkeypatch.delenv("CAE_AOT_CHECK_FULL_UPDATE", raising=False)
    else:
        monkeypatch.setenv("CAE_AOT_CHECK_FULL_UPDATE", override)

    class CoverageCheckingPackage(_StubPackage):
        def load_constants(self, constants: dict, *, check_full_update: bool = True) -> None:
            super().load_constants(constants, check_full_update=check_full_update)
            if coverage_error and check_full_update:
                raise RuntimeError("incomplete constant update")

    package = CoverageCheckingPackage()
    monkeypatch.setattr(MOD, "_aoti_load_package", lambda p: package)
    (tmp_path / "chess_b2.pt2").write_bytes(b"synthetic package")
    model = _StubModel()

    n_pass, n_fail, rows = MOD.verify_packages(
        out_dir=tmp_path, model=model, buckets=[2], max_batch=2,
        input_planes=175, tv_ratio_max=1.5, verify_n=1, seed=3,
    )

    constants, actual_check_full = package.rebinds[0]
    assert set(constants) == {"w"}
    if coverage_error and check_full:
        assert len(package.rebinds) == 1
        assert (n_pass, n_fail) == (0, 1), rows
        assert rows == [(2, "FAIL", "RuntimeError: incomplete constant update")]
        assert not package.fed
        assert not model.seen
    else:
        # The healthy rebind and explicit runtime escape hatch remain usable.
        # Two rebinds: the real weights, then the rebind-tracking probe's
        # perturbed ones (issue #420) -- both under the same coverage policy.
        assert (n_pass, n_fail) == (1, 0), rows
        assert len(package.rebinds) == 2
        assert len(package.fed) == 2
        assert package.rebinds[1][1] is check_full
    assert actual_check_full is check_full


def test_verify_packages_encodes_in_the_models_own_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate must measure on the deployment input distribution.

    ``verify_packages`` reads the encoding off the model rather than taking it
    as a keyword, so there is nothing to forget. This asserts the realized
    encoder call: swap the model's declared encoding and the bytes fed to the
    package change with it.
    """
    import scripts.build_aot_packages as MOD

    calls: list[dict] = []
    real_batch = MOD._real_position_batch

    def recording(n: int, **kwargs: object) -> np.ndarray:
        calls.append(dict(kwargs))
        return real_batch(n, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(MOD, "_real_position_batch", recording)
    model = _StubModel()
    monkeypatch.setattr(MOD, "_aoti_load_package", lambda p: _StubPackage())
    (tmp_path / "chess_b2.pt2").write_bytes(b"x")

    n_pass, n_fail, rows = MOD.verify_packages(
        out_dir=tmp_path, model=model, buckets=[2], max_batch=2,
        input_planes=175, tv_ratio_max=1.5, verify_n=1, seed=3,
    )
    assert (n_pass, n_fail) == (1, 0), rows
    assert calls == [{
        "input_extra_features": _PROD_EXTRA,
        "input_history_encoding": _PROD_HISTORY,
        "seed": 3,
    }]
    # And the model really saw production-encoded planes. seen[0] is the
    # REFERENCE forward; the later calls are the batch-shape control, which by
    # construction re-runs the same rows at a different batch size.
    fed = model.seen[0].float().numpy()
    assert fed.shape == (2, 175, 8, 8)
    assert [int(t.shape[0]) for t in model.seen[1:3]] == [1, 1], (
        "the eager control must re-run the batch at a DIFFERENT shape, got "
        f"{[int(t.shape[0]) for t in model.seen[1:3]]}"
    )
    legacy = _real_position_batch(
        2, input_extra_features=_PROD_EXTRA,
        input_history_encoding="legacy", seed=3,
    )
    assert not np.array_equal(fed, legacy.astype(np.float32))


def test_verify_packages_refuses_a_model_that_does_not_declare_its_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guessing the layout is the failure mode; refusing is the fix."""
    import scripts.build_aot_packages as MOD

    model = _StubModel()
    del model.input_history_encoding
    (tmp_path / "chess_b2.pt2").write_bytes(b"x")
    monkeypatch.setattr(MOD, "_aoti_load_package", lambda p: _StubPackage({}))
    with pytest.raises(ValueError, match="input_history_encoding"):
        MOD.verify_packages(
            out_dir=tmp_path, model=model, buckets=[2], max_batch=2,
            input_planes=175, tv_ratio_max=1.5, verify_n=1, seed=3,
        )
