"""Synthetic host buffers only. No checkpoints, recorded outcomes or device calls."""
from __future__ import annotations

import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from chess_anti_engine.moves.encode import COMPACT_TO_FULL_POLICY as INDEX
from scripts.width_numerics import Auditor, _summary

FIT = {"beta": [0.5, *([0.] * 255)], "offset": 0.25}
CUT = {"threshold": 0.25}


def _chunk(n: int) -> tuple:
    legal = np.zeros((n, 1858), np.uint8)
    legal[:, [3, 99]] = 1
    use = np.arange(n) % 4 == 0
    h = np.zeros((n, 256), np.float32)
    h[:, 0] = np.where(use, 2, -2)
    scores = np.where(use, 1.25, -0.75)
    p = np.full((n, 4672), -998_244_352, np.float32)
    p[:, INDEX] = 0
    w = np.zeros((n, 3), np.float32)
    out = {k: (p.copy(), w.copy()) for k in ("short", "route", "concat", "split")}
    return legal, h.copy(), h, scores, use, out


class TestWidthNumerics(TestCase):
    def test_complete_panel_and_drift(self) -> None:
        a = Auditor(FIT, CUT, INDEX)
        with np.testing.assert_raises_regex(ValueError, "incomplete"):
            a.finish()
        for path, sizes in (("collect", [128, 384, 512, 512]), ("odds", [100, 512, 168, 512, 168, 12, 64])):
            data = _chunk(512)
            # A changed illegal logit affects the maximum logit error but cannot move legal TV or top-1.
            data[-1]["concat"][0][:, INDEX[2]] = 10
            data[-1]["route"][0][::4, INDEX[99]] = 0.02
            for block in range(12):
                for n in sizes:
                    data[1][0, 0] = -2 if block == 0 else 2  # a small permitted FP32 decision drift
                    out = {k: (p[:n], w[:n]) for k, (p, w) in data[-1].items()}
                    a.observe(path, block, data[0][:n], data[1][:n], data[2][:n], data[3][:n], data[4][:n], out)
        summary = a.finish()
        json.dumps(summary, allow_nan=False)
        arrays = a.arrays()
        for path, cap in (("collect", 9216), ("odds", 9288)):
            report = summary[path]
            assert report["capacity"] == cap
            assert report["selected"] == 4608
            assert report["coverage_by_generation"] == [0.25] * 6
            assert report["spare_by_generation"] == [(cap - 4608) // 6] * 6
            assert len(report["disagreement_rows"]) == (4 if path == "collect" else 7)
            dense = report["comparisons"]["concat_policy"]
            assert dense["max_tv"] == dense["top1_changes"] == 0
            assert dense["max_abs_logit"] == 10
            routed = report["comparisons"]["route_policy"]
            assert routed["rows"] == routed["top1_changes"] == 4608
            np.testing.assert_allclose(arrays[path + "_route_policy_tv"], 1 / (1 + np.exp(-0.02)) - 0.5)
        with patch.object(a, "arrays", return_value=arrays):
            arrays["odds_selected"][:3072] = False  # still above 20% overall
            with np.testing.assert_raises_regex(ValueError, "coverage"):
                a.finish()
            arrays["odds_selected"][:3072] = arrays["collect_selected"][:3072]
            arrays["odds_fp32_margin"][:] = -1
            with np.testing.assert_raises_regex(ValueError, "decision drift"):
                a.finish()

    def test_invalid_chunks(self) -> None:
        with np.testing.assert_raises_regex(ValueError, "policy map"):
            Auditor(FIT, CUT, INDEX[::-1])
        audit = Auditor(FIT, CUT, INDEX)
        for bad, why in (("score", "GPU scores"), ("tie", "cutoff tie"), ("bit", "selection"), ("swap", "selection"),
                         ("mask", "legal choices"), ("skipped", "skipped row"), ("nan", "logits"),
                         ("sentinel", "sentinel"), ("overflow", "capacity"), ("order", "block")):
            legal, fp, bf, scores, chosen, out = _chunk(128)
            if bad == "score":
                scores[0] += 1e-7
            elif bad == "tie":
                fp[0, 0] = 0
            elif bad == "bit":
                chosen[0] = False
            elif bad == "swap":
                chosen = np.roll(chosen, 1)
            elif bad == "mask":
                legal[0] = 0
            elif bad == "skipped":
                out["route"][1][1, 0] = -0.0
            elif bad == "nan":
                out["split"][0][1, INDEX[7]] = np.nan
            elif bad == "sentinel":
                out["short"][0][0, INDEX[3]] = -1e9
            elif bad == "overflow":
                chosen[:] = True
            with np.testing.assert_raises_regex(ValueError, why):
                audit.observe("collect", int(bad == "order"), legal, fp, bf, scores, chosen, out)

    def test_empty_and_full_capacity_chunks(self) -> None:
        a = Auditor(FIT, CUT, INDEX)
        for n, count in ((128, 0), (384, 192)):
            legal, fp, bf, scores, selected, out = _chunk(n)
            selected[:] = np.arange(n) < count
            fp[:, 0] = bf[:, 0] = np.where(selected, 2, -2)
            scores[:] = np.where(selected, 1.25, -0.75)
            for policy, _ in out.values():
                policy[policy < -1e8] = -1e9
            a.observe("collect", 0, legal, fp, bf, scores, selected, out)

    def test_nearest_rank_and_limits(self) -> None:
        tv = np.zeros(100)
        tv[-2:] = (0.05, 0.10)
        assert _summary(tv, tv, tv)["p99_tv"] == 0.05
        for values in (np.full(100, 0.011), np.r_[np.zeros(98), 0.051, 0.051], np.r_[np.zeros(99), 0.101]):
            with np.testing.assert_raises_regex(ValueError, "variation"):
                _summary(values, tv, tv)
