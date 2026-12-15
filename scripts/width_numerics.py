"""Independent host checks for one complete pass of the optional-width request panel.

The caller verifies source identities, actual work, fault latches and output digests.
Consume each path in physical graph order. No references to service buffers survive observe().
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

_CHUNKS = {"collect": (128, 384, 512, 512), "odds": (100, 512, 168, 512, 168, 12, 64)}
# COMPACT_TO_FULL_POLICY in moves/encode.py, serialized as little-endian int32.
_MAP_SHA = "a476c3aed68cc188acbff77479653036518485f924b69d639c2cd44aaf7589f1"
_SENTINELS = (-1_000_000_000.0, -998_244_352.0)  # FP32 and BF16 widened to FP32


def _require(ok: Any, why: str) -> None:
    if not ok:
        raise ValueError(why)


def _bits(x: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    _require(x.shape == shape and x.dtype.kind in "bui" and ((x == 0) | (x == 1)).all(), "invalid mask")
    return x.astype(bool)


def _softmax(x: np.ndarray) -> np.ndarray:
    p = np.exp(x - x.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def _compare(a: np.ndarray, b: np.ndarray, actions: tuple[np.ndarray, np.ndarray] | None,
             prefix: str) -> dict[str, np.ndarray]:
    # Measure logit drift on the entire head. Policy probabilities and top moves use only legal actions.
    difference = np.subtract(a, b, dtype=np.float64)
    delta = np.abs(difference, out=difference).max(axis=1)
    if actions is None:
        x, y = a.astype(np.float64), b.astype(np.float64)
    else:
        row, col = actions
        starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        slot = np.arange(row.size) - starts[row]
        x = np.full((a.shape[0], int(slot.max()) + 1), -np.inf)
        y = np.full_like(x, -np.inf)
        x[row, slot], y[row, slot] = a[row, col], b[row, col]
    return {prefix + "_tv": 0.5 * np.abs(_softmax(x) - _softmax(y)).sum(1),
            prefix + "_top1_changed": x.argmax(1) != y.argmax(1), prefix + "_max_abs_logit": delta}


def _summary(tv: np.ndarray, changed: np.ndarray, error: np.ndarray) -> dict[str, Any]:
    rank = (99 * tv.size + 99) // 100 - 1
    mean, p99, maximum = float(tv.mean()), float(np.partition(tv, rank)[rank]), float(tv.max())
    _require(mean <= 0.01 and p99 <= 0.05 and maximum <= 0.10, "total variation outside tolerance")
    return {"rows": int(tv.size), "mean_tv": mean, "p99_tv": p99, "max_tv": maximum,
            "top1_changes": int(changed.sum()), "max_abs_logit": float(error.max())}


class Auditor:
    """One instance per untimed audit. Discard the panel on any exception."""

    def __init__(self, fit: dict, cut: dict, indices: np.ndarray):
        idx = np.asarray(indices)
        _require(idx.shape == (1858,) and idx.dtype.kind in "iu" and (idx >= 0).all() and (idx < 4672).all()
                 and hashlib.sha256(idx.astype("<i4").tobytes()).hexdigest() == _MAP_SHA, "wrong policy map")
        self.indices = idx.astype(np.intp)
        self.invalid = np.ones(4672, bool)
        self.invalid[self.indices] = False
        self.beta = np.array(fit["beta"], dtype=np.float64)
        self.offset, self.cut = float(fit["offset"]), float(cut["threshold"])
        _require(self.beta.shape == (256,) and np.isfinite(self.beta).all()
                 and np.isfinite([self.offset, self.cut]).all(), "invalid selector")
        self._parts: dict[str, list[dict[str, np.ndarray]]] = {p: [] for p in _CHUNKS}
        self._counts: dict[str, list[dict]] = {p: [] for p in _CHUNKS}
        self._masks = {p: hashlib.sha256() for p in _CHUNKS}

    def observe(self, path: str, block: int, legal: np.ndarray, fp32_means: np.ndarray, bf16_means: np.ndarray,
                scores: np.ndarray, selected: np.ndarray, outputs: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        _require(path in _CHUNKS, "unknown path")
        sizes = _CHUNKS[path]
        expected, j = divmod(len(self._parts[path]), len(sizes))
        _require(expected < 12 and type(block) is int and block == expected, "wrong block")
        n = sizes[j]
        capacity = n if n < 64 else (n + 1) // 2
        mask = _bits(legal, (n, 1858))
        _require((mask.sum(1) >= 2).all(), "missing legal choices")
        use = _bits(selected, (n,))
        _require(use.sum() <= capacity, "capacity exceeded")
        for x in (fp32_means, bf16_means):
            _require(x.dtype == np.float32 and x.shape == (n, 256) and np.isfinite(x).all(), "bad feature means")
        _require(scores.shape == (n,) and scores.dtype == np.float64 and np.isfinite(scores).all(), "bad scores")
        with np.errstate(over="raise", invalid="raise"):
            terms = bf16_means * self.beta
            ref = terms.sum(1) + self.offset
            fp = (fp32_means * self.beta).sum(1) + self.offset
            # Allow different FP64 reduction orders, never different decisions.
            bound = 258 * np.finfo(np.float64).eps * (np.abs(terms).sum(1) + abs(self.offset))
            _require((np.abs(scores - ref) <= bound).all(), "wrong GPU scores")
            for s in (ref, fp, scores):
                _require((s != self.cut).all(), "cutoff tie")
            _require(np.array_equal(use, ref > self.cut) and np.array_equal(use, scores > self.cut), "wrong selection")
            part = {"selected": use, "fp32_margin": fp - self.cut, "bf16_margin": ref - self.cut,
                    "gpu_margin": scores - self.cut, "score_error": np.abs(scores - ref)}
        _require(set(outputs) == {"short", "route", "split", "concat"}, "wrong modes")
        for policy, wdl in outputs.values():
            for a, width in ((policy, 4672), (wdl, 3)):
                _require(a.shape == (n, width) and a.dtype == np.float32 and np.isfinite(a).all(), "bad logits")
            sentinel = policy[0, self.invalid.argmax()]
            _require(sentinel in _SENTINELS and ((policy == sentinel) == self.invalid).all()
                     and ((policy <= max(_SENTINELS)) == self.invalid).all(), "bad sentinel or mapped action")
        for i, head in enumerate(("policy", "wdl")):
            route, short, split, concat = (outputs[k][i] for k in ("route", "short", "split", "concat"))
            _require(np.array_equal(route[~use].view(np.uint32), short[~use].view(np.uint32)), "skipped row changed")
            for name, a, b, m in (("concat", concat, split, mask), ("route", route[use], split[use], mask[use])):
                actions = None
                if i == 0 and len(a):
                    row, col = np.nonzero(m)
                    actions = row, self.indices[col]
                part.update(_compare(a, b, actions, f"{name}_{head}"))
        self._counts[path].append({"block": block, "chunk": j, "rows": n,
                                   "capacity": capacity, "selected": int(use.sum())})
        self._masks[path].update(mask.tobytes())
        self._parts[path].append(part)

    def arrays(self) -> dict[str, np.ndarray]:
        """Path-prefixed vectors in panel order. Route comparisons contain selected rows only."""
        for path, parts in self._parts.items():
            _require(len(parts) == 12 * len(_CHUNKS[path]), "incomplete panel")
        _require(len({h.digest() for h in self._masks.values()}) == 1, "different legal masks across paths")
        return {f"{path}_{key}": np.concatenate([p[key] for p in parts])
                for path, parts in self._parts.items() for key in parts[0]}

    def finish(self) -> dict[str, Any]:
        arrays = self.arrays()
        report = {}
        for path, chunks in self._counts.items():
            data = {k.removeprefix(path + "_"): v for k, v in arrays.items() if k.startswith(path + "_")}
            use = data["selected"]
            gen = use.reshape(6, 3072).mean(axis=1)
            _require(0.20 <= use.mean() <= 0.30 and ((gen >= 0.15) & (gen <= 0.35)).all(), "coverage")
            disagreement = np.flatnonzero(use != (data["fp32_margin"] > 0))
            _require(100 * disagreement.size <= 2 * use.size, "FP32 decision drift")
            comparisons = {}
            for name in ("concat_policy", "concat_wdl", "route_policy", "route_wdl"):
                comparisons[name] = _summary(data[name + "_tv"], data[name + "_top1_changed"],
                                             data[name + "_max_abs_logit"])
            capacity = sum(c["capacity"] for c in chunks)
            report[path] = {
                "rows": int(use.size), "selected": int(use.sum()), "capacity": capacity,
                "chunks": chunks, "coverage": float(use.mean()), "coverage_by_generation": gen.tolist(),
                "spare_by_generation": (capacity // 6 - use.reshape(6, 3072).sum(1)).tolist(),
                "disagreement_rows": disagreement.tolist(), "max_score_error": float(data["score_error"].max()),
                "min_abs_margin": {k: float(np.abs(v).min()) for k, v in data.items() if k.endswith("_margin")},
                "comparisons": comparisons,
            }
        return report
