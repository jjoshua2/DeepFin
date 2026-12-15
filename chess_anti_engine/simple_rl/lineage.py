"""Stage lineage: refuse a broken chain of sealed stages, and unseal downstream.

Stages are ordered ``(generation, collect < train < eval)``; generation 0 is
the init stage. A sealed stage's manifest records the sha256 of every input it
consumed. ``verify_stage`` re-hashes the inputs that belong to the run's own
lineage (files inside the run dir, plus the TRAIN/EVAL openings) and refuses a
mismatch, so a redo of an earlier stage can never be silently built upon.

``unseal_after`` implements ``--redo-downstream``: every sealed stage after the
redone one is MOVED (rows and models kept) to
``<run>/superseded/<UTC stamp>[-N]/gen_NNNN/<stage>`` (``-N`` keeps two redos in the
same second apart), and the run-level files
derived from them are rewound: arena ledger rows of the unsealed evaluations,
the derived presentation ledger, the probe set (when generation 1's train or
collect is unsealed), and the duplicate-sketch / openings-seen files from the
first unsealed collect on. The opening cursor lives in the collect manifests,
so it rewinds with them.

``verify_stage`` also checks which weights each stage consumed (``weight_role_errors``):
a collect and an arena play a generation's PLAYING weights (``model_avg.pt`` when its
train stage averaged, else ``model.pt``), a train stage restores the previous
generation's RAW ``model.pt``. A stage that read the other file is refused.
"""
from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path
from typing import Any

from chess_anti_engine.simple_rl.common import (
    COLLECT_REFERENCE, MANIFEST, SHA_CACHE, read_manifest, sha256_tree, stat_stamp, verified_shard_refs, write_json_atomic,
)
from chess_anti_engine.simple_rl.weight_average import AVERAGE_MODEL_FILE, recorded_shas

STAGE_ORDER = ("collect", "train", "eval")
# Inputs outside the run dir that are part of the lineage (the split's files).
LINEAGE_EXTERNAL_INPUTS = frozenset({"train_openings", "openings"})
# A reference collect's source files (simple_rl.reference): another run's
# sealed collect and gen-0 model, re-hashed like in-run inputs.
SOURCE_INPUT_PREFIX = "source_"


def is_lineage_input(name: str, path: Path, run_dir: Path) -> bool:
    return _inside(path, run_dir) or name in LINEAGE_EXTERNAL_INPUTS or name.startswith(SOURCE_INPUT_PREFIX)


def stage_key(generation: int, stage: str) -> tuple[int, int]:
    return (int(generation), -1 if stage == "init" else STAGE_ORDER.index(stage))


def sealed_stages(run_dir: Path) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for gdir in sorted(Path(run_dir).glob("gen_[0-9][0-9][0-9][0-9]")):
        g = int(gdir.name.split("_")[1])
        if g == 0:
            if (gdir / MANIFEST).is_file():
                out.append((0, "init"))
            continue
        out += [(g, s) for s in STAGE_ORDER if (gdir / s / MANIFEST).is_file()]
    return sorted(out, key=lambda gs: stage_key(*gs))


def stage_dir(run_dir: Path, generation: int, stage: str) -> Path:
    gdir = Path(run_dir) / f"gen_{int(generation):04d}"
    return gdir if stage == "init" else gdir / stage


def later_sealed(run_dir: Path, generation: int, stage: str) -> list[tuple[int, str]]:
    k = stage_key(generation, stage)
    return [gs for gs in sealed_stages(run_dir) if stage_key(*gs) > k]


class LineageCache:
    """sha256 of a file keyed by (size, mtime_ns, inode), persisted in the run
    dir so a resume does not re-read every model of every generation. A
    directory is always hashed in full. Share an instance only across
    read-only verification. Save and discard it before any stage can
    seed the on-disk cache with new outputs."""

    stamp = staticmethod(stat_stamp)

    def __init__(self, run_dir: Path) -> None:
        self.path = Path(run_dir) / SHA_CACHE
        try:
            self.data: dict[str, Any] = json.loads(self.path.read_text()) if self.path.is_file() else {}
        except (OSError, ValueError):
            self.data = {}
        self.dirty = False

    def sha(self, p: Path) -> str:
        if p.is_dir():
            return sha256_tree(p)
        key = str(p.resolve())
        stamp = self.stamp(p.stat())
        hit = self.data.get(key)
        if hit and hit["stamp"] == stamp:
            return str(hit["sha256"])
        digest = sha256_tree(p)
        self.remember(p, stamp, digest)
        return digest

    def remember(self, p: Path, stamp_before: list[int], digest: str) -> None:
        """Cache ``digest`` only if the file's stamp did not move while it was hashed."""
        if self.stamp(p.stat()) == stamp_before:
            self.data[str(p.resolve())] = {"stamp": stamp_before, "sha256": digest}
            self.dirty = True

    def save(self) -> None:
        if self.dirty:
            write_json_atomic(self.path, self.data)


def _fresh_superseded_dir(run_dir: Path) -> Path:
    """A new ``superseded/<UTC stamp>[-N]`` dir; never one an earlier redo used."""
    base = Path(run_dir) / "superseded"
    base.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for n in itertools.count():
        d = base / (stamp if n == 0 else f"{stamp}-{n}")
        try:
            d.mkdir()
        except FileExistsError:
            continue
        return d
    raise AssertionError("unreachable")


def _inside(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def verify_stage(run_dir: Path, generation: int, stage: str, *, cache: LineageCache | None = None) -> None:
    """Refuse (SystemExit) when a sealed stage's lineage inputs changed."""
    run_dir = Path(run_dir)
    manifest = read_manifest(stage_dir(run_dir, generation, stage))
    if manifest is None:
        return
    own = cache or LineageCache(run_dir)
    bad = []
    source = manifest.get(COLLECT_REFERENCE) if stage == "collect" else None
    for name, ref in sorted(manifest.get("inputs", {}).items()):
        if source and name.startswith("source_shard_"):
            continue  # checked together against the original collect digest below
        if not isinstance(ref, dict) or "sha256" not in ref:
            continue
        p = Path(ref["path"])
        if not is_lineage_input(name, p, run_dir):
            continue
        now = own.sha(p) if p.exists() else None
        if now != ref["sha256"]:
            bad.append(f"{name}: {p} is {now and now[:12]}, sealed as {str(ref['sha256'])[:12]}")
    if source:
        store = Path(source["source_collect_dir"])
        # Older references could seal fresh per-shard hashes after checking
        # the source. Check both identities, including exact paths and membership.
        sealed = {k: v for k, v in manifest["inputs"].items() if k.startswith("source_shard_")}
        try:
            if verified_shard_refs(store, manifest) != sealed:
                bad.append(f"source_shards: wrong or missing files in {store / 'shards'}")
        except (ValueError, OSError) as exc:
            bad.append(f"source_shards: {exc}")
    if cache is None:
        own.save()
    if bad and any(b.startswith(SOURCE_INPUT_PREFIX) for b in bad):
        raise SystemExit(f"gen {generation} {stage}: the source collect this arm references changed after the "
                         f"reference was sealed ({'; '.join(bad)}). The arm's rows are no longer the ones it "
                         "recorded; redo this collect (re-reference) with --redo --redo-downstream")
    if bad:
        raise SystemExit(f"gen {generation} {stage}: sealed inputs no longer match their upstream "
                         f"({'; '.join(bad)}). An upstream stage was redone after this one was sealed; "
                         "redo from that stage with --redo-downstream")
    wrong = weight_role_errors(run_dir, generation, stage, manifest)
    if wrong:
        raise SystemExit(f"gen {generation} {stage}: consumed the wrong weights ({'; '.join(wrong)}). Redo this stage "
                         "with --redo --redo-downstream")


# (stage, input name) -> (generation offset of the weights it reads, role). "play": the generation's playing weights
# (its average when its train stage averaged); "raw": its raw model.pt, which training restores.
WEIGHT_ROLES: dict[tuple[str, str], tuple[int, str]] = {
    ("collect", "checkpoint"): (-1, "play"),
    ("train", "init_checkpoint"): (-1, "raw"),
    ("train", "prev_trainer_checkpoint"): (-1, "raw"),
    ("eval", "candidate"): (0, "play"),
    ("eval", "previous"): (-1, "play"),
}


def weight_role_errors(run_dir: Path, generation: int, stage: str, manifest: dict[str, Any]) -> list[str]:
    """Each weights input of a sealed stage whose sha256 is not the file its role names, judged by the sealed record
    of the generation that produced it (``weight_average.recorded_shas``). An input whose producer is not sealed in
    this run (a retarget / union output's upstream lives in another run) is not judged here."""
    out = []
    for (s, name), (offset, role) in WEIGHT_ROLES.items():
        ref = manifest.get("inputs", {}).get(name)
        if s != stage or not isinstance(ref, dict) or "sha256" not in ref or int(generation) + offset < 0:
            continue
        src = int(generation) + offset
        shas = recorded_shas(run_dir, src)
        if shas is None:
            continue
        want_role = "average" if role == "play" and "average" in shas else "raw"
        if ref["sha256"] == shas[want_role]:
            continue
        got = next((r for r, sha in shas.items() if sha == ref["sha256"]), None)
        want = AVERAGE_MODEL_FILE if want_role == "average" else "model.pt"
        what = {"average": f"generation {src}'s {AVERAGE_MODEL_FILE}", "raw": f"generation {src}'s raw model.pt",
                None: "neither of its sealed files"}[got]
        why = ("it averaged, so its average plays" if want_role == "average" else
               "training restores the raw weights" if role == "raw" else "it did not average, so model.pt plays")
        out.append(f"{name} {str(ref['sha256'])[:12]} is {what}; generation {src}'s {role} weights are {want} "
                   f"{shas[want_role][:12]} ({why})")
    return out


def verify_before(run_dir: Path, generation: int, stage: str, *, inclusive: bool) -> None:
    """Verify every sealed stage before (and, if inclusive, at) (generation, stage)."""
    cache = LineageCache(run_dir)
    k = stage_key(generation, stage)
    try:
        for g, s in sealed_stages(run_dir):
            if stage_key(g, s) < k or (inclusive and stage_key(g, s) == k):
                verify_stage(run_dir, g, s, cache=cache)
    finally:
        cache.save()


def unseal_after(run_dir: Path, generation: int, stage: str, *, include_self: bool) -> dict[str, Any]:
    """Move every sealed stage after (generation, stage) to ``superseded/`` and
    rewind the run-level files derived from them. Returns what was done."""
    from chess_anti_engine.simple_rl.evaluate import LEDGER, replace_ledger_rows

    run_dir = Path(run_dir)
    k = stage_key(generation, stage)
    sealed = sealed_stages(run_dir)
    targets = [gs for gs in sealed if stage_key(*gs) > k]
    # A kill just after sealing train can leave one or both temporary resume files.
    # Preserve that stage whole before --redo removes its seal. Without the seal,
    # leftovers would look like an active attempt (and a lone file like damage).
    if include_self and stage == "train" and (generation, stage) in sealed:
        train = stage_dir(run_dir, generation, stage)
        if any(train.glob("snapshots/step_*/resume_*.pt")):
            targets.append((generation, stage))
    dest = _fresh_superseded_dir(run_dir) if targets else None
    moved = []
    for g, s in targets:
        assert dest is not None
        src = stage_dir(run_dir, g, s)
        dst = dest / f"gen_{g:04d}" / s
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
        moved.append(f"gen_{g:04d}/{s}")
    unsealed = set(targets) | ({(int(generation), stage)} if include_self else set())
    rewound: list[str] = []
    for g in sorted({g for g, s in unsealed if s == "eval"}):
        if (run_dir / LEDGER).exists():
            replace_ledger_rows(run_dir / LEDGER, g, [])
            rewound.append(f"{LEDGER} gen {g}")
    if any(s == "train" for _, s in unsealed) and (run_dir / "presentation_ledger.json").exists():
        (run_dir / "presentation_ledger.json").unlink()  # derived; the next train rewrites it
        rewound.append("presentation_ledger.json")
    if {(1, "train"), (1, "collect")} & unsealed and (run_dir / "probe.npz").exists():
        (run_dir / "probe.npz").unlink()
        rewound.append("probe.npz")
    collect_gens = [g for g, s in unsealed if s == "collect"]
    if collect_gens:
        first = min(collect_gens)
        for sub in ("dup_sketch", "openings_seen"):
            for p in (run_dir / sub).glob("through_gen_*"):
                if int(p.stem.split(".")[0].rsplit("_", 1)[1]) >= first:
                    p.unlink()
                    rewound.append(f"{sub}/{p.name}")
    return {"moved_to": str(dest) if moved else None, "moved": moved, "rewound": rewound}
