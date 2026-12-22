"""Prepare the VTP forks outside the bank, after independent VHD authentication.

Only prepare() imports the CPU converter. The coordinator authenticates prepared.json
before subsequent checks. quick=True checks boundary identities, not payload bytes.
A partial preparation has no seal, must not be resumed and is left for inspection.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

ROLES = {"model": "model.pt", "model_avg": "model_avg.pt", "weight_average_state": "weight_average_state.pt"}
COLLECT = {"games": "games.jsonl", "starts": "starts.txt", "shards": "shards"}
# A collect with a start list also seals the rows it used (chess_anti_engine/simple_rl/start_lines.py). How the list was made
# lies beside it in the generation (scripts/hard_starts.py).
START_LINES, STARTS_USED, STARTS_FOLDER = "start_lines", "start_lines.jsonl", "starts"
TRAIN = {**ROLES, "presented": "presented.npz", "snapshot_125_model": "snapshots/step_125/model.pt",
         "snapshot_125_metrics": "snapshots/step_125/metrics.json"}
CONVERTER_SHA = "fdd49cc794c658a957b0f8bc1c5ca7658a3af2a0c79f5470908528ba5d02d1ab"
PARENT_PIN = "4acb64300261f975c75b44ca8926d9194c442d0e"


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError("VTP fork: " + msg)


def regular(path: Path) -> Path:
    check(path.is_file() and path.resolve(strict=True) == path.absolute(), f"missing or linked {path}")
    return path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with regular(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(regular(path).read_bytes())


def write(path: Path, data: dict) -> None:
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def files(root: Path) -> list[Path]:
    check(root.is_dir() and root.resolve(strict=True) == root.absolute(), f"linked or missing {root}")
    found = []
    for child in root.iterdir():
        check(not child.is_symlink(), f"linked {child}")
        if child.is_dir():
            found.extend(files(child))
        else:
            found.append(regular(child))
    return sorted(found)


def tree(mapping: dict[str, str]) -> str:
    h = hashlib.sha256()
    for name in sorted(mapping, key=Path):
        h.update(f"{name}\0{mapping[name]}\n".encode())
    return h.hexdigest()


def context(run: Path, bank: Path) -> tuple[dict, dict, Path]:
    check(run.resolve(strict=True) == run.absolute() and bank.resolve(strict=True) == bank.absolute()
          and not run.absolute().is_relative_to(bank.absolute()), "linked or in-bank work area")
    si = read(run / "start.json")
    rule = read(bank / "run_VHDnext/rule.json")
    b, src = si["base"], si["source"]
    won = rule["arms"]["T"]["word"] == "HELPS"
    offset = rule["K_T"] if won else rule["n_gens"]
    check(type(b) is int and type(offset) is int and offset >= 4 and b == rule["next_generation"] == 223 + offset
          and src == rule["next_run"] == ("run_VHDT" if won else "run_VLRQ")
          and si["mult"] == rule["next_mult"] == (0.5 if won else 0.25)
          and rule["lr"] == si["lr"] == 0.00025 and rule["arch"] == "s256x8", "wrong VHD selection")
    src_loop = bank / src / "loop"
    parent = src_loop / f"gen_{b:04d}"
    c, t = (read(parent / name / "manifest.json") for name in ("collect", "train"))
    cfg = t["config"]
    arch = cfg["arch"]
    check(arch["_schema_version"] == 20 and arch["num_layers"] == 8 and arch["embed_dim"] == 256
          and cfg["settings"]["value_head_lr_mult"] == si["mult"] and cfg["settings"]["lr"] == si["lr"]
          and cfg["settings"]["presentations"] == 2 and not cfg["settings"]["sample_with_replacement"]
          and cfg["settings"]["weight_average_decay"] == 0.996
          and c["git"] == t["git"] == {"sha": PARENT_PIN, "dirty": False}, "unexpected parent")
    for record, keys, expected in [(c, COLLECT, rule["next_replay"]), (t, ROLES, rule["next_digests"])]:
        check({k: record["outputs"][k]["sha256"] for k in keys} == expected, "VHD seal changed")
    return si, rule, src_loop


def inventory(src: Path, b: int) -> dict[str, str]:
    """Read only explicitly retained files. Resolve no paths from old manifests."""
    items: dict[str, str] = {}

    def add(path: Path) -> str:
        name = str(path.relative_to(src))
        items[name] = sha(path)
        return items[name]

    for name in ("probe.npz", "run_config.json", "gen_0000/manifest.json"):
        add(src / name)
    for g in range(1, b + 1):
        gen = src / f"gen_{g:04d}"
        for stage, fields in (("collect", COLLECT), ("train", TRAIN)):
            root = gen / stage
            manifest = root / "manifest.json"
            add(manifest)
            m = read(manifest)
            out = m["outputs"]
            check(m["generation"] == g and m["stage"] == stage and m["git"]["dirty"] is False,
                  f"incorrect stage {manifest}")
            add(root / ("stats.json" if stage == "collect" else "metrics.json"))
            if stage == "collect" or g == b:
                check(set(out) == set(fields), f"unexpected outputs {manifest}")
            for key, file in fields.items():
                if g < b and stage == "train" and key != "presented":
                    continue
                path = root / file
                ref = out[key]
                if g == b:
                    check(ref["path"] == str(path.absolute()), f"wrong B path {path}")
                if key == "shards":
                    meta = sorted(path.glob("shard_*.meta.npz"))
                    check(bool(meta), f"no metadata {path}")
                    if g < b:
                        for p in meta:
                            add(p)
                        continue
                    digest = tree({str(p.relative_to(path)): add(p) for p in files(path)})
                else:
                    digest = add(path)
                check(digest == ref["sha256"], f"seal differs {path}")
    last = src / f"gen_{b:04d}"
    add(last / "train/snapshots/step_125/snapshot.json")
    check({str(p.relative_to(src)) for p in files(last)} ==
          {p for p in items if p.startswith(last.name + "/")}, "extra parent files")
    return items


def output_path(loop: Path, name: str, b: int, arm: str) -> Path:
    path = Path(name)
    if arm == "T" and path.parts[:2] == (f"gen_{b:04d}", "train"):
        return loop / path.parts[0] / "historical" / Path(*path.parts[1:])
    return loop / name


def copy_file(src: Path, dest: Path, expected: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with regular(src).open("rb") as inp, dest.open("xb") as out:
        shutil.copyfileobj(inp, out, 1024 * 1024)
    check(sha(dest) == expected, f"copy differs {dest}")


def convert(gen: Path, parent_hash: str, revision: str) -> None:
    from scripts import convert_tied_checkpoint as converter

    check(sha(Path(converter.__file__)) == CONVERTER_SHA, "unregistered converter")
    old, train = gen / "historical/train", gen / "train"
    # Trainer creates a relative TensorBoard directory even in the CPU converter.
    logs = gen.parents[2] / "conversion_logs"
    logs.mkdir(mode=0o700)
    cwd = Path.cwd()
    try:
        os.chdir(logs)
        converter.convert_sealed(old, train, manifest_sha256=parent_hash, passes=2)
    finally:
        os.chdir(cwd)
    for file in ("metrics.json", "presented.npz"):
        copy_file(old / file, train / file, sha(old / file))
    write(train / "manifest.json", boundary(gen, revision))


def boundary(gen: Path, revision: str) -> dict:
    """Distinct producer. The copied ledger and metrics describe the v20 parent."""
    old, train = gen / "historical/train", gen / "train"
    parent = read(old / "manifest.json")
    conv = read(train / "conversion.json")
    summary = parent["summary"]
    arch = {**parent["config"]["arch"], "_schema_version": 21, "loop_start": 2, "loop_length": 4, "loop_passes": 2}
    check(conv["parent_manifest_sha256"] == sha(old / "manifest.json") and conv["parent_git_sha"] == PARENT_PIN
          and conv["converter_sha256"] == CONVERTER_SHA
          and conv["parent_generation"] == parent["generation"] and conv["conversion"] == "tied_middle_four_v1"
          and conv["arch"] == arch and conv["step"] == summary["end_step"]
          and conv["ema_updates"] == summary["weight_average"]["total_updates"]
          and conv["ema_decay"] == summary["weight_average"]["decay"]
          and conv["inputs_sha256"] == {f: parent["outputs"][k]["sha256"] for k, f in ROLES.items()},
          "conversion lineage")
    outputs = {k: {"path": str((train / f).absolute()), "sha256": conv["outputs_sha256"][f]} for k, f in ROLES.items()}
    outputs["presented"] = {"path": str((train / "presented.npz").absolute()),
                            "sha256": parent["outputs"]["presented"]["sha256"]}
    return {
        "schema": "VTP_CONVERSION_V1", "stage": "conversion", "generation": parent["generation"],
        "conversion_revision": revision, "conversion_sha256": sha(train / "conversion.json"),
        "parent_manifest_sha256": conv["parent_manifest_sha256"], "inherited": ["metrics.json", "presented.npz"],
        "config": {"arch": arch, "settings": parent["config"]["settings"]}, "outputs": outputs,
        "summary": {"end_step": conv["step"], "holdout_rows": summary["holdout_rows"],
                    "weight_average": {"total_updates": conv["ema_updates"], "mode": "ema",
                                       "decay": conv["ema_decay"], "sha256": outputs["model_avg"]["sha256"]}},
    }


def record(run: Path, bank: Path, si: dict) -> dict:
    b = si["base"]
    result: dict = {
        "base": b, "source": si["source"], "start": sha(run / "start.json"),
        "rule": sha(bank / "run_VHDnext/rule.json"), "arms": {},
    }
    for arm in ("M", "T"):
        gen = run / arm / "loop" / f"gen_{b:04d}"
        train = gen / "train"
        m = read(train / "manifest.json")
        if arm == "T":
            check(m == boundary(gen, si["revision"]), "conversion receipt changed")
        o = m["outputs"]
        result["arms"][arm] = {
            "raw": o["model"]["sha256"], "average": o["model_avg"]["sha256"],
            "carry": o["weight_average_state"]["sha256"], "train_manifest": sha(train / "manifest.json"),
            "collect_manifest": sha(gen / "collect/manifest.json"),
        }
    parent = bank / si["source"] / "loop" / f"gen_{b:04d}"
    check(result["arms"]["M"]["train_manifest"] == sha(parent / "train/manifest.json")
          == sha(run / "T/loop" / parent.name / "historical/train/manifest.json")
          and result["arms"]["M"]["collect_manifest"] == result["arms"]["T"]["collect_manifest"]
          == sha(parent / "collect/manifest.json"), "parent manifests")
    return result


def verify_conversion(gen: Path) -> None:
    train = gen / "train"
    old = gen / "historical/train"
    sums = read(train / "conversion.json")["outputs_sha256"]
    check(set(sums) == set(ROLES.values()), "conversion outputs")
    sums["conversion.json"] = sha(train / "conversion.json")
    expected = {f"{v}  {k}" for k, v in sums.items()}
    lines = regular(train / "SHA256SUMS").read_text().splitlines()
    check(len(lines) == len(expected) and set(lines) == expected, "conversion seal")
    for name in ("metrics.json", "presented.npz"):
        sums[name] = sha(old / name)
    for name, digest in sums.items():
        check(sha(train / name) == digest, f"conversion bytes {name}")


def verify(run: Path, bank: Path, *, quick: bool = False) -> dict:
    """Recheck the original decision and both forks. Rehash inherited bytes unless quick."""
    run, bank = run.absolute(), bank.absolute()
    si, _, src = context(run, bank)
    prepared = read(run / "prepared.json")
    expected = record(run, bank, si)
    check(prepared == {**expected, "inventory_sha256": prepared["inventory_sha256"]}, "changed identities")
    if quick:
        return prepared
    b = si["base"]
    items = inventory(src, b)
    check(tree(items) == prepared["inventory_sha256"], "source inventory changed")
    for arm in ("M", "T"):
        loop = run / arm / "loop"
        expected_files = {output_path(loop, k, b, arm): v for k, v in items.items()}
        for path, digest in expected_files.items():
            check(sha(path) == digest, f"changed input {path}")
        allowed = set(expected_files)
        if arm == "T":
            gen = loop / f"gen_{b:04d}"
            verify_conversion(gen)
            allowed.update(gen / "train" / name for name in (*ROLES.values(), "manifest.json", "conversion.json",
                                                              "SHA256SUMS", "presented.npz", "metrics.json"))
        for g in range(b + 1):
            for p in files(loop / f"gen_{g:04d}"):
                check(p in allowed, f"unexpected inherited file {p}")
    return prepared


def ready(si: dict) -> None:
    check(time.time() < si["deadline"] and not any(os.path.lexists(si[k]) for k in ("pause", "stop_all")),
          "deadline or pause")


def prepare(run: Path, bank: Path) -> dict:
    """New forks only. Call once under the coordinator lock with CPU-only PyTorch."""
    run, bank = run.absolute(), bank.absolute()
    si, _, src = context(run, bank)
    b = si["base"]
    ready(si)
    for name in ("M", "T", "conversion_logs", "prepared.json", "prepared.pending"):
        check(not os.path.lexists(run / name), f"already exists {name}")
    identities = sha(run / "start.json"), sha(bank / "run_VHDnext/rule.json")
    items = inventory(src, b)
    size = sum((src / k).stat().st_size for k in items)
    check(shutil.disk_usage(run).free > 2 * size + 12 * 2**30, "insufficient preparation space")
    for arm in ("M", "T"):
        ready(si)
        (run / arm).mkdir(mode=0o700)
        loop = run / arm / "loop"
        for name, digest in items.items():
            if name.endswith("/collect/manifest.json"):
                ready(si)
            copy_file(src / name, output_path(loop, name, b, arm), digest)
    ready(si)
    gen = run / "T/loop" / f"gen_{b:04d}"
    convert(gen, items[f"{gen.name}/train/manifest.json"], si["revision"])
    verify_conversion(gen)
    receipt = record(run, bank, si)
    check((receipt["start"], receipt["rule"]) == identities, "start or VHD rule changed")
    receipt["inventory_sha256"] = tree(items)
    write(run / "prepared.pending", receipt)
    ready(si)
    (run / "prepared.json").hardlink_to(run / "prepared.pending")
    (run / "prepared.pending").unlink()
    return receipt
