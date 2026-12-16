"""Fabricated two-window records. No training, evaluation, model imports or accelerator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from chess_anti_engine.simple_rl import game_weighting as gw, replay as rp, weighting_custody as wc
from chess_anti_engine.simple_rl.common import input_ref, is_holdout_game, seed_for, sha256_file

Json = dict[str, Any]


def _write(path: Path, obj: Json) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def _fixture(root: Path) -> tuple[list[Json], dict[str, str], Path]:
    initial = root / "run_VA/loop/gen_0050/train/model.pt"
    initial.parent.mkdir(parents=True)
    initial.write_bytes(b"initial")
    sources, records = [], []
    for j in (1, 2):
        store = root / f"run_VS3/loop/gen_{j + 50:04d}/collect"
        shard = store / "shards/shard_00000.zarr"
        shard.mkdir(parents=True)
        _write(shard / ".zgroup", {"zarr_format": 2})
        ids = np.arange(1000 * j, 1000 * j + 100)
        np.savez(shard.with_suffix(".meta.npz"), game_id=ids, ply_index=np.zeros_like(ids))
        games = store / "games.jsonl"
        games.write_text("".join(json.dumps({"game_id": int(g), "rows": 1}) + "\n" for g in ids))
        _write(store / "manifest.json", {"stage": "collect", "generation": j + 50, "counts": {"rows": len(ids)},
               "config": {"arch": {"policy_encoding": "lc0_1858"}}, "inputs": {"checkpoint": input_ref(initial)},
               "outputs": {"shards": input_ref(store / "shards"), "games": input_ref(games)}})
        _write(store.parent / "train/manifest.json", {"config": {"settings": {"holdout_frac": 0.05}}})
        rec, _ = rp.check_source(store, arch={}, holdout_frac=0.05)
        held = np.array([is_holdout_game(int(g), 0.05) for g in ids])
        sources.append({"store": store, "label": rec["label"], "index": j - 1, "table": gw.collect_games(store),
                        "holdout_frac": 0.05, "holdout_frac_from": "source train manifest",
                        "shards": [shard], "held": held})
        records.append(dict(rec, index=j, planned_presentations=3 - j, holdout_presented=0,
                            presentations_histogram={str(3 - j): rec["trainable_rows"]}))
    models = {}
    for label in ("position", "sqrt", "game", "cap8"):
        arm, cap = ("position", 8) if label == "cap8" else (label, 0)
        out = root / label
        run = out / "run"
        augment = {"mirror_rule": "all", "mirror_prob": 0.5, "accum_steps": 1}
        settings: Json = {**augment, "device": "cuda", "seed": 2026121501, "warmup_steps": 0, "holdout_frac": 0.05,
                        "optimizer_state": "continue", "init_optimizer_state": "checkpoint", "presentations": 2,
                        "value_rows_per_game": cap}
        if arm != "position":
            settings["value_game_weighting"] = arm
        windows = []
        git = {"sha": "a" * 40, "dirty": False}
        previous = input_ref(initial)
        sources_in: Json = {}
        for i in (1, 2):
            base = run / f"gen_{i:04d}"
            train = base / "train"
            train.mkdir(parents=True)
            ref = base / "collect/manifest.json"
            _write(ref, {rp.OFF_POLICY_REPLAY: {"source_index": i, "path": records[i - 1]["path"],
                        "manifest_sha256": records[i - 1]["manifest_sha256"]}})
            sources_in[f"gen_{i:04d}"] = input_ref(ref)
            inp = dict(sources_in, init_checkpoint=previous)
            if i > 1:
                inp["prev_trainer_checkpoint"] = previous
            for k in ("model", "model_avg"):
                (out / (k + ".pt")).write_bytes(f"{label}-{i}-{k}".encode())
            raw, avg = input_ref(out / "model.pt"), input_ref(out / "model_avg.pt")
            previous = raw
            rows = [np.flatnonzero(~s["held"]) for s in sources[:i]]
            ledger = train / "presented.npz"
            n = sum(map(len, rows))
            seed = seed_for(settings["seed"], "train", i)
            order = np.random.default_rng(seed).permutation(n)
            groups = np.concatenate([np.full_like(rr, k + 1) for k, rr in enumerate(rows)])
            np.savez(ledger, gen=groups[order], row=np.concatenate(rows)[order],
                     sl_start=0, sl_end=0, sl_rows=np.empty(0, np.int64))
            steps = {"steps": 2, "rows": n, "min": n // 2, "max": n - n // 2}
            gens = list(range(1, i + 1))
            body: Json = {"updates": 2, "start_step": 2 * i - 2, "end_step": 2 * i,
                          "holdout_rows": records[i - 1]["holdout_rows"]}
            summary: Json = dict(body, window_generations=gens, window_rows=n, drawn_rows=n,
                                 sampling="scheduled_exact_once", rows_per_optimizer_step=steps,
                                 mirror={"rule": "all", "prob": 0.5, "counted_over": "presented", "rows": n,
                                         "sl_rows": 0, "served_batches_by_rule": {"all": 2}, "castling_rights_rows": 1},
                                 value_rows={"value_rows_per_game": cap} if cap else None,
                                 optimizer_continued=i > 1, optimizer_from_init_checkpoint={"state_entries": 1},
                                 weight_average={"sha256": avg["sha256"]})
            if arm != "position":
                verified = {str(j + 1): dict(sources[j]["table"].record, train_rows=len(rr), train_games=len(rr))
                          for j, rr in enumerate(rows)}
                summary["value_game_weighting"] = {
                    "scheme": arm, "verification": verified, "realised_mean_weight": 1.00009,
                }
            _write(train / "manifest.json", {"stage": "train", "generation": i, "git": git,
                   "config": {"settings": settings, "realised": augment},
                   "seeds": {"train": seed, "base": settings["seed"], "global_seed_realised": seed & 0xFFFFFFFF},
                   "inputs": inp, "outputs": {"model": raw, "model_avg": avg, "presented": input_ref(ledger)},
                   "summary": summary})
            windows.append(dict(body, window=i, source_indices=gens, sources=[s["label"] for s in sources[:i]],
                           rows_presented=n, planned_updates=2, model_sha256=raw["sha256"],
                           realised={**augment, "rows_per_optimizer_step": steps,
                                     "seed_base": 2026121501, "weight_average": {"sha256": avg["sha256"]},
                                     "value_game_weighting": arm, "value_rows_per_game": cap}))
        _write(out / rp.REPLAY_MANIFEST, {"schema": "SIMPLE_RL_REPLAY_V1", "off_policy_replay": True, "git": git,
               "flags": {"allow_busy_gpu": {"given": None, "realised": "OK"},
                         "sources_file": {"realised": [r["path"] for r in records]},
                         "init_checkpoint": {"realised": input_ref(initial)},
                         "value_game_weighting": {"requested": arm, "realised": arm},
                         "value_rows_per_game": {"requested": cap, "realised": cap}},
               "run_dir": str(run), "arch": {}, "settings_requested": settings,
               "init_model_sha256": sha256_file(initial),
               "sources": records, "windows": windows, "realised_differs": [], "weights": {"plays": "model_avg.pt"},
               "totals": {"windows": 2, "updates": 4, "rows_presented": sum(w["rows_presented"] for w in windows)},
               "outputs": {"model": raw, "model_avg": avg}})
        models[label] = str(out / "model_avg.pt")
    return sources, models, initial


def test_registered_identity_and_mutants(tmp_path: Path) -> None:
    sources, models, initial = _fixture(tmp_path)
    pins = tuple(sha256_file(s["store"] / "manifest.json") for s in sources)
    with patch.object(wc, "COLLECT_SHAS", pins), patch.object(wc, "INIT_SHA", sha256_file(initial)):
        def verify() -> Json:
            return wc.verify_replays(sources, models, control="position", role="average")

        def refused() -> None:
            try:
                verify()
            except ValueError:
                return
            raise AssertionError("unverified replay got through")

        avg = verify()
        assert set(avg["arms"]) == {"position", "sqrt", "game", "cap8"}
        assert avg["settings"]["value_rows_per_game"] == 0
        cap_file = Path(models["cap8"]).parent / "run/gen_0001/train/manifest.json"
        orig_cap = json.loads(cap_file.read_text())
        _write(cap_file, dict(orig_cap, summary=dict(orig_cap["summary"], value_rows=None)))
        refused()
        _write(cap_file, orig_cap)
        manifests = [Path(p).parent / rp.REPLAY_MANIFEST for p in models.values()]
        for p in manifests:
            _write(p, dict(json.loads(p.read_text()), realised_differs=["same error"]))
        refused()
        for p in manifests:
            _write(p, dict(json.loads(p.read_text()), realised_differs=[]))
        raw = {k: str(Path(v).with_name("model.pt")) for k, v in models.items()}
        reported = wc.verify_replays(sources, raw, control="position", role="raw")
        assert reported["split_sha256"] == avg["split_sha256"]
        assert reported["presentations"] == avg["presentations"]
        assert len({r["ordered_rows_sha256"] for r in avg["presentations"]}) == 2
        assert avg["arms"]["sqrt"]["model_sha256"] == sha256_file(Path(models["sqrt"]))
        models["cap8"] = models["position"]
        refused()
        models.pop("cap8")
        assert verify()["settings"] == avg["settings"]
        original = models["sqrt"]
        for p in (raw["sqrt"], models["position"], models["game"]):
            models["sqrt"] = p
            refused()
        models["sqrt"] = original
        sources.reverse()
        refused()
        sources.reverse()
        with patch.object(wc, "COLLECT_SHAS", pins[::-1]):
            refused()
        with patch.object(wc, "INIT_SHA", "0" * 64):
            refused()
        mask = sources[0]["held"]
        mask[0] = not mask[0]
        refused()
        mask[0] = not mask[0]
        base = Path(original).parent
        for p in (Path(original), initial, sources[0]["store"] / "games.jsonl",
                  sources[0]["store"] / "shards/shard_00000.meta.npz"):
            data = p.read_bytes()
            p.write_bytes(data + b"changed")
            refused()
            p.write_bytes(data)
        manifest = base / rp.REPLAY_MANIFEST
        m = json.loads(manifest.read_text())
        for key, wrong in (("value_game_weighting", "position"), ("value_rows_per_game", 8)):
            for field in ("requested", "realised"):
                changed = json.loads(manifest.read_text())
                changed["flags"][key][field] = wrong
                _write(manifest, changed)
                refused()
                _write(manifest, m)
            changed = json.loads(manifest.read_text())
            changed["windows"][-1]["realised"][key] = wrong
            _write(manifest, changed)
            refused()
            _write(manifest, m)
        for status in ("OK inherited", "OK allowed", "OK cpu-only"):
            _write(manifest, {**m, "flags": {**m["flags"], "allow_busy_gpu": {"given": None, "realised": status}}})
            refused()
        _write(manifest, m)
        for change in ({"realised_differs": ["other"]}, {"windows": m["windows"][:-1]},
                       {"sources": m["sources"][::-1]}, {"init_model_sha256": "wrong"},
                       {"settings_requested": dict(m["settings_requested"], seed=1)}):
            _write(manifest, {**m, **change})
            refused()
        _write(manifest, m)
        phase = base / "run/gen_0002/train"
        record = phase / "manifest.json"
        ledger = phase / "presented.npz"
        saved = ledger.read_bytes()
        good = json.loads(record.read_text())
        with np.load(ledger) as z:
            arrays = dict(z)
        for key in ("gen", "row"):
            arrays[key][[0, -1]] = arrays[key][[-1, 0]]
        np.savez(ledger, **arrays)
        changed = json.loads(record.read_text())
        changed["outputs"]["presented"] = input_ref(ledger)
        _write(record, changed)
        refused()  # same rows, different order, fresh digest
        ledger.write_bytes(saved)
        changed = json.loads(json.dumps(good))
        changed["seeds"]["train"] += 1
        _write(record, changed)
        refused()
        for key, wrong_value in (("prob", 0.0), ("castling_rights_rows", 0)):
            changed = json.loads(json.dumps(good))
            changed["summary"]["mirror"][key] = wrong_value
            _write(record, changed)
            refused()
        _write(record, good)
        assert verify()["presentations"] == avg["presentations"]
        train = base / "run/gen_0001/train"
        ledger = train / "presented.npz"
        original_train = json.loads((train / "manifest.json").read_text())
        for bad in ({"scheme": "game"}, {"realised_mean_weight": 1.00011}, {"verification": {}}):
            t = json.loads(json.dumps(original_train))
            t["summary"]["value_game_weighting"].update(bad)
            _write(train / "manifest.json", t)
            refused()
        _write(train / "manifest.json", original_train)
        with np.load(ledger) as z:
            arrays = dict(z)
        arrays["row"][0] = np.flatnonzero(mask)[0]
        np.savez(ledger, **arrays)
        t = json.loads((train / "manifest.json").read_text())
        t["outputs"]["presented"] = input_ref(ledger)  # resealed leak, same row count
        _write(train / "manifest.json", t)
        refused()
