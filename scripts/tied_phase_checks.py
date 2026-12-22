"""Manifest, outcome and CPU checkpoint audit of one sealed tied-pass RL generation."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

# These sealed Q223 manifests fix the full recipe, including the defaults omitted
# by the historical serializer. VHD can change only the value-head multiplier.
Q223 = {
    "collect": "3bd5c6576d32be8b383aa1c94bcd1dae5a606476b6605d6d957e2f2a14c193e8",
    "train": "65ccbb38bda734255006849778093c2867f2a13c324803714dd8d09858b579b4",
}
NETS = ("model", "model_avg", "weight_average_state")
LR = 0.00025


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def expect(actual: dict, **values) -> None:
    for key, value in values.items():
        require(actual[key] == value, f"unexpected {key}")


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def sha(path: Path) -> str:
    require(
        path.is_file() and not path.is_symlink(),
        f"expected a regular file at {path.name}",
    )
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _raise(error: OSError) -> None:
    raise error


def shards(root: Path) -> str:
    paths = []
    for directory, dirs, files in os.walk(root, onerror=_raise):
        require(
            all(not (Path(directory) / d).is_symlink() for d in dirs),
            "linked shard directory",
        )
        paths.extend(Path(directory) / f for f in files)
    require(bool(paths) and not root.is_symlink(), "missing shards")
    digest = hashlib.sha256()
    for p in sorted(paths):
        digest.update(f"{p.relative_to(root)}\0{sha(p)}\n".encode())
    return digest.hexdigest()


def _seed(*parts) -> int:
    digest = hashlib.sha256(repr((2026120601, *parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def game_counts(path: Path, stats: dict, full: int = 100, fast: int = 16, carried: dict | None = None,
                resign_at: float = -0.9) -> dict:
    """Recount one collect's games. ``full`` / ``fast``: the searches of a full and of a fast move (100 / 16 in
    every run before VN; a line that collects at another budget passes its own). ``carried``: the checked
    ``stats.carried`` of a collect with carried games (scripts/carry_checks.py), which is charged the plies it played.
    ``resign_at``: the resignation threshold the collect was set to (-0.9 in every run before VP).
    ``holdout`` counts the held-out rows that are read: those of book games. A collect with a start list also has
    ``holdout_starts``, the held-out rows of its games from the list, which are neither trained on nor read."""
    seen: dict[int, set] = {}
    lines = wrong = played = triggered = rows = plies = 0
    held: dict[int, int] = {}
    listed: set[int] = set()
    with path.open() as games:
        for row in games:
            game = json.loads(row)
            gid = game["game_id"]
            # A hash of the moves: a short game played twice alike has one id, but two places in the deal.
            place, before = game.get("dole_index"), seen.setdefault(gid, set())
            require(not before or (place is not None and None not in before and place not in before), "duplicate game")
            before.add(place)
            lines += 1
            rows += game["rows"]
            plies += game["total_plies"] - game["start_ply"]
            split = hashlib.sha256(f"holdout:{gid}".encode()).digest()
            if int.from_bytes(split[:8], "little") / (1 << 64) < 0.05:
                held[gid] = held.get(gid, 0) + game["rows"]
            if game.get("start_source") == "list":
                listed.add(gid)
            rs = game["resign"]
            if rs is None:
                require(game["resolution"] != "resign", "unrecorded resignation")
                continue
            triggered += 1
            require(
                -1.00001 <= rs["value"] <= resign_at
                and rs["played_out"] is (game["resolution"] != "resign"),
                "resignation trigger",
            )
            lost = game["result"] == {"white": "0-1", "black": "1-0"}[rs["side"]]
            if rs["played_out"]:
                played += 1
                require(rs["wrong"] is (not lost), "resignation adjudication")
                wrong += int(not lost)
            else:
                require(lost, "incorrect resignation result")
    require(
        lines == 3840 and plies > 0 and 0.235 <= rows / plies <= 0.265,
        "game or row count",
    )
    expect(
        stats,
        games=3840,
        rows=rows,
        policy_rows=rows,
        rows_by_search_budget={str(full): rows},
        mean_plies_after_book=plies / 3840,
    )
    require(
        0.15 <= (triggered - played) / 3840 <= 0.90
        and 0.06 <= played / triggered <= 0.14,
        "resignation share or playthrough rate",
    )
    expect(
        stats["resign"],
        consecutive=1,
        false_max=0.05,
        min_ply=0,
        games=3840,
        triggered=triggered,
        played_out=played,
        played_out_wrong=wrong,
        resigned=triggered - played,
        threshold=resign_at,
        playthrough=0.1,
        counts_plies="full_search_only",
    )
    out = {
        "games": 3840,
        "rows": rows,
        "holdout": sum(n for gid, n in held.items() if gid not in listed),
        **({"holdout_starts": sum(n for gid, n in held.items() if gid in listed)} if listed else {}),
        "played_out": played,
        "wrong": wrong,
        "triggered": triggered,
        "resigned": triggered - played,
        "full_ply_share": rows / plies,
        "sims": rows * full + (plies - rows) * fast,
        "collect_wall_s": stats["wall_seconds"],
    }
    if carried is not None:  # the searches of the plies it played, at its finished games' share of full moves
        played_plies = plies - carried["plies_in"] + carried["plies_left"]
        out.update(plies_played=played_plies, sims=round(out["sims"] * played_plies / plies),
                   first_after_empty_start=carried["first_after_empty_start"])
    return out


def check_openings(openings: list[dict], block: list[bytes], worker: int, procs: int = 6) -> None:
    """Process ``worker`` of ``procs`` plays the slice ``openings[worker::procs]`` (collect's rule)."""
    per = 3840 // procs
    seen = set()
    for raw in block:
        game = json.loads(raw)
        index = game["dole_index"]
        require(type(index) is int and 0 <= index < per and index not in seen, "opening allocation")
        seen.add(index)
        opening = openings[procs*index + worker]
        expect(game, opening_id=opening["id"], book=opening["book"])
    require(len(seen) == per, "missing opening")


def heads_only_realised(worker: dict, expected: bool) -> None:
    """A collect worker's own record of the forward it ran: heads-only or full."""
    require(
        bool(worker.get("search_heads_only_realised")) is expected,
        "unexpected heads-only forward",
    )


class Phase:
    """One VTP generation. Subclasses replace __init__ and may override the hooks below.

    Everything the generation must realise is an attribute here: ``lr`` and ``optimizer`` (both
    trainer groups, the scheduler record), ``heads_only`` (the collect forward), ``w_wdl`` (the
    value-loss weight the trainer used), ``continued`` (the optimizer restore) and the receipt
    ``SCHEMA``. VTP's values are fixed below.
    """

    SCHEMA = "VTP_PHASE_V1"
    # Collect shape: processes, and the searches of a full and of a fast move. Fixed in every run before VN;
    # a subclass whose line collects differently sets them (per instance).
    PROCS = 6
    SEARCHES = (100, 16)
    # The evaluator batch capacity the collect must have realised: 2 x 128 games x topk 16, which every line before VO's
    # width change collected at. VO's phase sets it from the line's own settings.
    EVAL_MAX_BATCH = 4096
    # The resignation threshold of every run before VP; VP's phase sets its registered one.
    RESIGN_AT = -0.9
    # VTP's line T carries the learned tied gate: one more averaged parameter, and a gate in the receipt. A later
    # run whose own line is named T (VN's) sets this to None.
    TIED_LINE: str | None = "T"

    def __init__(self, run: Path, bank: Path, line: str, generation: int) -> None:
        self.start = s = read(run / "start.json")
        self.run, self.line, self.g = run, line, generation
        b, n, source = s["base"], s["N"], s["source"]
        require(
            line in ("M", "T")
            and n in (8, 12)
            and b < generation <= b + (n if line == "M" else 5 * n // 4),
            "outside registered generation range",
        )
        require(source in ("run_VLRQ", "run_VHDT"), "unrecognised source")
        expect(s, lr=LR, mult=0.25 if source == "run_VLRQ" else 0.5)
        self.loop = run / line / "loop"
        self.d = self.loop / f"gen_{generation:04d}"
        self.prev = self.loop / f"gen_{generation - 1:04d}"
        require(
            self.loop.resolve() == self.loop
            and self.d.resolve() == self.d
            and self.prev.resolve() == self.prev,
            "need absolute physical loop paths",
        )
        self.base = bank / source / f"loop/gen_{b:04d}"
        for stage, digest in Q223.items():
            path = bank / "run_VLRQ/loop/gen_0223" / stage / "manifest.json"
            require(sha(path) == digest, "Q223 recipe seal")
        q = bank / "run_VLRQ/loop/gen_0223"
        c0, t0 = (read(q / k / "manifest.json") for k in Q223)
        c, t = (read(self.base / k / "manifest.json") for k in Q223)
        expect(c, stage="collect", generation=b)
        expect(t, stage="train", generation=b)
        arch = t0["config"]["arch"]
        expect(c["config"], arch=arch, settings=c0["config"]["settings"])
        expect(
            t["config"],
            arch=arch,
            settings=dict(t0["config"]["settings"], value_head_lr_mult=s["mult"]),
        )
        expect(
            c0["inputs"]["train_openings"],
            sha256=s["train_sha256"],
            path=s["train_jsonl"],
        )
        self.collect, self.train = c["config"]["settings"], t["config"]["settings"]
        self.dataclasses = c0["config"]["dataclasses"]
        self.dataclasses["opening"]["opening_fen_list_path"] = str(
            self.d / "collect/starts.txt"
        )
        self.optimizer = t0["config"]["realised"]["optimizer"]
        self.arch = dict(arch)
        if line == "T":
            self.arch.update(
                _schema_version=21, loop_start=2, loop_length=4, loop_passes=2
            )
            self.optimizer["param_group_table"][1]["params"] += 1
        self.old = read(self.prev / "train/manifest.json")
        expect(self.old, generation=generation - 1)
        expect(self.old["config"], arch=self.arch, settings=self.train)
        self.parents = {k: self.old["outputs"][k]["sha256"] for k in NETS}
        self.lr, self.heads_only, self.w_wdl = LR, False, 0.25
        self.continued = {"reapplied": False, "differed": {}, "group_differed": []}

    def check_parent(self) -> None:
        c = read(self.prev / "collect/manifest.json")
        expect(c, stage="collect", generation=self.g - 1)
        expect(c["outputs"]["shards"], sha256=shards(self.prev / "collect/shards"))
        if self.g > self.start["base"] + 1:
            expect(
                read(self.prev / "phase.json"),
                schema=self.SCHEMA,
                line=self.line,
                generation=self.g - 1,
                start_sha=self.start_of(self.g - 1),
                collect_sha=sha(self.prev / "collect/manifest.json"),
                train_sha=sha(self.prev / "train/manifest.json"),
            )
        for k, digest in self.parents.items():
            require(sha(self.prev / f"train/{k}.pt") == digest, f"previous {k} seal")
        require(
            sha(self.prev / "train/presented.npz")
            == self.old["outputs"]["presented"]["sha256"],
            "previous presentation seal",
        )
        require(
            sha(self.loop / "probe.npz")
            == read(self.base / "train/manifest.json")["inputs"]["probe"]["sha256"],
            "probe seal",
        )
        require(
            sha(Path(self.start["train_jsonl"])) == self.start["train_sha256"],
            "opening seal",
        )

    def start_of(self, _generation: int) -> str:
        """The digest of the start record that this line's receipt of an earlier generation names."""
        return sha(self.run / "start.json")

    def manifest(self, stage: str) -> dict:
        m = read(self.d / stage / "manifest.json")
        expect(
            m,
            generation=self.g,
            stage=stage,
            schema="SIMPLE_RL_STAGE_V1",
            git={"sha": self.start["revision"], "dirty": False},
        )
        expect(
            m["config"],
            arch=self.arch,
            settings=self.collect if stage == "collect" else self.train,
        )
        return m

    def collect_check(self) -> dict:
        d = self.d / "collect"
        c = self.manifest("collect")
        st = read(d / "stats.json")
        from chess_anti_engine.simple_rl.collect import CollectSettings, draw_openings

        from scripts import carry_checks

        settings = CollectSettings(**self.collect)
        # The first draw upgrades the legacy cursor with the saved per-book seeds.
        openings, before, after, _ = draw_openings(
            d, self.g, Path(self.start["train_jsonl"]), settings
        )
        procs, per = self.PROCS, 3840 // self.PROCS
        boards = procs * int(settings.concurrency)
        carried_in = carry_checks.taken(self.prev) if settings.carry_games else None
        expect(c, stats=st, collect_procs=procs, opening_cursor_before=before,
               opening_cursor=after, game_resumes={})
        drawn = 3840 if carried_in is None else carry_checks.dealt(3840, boards, carried_in)
        require("moved_aside" not in c and len(openings) == drawn, "unplanned collect")
        require((d / "starts.txt").read_bytes() == "".join(x["line"] + "\n" for x in openings).encode(),
                "opening order")
        expect(c["config"], dataclasses=self.dataclasses)
        expect(
            c["inputs"],
            checkpoint={
                "path": str(self.prev / "train/model_avg.pt"),
                "sha256": self.parents["model_avg"],
            },
            train_openings={
                "path": self.start["train_jsonl"],
                "sha256": self.start["train_sha256"],
            },
        )
        for key, name in (
            ("games", "games.jsonl"),
            ("starts", "starts.txt"),
            ("shards", "shards"),
        ):
            p = d / name
            expect(
                c["outputs"][key],
                path=str(p),
                sha256=shards(p) if key == "shards" else sha(p),
            )
        left = None if carried_in is None else carry_checks.sealed(c, d, self.prev, carried_in, procs, boards)
        seeds = [_seed("collect", self.g, "proc", i, "of", procs) for i in range(procs)]
        expect(c["seeds"], collect_procs=seeds, openings=_seed("openings", self.g))
        expect(
            st,
            collect_procs=procs,
            cuda_graphs=True,
            evaluator_mode="cuda_graphs",
            buffer_full_flushes=0,
            eval_chunk_rows_realised=512,
            eval_max_batch_realised=self.EVAL_MAX_BATCH,
            timing_independent=True,
            procs_resumed=[],
            procs_game_resumed={},
        )
        games = (d / "games.jsonl").read_bytes().splitlines(keepends=True)
        require(len(st["procs"]) == procs and len(games) == 3840, "missing workers")
        for i, worker in enumerate(st["procs"]):
            block = games[per*i:per*(i+1)]
            if carried_in is None:
                check_openings(openings, block, i, procs)
            else:
                assert left is not None
                carry_checks.check_block(openings, block, i, procs, carried_in, left, self.g)
            expect(
                worker,
                proc=i,
                games=per,
                seed=seeds[i],
                device=self.collect["device"],
                model_device=self.collect["device"] + ":0",
                games_sha256=hashlib.sha256(b"".join(block)).hexdigest(),
                games_this_attempt=per,
                resumes=[],
                evaluator_mode="cuda_graphs",
                eval_chunk_rows_realised=512,
                eval_max_batch_realised=self.EVAL_MAX_BATCH,
                cuda_graphs=True,
                buffer_full_flushes=0,
            )
            heads_only_realised(worker, self.heads_only)
        carried = None if carried_in is None or left is None else carry_checks.check_stats(
            st, read(self.prev / "collect/stats.json"), carried_in, left, drawn, self.g)
        return game_counts(d / "games.jsonl", st, *self.SEARCHES, carried=carried, resign_at=self.RESIGN_AT)

    def train_check(self, games: dict) -> dict:
        d = self.d / "train"
        t = self.manifest("train")
        s, refs = t["summary"], t["inputs"]
        expect(
            t["config"]["realised"],
            weight_average=s["weight_average"],
            value_head_lr=s["value_head_lr"],
            effective_batch=512,
            accum_steps=1,
            amp=True,
            device=self.train["device"],
            mirror_prob=0.5,
            mirror_rule="no_castling_rights",
        )
        expect(t["seeds"], train=_seed("train", self.g))
        expect(read(d / "metrics.json"), summary=s)
        for key in (
            "init_checkpoint",
            "prev_trainer_checkpoint",
            "weight_average_carried",
        ):
            name = (
                "weight_average_state" if key == "weight_average_carried" else "model"
            )
            expect(
                refs[key],
                path=str(self.prev / f"train/{name}.pt"),
                sha256=self.parents[name],
            )
        for gen in (self.prev, self.d):
            p = gen / "collect/manifest.json"
            expect(refs[gen.name], path=str(p), sha256=sha(p))
        expect(
            refs["probe"],
            path=str(self.loop / "probe.npz"),
            sha256=sha(self.loop / "probe.npz"),
        )
        files = {k: f"{k}.pt" for k in NETS}
        files.update(
            presented="presented.npz",
            snapshot_125_metrics="snapshots/step_125/metrics.json",
            snapshot_125_model="snapshots/step_125/model.pt",
        )
        require(files.keys() == t["outputs"].keys(), "training outputs")
        for key, file in files.items():
            expect(t["outputs"][key], path=str(d / file), sha256=sha(d / file))
        last = self.old["summary"]
        starts_held = games.get("holdout_starts")  # None: the collect began every game from the book
        count = (
            read(self.prev / "collect/manifest.json")["stats"]["rows"]
            + games["rows"]
            - last["holdout_rows"]
            - last.get("holdout_start_rows", 0)
            - games["holdout"]
            - (starts_held or 0)
        )
        require(s.get("holdout_start_rows") == starts_held, "held-out rows of the start list")
        updates = math.ceil(count / 512)
        expect(
            s,
            updates=updates,
            start_step=last["end_step"],
            end_step=last["end_step"] + updates,
            window_generations=[self.g - 1, self.g],
            holdout_rows=games["holdout"],
            window_rows=count,
            drawn_rows=count,
            sampling="scheduled_exact_once",
            realised_w_wdl=self.w_wdl,
            optimizer_continued=True,
            optimizer_from_init_checkpoint=None,
            trained_on_capped_rows=False,
        )
        head, mult = s["value_head_lr"], self.start["mult"]
        self.check_rates(t, s, head, mult)
        expect(
            head,
            applied=True,
            steps_scaled=updates,
            mult=mult,
            param_groups=[0, 1],
            scaled_numel=1081987,
        )
        require(
            head["computed_step_norm"] > 0
            and abs(
                head["applied_step_norm"] / head["computed_step_norm"]
                - head["realised_step_ratio"]
            )
            < 1e-10,
            "step norms",
        )
        require(abs(head["realised_step_ratio"] - mult) < 0.0001, "effective head step")
        total = last["weight_average"]["total_updates"]
        avg = s["weight_average"]
        expect(
            avg,
            mode="ema",
            decay=0.996,
            start_share=0.0,
            points=updates,
            steps_seen=updates,
            first_update=1,
            last_update=updates,
            averaged_numel=16001237 + int(self.line == self.TIED_LINE),
            accumulator_dtype="float64",
            averaged_tensors=271 + int(self.line == self.TIED_LINE),
            initialised_from="carried_state",
            total_updates=total + updates,
            restarted_from=None,
            sha256=t["outputs"]["model_avg"]["sha256"],
        )
        expect(
            avg["carried_from"],
            **refs["weight_average_carried"],
            total_updates=total,
            decay=0.996,
        )
        # The step-125 record names its resume files' digests unless the run skips them; the seal left neither file.
        check_sealed_snapshot_record(d / "snapshots/step_125", resume_files=not skips_resume_files(self.start))
        self.check_train_extra(s)
        return dict(
            **games,
            updates=updates,
            window_rows=count,
            probe_kl=s["probe_vs_previous"]["policy_kl_prev_to_new"],
            ema_nll=avg["heldout_average"]["value_nll"],
            ema_ce=avg["heldout_average"]["policy_ce"],
            train_wall_s=s["wall_seconds"],
            value_ratio=head["realised_step_ratio"],
        )

    def check_rates(self, t: dict, s: dict, head: dict, mult: float) -> None:
        """Every realised learning rate: both trainer groups, the scheduler and the value head."""
        expect(t["config"]["realised"], optimizer=self.optimizer)
        expect(s, realised_lr_param_groups=[self.lr, self.lr])
        expect(s["optimizer_continue_check"], **self.continued)
        expect(
            head,
            final_effective_lr=[self.lr * mult] * 2,
            peak_effective_lr=[self.lr * mult] * 2,
        )

    def check_train_extra(self, s: dict) -> None:
        """Further train-summary checks of a subclass. VTP has none."""
        del s

    def receipt(self, gate: float | None) -> dict:
        if self.line == self.TIED_LINE:
            require(
                type(gate) is float and math.isfinite(gate) and gate != 0.0,
                "unlearned tied gate",
            )
        else:
            require(gate is None, "unexpected control gate")
        return {
            "schema": self.SCHEMA,
            "line": self.line,
            "generation": self.g,
            "start_sha": sha(self.run / "start.json"),
            "parents": self.parents,
            "collect_sha": sha(self.d / "collect/manifest.json"),
            "train_sha": sha(self.d / "train/manifest.json"),
            "gate": gate,
        }


def skips_resume_files(start: dict) -> bool:
    """The run's generation jobs keep no mid-phase resume files (``vo_checks.SKIP_RESUME_FILES``): recorded in its
    start record only when on, so every earlier run reads False."""
    value = start.get("skip_resume_files", False)
    require(type(value) is bool, "skip_resume_files")
    return value


def check_sealed_snapshot_record(d: Path, *, resume_files: bool) -> dict:
    from chess_anti_engine.simple_rl.learn import check_sealed_snapshot_record as checked

    return checked(d, resume_files=resume_files)


def check(run: Path, bank: Path, line: str, generation: int) -> dict:
    phase = Phase(run, bank, line, generation)
    phase.check_parent()
    result = phase.train_check(phase.collect_check())
    receipt = read(phase.d / "phase.json")
    require(receipt == phase.receipt(receipt["gate"]), "phase receipt")
    return dict(**result, gate=receipt["gate"])


def _weights(folder: Path, arch: dict, generation: int, summary: dict, base: Path) -> float | None:
    """Round-trip the served actor on CPU and observe its default block visits."""
    import torch

    from chess_anti_engine.model import infer_input_planes
    from chess_anti_engine.simple_rl.weight_average import (
        WeightAverage,
        load_carry_state,
    )
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    raw = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    avg = torch.load(folder / "model_avg.pt", map_location="cpu", weights_only=True)
    carry = load_carry_state(folder / "weight_average_state.pt")
    expect(carry, generation=generation, decay=0.996, total_updates=summary["weight_average"]["total_updates"])
    require(raw["step"] == summary["end_step"] and raw["arch"] == avg["arch"]
            and json.loads(json.dumps(avg["arch"])) == arch, "checkpoint architecture or step")
    actor: Any = load_model_from_checkpoint(folder / "model_avg.pt", device="cpu")
    expected = WeightAverage(actor, mode="ema", decay=carry["decay"], updates=1,
                             start=carry["tensors"], start_total=carry["total_updates"]).state_dict(actor)
    require(expected.keys() == raw["model"].keys() == avg["model"].keys(), "actor keys")
    for key, value in expected.items():
        require(torch.equal(value, avg["model"][key]) and bool(torch.isfinite(value).all()), f"bad EMA {key}")
    visits: list[int] = []
    for i, block in enumerate(actor.blocks):
        block.register_forward_hook(lambda *args, index=i: visits.append(index))
    with torch.no_grad():
        actor(torch.zeros(1, infer_input_planes(arch["input_extra_features"]), 8, 8))
    tied = arch["_schema_version"] == 21
    order = [0, 1, 2, 3, 4, 5, *([2, 3, 4, 5] if tied else []), 6, 7]
    require(visits == order, "unexpected default forward route")
    if not tied:
        return None
    # Conversion supplies no optimizer slot for the new scalar. Its first
    # gradient starts its own clock while the EMA keeps the original count.
    inherited = read(base / "train/manifest.json")["summary"]["weight_average"]["total_updates"]
    steps = carry["total_updates"] - inherited
    names = raw["opt_param_names"]
    require(names.count("loop_gates") == 1, "gate parameter order")
    state = raw["opt"]["state"][names.index("loop_gates")]
    raw_gate = float(raw["model"]["loop_gates"].item())
    require(math.isfinite(raw_gate) and raw_gate != 0, "inactive raw gate")
    moment = float(state["exp_avg_sq"].item())
    require(steps >= summary["updates"] > 0 and float(state["step"].item()) == steps
            and math.isfinite(moment) and moment > 0
            and math.isfinite(float(state["exp_avg"].item()))
            and 0 <= float(state["mu_product"].item()) <= 1,
            "missing gate updates")
    return float(avg["model"]["loop_gates"].item())
