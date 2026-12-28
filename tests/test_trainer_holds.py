"""A trainer that takes the memory for the rest of its phase at its first update (chess_anti_engine/simple_rl/held_memory.py): it leaves the same net as one that does not, and
no batch asks the driver for memory after that.

A CPU has none of these stores, so a stand-in keeps torch's books here (tests/held_stand_in.py). What the real ones do stands in the record of every learn step (``asked_since``).
The key of a run's table, its claim and its tiny line are in tests/test_run_older_net.py."""
from __future__ import annotations

import gc
import itertools
import json
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.simple_rl import held_memory
from chess_anti_engine.simple_rl.held_memory import HELD_MIB, MIB, HeldMemory
from tests.held_stand_in import LearnsOnACard, StandInCard

EMPTY = np.zeros(0, np.int64)


def _held(card: StandInCard, monkeypatch: pytest.MonkeyPatch, rows: dict[str, Any], batch: int) -> HeldMemory:
    """One whose learn step has begun on this card."""
    monkeypatch.setattr(held_memory, "Card", lambda _device: card)
    held = HeldMemory()
    held.begins("cuda", rows, batch)
    return held


# ── What a short batch asks for ────────────────────────────────────────────


def _pass(rng: np.random.Generator) -> list[tuple[str, int, int, int]]:
    """A training pass as torch's stores see it: ("new" or "gone", which tensor, its bytes for each row, its other bytes). The sizes are those of a net for chess of 384 numbers a
    square: from a number a row up to the logits of twelve heads. What the forward pass makes goes in the backward pass, which makes a gradient for it before that."""
    kinds = (4, 12, 256, 4672, 7432, 24_576, 32_768, 49_152, 98_304, 196_608)
    out, kept, k = [], [], 0
    for _ in range(int(rng.integers(40, 90))):
        stays, passing = (int(rng.integers(1, 5)) for _ in range(2))
        for i in range(stays + passing):
            out.append(("new", k, int(rng.choice(kinds)), 0))
            if i < stays:
                kept.append(k)
            else:
                out.append(("gone", k, 0, 0))
            k += 1
    for x in reversed(kept):
        out += [("new", k, int(rng.choice(kinds)), 0), ("new", k + 1, 0, int(rng.choice((512, 60_000, 2_400_000)))), ("gone", x, 0, 0), ("gone", k, 0, 0), ("gone", k + 1, 0, 0)]
        k += 2
    return out


def _runs(card: StandInCard, steps: list[tuple[str, int, int, int]], rows: int) -> int:
    """How often the pass over so many rows asked the driver."""
    before, alive = card.asked()["card"], {}
    for what, which, each, other in steps:
        if what == "new":
            alive[which] = card.block(each * rows + other)
        else:
            del alive[which]
    assert not alive
    return card.asked()["card"] - before


@pytest.mark.parametrize("seed", range(6))
def test_no_number_of_rows_asks_for_more_of_the_card(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    """After one pass over 512 rows. Without the memory that is taken then, a short one asks: that is the fault, and it shows that the stand-in has it."""
    rng = np.random.default_rng(seed)
    steps, card, bare, empty = _pass(rng), StandInCard(), StandInCard(), StandInCard()
    weights = [c.block(int(n)) for c in (card, bare) for n in (20 * MIB, 5 * MIB, 700_000, 1024)]  # which stay
    held = _held(card, monkeypatch, {"x": np.zeros((1, 3))}, 512)
    assert _runs(card, steps, 512) == _runs(bare, steps, 512) > 0
    held.takes()
    assert held.taken is not None
    assert held.taken["small_mib"] + held.taken["large_mib"] <= HELD_MIB
    _runs(empty, steps, 512)
    assert held.taken["large_tensors_at_once"] == empty.large_blocks()[1]  # what was there before the learn step is no part of it
    rows = [*range(1, 33), *(int(n) for n in rng.integers(33, 501, 24)), *range(501, 513)]
    assert [n for n in rows if _runs(card, steps, n)] == []
    assert sum(_runs(bare, steps, n) for n in rows) > 0
    assert held.says()["asked_since"] == {"card": 0, "pinned": 0}
    del weights


def test_no_last_batch_asks_for_pinned_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The batches are the trainer's own, from the sampler to the tensors, and each comes while the full one before it is still on its way."""
    import torch

    from chess_anti_engine.replay import dataset
    from chess_anti_engine.simple_rl.learn import ScheduledSampler, TrainSettings, build_trainer
    from tests.simple_rl_helpers import tiny_model_config
    from tests.test_simple_rl_learn import _scheduled

    batch, under_way, card = 32, [], StandInCard()

    def to_tensor(arr: np.ndarray, **_: Any) -> torch.Tensor:
        under_way.append(card.pinned(arr.nbytes))
        return torch.from_numpy(arr)

    monkeypatch.setattr(dataset, "_to_tensor", to_tensor)
    rows = _scheduled(batch, []).rows
    plan = [np.arange(n) for n in (batch, *(n for k in range(1, batch + 1) for n in (batch, k)))]
    sampler = ScheduledSampler(rows, [(own, EMPTY) for own in plan], rng=np.random.default_rng(0), mirror_rule="all")
    trainer = build_trainer(tiny_model_config(), TrainSettings(device="cpu"), log_dir=None)

    def sends() -> dict[str, int]:
        trainer._host_batch_to_tensors(trainer._sample_batch_host(sampler, batch_size=batch, mirror_prob=0.5))
        return card.asked()

    held = _held(card, monkeypatch, rows, batch)
    fields = sends()["pinned"]
    assert fields == len(under_way) > 8
    held.takes()
    asked = card.asked()
    for _ in range(batch):
        under_way.clear()
        sends()
        assert sends() == asked
    card = StandInCard()  # which ``to_tensor`` uses from here on. Without the memory that was taken, a last batch of half the rows needs a new block for each field
    sampler.cursor = 0
    under_way.clear()
    full, short = sends(), None
    sampler.cursor = 1 + 2 * (batch // 2) - 1
    short = sends()
    assert full["pinned"] == fields
    assert short["pinned"] > fields + fields // 2


def test_packed_rows_count_as_the_rows_that_come_out_of_them(monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl.packed_rows import PackedMask, PackedPlanes

    packed = {"x": PackedPlanes(3, 175, "lc0_root_legacy_meta"), "legal_mask": PackedMask(3, 1858), "_input_history_encoding": "lc0_root_legacy_meta"}
    dense = {"x": np.zeros((3, 175, 8, 8), np.float16), "legal_mask": np.zeros((3, 1858), np.uint8)}
    blocks = []
    for rows in (packed, dense):
        held = _held(StandInCard(), monkeypatch, rows, 512)
        held.takes()
        assert held.taken is not None
        blocks.append((held.taken["pinned_blocks"], held.taken["pinned_mib"]))
    assert blocks[0] == blocks[1]
    assert blocks[0][1] > 512 * 175 * 64 * 2 / MIB


# ── The learn step ─────────────────────────────────────────────────────────


def _learns(at: Path, holds: HeldMemory | None, **more: Any) -> tuple[Path, dict[str, Any]]:
    from chess_anti_engine.simple_rl.learn import TrainSettings, train_generation
    from tests.test_simple_rl_weight_average import _COMMON, _phase_run

    run = at / "run" if (at / "run").exists() else _phase_run(at)
    said = train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000/model.pt", prev_trainer_checkpoint=None,
                            settings=TrainSettings(**_COMMON, weight_average="ema", **more), holds=holds)
    return run / "gen_0001/train", said


def test_the_same_net_optimizer_average_and_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import torch

    from tests.block_tiny import _report
    from tests.test_simple_rl_aux_surprise import _same

    monkeypatch.setattr(held_memory, "Card", LearnsOnACard)
    off, _ = _learns(tmp_path / "off", None)
    assert "holds" not in "".join((off / name).read_text() for name in ("metrics.json",)) + capsys.readouterr().err
    on, said = _learns(tmp_path / "on", HeldMemory())
    assert {p.name for p in off.iterdir()} == {p.name for p in on.iterdir()}
    for name in sorted(p.name for p in off.iterdir() if p.suffix == ".pt"):
        assert _same(*(torch.load(d / name, map_location="cpu", weights_only=False) for d in (off, on))), name
    with np.load(off / "presented.npz") as a, np.load(on / "presented.npz") as b:
        assert _same({k: a[k] for k in a}, {k: b[k] for k in b})
    for name in ("metrics.json", "manifest.json"):
        assert _report(off / name) == _report(on / name), name
    held = json.loads((on / "metrics.json").read_text())["summary"]["trainer_holds"]
    assert held == said["trainer_holds"]
    assert (held["small_mib"], held["large_mib"], held["large_tensors_at_once"]) == (3, held_memory.LARGE_MIB, 3)
    assert held["pinned_mib"] > 0 < held["pinned_blocks"]
    assert held["asked_since"] == {"card": 0, "pinned": 0}
    log = capsys.readouterr().err  # so that a setting without effect is seen while the run goes on
    assert f'"pinned_mib": {held["pinned_mib"]}' in log
    assert 'requests to the driver since the first update: {"card": 0, "pinned": 0}' in log


def test_it_is_taken_when_the_first_update_is_made_and_before_anybody_hears_of_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl import learn

    did: list[str] = []
    build = learn.build_trainer

    def built(*a: Any, **kw: Any) -> Any:
        trainer = build(*a, **kw)
        trainer.opt.register_step_post_hook(lambda *_: did.append("update"))
        return trainer

    class Card(LearnsOnACard):
        def pinned(self, size: int) -> Any:
            did.append("pinned")
            return super().pinned(size)

        def block(self, size: int) -> Any:
            did.append("card")
            return super().block(size)

    monkeypatch.setattr(held_memory, "Card", Card)
    monkeypatch.setattr(learn, "build_trainer", built)
    monkeypatch.setattr(learn, "stamp", lambda phase, **_: did.append(phase))
    _learns(tmp_path, HeldMemory())
    from_here = did[did.index("updates_started"):]
    order = [x for i, x in enumerate(from_here) if i == 0 or from_here[i - 1] != x]
    assert order[:6] == ["updates_started", "update", "pinned", "card", "first_update", "update"]
    assert {"pinned", "card"} & set(order[5:]) == set()


def test_a_process_that_learns_twice_takes_it_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The requests are counted anew, in the later step from its beginning too."""
    cards: list[LearnsOnACard] = []

    def card(device: str) -> LearnsOnACard:
        cards.append(LearnsOnACard(device))
        return cards[-1]

    monkeypatch.setattr(held_memory, "Card", card)
    held = HeldMemory()
    first = _learns(tmp_path / "1", held)[1]["trainer_holds"]
    asked = cards[0].asked()
    more = cards[0].block(3 << 30)  # what somebody else asks for between the two
    second = _learns(tmp_path / "2", held)[1]["trainer_holds"]
    assert second == {**first, "asked_in_step": {"card": 0, "pinned": 0}}
    assert len(cards) == 1
    assert cards[0].asked() == {**asked, "card": asked["card"] + 1}
    assert capsys.readouterr().err.count("the trainer holds memory") == 1
    del more


def test_a_learn_step_that_goes_on_after_its_last_update_takes_it_for_its_readings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """It was broken off behind the snapshot of the last update. No update is left that would tell."""
    import torch

    from chess_anti_engine.simple_rl import learn
    from tests.test_simple_rl_aux_surprise import _same

    monkeypatch.setattr(held_memory, "Card", LearnsOnACard)
    updates = _learns(tmp_path / "plan", None)[1]["updates"]
    whole, _ = _learns(tmp_path / "whole", HeldMemory(), snapshot_updates=(updates,))
    with monkeypatch.context() as m:
        m.setattr(learn, "seal_weight_average", lambda *_a, **_k: 1 // 0)
        with pytest.raises(ZeroDivisionError):
            _learns(tmp_path / "broken", HeldMemory(), snapshot_updates=(updates,))
    broken, said = _learns(tmp_path / "broken", HeldMemory(), snapshot_updates=(updates,))
    assert said["resumed_from_snapshot"] == updates
    held = said["trainer_holds"]
    assert held["pinned_mib"] > 0 < held["small_mib"]
    assert (held["large_mib"], held["asked_since"]) == (held_memory.LARGE_MIB, {"card": 0, "pinned": 0})
    for name in ("model.pt", "model_avg.pt"):
        assert _same(*(torch.load(d / name, map_location="cpu", weights_only=False) for d in (whole, broken))), name


def test_the_trainer_of_the_step_before_is_gone_when_the_next_one_is_made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also when a ring holds it, as a recorded pass and its trainer hold each other. Else the next one would have to ask the driver for as much memory again."""
    from chess_anti_engine.simple_rl import learn
    from tests.test_simple_rl_weight_average import _phase_run

    made: list[Any] = []
    there: list[int] = []
    build = learn.build_trainer

    def built(*a: Any, **kw: Any) -> Any:
        there.append(sum(x() is not None for x in made))
        trainer: Any = build(*a, **kw)
        trainer.held_by_itself = trainer
        made.append(weakref.ref(trainer))
        return trainer

    steps = [tmp_path / k for k in ("1", "2", "3")]
    for at in steps:
        _phase_run(at)
    monkeypatch.setattr(held_memory, "Card", LearnsOnACard)
    monkeypatch.setattr(learn, "build_trainer", built)
    held = HeldMemory()
    gc.disable()  # it would come at a moment of its own
    try:
        for at in steps:
            _learns(at, held)
    finally:
        gc.enable()
    assert there == [0, 0, 0]


def test_a_request_after_the_first_update_is_in_the_record(monkeypatch: pytest.MonkeyPatch) -> None:
    card = StandInCard()
    held = _held(card, monkeypatch, {"x": np.zeros((4, 3), np.float32)}, 64)
    held.takes()
    kept = [card.block(3 << 30), card.pinned(1 << 30), card.pinned(1 << 30)]
    assert held.says()["asked_since"] == {"card": 1, "pinned": 2}
    del kept


def test_a_request_between_two_updates_is_in_the_record_of_the_learn_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """At the third of its updates: no later one begins the count anew."""
    from chess_anti_engine.simple_rl import learn

    cards: list[LearnsOnACard] = []
    kept: list[Any] = []
    build, updates = learn.build_trainer, itertools.count(1)

    def card(device: str) -> LearnsOnACard:
        cards.append(LearnsOnACard(device))
        return cards[-1]

    def built(*a: Any, **kw: Any) -> Any:
        trainer = build(*a, **kw)
        trainer.opt.register_step_post_hook(lambda *_: kept.append(cards[0].block(3 << 30)) if next(updates) == 3 else None)
        return trainer

    monkeypatch.setattr(held_memory, "Card", card)
    monkeypatch.setattr(learn, "build_trainer", built)
    said = _learns(tmp_path, HeldMemory())[1]
    assert said["updates"] > 3
    assert said["trainer_holds"]["asked_since"] == {"card": 1, "pinned": 0}


@pytest.mark.parametrize(("at_once", "small"), [(0, 1), (300, 300), (700, 512)])
def test_the_record_counts_what_was_taken(monkeypatch: pytest.MonkeyPatch, at_once: int, small: int) -> None:
    """1 MiB for each large tensor that the first update had at once, up to a limit, and eight pieces of 128 MiB."""
    card = StandInCard()
    held = _held(card, monkeypatch, {"x": np.zeros((4, 3), np.float32)}, 64)  # 768 bytes a batch
    monkeypatch.setattr(card, "large_blocks", lambda: (0, at_once))
    held.takes()
    assert held.taken is not None
    assert (held.taken["small_mib"], held.taken["large_mib"], held.taken["pinned_blocks"]) == (small, 1024, 11)
    assert card.asked() == {"card": (small + 1) // 2 + 8, "pinned": 11}  # two of 1 MiB in each segment


@pytest.mark.parametrize("what", ["pinned", "small", "large"])
def test_a_request_that_the_driver_refuses_ends_the_learn_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    """After its first update and before anybody hears of that. So no player begins beside it, nothing is sealed, and no record says that the memory was taken."""
    from chess_anti_engine.simple_rl import learn

    did: list[str] = []
    build = learn.build_trainer

    def built(*a: Any, **kw: Any) -> Any:
        trainer = build(*a, **kw)
        trainer.opt.register_step_post_hook(lambda *_: did.append("update"))
        return trainer

    class Full(LearnsOnACard):
        def asks(self, kind: str) -> None:
            did.append(kind)
            if kind == what and did.count(kind) == 2:
                raise RuntimeError("CUDA out of memory")

        def pinned(self, size: int) -> Any:
            self.asks("pinned")
            return super().pinned(size)

        def block(self, size: int) -> Any:
            self.asks("small" if size <= MIB else "large")
            return super().block(size)

    monkeypatch.setattr(held_memory, "Card", Full)
    monkeypatch.setattr(learn, "build_trainer", built)
    monkeypatch.setattr(learn, "stamp", lambda phase, **_: did.append(phase))
    held = HeldMemory()
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        _learns(tmp_path, held)
    assert held.taken is None
    assert (did.count("update"), "first_update" in did) == (1, False)
    assert not (tmp_path / "run/gen_0001/train/manifest.json").exists()


# ── What is refused ────────────────────────────────────────────────────────


def test_it_is_refused_where_it_would_have_no_effect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On a device without these stores, beside a recorded pass, which empties them, and at the end of a learn step in which nothing was taken."""
    from chess_anti_engine.simple_rl.learn import FirstUpdateStamp

    with pytest.raises(ValueError, match="on a CUDA device only, not on cpu"):
        _learns(tmp_path / "cpu", HeldMemory())
    monkeypatch.setattr("chess_anti_engine.simple_rl.learn.TrainSettings.validate", lambda _self: None)  # it refuses a recorded pass on this device
    with pytest.raises(ValueError, match="holds: a recorded training pass"):
        _learns(tmp_path / "graphs", HeldMemory(), cuda_graphs=True)
    assert not (tmp_path / "graphs/run/gen_0001/train").exists()
    with pytest.raises(RuntimeError, match="the learn step has not begun"):
        HeldMemory().takes()
    monkeypatch.setattr(held_memory, "Card", LearnsOnACard)
    with monkeypatch.context() as m:
        m.setattr(FirstUpdateStamp, "_post", lambda *_: None)
        with pytest.raises(RuntimeError, match="was to hold its memory, and took none"):
            _learns(tmp_path / "none", HeldMemory())


# ── A run's job and its audit ──────────────────────────────────────────────


@pytest.mark.parametrize("asked", [None, False, True])
def test_the_job_asks_for_it_when_the_start_record_does(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked: bool | None) -> None:
    from chess_anti_engine.simple_rl import collect, learn
    from scripts import rl_vn_phase

    got: list[Any] = []
    monkeypatch.setattr(rl_vn_phase, "settings", lambda _: (SimpleNamespace(collect_procs=1), None))
    monkeypatch.setattr(rl_vn_phase, "_controls", lambda *_: None)
    monkeypatch.setattr(collect, "collect_generation", lambda **_: None)
    monkeypatch.setattr(learn, "train_generation", lambda **kw: got.append(kw["holds"]))
    block = None if asked is None else {"generations": 12, "lanes": 1, "trainer_holds": asked}
    phase: Any = SimpleNamespace(run=tmp_path, loop=tmp_path, d=tmp_path / "gen_0005", prev=tmp_path / "gen_0004", g=5, line="M", resume_files=False,
                                 start={"train_jsonl": "/t", "pause": "/p", "block": block, "base": 4, "parent": {"lines": {"M": {"train_manifest": "0" * 64}}}}, collect_check=lambda: None, actor=lambda: {"path": "/n"},
                                 train_check=lambda _: {"ok": 1}, receipt=lambda _: {"sealed": 5})
    assert rl_vn_phase.produce(phase, "M-5") == {"ok": 1}
    assert [isinstance(x, HeldMemory) for x in got] == [bool(asked)]
    assert asked or got == [None]


def test_the_audit_wants_to_see_it_exactly_when_the_run_asks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import run_checks

    monkeypatch.setattr(run_checks.VpPhase, "train_check", lambda *_: {"lever": {}})
    phase: Any = object.__new__(run_checks.RunPhase)
    phase.line, phase.g, phase.d = "A", 5, tmp_path
    (tmp_path / "train").mkdir()
    took = {"pinned_mib": 51.2, "pinned_blocks": 300, "small_mib": 200, "large_mib": 1024, "asked_since": {"card": 0, "pinned": 0}}
    asks, asks_not = {"block": {"trainer_holds": True}}, [{}, {"block": None}, {"block": {"trainer_holds": False}}]

    def says(start: dict[str, Any], held: dict[str, Any] | None) -> dict[str, Any]:
        (tmp_path / "train/metrics.json").write_text(json.dumps({"summary": {"updates": 3, **({} if held is None else {"trainer_holds": held})}}))
        phase.start = start
        return phase.train_check({})

    assert says(asks, took) == {"lever": {"trainer_holds": {"asked_since": {"card": 0, "pinned": 0}}}}
    more = {"card": 3, "pinned": 1}  # which changes no bit. The generation's row says it, and the supervisor prints that
    assert says(asks, {**took, "asked_since": more}) == {"lever": {"trainer_holds": {"asked_since": more}}}
    for start in asks_not:
        assert says(start, None) == {"lever": {}}
        with pytest.raises(ValueError, match="took memory beforehand, which the run does not ask for"):
            says(start, took)
    for held in (None, {**took, "pinned_mib": 0}, {**took, "small_mib": 0}, {**took, "large_mib": 896}, {k: x for k, x in took.items() if k != "asked_since"},
                 {**took, "asked_since": {"card": 0}}, {**took, "asked_since": {"card": 0, "pinned": -1}}, {**took, "asked_since": {"card": None, "pinned": 0}}):
        with pytest.raises(ValueError, match="was to take its memory beforehand, and its record says"):
            says(asks, held)


def test_the_audit_wants_the_count_of_the_whole_learn_step_from_the_second_one_of_a_job_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Players of a job that stays compute beside it from its beginning."""
    from scripts import run_checks

    monkeypatch.setattr(run_checks.VpPhase, "train_check", lambda *_: {"lever": {}})
    phase: Any = object.__new__(run_checks.RunPhase)
    phase.line, phase.g, phase.d, phase.PROCS = "A", 5, tmp_path, 2
    phase.start = {"block": {"trainer_holds": True, "stays": "at_seal"}, "seal_beside_ends": True}
    for name in ("train", "collect"):
        (tmp_path / name).mkdir()
    none = {"card": 0, "pinned": 0}
    took = {"pinned_mib": 51.2, "pinned_blocks": 300, "small_mib": 200, "large_mib": 1024, "asked_since": none}

    def says(plays: int, **more: Any) -> dict[str, Any]:
        (tmp_path / "collect/stats.json").write_text(json.dumps({"stays": {"players": 2, "plays": plays}}))
        (tmp_path / "collect/players_idle.json").write_text(json.dumps({"idle": {str(p): {"generation": 5, "plays": plays} for p in range(2)}}))
        (tmp_path / "train/metrics.json").write_text(json.dumps({"summary": {"trainer_holds": {**took, **more}}}))
        return phase.train_check({})["lever"]["trainer_holds"]

    assert says(1) == {"asked_since": none}
    assert says(2, asked_in_step={"card": 2, "pinned": 0}) == {"asked_since": none, "asked_in_step": {"card": 2, "pinned": 0}}
    with pytest.raises(ValueError, match="was not the second or a later one of its job"):
        says(1, asked_in_step=none)
    for more in ({}, {"asked_in_step": None}, {"asked_in_step": {"card": 0}}, {"asked_in_step": {"card": 0, "pinned": -1}}):
        with pytest.raises(ValueError, match="was the second or a later one of its job"):
            says(3, **more)
