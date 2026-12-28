"""The memory that a learn step is still going to ask the graphics driver for, asked for before others compute on the card.

Beside processes at work such a request can wait until they pause, often until they have ended. In the long line that is most of what a trainer waits for beside the next
generation's players (docs/experiments/2026-12-28-trainer-holds-its-memory.md). torch keeps all that it was ever given, so only sizes that are new to it are asked for. After the first
update of a learn step these are left:

* **The last batch, on its way to the card.** It is copied from pinned memory. torch's blocks of that have a power of two as their size, and none serves for another power. A short batch
  needs smaller ones than every batch before it.
* **The last batch, on the card.** Tensors of up to 1 MiB lie in segments of their own. In a full batch few are so small. In a short one many are, and how many depends on its rows.
* **What the readings after the last update make**: another net, an average in float64.

``HeldMemory.takes`` asks for room for all of it at one moment: when the first update is made, and before its stamp, for which others wait (scripts/run_block.py, ``trainer_first``). It gives
everything back to torch at once, not to the driver. There it lies ready. No tensor of the learn step is touched, so every result is the same.

A recorded training pass (train/pass_graph.py) is refused beside it: every recording gives torch's stores back to the driver, and these with them.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

MIB = 1 << 20
LARGE_MIB, PIECE_MIB = 1024, 128  # of the card, for tensors above 1 MiB, beside what the first update has left in torch's stores; in pieces of so many
SMALL_MOST_MIB = 512              # of the card, the most for the smaller ones. How many it is, ``takes`` says
HELD_MIB = LARGE_MIB + SMALL_MOST_MIB  # what the claim of a run charges (scripts/run_checks.py)


class Card:
    """torch's stores of the card's memory and of pinned memory. The tests put one in its place that needs no card."""

    def __init__(self, device: str) -> None:
        import torch

        if torch.device(device).type != "cuda":
            raise ValueError(f"a trainer holds its memory on a CUDA device only, not on {device}")
        self._torch, self._device = torch, torch.device(device)

    def pinned(self, size: int) -> Any:
        return self._torch.empty(size, dtype=self._torch.uint8, pin_memory=True)

    def block(self, size: int) -> Any:
        return self._torch.empty(size, dtype=self._torch.uint8, device=self._device)

    def large_blocks(self) -> tuple[int, int]:
        """How many tensors above 1 MiB lie on the card, and the most that did at once."""
        s = self._torch.cuda.memory_stats(self._device)
        return s["active.large_pool.current"], s["active.large_pool.peak"]

    def asked(self) -> dict[str, int]:
        """How often torch has asked the driver for memory, of each kind."""
        return {"card": self._torch.cuda.memory_stats(self._device)["num_device_alloc"], "pinned": self._torch.cuda.host_memory_stats()["num_host_alloc"]}


class HeldMemory:
    """What one process holds. It asks once: a caller whose process makes several learn steps gives them the same one."""

    def __init__(self) -> None:
        self._card: Card | None = None
        self._fields: list[int] = []  # the bytes of a full batch, field by field
        self._large_before = 0
        self._asked: dict[str, int] = {}
        self._begun: dict[str, int] | None = None
        self.taken: dict[str, Any] | None = None

    def lets_go(self) -> None:
        """Before a learn step makes its trainer. If a ring still holds the trainer of the step before in this process, it goes now, and its memory on the card is ready for this one. Python's own
        collector comes at some later moment, and until then the new trainer would ask the driver for that much more. What the driver is asked for from here on counts for a learn step that
        begins with all of its memory (``says``): others may compute on the card already."""
        gc.collect()
        self._begun = None if self._card is None or self.taken is None else self._card.asked()

    def begins(self, device: str, rows: Mapping[str, Any], batch_size: int) -> None:
        """Before the first update of a learn step. ``rows``: the window that it trains on, packed or not."""
        if self._card is None:
            self._card = Card(device)
        own = [np.dtype(v.dtype).itemsize * math.prod(v.shape[1:]) for k, v in rows.items() if not str(k).startswith("_")]
        fields = [b * int(batch_size) for b in own]
        if self.taken is not None and fields != self._fields:
            raise ValueError("this learn step has batches of another size or with other fields than the one that the memory was taken for")
        self._fields = fields
        self._large_before = self._card.large_blocks()[0]

    def takes(self) -> None:
        """After the first update, before anybody hears of it.

        *Pinned:* for each field a block of every power of two up to that of a full batch, all at once, because the copies of a batch may still be under way when its last field is pinned.
        The two small fields that the trainer adds to a batch find their blocks among those of the large fields, which are never of one power with them.

        *Card, small:* a tensor that lies in a small segment in a short batch and does not in a full one is one of those above 1 MiB there, and at no moment are more of them there than the
        first update had at once. So as many MiB as it had such tensors are enough for any number of rows.

        A request that the driver refuses ends the learn step here. ``taken`` counts what is there."""
        card = self._card
        if card is None:
            raise RuntimeError("the learn step has not begun")
        if self.taken is None:
            begun = time.perf_counter()
            at_once = card.large_blocks()[1] - self._large_before
            powers = [1 << k for b in self._fields for k in range((b - 1).bit_length() + 1)]
            pinned = [card.pinned(n) for n in powers]
            small = [card.block(MIB) for _ in range(min(max(at_once, 1), SMALL_MOST_MIB))]
            large = [card.block(PIECE_MIB * MIB) for _ in range(LARGE_MIB // PIECE_MIB)]
            self.taken = {"pinned_mib": round(sum(powers) / MIB, 1), "pinned_blocks": len(pinned), "small_mib": len(small), "large_mib": PIECE_MIB * len(large),
                          "large_tensors_at_once": at_once, "seconds": round(time.perf_counter() - begun, 3)}
            del pinned, small, large  # to torch, which keeps it
            print(f"[simple_rl] the trainer holds memory for the rest of its phase: {json.dumps(self.taken)}", file=sys.stderr, flush=True)
        self._asked = card.asked()

    def says(self) -> dict[str, Any]:
        """For the record of the learn step: what was taken, and how often the driver was asked for more after the first update, and, when it was taken in an earlier step, in the whole of
        this one (``asked_in_step``). Refused when nothing was taken."""
        if self._card is None or self.taken is None:
            raise RuntimeError("the trainer was to hold its memory, and took none: no first update was seen")
        now = self._card.asked()
        out = {"asked_since": {k: now[k] - self._asked[k] for k in now}}
        print(f"[simple_rl] requests to the driver since the first update: {json.dumps(out['asked_since'])}", file=sys.stderr, flush=True)
        if self._begun is not None:
            out["asked_in_step"] = {k: now[k] - self._begun[k] for k in now}
            print(f"[simple_rl] requests to the driver in this whole learn step: {json.dumps(out['asked_in_step'])}", file=sys.stderr, flush=True)
        return {**self.taken, **out}
