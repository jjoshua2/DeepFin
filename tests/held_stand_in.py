"""torch's stores of memory without a card, for the tests of a trainer that holds its memory (chess_anti_engine/simple_rl/held_memory.py).

The rules are those of torch 2.10's c10/cuda/CUDACachingAllocator.cpp and ATen/core/CachingHostAllocator.h:

* Pinned memory comes in blocks of a power of two. A free block serves requests of its own power, and is never cut.
* On the card a tensor of up to 1 MiB is cut from a segment of 2 MiB, one above that from a segment of 20 MiB, or from one of its own from 10 MiB on. The smallest free piece that is
  large enough serves, and what is left of it stays free, in a large segment only when it is more than 1 MiB. Neighbours that are both free become one piece.
* Memory that is given back stays in the store. Only where nothing fits is the driver asked, and ``asked`` counts that.
"""
from __future__ import annotations

from bisect import bisect_left, insort
from collections import Counter
from typing import Any

MIB = 1 << 20


class _Pool:
    """The segments of one kind, each a list of [offset, size, free], and the free pieces by (size, segment, offset)."""

    def __init__(self, small: bool) -> None:
        self.small = small
        self.segments: list[list[list[Any]]] = []
        self.free: list[tuple[int, int, int]] = []

    def take(self, size: int) -> tuple[int, int, bool]:
        """Where it lies, and whether the driver was asked for it."""
        i = bisect_left(self.free, (size, -1, -1))
        new = i == len(self.free)
        if new:
            whole = 2 * MIB if self.small else 20 * MIB if size < 10 * MIB else -(-size // (2 * MIB)) * 2 * MIB
            self.segments.append([[0, whole, True]])
            self.free.append((whole, len(self.segments) - 1, 0))
        have, segment, offset = self.free.pop(i)
        pieces = self.segments[segment]
        k = next(k for k, p in enumerate(pieces) if p[0] == offset)
        rest = have - size
        cut = rest >= 512 if self.small else rest > MIB
        pieces[k][2] = False
        if cut:
            pieces[k][1] = size
            pieces.insert(k + 1, [offset + size, rest, True])
            insort(self.free, (rest, segment, offset + size))
        return segment, offset, new

    def give(self, segment: int, offset: int) -> None:
        pieces = self.segments[segment]
        k = next(k for k, p in enumerate(pieces) if p[0] == offset)
        for near in (k + 1, k - 1):
            if 0 <= near < len(pieces) and pieces[near][2]:
                self.free.remove((pieces[near][1], segment, pieces[near][0]))
        if k + 1 < len(pieces) and pieces[k + 1][2]:
            pieces[k][1] += pieces.pop(k + 1)[1]
        if k > 0 and pieces[k - 1][2]:
            pieces[k - 1][1] += pieces.pop(k)[1]
            k -= 1
        pieces[k][2] = True
        insort(self.free, (pieces[k][1], segment, pieces[k][0]))


class _Block:
    """Lies in its store until nobody holds it, as a tensor's memory does."""

    def __init__(self, gives: Any) -> None:
        self._gives = gives

    def __del__(self) -> None:
        self._gives()


class StandInCard:
    """In place of ``held_memory.Card``."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._pools = {small: _Pool(small) for small in (True, False)}
        self._pinned: Counter[int] = Counter()  # free blocks by their power of two
        self._asked = {"card": 0, "pinned": 0}
        self._large = [0, 0]  # now, and the most at once

    def pinned(self, size: int) -> _Block:
        power = (size - 1).bit_length()
        if self._pinned[power]:
            self._pinned[power] -= 1
        else:
            self._asked["pinned"] += 1
        return _Block(lambda: self._pinned.update((power,)))

    def block(self, size: int) -> _Block:
        size = max(1, -(-size // 512)) * 512
        small = size <= MIB
        segment, offset, new = self._pools[small].take(size)
        self._asked["card"] += new
        self._count(not small)

        def gives() -> None:
            self._pools[small].give(segment, offset)
            self._count(-(not small))

        return _Block(gives)

    def _count(self, more: int) -> None:
        self._large[0] += more
        self._large[1] = max(self._large)

    def large_blocks(self) -> tuple[int, int]:
        return self._large[0], self._large[1]

    def asked(self) -> dict[str, int]:
        return dict(self._asked)


class LearnsOnACard(StandInCard):
    """For a learn step on the CPU, whose tensors are in none of its stores: it finds that three tensors above 1 MiB were there at once in the first update."""

    def large_blocks(self) -> tuple[int, int]:
        return 0, 3
