from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any


def _coerce_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} values must be positive integers, got {value!r}")
    if isinstance(value, int):
        val = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{name} values must be positive integers, got {value!r}")
        val = int(value)
    else:
        val = int(value)
    if val <= 0:
        raise ValueError(f"{name} values must be positive integers, got {value!r}")
    return val


def normalize_ffn_mult_by_layer(
    value: Any,
    *,
    num_layers: int | None = None,
) -> tuple[float, ...] | None:
    """Normalize an optional comma/list FFN multiplier schedule.

    ``None`` means "use the scalar ffn_mult for every layer". Non-empty
    schedules must provide exactly one positive finite multiplier per layer
    when ``num_layers`` is known.
    """
    if value is None:
        return None
    if isinstance(value, str):
        raw = value.strip()
        if raw.lower() in ("", "none", "null", "off", "false"):
            return None
        parts: Iterable[Any] = raw.replace(";", ",").split(",")
    elif isinstance(value, (int, float, bool)):
        raise ValueError("ffn_mult_by_layer must be a sequence, not a scalar")
    else:
        try:
            parts = iter(value)
        except TypeError as exc:
            raise ValueError("ffn_mult_by_layer must be a sequence") from exc

    vals = tuple(float(part) for part in parts if str(part).strip())
    if not vals:
        return None
    for val in vals:
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"ffn_mult_by_layer values must be positive finite floats, got {val!r}")
    if num_layers is not None and len(vals) != int(num_layers):
        raise ValueError(
            f"ffn_mult_by_layer length {len(vals)} must match num_layers {int(num_layers)}"
        )
    return vals


def normalize_embed_dim_by_layer(
    value: Any,
    *,
    num_layers: int | None = None,
) -> tuple[int, ...] | None:
    """Normalize an optional comma/list embedding-width schedule.

    ``None`` means "use embed_dim for every layer". Non-empty schedules must
    provide exactly one positive integer width per layer when ``num_layers`` is
    known. The fixed head-count divisibility constraint is checked in the model
    builder because it needs ``num_heads`` too.
    """
    if value is None:
        return None
    if isinstance(value, str):
        raw = value.strip()
        if raw.lower() in ("", "none", "null", "off", "false"):
            return None
        parts: Iterable[Any] = raw.replace(";", ",").split(",")
    elif isinstance(value, (int, float, bool)):
        raise ValueError("embed_dim_by_layer must be a sequence, not a scalar")
    else:
        try:
            parts = iter(value)
        except TypeError as exc:
            raise ValueError("embed_dim_by_layer must be a sequence") from exc

    vals = tuple(_coerce_positive_int(part, name="embed_dim_by_layer") for part in parts if str(part).strip())
    if not vals:
        return None
    if num_layers is not None and len(vals) != int(num_layers):
        raise ValueError(
            f"embed_dim_by_layer length {len(vals)} must match num_layers {int(num_layers)}"
        )
    return vals


def normalize_aux_policy_head_dim(value: Any = None) -> int | None:
    """Normalize the AUXILIARY policy heads' projection width.

    ``None`` (and yaml's ``null`` / an absent key) means "trunk width" — today's
    exact behaviour, bit-identical. Anything else must be a positive integer.

    ⚑ Kept None-preserving on purpose. Collapsing ``None`` to ``0`` or to a
    hardcoded default would build zero-width or wrongly-sized ``q``/``k``
    projections that ``load_state_dict_tolerant`` then DROPS with only a
    ``print()`` — the silent-wrongness shape this repo keeps getting bitten by.

    ⚑ ``off`` / ``false`` mean ``None`` too, matching the sibling normalizers
    above. A bare yaml ``off`` parses as the BOOLEAN ``False``, so without this
    the natural operator edit to END the experiment
    (``aux_policy_head_dim: off``) would be rejected by ``_coerce_positive_int``
    — a category-(b) live-yaml failure that KILLS the trial mid-iteration
    instead of reverting the heads to trunk width.
    """
    if value is None or value is False:
        return None
    if isinstance(value, str):
        raw = value.strip()
        if raw.lower() in ("", "none", "null", "off", "false"):
            return None
        value = raw
    try:
        return _coerce_positive_int(value, name="aux_policy_head_dim")
    except (TypeError, ValueError) as exc:
        # ⚑ Every rejection path is normalized to ONE ValueError that NAMES the
        # key. Raw `int()` failures do not: a yaml list/dict surfaces as
        # `TypeError`, and `aux_policy_head_dim: wide` surfaces as
        # "invalid literal for int() with base 10: 'wide'" — which tells an
        # operator staring at a boot failure nothing about which of the ~200
        # yaml keys they mistyped.
        raise ValueError(
            f"aux_policy_head_dim must be a positive int or None, got {value!r}"
        ) from exc


# The project's ONE definition of a game phase, as piece counts:
# ``end`` is ``count <= 13``, ``open`` is ``count > 22``, ``mid`` is the rest.
#
# Lives here — in the dependency-free architecture helpers — rather than in
# either consumer, because both `eval/audit.py` (per-phase deep-SF regret) and
# `train/losses.py` (per-phase loss split) bucket against it and the two are
# only comparable while they agree. It was previously written out twice in this
# function and a third time in `eval/audit.py`; a rule stated three times is a
# rule stated inconsistently.
DEFAULT_PHASE_PIECE_THRESHOLDS: tuple[int, int] = (13, 22)


def normalize_phase_piece_thresholds(value: Any = None) -> tuple[int, int]:
    """Normalize phase buckets as ``(end_max_pieces, mid_max_pieces)``."""
    if value is None:
        return DEFAULT_PHASE_PIECE_THRESHOLDS
    if isinstance(value, str):
        raw = value.strip()
        if raw.lower() in ("", "none", "null"):
            return DEFAULT_PHASE_PIECE_THRESHOLDS
        parts: Iterable[Any] = raw.replace(";", ",").split(",")
    elif isinstance(value, (int, float, bool)):
        raise ValueError("phase_piece_thresholds must be a sequence, not a scalar")
    else:
        try:
            parts = iter(value)
        except TypeError as exc:
            raise ValueError("phase_piece_thresholds must be a sequence") from exc

    vals = tuple(int(part) for part in parts if str(part).strip())
    if len(vals) != 2:
        raise ValueError("phase_piece_thresholds must contain exactly two integers")
    low, high = vals
    # A full board has 32 pieces, and the open bucket is ``count > high``; high
    # must stay <= 31 so that bucket is reachable. low >= 2 keeps both kings.
    if low < 2 or high > 31 or low >= high:
        raise ValueError(
            "phase_piece_thresholds must be ordered chess piece counts "
            "(2 <= end_max < mid_max <= 31), "
            f"got {(low, high)!r}"
        )
    return (low, high)


#: Options of TrunkParts that came after the first checkpoints with trunk parts. All are off by default.
_LATER_LINKS = ("mixed_only", "raw_by_constants", "weight_board_only", "head_scale")
_LATER_PARTS = (*_LATER_LINKS, "input_norm")


@dataclass(frozen=True, kw_only=True)
class TrunkParts:
    """The BT6-like parts of the trunk (model/pair_links.py). Every part is off by default.

    A net without any part is an ordinary net and has no ``TrunkParts`` at all, so an all-off object is refused. So is
    an option that would do nothing because the part it belongs to is off.
    """

    # Attention bias from the board: 34 channels "square i acts on square j", computed inside the net from its own input.
    pair_links: bool = False
    # Pair stream: this many learned mixtures of the 34 channels plus one number per square offset. 0 = none.
    pair_channels: int = 0
    # The weight of a channel also depends on the piece's own query and key, not only on the head.
    link_query_key: bool = False
    # The pair stream also moves the from-to logits of policy_own.
    policy_link: bool = False
    # CONTROL ARM: the 34 board channels read zero. Parameters, shapes and cost stay the same.
    blank_board: bool = False
    # Edge state: channels per pair of squares, updated after the (zero-based) blocks in edge_sites.
    edge_channels: int = 0
    edge_sites: tuple[int, ...] = ()
    edge_hidden: int = 0
    # out = (A v) * 2 sigmoid(g(x)) before the output matrix.
    output_gate: bool = False
    # Feed-forward: down(sigmoid(gate x) * up x), ffn_mult * width wide, instead of down(mish(up x)).
    gated_ffn: bool = False
    # Norm before attention and feed-forward and one after the last block, instead of after each sum.
    pre_norm: bool = False
    # A cheaper form of the links: the blocks read only the pair stream, not the 34 channels themselves.
    mixed_only: bool = False
    # With mixed_only: the 34 channels count too, by one number a block, head and channel, never by query and key.
    raw_by_constants: bool = False
    # BT6's weighting: query and key weight only the 34 channels; the pair stream counts by one number a head and channel.
    # With blank_board, query and key then weight nothing at all, not only the board.
    weight_board_only: bool = False
    # BT6's factor per block and head on the whole attention score, starts at 1.
    head_scale: bool = False
    # With pre_norm: one more norm between the input stage and the first block, as in BT6.
    input_norm: bool = False

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name == "edge_sites":
                if not isinstance(value, (tuple, list)) or any(type(v) is not int or v < 0 for v in value):
                    raise ValueError(f"trunk_parts.edge_sites must be a list of block numbers from 0, got {value!r}")
                if list(value) != sorted(set(value)):
                    raise ValueError(f"trunk_parts.edge_sites must rise and not repeat, got {value!r}")
                object.__setattr__(self, f.name, tuple(value))
            elif isinstance(f.default, bool):
                if type(value) is not bool:
                    raise ValueError(f"trunk_parts.{f.name} must be true or false, got {value!r}")
            elif type(value) is not int or value < 0:
                raise ValueError(f"trunk_parts.{f.name} must be an integer from 0, got {value!r}")
        if not any(getattr(self, f.name) for f in fields(self)):
            raise ValueError("trunk_parts turns every part off: that is an ordinary net, leave trunk_parts out")
        if not self.pair_links:
            idle = [k for k in ("pair_channels", "link_query_key", "policy_link", "blank_board", "edge_channels",
                                "edge_sites", "edge_hidden", *_LATER_LINKS) if getattr(self, k)]
            if idle:
                raise ValueError(f"trunk_parts {idle} do nothing without pair_links")
        if self.policy_link and not self.pair_channels:
            raise ValueError("trunk_parts.policy_link reads the pair stream: it needs pair_channels")
        if self.blank_board and not self.pair_channels:
            raise ValueError("trunk_parts.blank_board without pair_channels leaves the links nothing to read")
        if len({bool(self.edge_channels), bool(self.edge_sites), bool(self.edge_hidden)}) != 1:
            raise ValueError("trunk_parts.edge_channels, edge_sites and edge_hidden go together")
        if self.mixed_only and not self.pair_channels:
            raise ValueError("trunk_parts.mixed_only leaves the blocks only the pair stream: it needs pair_channels")
        if self.mixed_only and self.edge_channels:
            raise ValueError("trunk_parts.mixed_only has no form with an edge state")
        if self.raw_by_constants and not self.mixed_only:
            raise ValueError("trunk_parts.raw_by_constants belongs to mixed_only: without it the blocks read the 34 channels anyway")
        if self.weight_board_only and not (self.link_query_key and self.pair_channels):
            raise ValueError("trunk_parts.weight_board_only says what query and key do not weight: it needs link_query_key and pair_channels")
        if self.weight_board_only and (self.mixed_only or self.edge_channels):
            raise ValueError("trunk_parts.weight_board_only has no form with mixed_only or an edge state")
        if self.input_norm and not self.pre_norm:
            raise ValueError("trunk_parts.input_norm belongs to pre_norm: a post-norm block norms the input itself")

    @classmethod
    def from_payload(cls, value: Any) -> TrunkParts | None:
        """The parts of a checkpoint, manifest, model file or run config. ``None``: an ordinary net.

        Every option must be named, so no reader fills in a part that the writer did not state. Only an option that
        is younger than the format may be missing (``_LATER_PARTS``): the writer had only what is its default now.
        """
        if value is None or isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ValueError(f"trunk_parts must be a mapping of options, got {value!r}")
        options: dict[str, Any] = {str(k): v for k, v in value.items()}
        names = {f.name for f in fields(cls)}
        missing, unknown = names - set(options) - set(_LATER_PARTS), set(options) - names
        if missing or unknown:
            raise ValueError(f"trunk_parts must name every option: missing {sorted(missing)}, unknown {sorted(unknown)}")
        return cls(**options)

    def payload(self) -> dict[str, Any]:
        """JSON-ready inverse of ``from_payload``."""
        return {**self.named(), "edge_sites": list(self.edge_sites)}

    def named(self) -> dict[str, Any]:
        """The options as a checkpoint names them. A younger option appears only when it is on: so a net without it
        keeps its payload, and older code reads it; with it, older code refuses the unknown name."""
        return {k: v for k, v in asdict(self).items() if v or k not in _LATER_PARTS}
