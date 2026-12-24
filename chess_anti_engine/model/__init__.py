from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import torch

from chess_anti_engine.encoding import input_plane_count
from chess_anti_engine.encoding import rep_fix
from chess_anti_engine.encoding.features import (
    EXTRA_FEATURES_V1,
    EXTRA_FEATURES_V2_THREATS,
    RELATION_COUNT,
    normalize_extra_features_encoding,
)
from chess_anti_engine.encoding.lc0 import (
    LC0_HISTORY_LEGACY,
    normalize_lc0_history_encoding,
    uses_lc0_root_history,
)
from chess_anti_engine.moves import MODEL_POLICY_ENCODING
from chess_anti_engine.utils.architecture import (
    DEFAULT_PHASE_PIECE_THRESHOLDS,
    TrunkParts,
    normalize_aux_policy_head_dim,
    normalize_embed_dim_by_layer,
    normalize_ffn_mult_by_layer,
    normalize_phase_piece_thresholds,
)

from .pair_links import is_trunk_part_key
from .tiny import TinyNet
from .transformer import (
    ChessNet,
    TiedPassTransformerConfig,
    TransformerConfig,
    TrunkPartsTransformerConfig,
    validate_loop,
)

# Bump this when ModelConfig gains a field that a defaulted value would
# misrepresent. Trainer embeds this version when saving; the UCI loader
# rejects checkpoints with a higher version AND rejects unknown keys at
# the same version — both prevent silent architecture mismatch on skew.
# v17: history_rep_fix (defaulting it would silently feed a rep-fix-trained
# model legacy repetition planes at eval time).
# v18: categorical_head_coupled (defaulting it builds the standalone
# `value_categorical` head for a checkpoint that has none, so the arena/UCI
# loader would score a DEFAULTED architecture and report it as the coupled arm).
# v19: policy_embedding_mode / enable_policy_sf_head. Defaulting the first
# drops the shared policy embedding, so the arena/UCI loader would score a net
# whose search prior is read straight off the trunk -- a DIFFERENT policy from
# the trained one -- and report it as the shared-embedding arm. Defaulting the
# second rebuilds a policy_sf head the checkpoint does not have.
# v20: aux_policy_head_dim. Defaulting it rebuilds policy_soft / policy_sf at
# full trunk width, so their q/k tensors no longer match the checkpoint's --
# load_state_dict_tolerant DROPS the mismatched blocks with only a print() and
# the heads come up RANDOMLY INITIALISED. Who that actually hurts, measured:
#   * TRAINING (the real one). `ChessNet.forward` reads `policy_soft` and
#     `policy_sf`, so a defaulted rebuild silently restarts the SF-teacher heads
#     from random while `w_soft`/`w_sf_move` keep training them, and the
#     donor's moments for those tensors are dropped (see
#     `reset_mismatched_optimizer_state`). Nothing crashes; no metric need move.
#   * SERVING. NOT affected. Nothing downstream of a search evaluator READS
#     `policy_soft` / `policy_sf`: every consumer takes `policy_own` (or
#     `policy`) and `wdl` and nothing else. Selfplay and the brokers additionally
#     never COMPUTE them -- worker.py:1700, inference.py:1987 and :3677 set
#     `_inference_only = True`, and that branch of `ChessNet.forward`, like
#     `forward_legal_policy` / `forward_legal_policy_rows`, emits only
#     `policy_own` + `wdl`. (`uci/model_loader.py` does NOT set the flag, so a
#     full forward there evaluates the re-initialised aux heads and discards
#     them: wasted compute, not wrong play.)
# ⚑ SEQUENCING: this bump makes every checkpoint written after it UNREADABLE by
# v19 code (the loader rejects a higher version), and `Trainer.save` embeds
# `dataclasses.asdict(ModelConfig)`, which emits the key even when it is None.
# An arena / audit / UCI run driven from a pre-merge worktree will hard-fail on
# a fresh checkpoint -- loudly, which is the point, but plan the merge for it.
ARCH_SCHEMA_VERSION = 20  # ordinary checkpoints, readable by deployed v20 workers
TIED_PASS_SCHEMA_VERSION = 21  # explicit extension, requires all three loop fields
TRUNK_PARTS_SCHEMA_VERSION = 22  # explicit extension: a trunk with BT6-like parts (model/pair_links.py)


@dataclass
class ModelConfig:
    kind: str = "transformer"  # tiny|transformer
    embed_dim: int = 256
    num_layers: int = 6
    num_heads: int = 8
    # When set, this schedule defines each trunk layer's width. ``embed_dim``
    # remains the uniform-width fallback and manifest compatibility field.
    embed_dim_by_layer: tuple[int, ...] | None = None
    ffn_mult: float = 2.0
    ffn_mult_by_layer: tuple[float, ...] | None = None
    use_smolgen: bool = True
    use_nla: bool = False
    use_qk_rmsnorm: bool = False
    use_gradient_checkpointing: bool = False
    input_pos_encoding: str = "none"
    qkv_projection: str = "fused"
    use_deepnorm: bool = False
    policy_encoding: str = MODEL_POLICY_ENCODING
    input_history_encoding: str = LC0_HISTORY_LEGACY
    # Gated candidate (see encoding/rep_fix.py): the model was trained on
    # corrected lc0-root repetition planes, so eval-time encoding must apply
    # the same fix. Part of checkpoint/manifest identity — a legacy default
    # would silently feed such a model legacy planes.
    history_rep_fix: bool = False
    input_extra_features: str = EXTRA_FEATURES_V2_THREATS
    use_dynamic_relations: bool = False
    dynamic_relation_count: int = 5
    policy_dynamic_relations: bool = False
    input_global_embedding: str = "none"
    input_global_embedding_channels: int = 0
    input_square_embedding: str = "none"
    smolgen_mode: str = "shared"
    smolgen_pooling: str = "flatten"
    smolgen_hidden_channels: int = 32
    smolgen_hidden_sz: int = 256
    smolgen_gen_sz: int = 256
    smolgen_bias_scale: str = "none"
    smolgen_bias_norm: str = "none"
    arc_attention_bias: str = "none"
    smolgen_relation_basis: bool = False
    smolgen_relation_norm: str = "none"
    smolgen_relation_coeff_norm: str = "none"
    smolgen_relation_scale: str = "none"
    phase_output_adapter: bool = False
    phase_output_adapter_dim: int = 64
    phase_smolgen: bool = False
  # Attach the categorical value output to value_wdl's hidden activation
  # (lc0 value-embedding topology) instead of a standalone ValueHead. Part of
  # checkpoint identity: the two topologies have different state_dict keys.
    categorical_head_coupled: bool = False
    policy_embedding_mode: str = "off"
    enable_policy_sf_head: bool = True
  # Projection width of the AUXILIARY policy heads (policy_soft / policy_sf)
  # ONLY -- see transformer.AUX_POLICY_HEAD_DIM_HEADS. None = trunk width, which
  # is today's exact behaviour. policy_own (the search prior, the only policy
  # head an AOT package traces) and policy_future are never narrowed.
    aux_policy_head_dim: int | None = None
    phase_piece_thresholds: tuple[int, int] = DEFAULT_PHASE_PIECE_THRESHOLDS


@dataclass(kw_only=True)
class TiedPassModelConfig(ModelConfig):
    """An explicit topology extension. Ordinary v20 checkpoint and manifest
    payloads stay byte-compatible. Tied checkpoints write v21 so older
    strict loaders refuse them before loading a single weight.
    """

    loop_start: int
    loop_length: int
    loop_passes: int

    def __post_init__(self) -> None:
        if self.kind != "transformer":
            raise ValueError("tied passes require a transformer")
        validate_loop(self.loop_start, self.loop_length, self.loop_passes, self.num_layers)


_LOOP_KEYS = ("loop_start", "loop_length", "loop_passes")


@dataclass(kw_only=True)
class TrunkPartsModelConfig(ModelConfig):
    """A trunk with BT6-like parts: attention links from the board, output gate, gated feed-forward, pre-norm.

    An explicit extension like ``TiedPassModelConfig``: ordinary checkpoints and manifests keep their v20 payload,
    byte for byte, and these write v22, which an older strict loader refuses before it loads a weight. The manifest
    path of an older worker or broker has no such check: it drops the unknown tensors and plays another net. So
    publish such a net only to workers of this code.
    """

    trunk_parts: TrunkParts

    def __post_init__(self) -> None:
        parts = TrunkParts.from_payload(self.trunk_parts)
        if parts is None:
            raise ValueError("trunk_parts is empty: use an ordinary ModelConfig")
        self.trunk_parts = parts
        if self.kind != "transformer":
            raise ValueError("trunk_parts require a transformer")
        if parts.pair_links and not uses_lc0_root_history(self.input_history_encoding):
            # Input planes 13-24 hold the previous position only there; BoardLinks would read other planes.
            raise ValueError("trunk_parts.pair_links needs a root-history input encoding, "
                             f"not {self.input_history_encoding!r}")


def with_trunk_parts(cfg: ModelConfig, parts: TrunkParts | None) -> ModelConfig:
    """``cfg`` with ``parts``; ``None`` leaves the ordinary config as it is."""
    if parts is None:
        return cfg
    if type(cfg) is not ModelConfig:
        raise ValueError(f"trunk_parts cannot be combined with a {type(cfg).__name__}")
    return TrunkPartsModelConfig(**{f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}, trunk_parts=parts)


def trunk_parts_of(cfg: object) -> TrunkParts | None:
    """The parts of a ModelConfig or TransformerConfig; ``None`` for an ordinary one."""
    return cfg.trunk_parts if isinstance(cfg, (TrunkPartsModelConfig, TrunkPartsTransformerConfig)) else None


def model_config_type(payload: dict) -> type[ModelConfig]:
    """Recognize only complete loop specs, including on resume. ``trunk_parts`` names the other extension."""
    present = set(payload).intersection(_LOOP_KEYS)
    if payload.get("trunk_parts") is not None:
        if present:
            raise ValueError("a loop segment and trunk_parts cannot be combined")
        return TrunkPartsModelConfig
    if not present:
        return ModelConfig
    if len(present) != len(_LOOP_KEYS):
        raise ValueError("loop_start, loop_length and loop_passes must be supplied together")
    return TiedPassModelConfig


def arch_version(config_type: type[ModelConfig]) -> int:
    if issubclass(config_type, TrunkPartsModelConfig):
        return TRUNK_PARTS_SCHEMA_VERSION
    return TIED_PASS_SCHEMA_VERSION if issubclass(config_type, TiedPassModelConfig) else ARCH_SCHEMA_VERSION


def named_settings(cfg: ModelConfig | TransformerConfig) -> dict[str, Any]:
    """Every setting of ``cfg`` as a checkpoint names it. ``dataclasses.asdict`` is the same for a net without trunk parts only."""
    parts = trunk_parts_of(cfg)
    return {**dataclasses.asdict(cfg), **({} if parts is None else {"trunk_parts": parts.named()})}


def checkpoint_arch(cfg: ModelConfig) -> dict:
    """The exact architecture payload shared by training and export, and the one to compare a checkpoint's with."""
    return {"_schema_version": arch_version(type(cfg)), **named_settings(cfg)}


def check_arch_version(version: object, config_type: type[ModelConfig]) -> None:
    """An extension's checkpoint carries exactly the extension's version: a lower one was not written by us."""
    supported = arch_version(config_type)
    if config_type is not ModelConfig and (type(version) is not int or version < supported):
        kind = "tied passes" if config_type is TiedPassModelConfig else "trunk_parts"
        raise ValueError(f"{kind} require checkpoint arch schema v{supported}")


def _loop_fields(cfg: ModelConfig) -> dict[str, int]:
    if isinstance(cfg, TiedPassModelConfig):
        return {k: getattr(cfg, k) for k in _LOOP_KEYS}
    return {}


def _extension_fields(payload: dict) -> dict[str, Any]:
    """The constructor arguments of ``model_config_type(payload)`` beyond the ordinary ones."""
    fields: dict[str, Any] = {k: payload[k] for k in _LOOP_KEYS if k in payload}
    if payload.get("trunk_parts") is not None:
        fields["trunk_parts"] = payload["trunk_parts"]
    return fields


def model_config_from_manifest_dict(mc: dict) -> ModelConfig:
    """Build a ModelConfig from the ``model_config`` block of a publish manifest.

    Manifest field name is ``gradient_checkpointing`` (not ``use_*``) for
    historical reasons; everything else maps 1:1. The resume path also feeds
    this with ``dataclasses.asdict(ModelConfig)`` (what ``Trainer.save`` embeds
    as ``arch``), where the field is spelled ``use_gradient_checkpointing`` — so
    accept either spelling, preferring the dataclass key, else the model would
    silently rebuild with checkpointing OFF on resume and large runs could OOM.
    """
    num_layers = int(mc.get("num_layers", 6))
    return model_config_type(mc)(
        **_extension_fields(mc),
        kind=str(mc.get("kind", "transformer")),
        embed_dim=int(mc.get("embed_dim", 256)),
        num_layers=num_layers,
        num_heads=int(mc.get("num_heads", 8)),
        embed_dim_by_layer=normalize_embed_dim_by_layer(
            mc.get("embed_dim_by_layer"),
            num_layers=num_layers,
        ),
        ffn_mult=float(mc.get("ffn_mult", 2)),
        ffn_mult_by_layer=normalize_ffn_mult_by_layer(
            mc.get("ffn_mult_by_layer"),
            num_layers=num_layers,
        ),
        use_smolgen=bool(mc.get("use_smolgen", True)),
        use_nla=bool(mc.get("use_nla", False)),
        use_qk_rmsnorm=bool(mc.get("use_qk_rmsnorm", False)),
        use_gradient_checkpointing=bool(
            mc.get("use_gradient_checkpointing", mc.get("gradient_checkpointing", False))
        ),
        input_pos_encoding=str(mc.get("input_pos_encoding", "none")),
        qkv_projection=str(mc.get("qkv_projection", "fused")),
        use_deepnorm=bool(mc.get("use_deepnorm", False)),
        # Always compact; model heads ignore any other declared width.
        policy_encoding=MODEL_POLICY_ENCODING,
        input_history_encoding=normalize_lc0_history_encoding(mc.get("input_history_encoding", LC0_HISTORY_LEGACY)),
        history_rep_fix=bool(mc.get("history_rep_fix", False)),
        input_extra_features=normalize_extra_features_encoding(mc.get("input_extra_features", EXTRA_FEATURES_V1)),
        use_dynamic_relations=bool(mc.get("use_dynamic_relations", False)),
        dynamic_relation_count=int(mc.get("dynamic_relation_count", 5)),
        policy_dynamic_relations=bool(mc.get("policy_dynamic_relations", False)),
        input_global_embedding=str(mc.get("input_global_embedding", "none")),
        input_global_embedding_channels=int(mc.get("input_global_embedding_channels", 0)),
        input_square_embedding=str(mc.get("input_square_embedding", "none")),
        smolgen_mode=str(mc.get("smolgen_mode", "shared")),
        smolgen_pooling=str(mc.get("smolgen_pooling", "flatten")),
        smolgen_hidden_channels=int(mc.get("smolgen_hidden_channels", 32)),
        smolgen_hidden_sz=int(mc.get("smolgen_hidden_sz", 256)),
        smolgen_gen_sz=int(mc.get("smolgen_gen_sz", 256)),
        smolgen_bias_scale=str(mc.get("smolgen_bias_scale", "none")),
        smolgen_bias_norm=str(mc.get("smolgen_bias_norm", "none")),
        arc_attention_bias=str(mc.get("arc_attention_bias", "none")),
        smolgen_relation_basis=bool(mc.get("smolgen_relation_basis", False)),
        smolgen_relation_norm=str(mc.get("smolgen_relation_norm", "none")),
        smolgen_relation_coeff_norm=str(mc.get("smolgen_relation_coeff_norm", "none")),
        smolgen_relation_scale=str(mc.get("smolgen_relation_scale", "none")),
        phase_output_adapter=bool(mc.get("phase_output_adapter", False)),
        phase_output_adapter_dim=int(mc.get("phase_output_adapter_dim", 64)),
        phase_smolgen=bool(mc.get("phase_smolgen", False)),
        categorical_head_coupled=bool(mc.get("categorical_head_coupled", False)),
        policy_embedding_mode=str(mc.get("policy_embedding_mode", "off")),
        enable_policy_sf_head=bool(mc.get("enable_policy_sf_head", True)),
        aux_policy_head_dim=normalize_aux_policy_head_dim(mc.get("aux_policy_head_dim")),
        phase_piece_thresholds=normalize_phase_piece_thresholds(mc.get("phase_piece_thresholds")),
    )


# Fields a deliberate warm-start migration changes on resume. These MUST follow
# the run config, not the donor checkpoint's saved arch, so the model is built
# with the NEW layout and the tolerant loader / optimizer remap can zero-init
# the added tensors. Everything else in ModelConfig is SHAPE/topology and must
# follow the checkpoint, so the rebuilt model matches the saved tensors and the
# optimizer moments load.
#
# Classes:
#   * Input encoding identity (e.g. v1 -> v2_threats input planes): the tolerant
#     loader keeps the rebuilt model's zero-init columns for the widened input
#     projection, and Trainer.load -> migrate_optimizer_input_plane_state
#     zero-pads the matching optimizer moments. This IS a warm start.
#   * policy_encoding is fixed to compact lc0_1858 on every build (manifest
#     identity only). Search expands compact→full 4672 action ids at MCTS.
#   * Zero-init experiment flags whose freshly added parameters are handled by
#     Trainer._remap_optimizer_state_for_new_params (the dynamic_relation_weight
#     / policy_relation_weight splice). If these followed the donor arch instead,
#     enabling the experiment on resume would silently rebuild the OLD topology
#     and drop the requested experiment.
# input_pos_encoding=arc_adapter is deliberately NOT here: its pos_adapter param
# has no remap machinery, so it is treated as a topology change (checkpoint-owned).
_RESUME_CONFIG_OWNED_ENCODING_KEYS = (
    "input_extra_features",
    "policy_encoding",
    "input_history_encoding",
    "history_rep_fix",
    "use_dynamic_relations",
    "policy_dynamic_relations",
    # Shape of the (zero-init) relation weights, so a freshly enabled
    # use_dynamic_relations builds them at the config's count rather than the
    # donor's stale default.
    "dynamic_relation_count",
    # Which categorical value head exists (standalone ValueHead vs the 32-way
    # Linear on value_wdl's hidden). Config-owned for the same reason as the
    # keys above: the flag's whole purpose is a deliberate warm-start migration
    # off a checkpoint built with the other head, and the two heads share no
    # state_dict keys, so the tolerant loader zero-inits the new one and drops
    # the old. Checkpoint-owned, it would silently revert to the donor's layout
    # on every resume and the experiment could never actually run.
    "categorical_head_coupled",
    # Whether the shared policy embedding exists, and whether the (dead)
    # policy_sf head is built. Config-owned for the same reason: both are
    # deliberate warm-start migrations whose whole point is to differ from the
    # donor checkpoint. policy_embedding is zero-initialised and therefore
    # function-preserving, and dropping policy_sf removes state_dict keys the
    # tolerant loader is happy to ignore -- so checkpoint-owned, BOTH would
    # silently revert on every resume and neither experiment could run.
    "policy_embedding_mode",
    "enable_policy_sf_head",
    # Projection width of the AUXILIARY policy heads. Config-owned for the same
    # reason as the keys above: the key exists to run a deliberate warm-start
    # migration off a donor built at the other width, and checkpoint-owned it
    # would silently revert to the donor's width on EVERY resume, so the
    # experiment could never actually run.
    #
    # ⚑ Unlike the keys above, this one CHANGES TENSOR SHAPES rather than adding
    # or removing state_dict keys: `policy_soft.q/k` and `policy_sf.q/k` keep
    # their names and change size, so `load_state_dict_tolerant` drops them and
    # they come up RANDOMLY INITIALISED (not zero-init, and therefore NOT
    # function-preserving). That is the intended cost of the migration — both
    # are auxiliary SF-teacher heads that `policy_own` does not read — but it
    # means such a resume is a partial head retrain, not a free warm start. Do
    # not change this key expecting continuity. The rest of ModelConfig stays
    # checkpoint-owned precisely because the same drop would hit shapes
    # `policy_own` DOES read.
    #
    # ⚑ The optimizer moments are NOT reinitialised by that drop. Torch restores
    # them by param INDEX with no shape check, and `Trainer.load` only reaches
    # its reinit fallback on a param COUNT change — which a pure width change is
    # not. `Trainer.load` therefore calls `reset_mismatched_optimizer_state`
    # explicitly; without it the migration loads clean and dies at the first
    # `opt.step()`.
    "aux_policy_head_dim",
)


def resume_model_config_from_arch(arch: dict, config_cfg: ModelConfig) -> ModelConfig:
    """Pick a resume ModelConfig: topology from the checkpoint ``arch`` dict,
    encoding identity from the run config.

    On resume, the rebuilt model must match the checkpoint's saved tensor
    shapes (else the tolerant loader silently drops the mismatched blocks and
    the optimizer moments crash at ``step()`` — the variable-width-FFN resume
    bug). So every shape/topology field comes from ``arch``. The keys in
    ``_RESUME_CONFIG_OWNED_ENCODING_KEYS`` stay config-driven so a deliberate
    warm-start migration (v1 -> v2_threats input planes, or enabling a
    dynamic-relations experiment) still works: the model is built with the NEW
    layout and the tolerant loader / optimizer remap zero-inits the added
    tensors.

    ``arch`` is the dict written by ``Trainer.save`` (``dataclasses.asdict(
    ModelConfig)`` plus a ``_schema_version`` tag), which
    ``model_config_from_manifest_dict`` round-trips — including the
    ``use_gradient_checkpointing`` field that the manifest spells
    ``gradient_checkpointing``.

    Like the UCI loader (``uci.model_loader.model_config_from_arch``), reject a
    checkpoint whose ``_schema_version`` is newer than this build or that carries
    unknown topology keys, instead of letting ``model_config_from_manifest_dict``
    silently default them and hide the drift behind the tolerant state-dict
    loader — the exact silent partial-load this arch-peek path exists to prevent.
    """
    _reject_incompatible_arch_schema(arch)
    topo = model_config_from_manifest_dict(arch)
    wanted = trunk_parts_of(config_cfg)
    if wanted is not None and wanted != trunk_parts_of(topo):
        # The checkpoint owns the topology, so the run would go on without the parts its config asks for. A config
        # that names no parts asks for nothing: it resumes a net with parts as it resumes any other topology.
        raise ValueError(f"the run config asks for {wanted}, but the checkpoint was trained with "
                         f"{trunk_parts_of(topo)}: a net with other trunk_parts starts from new weights")
    overrides = {k: getattr(config_cfg, k) for k in _RESUME_CONFIG_OWNED_ENCODING_KEYS}
    return dataclasses.replace(topo, **overrides)


def _reject_incompatible_arch_schema(arch: dict) -> None:
    """Fail loudly on a forward-incompatible resume ``arch`` (mirrors the UCI loader).

    A missing/non-int ``_schema_version`` is tolerated (older checkpoints predate
    the tag and ``peek_checkpoint_arch`` returns them for the config-driven
    fallback); a NEWER version or an unknown ModelConfig key is not, because
    ``model_config_from_manifest_dict`` would otherwise default the unknown shape
    fields and the tolerant loader would skip the new tensors — reintroducing the
    silent topology/optimizer-state mismatch this path prevents.
    """
    version = arch.get("_schema_version")
    config_type = model_config_type(arch)
    supported = arch_version(config_type)
    check_arch_version(version, config_type)
    if isinstance(version, int) and version > supported:
        raise ValueError(
            f"checkpoint arch schema v{version} is newer than this build "
            f"(v{supported}); upgrade chess_anti_engine before resuming"
        )
    valid = {f.name for f in dataclasses.fields(config_type)}
    unknown = {k for k in arch if k != "_schema_version"} - valid
    if unknown:
        raise ValueError(
            f"checkpoint arch has unknown ModelConfig keys {sorted(unknown)}; this "
            "build would silently default them away on resume — upgrade the package "
            "or re-save the checkpoint"
        )


def model_config_from_flat_config(
    cfg: dict,
    *,
    embed_dim_default: int = 384,
    num_layers_default: int = 9,
    num_heads_default: int = 8,
) -> ModelConfig:
    """Build a ModelConfig from a flattened run-config dict (``configs/*.yaml``).

    Distinct from ``model_config_from_manifest_dict``: the flat run config keys
    the model kind under ``model`` (not ``kind``) and may carry the legacy
    ``no_smolgen`` negation. Used by the offline diagnostic / bootstrap / replay
    scripts that rebuild a model from a YAML config rather than a publish
    manifest. ``policy_encoding`` / ``input_history_encoding`` are normalized
    to canonical names, matching ``model_config_from_manifest_dict``. The
    dimension defaults are explicit because a few scripts historically used
    smaller fallback models when those keys were absent.
    """
    num_layers = int(cfg.get("num_layers", num_layers_default))
    return model_config_type(cfg)(
        **_extension_fields(cfg),
        kind=str(cfg.get("model", "transformer")),
        embed_dim=int(cfg.get("embed_dim", embed_dim_default)),
        num_layers=num_layers,
        num_heads=int(cfg.get("num_heads", num_heads_default)),
        embed_dim_by_layer=normalize_embed_dim_by_layer(
            cfg.get("embed_dim_by_layer"),
            num_layers=num_layers,
        ),
        ffn_mult=float(cfg.get("ffn_mult", 2.0)),
        ffn_mult_by_layer=normalize_ffn_mult_by_layer(
            cfg.get("ffn_mult_by_layer"),
            num_layers=num_layers,
        ),
        use_smolgen=bool(cfg.get("use_smolgen", not bool(cfg.get("no_smolgen", False)))),
        use_nla=bool(cfg.get("use_nla", False)),
        use_qk_rmsnorm=bool(cfg.get("use_qk_rmsnorm", False)),
        use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", False)),
        input_pos_encoding=str(cfg.get("input_pos_encoding", "none")),
        qkv_projection=str(cfg.get("qkv_projection", "fused")),
        use_deepnorm=bool(cfg.get("use_deepnorm", False)),
        policy_encoding=MODEL_POLICY_ENCODING,
        input_history_encoding=normalize_lc0_history_encoding(
            cfg.get("input_history_encoding", LC0_HISTORY_LEGACY)
        ),
        history_rep_fix=bool(cfg.get("history_rep_fix", False)),
        input_extra_features=normalize_extra_features_encoding(
            cfg.get("input_extra_features", EXTRA_FEATURES_V2_THREATS)
        ),
        use_dynamic_relations=bool(cfg.get("use_dynamic_relations", False)),
        dynamic_relation_count=int(cfg.get("dynamic_relation_count", 5)),
        policy_dynamic_relations=bool(cfg.get("policy_dynamic_relations", False)),
        input_global_embedding=str(cfg.get("input_global_embedding", "none")),
        input_global_embedding_channels=int(cfg.get("input_global_embedding_channels", 0)),
        input_square_embedding=str(cfg.get("input_square_embedding", "none")),
        smolgen_mode=str(cfg.get("smolgen_mode", "shared")),
        smolgen_pooling=str(cfg.get("smolgen_pooling", "flatten")),
        smolgen_hidden_channels=int(cfg.get("smolgen_hidden_channels", 32)),
        smolgen_hidden_sz=int(cfg.get("smolgen_hidden_sz", 256)),
        smolgen_gen_sz=int(cfg.get("smolgen_gen_sz", 256)),
        smolgen_bias_scale=str(cfg.get("smolgen_bias_scale", "none")),
        smolgen_bias_norm=str(cfg.get("smolgen_bias_norm", "none")),
        arc_attention_bias=str(cfg.get("arc_attention_bias", "none")),
        smolgen_relation_basis=bool(cfg.get("smolgen_relation_basis", False)),
        smolgen_relation_norm=str(cfg.get("smolgen_relation_norm", "none")),
        smolgen_relation_coeff_norm=str(cfg.get("smolgen_relation_coeff_norm", "none")),
        smolgen_relation_scale=str(cfg.get("smolgen_relation_scale", "none")),
        phase_output_adapter=bool(cfg.get("phase_output_adapter", False)),
        phase_output_adapter_dim=int(cfg.get("phase_output_adapter_dim", 64)),
        phase_smolgen=bool(cfg.get("phase_smolgen", False)),
        categorical_head_coupled=bool(cfg.get("categorical_head_coupled", False)),
        policy_embedding_mode=str(cfg.get("policy_embedding_mode", "off")),
        enable_policy_sf_head=bool(cfg.get("enable_policy_sf_head", True)),
        aux_policy_head_dim=normalize_aux_policy_head_dim(cfg.get("aux_policy_head_dim")),
        phase_piece_thresholds=normalize_phase_piece_thresholds(
            cfg.get("phase_piece_thresholds")
        ),
    )


def model_config_to_manifest_dict(cfg: ModelConfig) -> dict:
    """Inverse of ``model_config_from_manifest_dict``.

    Use when writing the manifest's ``model_config`` block, so encode and
    decode stay in sync as ModelConfig fields evolve.
    """
    ffn_mult_by_layer = normalize_ffn_mult_by_layer(
        cfg.ffn_mult_by_layer,
        num_layers=int(cfg.num_layers),
    )
    embed_dim_by_layer = normalize_embed_dim_by_layer(
        cfg.embed_dim_by_layer,
        num_layers=int(cfg.num_layers),
    )
    parts = trunk_parts_of(cfg)
    return {
        **_loop_fields(cfg),
        **({} if parts is None else {"trunk_parts": parts.payload()}),
        "kind": str(cfg.kind),
        "embed_dim": int(cfg.embed_dim),
        "num_layers": int(cfg.num_layers),
        "num_heads": int(cfg.num_heads),
        "embed_dim_by_layer": list(embed_dim_by_layer) if embed_dim_by_layer is not None else None,
        "ffn_mult": float(cfg.ffn_mult),
        "ffn_mult_by_layer": list(ffn_mult_by_layer) if ffn_mult_by_layer is not None else None,
        "use_smolgen": bool(cfg.use_smolgen),
        "use_nla": bool(cfg.use_nla),
        "use_qk_rmsnorm": bool(cfg.use_qk_rmsnorm),
        "gradient_checkpointing": bool(cfg.use_gradient_checkpointing),
        "input_pos_encoding": str(cfg.input_pos_encoding),
        "qkv_projection": str(cfg.qkv_projection),
        "use_deepnorm": bool(cfg.use_deepnorm),
        "policy_encoding": MODEL_POLICY_ENCODING,
        "input_history_encoding": normalize_lc0_history_encoding(cfg.input_history_encoding),
        "history_rep_fix": bool(cfg.history_rep_fix),
        "input_extra_features": normalize_extra_features_encoding(cfg.input_extra_features),
        "use_dynamic_relations": bool(cfg.use_dynamic_relations),
        "dynamic_relation_count": int(cfg.dynamic_relation_count),
        "policy_dynamic_relations": bool(cfg.policy_dynamic_relations),
        "input_global_embedding": str(cfg.input_global_embedding),
        "input_global_embedding_channels": int(cfg.input_global_embedding_channels),
        "input_square_embedding": str(cfg.input_square_embedding),
        "smolgen_mode": str(cfg.smolgen_mode),
        "smolgen_pooling": str(cfg.smolgen_pooling),
        "smolgen_hidden_channels": int(cfg.smolgen_hidden_channels),
        "smolgen_hidden_sz": int(cfg.smolgen_hidden_sz),
        "smolgen_gen_sz": int(cfg.smolgen_gen_sz),
        "smolgen_bias_scale": str(cfg.smolgen_bias_scale),
        "smolgen_bias_norm": str(cfg.smolgen_bias_norm),
        "arc_attention_bias": str(cfg.arc_attention_bias),
        "smolgen_relation_basis": bool(cfg.smolgen_relation_basis),
        "smolgen_relation_norm": str(cfg.smolgen_relation_norm),
        "smolgen_relation_coeff_norm": str(cfg.smolgen_relation_coeff_norm),
        "smolgen_relation_scale": str(cfg.smolgen_relation_scale),
        "phase_output_adapter": bool(cfg.phase_output_adapter),
        "phase_output_adapter_dim": int(cfg.phase_output_adapter_dim),
        "phase_smolgen": bool(cfg.phase_smolgen),
        "categorical_head_coupled": bool(cfg.categorical_head_coupled),
        "policy_embedding_mode": str(cfg.policy_embedding_mode),
        "enable_policy_sf_head": bool(cfg.enable_policy_sf_head),
        # ⚑ Omitted here, the trainer builds 128-wide aux heads while every
        # worker rebuilds them at trunk width from the manifest, and
        # load_state_dict_tolerant drops the mismatched tensors with only a
        # print(). Two consequences, and NEITHER is "selfplay serves a random
        # policy_soft" -- it cannot. No search evaluator READS policy_soft /
        # policy_sf (they take policy_own/policy + wdl and nothing else), and
        # selfplay does not even COMPUTE them: worker.py:1700, inference.py:1987
        # and :3677 set `_inference_only = True`, whose forward branch -- like
        # forward_legal_policy / forward_legal_policy_rows -- emits only
        # policy_own + wdl. What DOES break:
        #   * the served state_dict stops being the published one -- the worker
        #     silently carries randomly-initialised aux weights it paid memory
        #     for and never evaluates, and the drop is a bare print(); and
        #   * `model_config_identity_key` (inference.py) is computed off the
        #     ModelConfig rebuilt FROM this manifest, so two genuinely different
        #     architectures hash equal and the shared broker's "different model
        #     config, skipping" guard CANNOT FAIL on this field -- the exact
        #     gate-that-cannot-fire shape it was rewritten to close.
        "aux_policy_head_dim": normalize_aux_policy_head_dim(cfg.aux_policy_head_dim),
        "phase_piece_thresholds": list(normalize_phase_piece_thresholds(cfg.phase_piece_thresholds)),
    }


def infer_input_planes(input_extra_features: str | None = None) -> int:
    """Input plane count for ``input_extra_features`` (alias of ``input_plane_count``).

    This used to run the Python encoder on the start position just to read the
    plane count; the arithmetic gives the same integer for every registered
    version and raises the same ``ValueError`` for an unknown one
    (``tests/test_c_core_required.py``).
    """
    return input_plane_count(input_extra_features)


def _attach_runtime_model_metadata(model: torch.nn.Module, cfg: ModelConfig) -> torch.nn.Module:
    setattr(model, "policy_encoding", MODEL_POLICY_ENCODING)
    setattr(model, "input_history_encoding", normalize_lc0_history_encoding(cfg.input_history_encoding))
    setattr(model, "history_rep_fix", bool(cfg.history_rep_fix))
    setattr(model, "input_extra_features", normalize_extra_features_encoding(cfg.input_extra_features))
    # Runtime consumers use this flag to request relation input, which either
    # the trunk or the independently enabled policy bias can require. Keep
    # the architecture flags separate in ModelConfig / checkpoint metadata.
    setattr(model, "use_dynamic_relations", bool(cfg.use_dynamic_relations or cfg.policy_dynamic_relations))
    # The repetition-plane fix is process-global in the C encoders, so apply
    # it here — the one chokepoint every loader (trainer, worker, UCI, arena,
    # inference) passes through. Selfplay re-applies per batch from
    # GameConfig with the same trial value. Two models with different flag
    # values cannot share a process; cross-encoding arenas already run each
    # side as its own engine subprocess.
    # boards_discarded: a model is built before it evaluates anything, and the
    # only in-process cross-flag case (an arena loading two checkpoints) rebuilds
    # its CBoards per search call — see selfplay/match.py.
    rep_fix.apply(bool(cfg.history_rep_fix), boards_discarded=True)
    return model


def build_model(cfg: ModelConfig) -> torch.nn.Module:
    if (cfg.use_dynamic_relations or cfg.policy_dynamic_relations) and (
        int(cfg.dynamic_relation_count) != RELATION_COUNT
    ):
  # The relation count is baked into the C computation, the shard field
  # shape, and every transport buffer — reject mismatches at build time
  # instead of failing at the first einsum.
        raise ValueError(
            f"dynamic_relation_count must be {RELATION_COUNT} "
            f"(got {cfg.dynamic_relation_count}); the relation set is fixed "
            "by the C extension / shard schema"
        )
    in_planes = input_plane_count(cfg.input_extra_features)
    if cfg.kind == "tiny":
        return _attach_runtime_model_metadata(TinyNet(in_planes=in_planes), cfg)
    if cfg.kind == "transformer":
        config_type: Any = TransformerConfig
        extension: dict[str, Any] = _loop_fields(cfg)
        if isinstance(cfg, TiedPassModelConfig):
            config_type = TiedPassTransformerConfig
        elif isinstance(cfg, TrunkPartsModelConfig):
            config_type, extension = TrunkPartsTransformerConfig, {"trunk_parts": cfg.trunk_parts}
        tcfg = config_type(
            **extension,
            in_planes=in_planes,
            embed_dim=int(cfg.embed_dim),
            num_layers=int(cfg.num_layers),
            num_heads=int(cfg.num_heads),
            embed_dim_by_layer=normalize_embed_dim_by_layer(
                cfg.embed_dim_by_layer,
                num_layers=int(cfg.num_layers),
            ),
            ffn_mult=float(cfg.ffn_mult),
            ffn_mult_by_layer=normalize_ffn_mult_by_layer(
                cfg.ffn_mult_by_layer,
                num_layers=int(cfg.num_layers),
            ),
            use_smolgen=bool(cfg.use_smolgen),
            use_nla=bool(cfg.use_nla),
            use_qk_rmsnorm=bool(cfg.use_qk_rmsnorm),
            use_gradient_checkpointing=bool(cfg.use_gradient_checkpointing),
            input_pos_encoding=str(cfg.input_pos_encoding),
            qkv_projection=str(cfg.qkv_projection),
            use_deepnorm=bool(cfg.use_deepnorm),
            policy_encoding=MODEL_POLICY_ENCODING,
            use_dynamic_relations=bool(cfg.use_dynamic_relations),
            dynamic_relation_count=int(cfg.dynamic_relation_count),
            policy_dynamic_relations=bool(cfg.policy_dynamic_relations),
            input_global_embedding=str(cfg.input_global_embedding),
            input_global_embedding_channels=int(cfg.input_global_embedding_channels),
            input_square_embedding=str(cfg.input_square_embedding),
            smolgen_mode=str(cfg.smolgen_mode),
            smolgen_pooling=str(cfg.smolgen_pooling),
            smolgen_hidden_channels=int(cfg.smolgen_hidden_channels),
            smolgen_hidden_sz=int(cfg.smolgen_hidden_sz),
            smolgen_gen_sz=int(cfg.smolgen_gen_sz),
            smolgen_bias_scale=str(cfg.smolgen_bias_scale),
            smolgen_bias_norm=str(cfg.smolgen_bias_norm),
            arc_attention_bias=str(cfg.arc_attention_bias),
            smolgen_relation_basis=bool(cfg.smolgen_relation_basis),
            smolgen_relation_norm=str(cfg.smolgen_relation_norm),
            smolgen_relation_coeff_norm=str(cfg.smolgen_relation_coeff_norm),
            smolgen_relation_scale=str(cfg.smolgen_relation_scale),
            phase_output_adapter=bool(cfg.phase_output_adapter),
            phase_output_adapter_dim=int(cfg.phase_output_adapter_dim),
            phase_smolgen=bool(cfg.phase_smolgen),
            categorical_head_coupled=bool(cfg.categorical_head_coupled),
            policy_embedding_mode=str(cfg.policy_embedding_mode),
            enable_policy_sf_head=bool(cfg.enable_policy_sf_head),
            aux_policy_head_dim=normalize_aux_policy_head_dim(cfg.aux_policy_head_dim),
            phase_piece_thresholds=normalize_phase_piece_thresholds(cfg.phase_piece_thresholds),
        )
        return _attach_runtime_model_metadata(ChessNet(tcfg), cfg)
    raise ValueError(f"Unknown model kind: {cfg.kind}")


def _reinit_heads(model: torch.nn.Module, head_names: tuple[str, ...]) -> list[str]:
    """Re-init named heads with small Xavier-uniform weights and zero biases.

    Uses Xavier(gain=0.1) instead of zeros to avoid multiplicative dead
    gradients in attention-based policy heads (logits = Q @ K^T — both zero
    means d_logits/d_Q = K^T = 0).
    """
    reinit: list[str] = []
    for name in head_names:
        head = getattr(model, name, None)
        if not isinstance(head, torch.nn.Module):
            continue
        for param in head.parameters():
            if param.dim() >= 2:
                torch.nn.init.xavier_uniform_(param, gain=0.1)
            else:
                torch.nn.init.zeros_(param)
        reset_neutral_bias = getattr(head, "reset_neutral_output_bias_", None)
        if callable(reset_neutral_bias):
            reset_neutral_bias()
        reinit.append(name)
    return reinit


_POLICY_HEADS = ("policy", "policy_own", "policy_soft", "policy_sf", "policy_future")
_VOLATILITY_HEADS = ("volatility", "sf_volatility")


def zero_policy_head_parameters_(model: torch.nn.Module) -> list[str]:
    """Re-init policy-head parameters to small random values."""
    return _reinit_heads(model, _POLICY_HEADS)


def reinit_volatility_head_parameters_(model: torch.nn.Module) -> list[str]:
    """Re-init volatility heads while leaving trunk/policy/value intact."""
    return _reinit_heads(model, _VOLATILITY_HEADS)


def _migrate_qkv_keys(ckpt_state: dict, *, model_state: dict, label: str) -> dict:
    """Translate between fused and split QKV keys when topology changes."""
    original_state = dict(ckpt_state)

    split_prefixes: set[str] = set()
    for k in original_state:
        for proj in ("q_proj", "k_proj", "v_proj"):
            if k.endswith((f".{proj}.weight", f".{proj}.bias")):
                prefix = k.rsplit(f".{proj}.", 1)[0]
                suffix = k.rsplit(f".{proj}.", 1)[1]
                if (
                    f"{prefix}.qkv_proj.{suffix}" in model_state
                    and f"{prefix}.qkv_proj.{suffix}" not in original_state
                ):
                    split_prefixes.add(prefix)
                break

    extra: dict = {}
    migrated_count = 0
    for prefix in split_prefixes:
        for suffix in ("weight", "bias"):
            q_k = f"{prefix}.q_proj.{suffix}"
            k_k = f"{prefix}.k_proj.{suffix}"
            v_k = f"{prefix}.v_proj.{suffix}"
            fused_k = f"{prefix}.qkv_proj.{suffix}"
            if (
                q_k in original_state
                and k_k in original_state
                and v_k in original_state
                and fused_k not in original_state
            ):
                extra[fused_k] = torch.cat(
                    [original_state[q_k], original_state[k_k], original_state[v_k]],
                    dim=0,
                )
                migrated_count += 3
    if migrated_count:
        print(f"[{label}] Migrated {migrated_count} separate q/k/v keys -> fused qkv_proj")

    fused_extra: dict = {}
    migrated_count = 0
    fused_prefixes: set[str] = set()
    for k in original_state:
        if k.endswith((".qkv_proj.weight", ".qkv_proj.bias")):
            prefix = k.rsplit(".qkv_proj.", 1)[0]
            suffix = k.rsplit(".qkv_proj.", 1)[1]
            if (
                f"{prefix}.q_proj.{suffix}" in model_state
                and f"{prefix}.q_proj.{suffix}" not in original_state
            ):
                fused_prefixes.add(prefix)

    for prefix in fused_prefixes:
        for suffix in ("weight", "bias"):
            fused_k = f"{prefix}.qkv_proj.{suffix}"
            if fused_k not in original_state:
                continue
            tensor = original_state[fused_k]
            if tensor.shape[0] % 3 != 0:
                continue
            q, k, v = tensor.chunk(3, dim=0)
            for proj, part in (("q_proj", q), ("k_proj", k), ("v_proj", v)):
                split_k = f"{prefix}.{proj}.{suffix}"
                if split_k in model_state and split_k not in original_state:
                    fused_extra[split_k] = part
                    migrated_count += 1
    if migrated_count:
        print(f"[{label}] Migrated {migrated_count} fused qkv_proj keys -> separate q/k/v")
    return {**original_state, **extra, **fused_extra}


def _normalize_orig_mod_prefix(ckpt_state: dict, *, model_state: dict) -> dict:
    """Add/remove torch.compile's ``_orig_mod.`` prefix so a checkpoint saved
    under one wrap-state loads under either."""
    ckpt_has_prefix = any(k.startswith("_orig_mod.") for k in ckpt_state)
    model_has_prefix = any(k.startswith("_orig_mod.") for k in model_state)
    if ckpt_has_prefix and not model_has_prefix:
        return {k.removeprefix("_orig_mod."): v for k, v in ckpt_state.items()}
    if model_has_prefix and not ckpt_has_prefix:
        return {f"_orig_mod.{k}": v for k, v in ckpt_state.items()}
    return ckpt_state


# Derived from the canonical plane counts so a future extra-feature version
# can't leave these literals stale (see encoding/features.py).
_V1_INPUT_PLANES = input_plane_count(EXTRA_FEATURES_V1)            # 146 = 112 LC0 + 34 v1 extra
_V2_EXTRA_DELTA = input_plane_count(EXTRA_FEATURES_V2_THREATS) - _V1_INPUT_PLANES  # 29


def _pad_v1_input_columns(value: torch.Tensor, target_shape: torch.Size) -> torch.Tensor | None:
    """Insert 29 zero input columns at index 146 if the shapes match the
    v1 -> v2_threats migration pattern; return None otherwise.

    The new planes sit at indices [146:175] (any appended channels like arc
    position encodings come after the plane block), so the tensor is split
    there. Zeros are exact: zero weights make the new planes no-ops, and zero
    AdamW moments are the exact continuation for zero-initialized weights.
    """
    if value.shape == target_shape or value.ndim != len(target_shape):
        return None
    diff_dims = [d for d in range(value.ndim) if value.shape[d] != target_shape[d]]
    if len(diff_dims) != 1:
        return None
    d = diff_dims[0]
    if target_shape[d] - value.shape[d] != _V2_EXTRA_DELTA or value.shape[d] < _V1_INPUT_PLANES:
        return None
    pad_shape = list(value.shape)
    pad_shape[d] = _V2_EXTRA_DELTA
    head = value.narrow(d, 0, _V1_INPUT_PLANES)
    tail = value.narrow(d, _V1_INPUT_PLANES, value.shape[d] - _V1_INPUT_PLANES)
    return torch.cat(
        [head, torch.zeros(pad_shape, dtype=value.dtype, device=value.device), tail],
        dim=d,
    )


def _migrate_input_plane_columns(
    ckpt_state: dict, *, model_state: dict, label: str,
) -> dict:
    """Zero-init the v2_threats input columns when warm-starting from v1.

    A v1 checkpoint's input projection has 146 input channels; a v2_threats
    model has 175 — see _pad_v1_input_columns. The warm-started model is
    bit-identical to the v1 model at step 0.
    """
    out = dict(ckpt_state)
    migrated = 0
    for k, mv in model_state.items():
        cv = out.get(k)
        if cv is None or not torch.is_tensor(cv):
            continue
        padded = _pad_v1_input_columns(cv, mv.shape)
        if padded is not None:
            out[k] = padded
            migrated += 1
    if migrated:
        print(
            f"[{label}] Zero-initialized {_V2_EXTRA_DELTA} v2_threats input "
            f"columns on {migrated} tensor(s) (v1 -> v2 warm start)"
        )
    return out


def migrate_optimizer_input_plane_state(optimizer: torch.optim.Optimizer) -> int:
    """Zero-pad per-parameter optimizer state after a v1 -> v2 warm start.

    ``Optimizer.load_state_dict`` restores moment tensors by parameter order
    without shape validation, so a v1 checkpoint's exp_avg/exp_avg_sq for the
    input projection silently keeps 146 columns under a 175-column parameter
    and crashes at the first ``step()``. Zero moments are the exact AdamW
    continuation for the zero-initialized new weight columns.

    Only tensors matching the v1 -> v2 pattern are touched — optimizers with
    legitimately param-shape-mismatched state (factored preconditioners)
    pass through untouched. Returns the number of migrated tensors.
    """
    migrated = 0
    for group in optimizer.param_groups:
        for param in group["params"]:
            state = optimizer.state.get(param)
            if not state:
                continue
            for key, value in list(state.items()):
                if not torch.is_tensor(value):
                    continue
                padded = _pad_v1_input_columns(value, param.shape)
                if padded is not None:
                    state[key] = padded
                    migrated += 1
    return migrated


def reset_mismatched_optimizer_state(
    optimizer: torch.optim.Optimizer,
    *,
    param_names: dict[int, str] | None = None,
) -> list[str]:
    """Drop per-parameter optimizer state that no longer fits its parameter.

    ⚑ THE GENERAL CASE of the bug ``migrate_optimizer_input_plane_state``
    handles ONE instance of. ``Optimizer.load_state_dict`` restores moment
    tensors by parameter INDEX with no shape validation, and ``Trainer.load``
    only reaches its reinitialise-everything fallback when the param COUNT
    differs. So any warm start that changes a tensor's SHAPE while keeping the
    count — a config-owned encoding key such as ``aux_policy_head_dim``, which
    re-widens ``policy_soft``/``policy_sf`` ``q``/``k`` — loads "successfully",
    leaves a donor-shaped moment under a differently-shaped parameter, and
    crashes at the FIRST ``opt.step()``, outside every ``except`` that could
    have recovered.

    A state tensor is treated as stale when it has the same rank as its
    parameter but a different shape; that is the shape a moment/momentum buffer
    has, and it deliberately does NOT match rank-0 step counters or the
    factored row/column statistics of an Adafactor-style optimizer (different
    rank), nor SOAP's preconditioner LISTS (not tensors at all).

    The WHOLE per-parameter state entry is cleared, not just the offending
    tensor: optimizers decide whether to initialise by ``len(state) == 0``
    (torch's AdamW) or by probing one key (``AuroraWithAuxAdam``: the Aurora
    matrix group keeps ``momentum_buffer`` only, the AdamW aux groups keep
    ``exp_avg``/``exp_avg_sq``/``step``), so a partial clear either leaves a
    stale sibling in place or raises a ``KeyError``. Clearing restarts that
    parameter at zero moments and step 0 — the correct continuation for weights
    the tolerant loader has just re-initialised anyway.

    Returns one human-readable description per reset parameter, so the caller
    can LOG what it dropped. Silence is how this class of bug survives.
    """
    names = param_names or {}
    dropped: list[str] = []
    for group in optimizer.param_groups:
        for param in group["params"]:
            state = optimizer.state.get(param)
            if not state:
                continue
            stale = [
                f"{key}{tuple(value.shape)}"
                for key, value in state.items()
                if torch.is_tensor(value)
                and value.dim() == param.dim()
                and tuple(value.shape) != tuple(param.shape)
            ]
            if not stale:
                continue
            name = names.get(id(param), "<unnamed>")
            dropped.append(
                f"{name} {tuple(param.shape)} <- stale {', '.join(sorted(stale))}"
            )
            state.clear()
    return dropped


def _filter_shape_mismatches(ckpt_state: dict, model_state: dict) -> tuple[dict, list[str]]:
    """Drop keys whose checkpoint shape differs from the model. Returns (filtered, skipped)."""
    filtered: dict = {}
    skipped: list[str] = []
    for k, v in ckpt_state.items():
        if k in model_state and v.shape != model_state[k].shape:
            skipped.append(k)
        else:
            filtered[k] = v
    return filtered, skipped


@dataclass(frozen=True)
class TolerantLoadReport:
    """What ``load_state_dict_tolerant`` did, after its migrations.

    ``missing`` and ``shape_skipped`` name model tensors left at their fresh
    initialisation; ``unexpected`` names checkpoint tensors the model ignored.
    """

    shape_skipped: tuple[str, ...]
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    compile_prefix_normalized: bool


def declares_tied_arch(arch: object) -> bool:
    """Detect tied metadata, including a damaged or incomplete spec."""
    return isinstance(arch, dict) and (
        arch.get("_schema_version") == TIED_PASS_SCHEMA_VERSION or any(k in arch for k in _LOOP_KEYS)
    )


def check_loop_arch(arch: object, target: ModelConfig | torch.nn.Module) -> None:
    """Refuse a checkpoint of another extension than the model's.

    Gate shapes identify the number of visits, but not which blocks are revisited; and a control arm's blanked board
    changes no key at all.
    """
    if not isinstance(arch, dict):
        return  # no embedded architecture, e.g. a bare state dict
    cfg = getattr(target, "cfg", None) if isinstance(target, torch.nn.Module) else target
    saved, built = TrunkParts.from_payload(arch.get("trunk_parts")), trunk_parts_of(cfg)
    if saved != built:
        raise ValueError(f"trunk_parts mismatch: the checkpoint was trained with {saved}, the model has {built}")
    tied = isinstance(cfg, (TiedPassModelConfig, TiedPassTransformerConfig))
    if not tied and not declares_tied_arch(arch):
        return
    if not tied or arch.get("_schema_version") != TIED_PASS_SCHEMA_VERSION or any(
        type(arch.get(k)) is not int or arch[k] != getattr(cfg, k) for k in _LOOP_KEYS
    ):
        raise ValueError("tied segment mismatch between checkpoint architecture and model")


def check_loop_gates(source: dict, target: dict) -> None:
    """Refuse silent changes in effective depth, or in the trunk's parts, before copying any weights."""
    def gates(state: dict) -> dict:
        return {k: v.shape for k, v in state.items() if k.rsplit(".", 1)[-1] == "loop_gates"}

    if gates(source) != gates(target):
        raise ValueError("loop_gates mismatch: a tied segment requires matching model and checkpoint topology")

    def part_keys(state: dict) -> set[tuple[str, tuple[int, ...]]]:
        # Two forms of the links have tables of the same names: there the shape tells them apart.
        names = {k: k.removeprefix("_orig_mod.") for k in state if is_trunk_part_key(k)}
        return {(name, tuple(state[k].shape) if name.startswith("pair_links.") else ()) for k, name in names.items()}

    only_one = sorted({name for name, _ in part_keys(source) ^ part_keys(target)})
    if only_one:
        raise ValueError(f"trunk_parts mismatch: checkpoint and model differ in {only_one[:4]} ({len(only_one)} keys)")


def load_state_dict_tolerant(
    model: torch.nn.Module,
    ckpt_state: dict,
    *,
    label: str = "checkpoint",
    require_complete: bool = False,
) -> TolerantLoadReport:
    """Load checkpoint into *model*, tolerating shape and key mismatches.

    A tied segment requires matching loop_gates keys and shapes before
    any copy. Any other key whose shape differs between checkpoint and model is
    dropped (model keeps its freshly-initialised weights for that layer).
    Missing and unexpected keys are logged but not fatal, allowing
    architecture changes (new layers, renamed modules) to load gracefully.

    With ``require_complete=True`` any drop at all (shape skip, missing or
    unexpected key, after the compile-prefix/qkv/plane migrations) raises
    instead. Use this when the model was reconstructed from the checkpoint's
    own ``arch`` payload, where the load must be exact and a partially
    random-init model would silently corrupt whatever consumes it.
    """
    model_state = model.state_dict()
    raw_keys = set(ckpt_state)
    ckpt_state = _normalize_orig_mod_prefix(ckpt_state, model_state=model_state)
    prefix_normalized = set(ckpt_state) != raw_keys
    check_loop_gates(ckpt_state, model_state)
    ckpt_state = _migrate_qkv_keys(ckpt_state, model_state=model_state, label=label)
    ckpt_state = _migrate_input_plane_columns(ckpt_state, model_state=model_state, label=label)
    filtered, skipped = _filter_shape_mismatches(ckpt_state, model_state)

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    # Declared, so nothing keeps serving this model's outputs from before the load (the cross-ply leaf
    # cache reads the weights generation into its identity of the network).
    from chess_anti_engine.weights_generation import weights_changed

    weights_changed(model)

    if require_complete and (skipped or missing or unexpected):
        raise RuntimeError(
            f"[{label}] Incomplete state-dict load with require_complete=True: "
            f"shape_skipped={skipped}, missing={missing}, unexpected={unexpected}. "
            f"The model config claims to match this checkpoint exactly, so any "
            f"drop means a partially fresh-initialized model."
        )

    # Catastrophic-load detector: if essentially nothing loaded, bail loudly.
    # Trainer would otherwise silently fall back to fresh-init weights and
    # then publish them to selfplay workers, destroying the model. Threshold
    # is generous (50%): partial loads with arch drift are still allowed,
    # but "0/192 keys loaded" gets caught.
    n_expected = len(model_state)
    n_loaded = n_expected - len(missing)
    if n_expected > 0 and n_loaded < max(1, n_expected // 2):
        raise RuntimeError(
            f"[{label}] Catastrophic state-dict load: only {n_loaded}/{n_expected} "
            f"parameters loaded from checkpoint. This usually indicates a key-prefix "
            f"mismatch (e.g. saving under torch.compile then loading without it). "
            f"Refusing to continue with a fresh-initialized model. "
            f"Sample missing keys: {missing[:5]}, sample unexpected: {unexpected[:5]}"
        )
    if skipped or missing or unexpected:
        print(f"[{label}] Tolerant load — shape_skipped={skipped}, "
              f"missing={missing}, unexpected={unexpected}")
    return TolerantLoadReport(
        shape_skipped=tuple(skipped), missing=tuple(missing), unexpected=tuple(unexpected),
        compile_prefix_normalized=prefix_normalized,
    )
