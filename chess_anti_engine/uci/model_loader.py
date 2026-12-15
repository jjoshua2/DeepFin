"""Standalone checkpoint loader for the UCI engine.

Accepts either a ``trainer.pt`` file or a checkpoint directory containing
one. Reconstructs ``ModelConfig`` from the trial's ``params.json`` that
Ray Tune writes next to each trial's checkpoints, then calls
``build_model`` + ``load_state_dict_tolerant``.

No Trainer, no Ray — this path is deliberately minimal so it works in a
subprocess with nothing but the package importable.
"""
from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path

import torch

from chess_anti_engine.encoding.lc0 import LC0_HISTORY_LEGACY, normalize_lc0_history_encoding
from chess_anti_engine.model import (
    ARCH_SCHEMA_VERSION as ARCH_SCHEMA_VERSION,
    ModelConfig,
    TiedPassModelConfig,
    arch_version,
    build_model,
    check_loop_arch,
    load_state_dict_tolerant,
    model_config_type,
    normalize_embed_dim_by_layer,
    normalize_ffn_mult_by_layer,
)
from chess_anti_engine.utils.architecture import normalize_phase_piece_thresholds


def _resolve_trainer_pt(path: Path) -> Path:
    if path.is_file():
        return path
    if path.is_dir():
        candidate = path / "trainer.pt"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no trainer.pt at {path}")


def _find_params_json(trainer_pt: Path) -> Path | None:
    """Walk up from ``trainer.pt`` looking for a sibling ``params.json``.

    Only searches within the checkpoint's own ancestor chain — a params.json
    from a different training run would describe a different architecture,
    and ``load_state_dict_tolerant`` would then silently accept shape
    mismatches. New checkpoints should carry their architecture embedded
    under the ``arch`` key (see ``load_model_from_checkpoint``); this walk
    exists for the Ray trial layout
    ``<trial_dir>/{params.json, checkpoint_NNNN/trainer.pt}`` and a few
    nested salvage variants.
    """
    current = trainer_pt.parent
    for _ in range(6):
        candidate = current / "params.json"
        if candidate.is_file():
            return candidate
        if current.parent == current:  # filesystem root
            break
        current = current.parent
    return None


def _normalize_config_fields(d: dict) -> None:
    """Normalize the per-layer / threshold fields ``ModelConfig`` accepts, in place.

    The only logic shared by the tolerant ``_model_config_from_params`` and the
    strict ``_model_config_from_arch`` paths: their key-*filtering* philosophies
    deliberately differ, but both must normalize these three fields identically.
    """
    if "ffn_mult_by_layer" in d:
        d["ffn_mult_by_layer"] = normalize_ffn_mult_by_layer(
            d["ffn_mult_by_layer"],
            num_layers=int(d.get("num_layers", 6)),
        )
    if "embed_dim_by_layer" in d:
        d["embed_dim_by_layer"] = normalize_embed_dim_by_layer(
            d["embed_dim_by_layer"],
            num_layers=int(d.get("num_layers", 6)),
        )
    if "phase_piece_thresholds" in d:
        d["phase_piece_thresholds"] = normalize_phase_piece_thresholds(
            d["phase_piece_thresholds"]
        )


def _model_config_from_params(params: dict) -> ModelConfig:
    """Keep only the fields ``ModelConfig`` recognises.

    ``params.json`` is flat and contains many unrelated tune knobs. The
    overlap with ``ModelConfig`` is small and well-defined.
    """
    kind = str(params.get("model", "transformer"))
    config_type = model_config_type(params)
    valid = {f.name for f in fields(config_type)}
    filtered = {k: v for k, v in params.items() if k in valid}
    filtered.setdefault("kind", kind)
  # 'use_smolgen' is stored as the negation 'no_smolgen' in some trials.
    if "no_smolgen" in params and "use_smolgen" not in filtered:
        filtered["use_smolgen"] = not bool(params["no_smolgen"])
    _normalize_config_fields(filtered)
    return config_type(**filtered)


def model_config_from_arch(arch: dict) -> ModelConfig:
    """Strict construction from the embedded ``arch`` payload.

    Unlike ``_model_config_from_params`` (which filters unknown keys
    because it's fed a noisy superset from Ray Tune), this path refuses
    to default-past anything it doesn't understand. A newer checkpoint
    with a new ModelConfig field would otherwise silently build a
    defaulted model and then hide the mismatch behind the tolerant
    state-dict loader — exactly the silent-corruption failure mode the
    schema version is meant to catch.
    """
    if not isinstance(arch.get("_schema_version"), int):
        raise ValueError("embedded arch is missing an integer _schema_version")
    version = int(arch["_schema_version"])
    config_type = model_config_type(arch)
    supported = arch_version(config_type)
    if config_type is TiedPassModelConfig and version < supported:
        raise ValueError(f"tied passes require checkpoint arch schema v{supported}")
    if version > supported:
        raise ValueError(
            f"checkpoint arch schema v{version} is newer than this loader "
            f"(v{supported}); upgrade chess_anti_engine"
        )
    valid = {f.name for f in fields(config_type)}
    payload = {k: v for k, v in arch.items() if k != "_schema_version"}
    unknown = set(payload) - valid
    if unknown:
        raise ValueError(
            f"embedded arch has unknown keys {sorted(unknown)}; this loader "
            "does not recognise them and would silently default them away. "
            "Upgrade the package or re-save the checkpoint."
        )
    _normalize_config_fields(payload)
    return config_type(**payload)


def _history_encoding_from_mapping(mapping: dict | None) -> str | None:
    if not isinstance(mapping, dict) or "input_history_encoding" not in mapping:
        return None
    return normalize_lc0_history_encoding(mapping.get("input_history_encoding"))


def enable_search_heads_only(model: torch.nn.Module, *, volatility: bool) -> None:
    """Limit a dedicated search model to policy_own and wdl before building its evaluator.

    Volatility search substitutes zero when its head is missing. Never silently change
    that search. Training and models shared with other consumers must keep all heads.
    """
    if volatility:
        raise ValueError("--search-heads-only cannot serve a volatility search")
    if model.training or not hasattr(model, "_inference_only"):
        raise ValueError("--search-heads-only requires an eval-mode model supporting _inference_only")
    setattr(model, "_inference_only", True)
    if getattr(model, "_inference_only") is not True:
        raise ValueError("model did not enable --search-heads-only")


def load_model_from_checkpoint(
    path: str | Path,
    *,
    device: str = "cpu",
    model_config: ModelConfig | None = None,
    require_complete: bool | None = None,
) -> torch.nn.Module:
    """Load a trained ChessNet in eval mode.

    ``path`` may be a trainer.pt file or a checkpoint directory. Resolution
    order for the architecture (when ``model_config`` is not explicitly
    passed):
      1. ``ckpt["arch"]`` embedded by ``Trainer.save()``. Self-describing
         checkpoint; strict schema-version check.
      2. A ``params.json`` sibling / walked-up-from the checkpoint directory
         (Ray trial layout). Not scanned across unrelated training runs —
         that silently misloads on architecture drift.

    Raises if neither is available. ``load_state_dict_tolerant`` will
    otherwise accept shape-mismatched tensors silently, so we fail loud
    here rather than start a partly-random model.

    ``require_complete`` defaults to *auto*: True exactly when the architecture
    came from the checkpoint's own embedded ``arch``, which is the case
    ``load_state_dict_tolerant`` reserves it for — the model then claims to
    match the file exactly, so any dropped key is a partially fresh-initialised
    net rather than tolerable architecture drift. This is the eval/serving
    loader that both sides of ``scripts/arena_standard.py`` go through, and up
    to 50% of keys could previously vanish behind a single stdout line before
    the catastrophic-load guard fired (audit invariant L12). Pass
    ``require_complete=False`` to deliberately load a checkpoint into a
    different architecture; pass True to demand an exact load even off the
    ``params.json`` path.
    """
    trainer_pt = _resolve_trainer_pt(Path(path))
  # weights_only=True blocks arbitrary pickle execution — our trainer only
  # writes tensors + primitives (including the `arch` dict), so this stays
  # safe with no loss.
    ckpt = torch.load(trainer_pt, map_location=device, weights_only=True)
    params_path = _find_params_json(trainer_pt)
    params: dict | None = None
    explicit_model_config = model_config is not None

    def _load_params() -> dict | None:
        nonlocal params
        if params is None and params_path is not None:
            with params_path.open() as fh:
                params = json.load(fh)
        return params

    input_history_encoding = LC0_HISTORY_LEGACY
    arch_history_encoding: str | None = None
    if isinstance(ckpt, dict):
        arch_history_encoding = _history_encoding_from_mapping(ckpt.get("arch"))
        input_history_encoding = (
            _history_encoding_from_mapping(ckpt)
            or arch_history_encoding
            or input_history_encoding
        )

    arch_from_checkpoint = False
    if model_config is None:
        if isinstance(ckpt, dict) and isinstance(ckpt.get("arch"), dict):
            model_config = model_config_from_arch(ckpt["arch"])
            arch_from_checkpoint = True
        else:
            if params_path is None:
                raise FileNotFoundError(
                    f"{trainer_pt} has no embedded arch and no params.json "
                    "in its own directory tree. Re-save with the current "
                    "Trainer to embed the arch key, or pass model_config "
                    "explicitly."
                )
            params = _load_params()
            assert params is not None
            model_config = _model_config_from_params(params)

    params_history_encoding = None if explicit_model_config else _history_encoding_from_mapping(_load_params())
    input_history_encoding = normalize_lc0_history_encoding(
        arch_history_encoding
        or params_history_encoding
        or getattr(model_config, "input_history_encoding", input_history_encoding),
    )
    model_config = replace(model_config, input_history_encoding=input_history_encoding)

    if isinstance(ckpt, dict):
        check_loop_arch(ckpt.get("arch"), model_config)
    model = build_model(model_config)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    report = load_state_dict_tolerant(
        model,
        state,
        label="uci-load",
        require_complete=arch_from_checkpoint if require_complete is None else require_complete,
    )
    setattr(
        model,
        "input_history_encoding",
        model_config.input_history_encoding,
    )
  # What the tolerant load left uninitialised or migrated; `deepfin --selfcheck`
  # reads it rather than re-deriving the loader's migrations.
    setattr(model, "tolerant_load_report", report)
    model.to(device).eval()
    return model
