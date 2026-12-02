"""A boolean yaml key must hold a YAML boolean.

The trial and the distributed runtime read many keys with a bare
``bool(config.get(key))``. A quoted ``"false"`` (or ``"no"``, or ``0.0`` typed
as a string) is truthy there, so it would silently turn a data- or
topology-affecting feature ON. ``flatten_run_config_defaults`` refuses any
non-boolean value for a key in ``_RUN_BOOLEAN_KEYS``:

* at launch, the run refuses to start (fatal, like an unknown key);
* on a mid-run reload, the WHOLE reload is rejected and the previous config
  stays in force (``_reload_yaml_into_config`` catches the ValueError and logs
  ``YAML reload failed``); the trial keeps running.
"""
from __future__ import annotations

import ast
import dataclasses
import functools
import re
import sys
from pathlib import Path

import pytest
import yaml

from chess_anti_engine.tune.trainable_config_ops import _reload_yaml_into_config
from chess_anti_engine.utils.config_yaml import (
    _FLAT_ALLOWLIST,
    _RUN_BOOLEAN_KEYS,
    flatten_run_config_defaults,
    load_yaml_file,
)

_REPO = Path(__file__).resolve().parents[1]

# Spelled out, not derived: these were read with bare bool() and accepted any
# value until this change. A parametrize over the module set would go vacuous
# the moment a key is dropped from it.
_ADDED = (
    "bootstrap_reinit_volatility_heads", "distributed_async_test_eval",
    "distributed_inference_use_compile", "distributed_pause_selfplay_during_training",
    "distributed_prefetch_shards", "gumbel_root_full_width",
    "gumbel_target_untempered_prior", "rebuild_sf_targets", "replay_upgrade_v1_planes",
    "require_worker_lease", "selfplay_resume_inflight_games",
    "sf_refute_full_node_moves", "sf_refute_record_opp_rows", "sf_wdl_use_cp_logistic",
    "syzygy_adjudicate", "syzygy_in_search", "syzygy_rescore_policy",
    "use_adjusted_wdl_target", "worker_self_register",
    # Outside tune/: train/trainer.py builds TrainerConfig from the trial config.
    "rebuild_categorical_target", "sf_policy_sparse_ce",
)

_BARE_BOOL_READ = (
    re.compile(r'bool\(\s*[\w.]+?\.get\(\s*["\']([a-z_0-9]+)["\']'),
    re.compile(r'bool\(\s*[\w.]+?\[\s*["\']([a-z_0-9]+)["\']\s*\]'),
)


def _scanned_files() -> list[Path]:
    """Every module that could read the flattened trial config.

    The trial config dict travels through tune/, train/, selfplay/, replay/,
    the distributed runtime and run.py, and scripts re-read it; rather than
    guess which modules hold it, scan ALL of them and scope by KEY: a bare
    ``bool()`` read of a flattened trial-config key (``_FLAT_ALLOWLIST``) whose
    value is boolean (or unset) in the schema defaults and every shipped yaml
    (``_unchecked``). A key that is non-boolean anywhere is never a candidate.
    """
    return [
        *sorted((_REPO / "chess_anti_engine").rglob("*.py")),
        *sorted((_REPO / "scripts").rglob("*.py")),
    ]


def _bare_bool_reads() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in _scanned_files():
        src = path.read_text(encoding="utf-8")
        for pattern in _BARE_BOOL_READ:
            for key in pattern.findall(src):
                found.setdefault(key, set()).add(str(path.relative_to(_REPO)))
    return found


def test_the_scan_covers_every_trial_config_reader() -> None:
    names = {str(p.relative_to(_REPO)) for p in _scanned_files()}
    for module in (
        "chess_anti_engine/run.py", "chess_anti_engine/train/trainer.py",
        "chess_anti_engine/tune/trainable.py",
    ):
        assert module in names
    for package in ("train", "selfplay", "replay", "tune"):
        assert any(n.startswith(f"chess_anti_engine/{package}/") for n in names), package
    reads = _bare_bool_reads()
    # The two reads the first scan (tune/ + run.py only) missed.
    assert "chess_anti_engine/train/trainer.py" in reads["rebuild_categorical_target"]
    assert "chess_anti_engine/train/trainer.py" in reads["sf_policy_sparse_ce"]


_SHIPPED_YAMLS = tuple(sorted((_REPO / "configs").rglob("*.yaml")))

# Sites that read a trial-config key NAME with bare bool() from a dict that is
# NOT the trial config, as ``"<repo-relative file>:<key>"``. Reviewed in the
# diff: each entry is a claim that the dict at that site never holds yaml.
_SCAN_EXEMPT: frozenset[str] = frozenset()


@functools.cache
def _known_values() -> dict[str, tuple[object, ...]]:
    """Every value a trial-config key takes in the schema defaults
    (``TrialConfig``) and in every shipped yaml (``configs/**``, which includes
    the live-yaml snapshot ``configs/snapshots/live_*.yaml``)."""
    from chess_anti_engine.tune.trial_config import TrialConfig

    seen: dict[str, list[object]] = {}
    for f in dataclasses.fields(TrialConfig):
        if f.default is not dataclasses.MISSING:
            seen.setdefault(f.name, []).append(f.default)
    for path in _SHIPPED_YAMLS:
        for key, value in flatten_run_config_defaults(load_yaml_file(str(path))).items():
            seen.setdefault(key, []).append(value)
    return {k: tuple(v) for k, v in seen.items()}


def _boolean_everywhere(key: str) -> bool:
    """True when every known value of ``key`` is a bool or unset. A key that is
    non-boolean ANYWHERE (``device``, ``seed``) is never a candidate: adding it
    to ``_RUN_BOOLEAN_KEYS`` would make that config refuse to load."""
    return all(v is None or isinstance(v, bool) for v in _known_values().get(key, ()))


def _unchecked(reads: dict[str, set[str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for key, files in reads.items():
        if key not in _FLAT_ALLOWLIST or key in _RUN_BOOLEAN_KEYS or not _boolean_everywhere(key):
            continue
        sites = sorted(f for f in files if f"{f}:{key}" not in _SCAN_EXEMPT)
        if sites:
            out[key] = sites
    return out


def test_every_bare_bool_read_of_a_yaml_key_is_type_checked() -> None:
    reads = _bare_bool_reads()
    assert "syzygy_adjudicate" in reads, "the scan itself found nothing"
    unchecked = _unchecked(reads)
    assert not unchecked, (
        f"bare bool() reads of boolean trial-config key names: {unchecked}. If the "
        "key is a trial-config boolean, add it to _RUN_BOOLEAN_KEYS; if the dict at "
        "that site is not the trial config, read it without bool() or add the site "
        "('file:key') to _SCAN_EXEMPT in this test."
    )


# --- truthiness reads that do not go through bool() ----------------------------
# `if cfg.get("k"):`, `not cfg.get("k")`, `cfg.get("k") or ...`, `x if cfg["k"]
# else y`: the same bug class as bare bool() -- a quoted "false" is truthy.


def _read_key(node: ast.AST) -> tuple[str, bool] | None:
    """``(key, has_bool_default)`` for ``<expr>.get("k"[, default])`` or
    ``<expr>["k"]``; None for anything else."""
    if (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get" and node.args
        and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
    ):
        default = node.args[1] if len(node.args) > 1 else None
        has_bool_default = isinstance(default, ast.Constant) and isinstance(default.value, bool)
        return node.args[0].value, has_bool_default
    if (
        isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return node.slice.value, False
    return None


def _boolean_contexts(tree: ast.AST) -> list[ast.AST]:
    """Every expression Python evaluates for its truth value."""
    out: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            out.append(node.test)
        elif isinstance(node, ast.BoolOp):
            out.extend(node.values)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            out.append(node.operand)
        elif isinstance(node, ast.comprehension):
            out.extend(node.ifs)
    return out


def _truthiness_reads(sources: dict[str, str] | None = None) -> dict[str, set[str]]:
    """``key -> {"file:line"}`` for keys read in a boolean context. A key counts
    only when it is POSITIVELY boolean (some shipped yaml or schema default sets
    it to a bool and none to anything else) or the read itself defaults to a
    bool (``cfg.get("k", False)``): a key with no known value and no bool default
    (paths, devices, dicts read as "is it set?") cannot be classified, and its
    truthiness test is usually the intended "present and non-empty".

    Known misses (the read is not syntactically in the truth test): a value
    assigned first and tested later (``x = cfg.get("k"); if x:``), a value
    passed to a helper that tests it (``_enabled(cfg.get("k"))``), and
    ``any(...)`` / ``all(...)`` over reads."""
    if sources is None:
        sources = {
            str(path.relative_to(_REPO)): path.read_text(encoding="utf-8")
            for path in _scanned_files()
        }
    found: dict[str, set[str]] = {}
    for name, src in sources.items():
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for expr in _boolean_contexts(tree):
            read = _read_key(expr)
            if read is None:
                continue
            key, has_bool_default = read
            values = [v for v in _known_values().get(key, ()) if v is not None]
            positively_boolean = bool(values) and all(isinstance(v, bool) for v in values)
            if positively_boolean or (has_bool_default and _boolean_everywhere(key)):
                found.setdefault(key, set()).add(f"{name}:{getattr(expr, 'lineno', 0)}")
    return found


def test_every_truthiness_read_of_a_boolean_key_is_type_checked() -> None:
    unchecked = _unchecked({
        key: {site.rsplit(":", 1)[0] for site in sites}
        for key, sites in _truthiness_reads().items()
    })
    assert not unchecked, (
        f"truthiness reads (if/not/and/or) of boolean trial-config keys: {unchecked}. "
        "If the key is a trial-config boolean, add it to _RUN_BOOLEAN_KEYS; if the "
        "dict is not the trial config, add the site ('file:key') to _SCAN_EXEMPT."
    )


@pytest.mark.parametrize("snippet", [
    'if cfg.get("syzygy_adjudicate"):\n    pass\n',
    'x = not cfg.get("syzygy_adjudicate")\n',
    'x = cfg.get("syzygy_adjudicate") or other\n',
    'x = a if cfg["syzygy_adjudicate"] else b\n',
    'x = [r for r in rows if cfg.get("syzygy_adjudicate", False)]\n',
    'assert cfg["syzygy_adjudicate"]\n',
])
def test_each_truthiness_form_is_found(snippet: str) -> None:
    reads = _truthiness_reads({"scripts/probe.py": snippet})
    assert set(reads) == {"syzygy_adjudicate"}


def test_a_truthiness_read_of_an_unchecked_boolean_key_fails_the_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chess_anti_engine.utils.config_yaml as cy

    monkeypatch.setattr(sys.modules[__name__], "_RUN_BOOLEAN_KEYS", cy._RUN_BOOLEAN_KEYS - {"syzygy_adjudicate"})
    reads = _truthiness_reads({"scripts/probe.py": 'if cfg.get("syzygy_adjudicate"):\n    pass\n'})
    assert _unchecked({k: {s.rsplit(":", 1)[0] for s in v} for k, v in reads.items()}) == {
        "syzygy_adjudicate": ["scripts/probe.py"],
    }


def test_a_bool_default_alone_classifies_an_otherwise_unknown_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no known value for the key, ``.get(k, <bool>)`` in a truth test is
    the only evidence it is boolean -- and it must be enough."""
    monkeypatch.setattr(sys.modules[__name__], "_known_values", lambda: {})
    assert set(_truthiness_reads({"scripts/probe.py": 'if cfg.get("resume", False):\n    pass\n'})) == {"resume"}
    assert _truthiness_reads({"scripts/probe.py": 'if cfg.get("resume"):\n    pass\n'}) == {}


@pytest.mark.parametrize("key", ["resume", "distributed_worker_auto_tune", "search_volatility_source"])
def test_keys_pinned_only_by_their_bool_default_reads_are_found(key: str) -> None:
    """These keys are read in the repo as ``.get(k, <bool>)`` in a truth test;
    the bool-default rule is what keeps them under the guard."""
    assert key in _truthiness_reads()
    assert key in _RUN_BOOLEAN_KEYS


@pytest.mark.parametrize("snippet", [
    'if cfg.get("device"):\n    pass\n',  # a string key: "is it set?"
    'if cfg.get("distributed_worker_device"):\n    pass\n',  # no known value, no bool default
    'x = cfg.get("syzygy_adjudicate") == "x"\n',  # a comparison, not a truth test
])
def test_non_boolean_or_non_truthiness_reads_are_not_found(snippet: str) -> None:
    assert _truthiness_reads({"scripts/probe.py": snippet}) == {}


@pytest.mark.parametrize(("site", "key"), [
    ("scripts/some_probe.py", "device"),  # bool(row.get("device")) on a result row
    ("scripts/some_probe.py", "seed"),  # bool(meta.get("seed")) on run metadata
])
def test_a_non_boolean_key_name_read_elsewhere_is_not_flagged(site: str, key: str) -> None:
    assert key in _FLAT_ALLOWLIST  # the name collides with a trial-config key...
    assert not _boolean_everywhere(key)  # ...whose shipped values are not booleans
    assert _unchecked({key: {site}}) == {}


def test_shipped_yaml_values_count_not_only_schema_defaults() -> None:
    """``sf_pid_min_nodes`` has no TrialConfig field; only the shipped yamls
    (the live snapshot among them) show it is an integer, so only they keep a
    ``bool(cfg.get("sf_pid_min_nodes"))`` site from being flagged."""
    import dataclasses as dc

    from chess_anti_engine.tune.trial_config import TrialConfig

    assert "sf_pid_min_nodes" not in {f.name for f in dc.fields(TrialConfig)}
    assert not _boolean_everywhere("sf_pid_min_nodes")
    assert _unchecked({"sf_pid_min_nodes": {"scripts/x.py"}}) == {}


def test_a_boolean_key_read_is_flagged_unless_its_site_is_exempt(monkeypatch: pytest.MonkeyPatch) -> None:
    import chess_anti_engine.utils.config_yaml as cy

    key = "syzygy_adjudicate"
    monkeypatch.setattr(sys.modules[__name__], "_RUN_BOOLEAN_KEYS", cy._RUN_BOOLEAN_KEYS - {key})
    assert _unchecked({key: {"scripts/x.py"}}) == {key: ["scripts/x.py"]}
    monkeypatch.setattr(sys.modules[__name__], "_SCAN_EXEMPT", frozenset({f"scripts/x.py:{key}"}))
    assert _unchecked({key: {"scripts/x.py"}}) == {}


def test_every_boolean_key_is_boolean_in_every_shipped_config() -> None:
    """A key added to _RUN_BOOLEAN_KEYS that some shipped yaml (or the schema
    default) sets to a non-boolean fails HERE, before it can refuse a
    production config at launch."""
    import chess_anti_engine.utils.config_yaml as cy

    bad = {
        key: sorted({repr(v) for v in _known_values().get(key, ()) if v is not None and not isinstance(v, bool)})
        for key in cy._RUN_BOOLEAN_KEYS  # the live set, not this module's import
        if not _boolean_everywhere(key)
    }
    assert not bad, f"_RUN_BOOLEAN_KEYS entries with non-boolean shipped values: {bad}"


@pytest.mark.parametrize("bogus", ["device", "seed"])
def test_adding_a_non_boolean_key_to_the_set_fails_the_guard(
    monkeypatch: pytest.MonkeyPatch, bogus: str,
) -> None:
    import chess_anti_engine.utils.config_yaml as cy

    assert not _boolean_everywhere(bogus)
    monkeypatch.setattr(cy, "_RUN_BOOLEAN_KEYS", cy._RUN_BOOLEAN_KEYS | {bogus})
    with pytest.raises(AssertionError, match=bogus):
        test_every_boolean_key_is_boolean_in_every_shipped_config()


@pytest.mark.parametrize("path", _SHIPPED_YAMLS, ids=lambda p: str(p.relative_to(_REPO)))
def test_every_shipped_yaml_loads(path: Path) -> None:
    """Every shipped yaml, the live-yaml snapshot included, passes the loader."""
    flatten_run_config_defaults(load_yaml_file(str(path)))


@pytest.mark.parametrize("key", _ADDED)
@pytest.mark.parametrize("value", ["false", "no", "true", 0, 1])
def test_a_non_boolean_value_is_refused_at_load(key: str, value: object) -> None:
    assert key in _FLAT_ALLOWLIST
    with pytest.raises(ValueError, match=key):
        flatten_run_config_defaults({key: value})


@pytest.mark.parametrize("key", _ADDED)
@pytest.mark.parametrize("value", [True, False])
def test_a_real_boolean_is_accepted(key: str, value: bool) -> None:
    # The two companions other loader checks demand when these flags are on.
    companions = {
        "gumbel_target_untempered_prior": {"temperature": 0.0, "temperature_endgame": 0.0},
        "worker_self_register": {"worker_self_register_max_accounts": 10},
    }.get(key, {}) if value else {}
    assert flatten_run_config_defaults({key: value, **companions})[key] is value


def test_an_integer_for_a_boolean_key_names_the_fix() -> None:
    with pytest.raises(ValueError, match="use true/false, not 0/1"):
        flatten_run_config_defaults({"syzygy_adjudicate": 0})


def test_a_rejected_mid_run_reload_reaches_the_trainer_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """The trainer log is train.sh's stdout capture; the reload failure is printed
    there, not only sent to the logging module."""
    path = tmp_path / "live.yaml"
    path.write_text(yaml.safe_dump({"selfplay": {"syzygy_adjudicate": 1}}), encoding="utf-8")
    config: dict = {"syzygy_adjudicate": True}
    _reload_yaml_into_config(config, str(path), live_reload=True)
    out = capsys.readouterr().out
    assert "[trial] WARNING: YAML reload failed" in out
    assert "use true/false, not 0/1" in out
    assert "the previous config stays in force" in out
    assert config["syzygy_adjudicate"] is True


def test_a_broken_stdout_cannot_turn_a_rejected_reload_into_a_dead_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenStdout:
        def write(self, _text: str) -> int:
            raise BrokenPipeError("stdout pipe closed")

        def flush(self) -> None:
            raise BrokenPipeError("stdout pipe closed")

    path = tmp_path / "live.yaml"
    path.write_text(
        yaml.safe_dump({"stockfish": {"nodes": 9000}, "selfplay": {"syzygy_adjudicate": 1}}),
        encoding="utf-8",
    )
    config: dict = {"syzygy_adjudicate": True, "sf_nodes": 5000}
    monkeypatch.setattr(sys, "stdout", _BrokenStdout())
    _reload_yaml_into_config(config, str(path), live_reload=True)  # must not raise
    assert config == {"syzygy_adjudicate": True, "sf_nodes": 5000}  # whole reload rejected


def test_a_mid_run_reload_with_a_quoted_false_keeps_the_old_config(tmp_path: Path) -> None:
    path = tmp_path / "live.yaml"
    path.write_text(yaml.safe_dump({"selfplay": {"syzygy_adjudicate": True}}), encoding="utf-8")
    config: dict = {"syzygy_adjudicate": True, "sf_nodes": 5000}
    _reload_yaml_into_config(config, str(path), live_reload=True)
    assert config["syzygy_adjudicate"] is True

    path.write_text(
        yaml.safe_dump({"stockfish": {"nodes": 9000}, "selfplay": {"syzygy_adjudicate": "false"}}),
        encoding="utf-8",
    )
    _reload_yaml_into_config(config, str(path), live_reload=True)
    assert config["syzygy_adjudicate"] is True  # not the truthy string
    assert config["sf_nodes"] == 5000  # the whole reload was rejected, not one key
