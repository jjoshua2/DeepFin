"""Small checkpoint/manifest contracts; no compilation, search or full chess model."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from chess_anti_engine.model import ARCH_SCHEMA_VERSION, ModelConfig
from native.bend_engine.neural_probe import checkpoint as cp
from native.bend_engine.neural_probe.backend import (
    CHECKPOINT_FORMAT, execution_spec, runtime_fingerprint, validate_target_runtime,
)
from native.bend_engine.neural_probe.checkpoint_probe import tolerances


def payload() -> dict:
    cfg = ModelConfig(kind='tiny', input_history_encoding='lc0_root', history_rep_fix=False)
    return {'arch': {'_schema_version': ARCH_SCHEMA_VERSION, **asdict(cfg)},
            'model': {'weight': torch.ones(2, 2), 'bias': torch.ones(2)}, 'step': 7}


def test_explicit_saved_weights_and_directory(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cp, 'build_model', lambda cfg: torch.nn.Linear(2, 2))
    data = payload()
    data['swa_model'] = {k: v * 2 for k, v in data['model'].items()}
    path = tmp_path / 'trainer.pt'
    torch.save(data, path)
    normal = cp.load_checkpoint(tmp_path)
    swa = cp.load_checkpoint(path, weights_key='swa_model')
    assert torch.equal(normal.model.state_dict()['weight'], torch.ones(2, 2))
    assert torch.equal(swa.model.state_dict()['weight'], torch.full((2, 2), 2.0))
    assert normal.identity['checkpoint_sha256'] == swa.identity['checkpoint_sha256']
    assert normal.identity['weights_key'] != swa.identity['weights_key']
    assert normal.identity['checkpoint_step'] == 7


@pytest.mark.parametrize('change', ['arch', 'schema', 'future', 'unknown', 'encoding', 'missing', 'extra', 'shape', 'nan', 'empty', 'swa'])
def test_strict_checkpoint_rejects_ambiguous_or_incomplete(monkeypatch, tmp_path: Path, change: str) -> None:
    monkeypatch.setattr(cp, 'build_model', lambda cfg: torch.nn.Linear(2, 2))
    data = payload()
    if change == 'arch':
        del data['arch']
    elif change == 'schema':
        data['arch']['_schema_version'] = True
    elif change == 'future':
        data['arch']['_schema_version'] = ARCH_SCHEMA_VERSION + 1
    elif change == 'unknown':
        data['arch']['unsupported_feature'] = True
    elif change == 'encoding':
        del data['arch']['input_history_encoding']
    elif change == 'missing':
        del data['model']['bias']
    elif change == 'extra':
        data['model']['unexpected'] = torch.zeros(1)
    elif change == 'shape':
        data['model']['weight'] = torch.ones(3, 3)
    elif change == 'nan':
        data['model']['weight'][0, 0] = float('nan')
    elif change == 'empty':
        data['model'] = {}
    path = tmp_path / 'trainer.pt'
    torch.save(data, path)
    with pytest.raises((ValueError, RuntimeError), match=r'arch|metadata|state|nonfinite|size|key'):
        cp.load_checkpoint(path, weights_key='swa_model' if change == 'swa' else 'model')


def test_conflicting_tied_weights_are_not_silently_overwritten(monkeypatch, tmp_path: Path) -> None:
    class Shared(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(2, 2)
            self.b = self.a
    monkeypatch.setattr(cp, 'build_model', lambda cfg: Shared())
    data = payload()
    data['model'] = {k: v.clone() for k, v in Shared().state_dict().items()}
    data['model']['b.weight'] += 1
    path = tmp_path / 'trainer.pt'
    torch.save(data, path)
    with pytest.raises(ValueError, match='alias/dtype conflict'):
        cp.load_checkpoint(path)


@pytest.mark.parametrize('name', ['policy', 'policy_own'])
def test_real_policy_alias_is_used_instead_of_auxiliary_heads(name: str) -> None:
    class Output(torch.nn.Module):
        def forward(self, x):
            return {name: x, 'policy_sf': -x, 'wdl': x + 1}
    p, w = cp.OutputTuple(Output())(torch.ones(1, 3))
    assert torch.equal(p, torch.ones(1, 3))
    assert torch.equal(w, torch.full((1, 3), 2.0))


def spec() -> dict[str, object]:
    return {'format': CHECKPOINT_FORMAT, 'device': 'cpu', 'dtype': 'float32',
            'device_index': 0, 'checkpoint_sha256': 'a' * 64, 'weights_key': 'model'}


@pytest.mark.parametrize(('key', 'value'), [('device', 'auto'), ('dtype', 'bfloat16'), ('device_index', -1),
                                          ('device_index', 1), ('device_index', True), ('checkpoint_sha256', 'x' * 64),
                                          ('checkpoint_sha256', None), ('weights_key', 'guess')])
def test_manifest_does_not_guess_execution_contract(key: str, value: object) -> None:
    data = spec()
    data[key] = value
    with pytest.raises(ValueError, match=r'contract|index|fingerprint|key'):
        execution_spec(data)


def test_old_and_explicit_device_contracts() -> None:
    assert execution_spec({'format': 'old'}) == ('cpu', 'float32', 0)
    assert execution_spec(spec()) == ('cpu', 'float32', 0)
    data = spec()
    data.update(device='cuda', dtype='bfloat16', device_index=1)
    assert execution_spec(data) == ('cuda', 'bfloat16', 1)


def test_cuda_never_falls_back_to_cpu(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='no CPU fallback'):
        cp.target('cuda', 0)
    with pytest.raises(ValueError, match='explicit predeclared'):
        tolerances('cuda', None, None)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -1])
def test_tolerances_are_validated(value: float) -> None:
    with pytest.raises(ValueError, match='finite and nonnegative'):
        tolerances('cpu', value, 0)


@pytest.mark.parametrize('batch', [1, 2, 4, 8, 16])
def test_group_limits_follow_package_bucket(batch: int) -> None:
    from native.bend_engine.neural_probe.batch_probe import group_limits
    limit, capacity = group_limits(batch, None)
    assert limit == batch
    assert batch <= capacity <= 16
    assert group_limits(batch, 1) == (1, capacity)


@pytest.mark.parametrize(('batch', 'rows'), [(3, None), (True, None), (1, 4), (4, 0), (4, True)])
def test_group_limits_reject_invalid_requests(batch: int, rows: int | None) -> None:
    from native.bend_engine.neural_probe.batch_probe import group_limits
    with pytest.raises(ValueError, match=r'group batch|row limit'):
        group_limits(batch, rows)


@pytest.mark.parametrize('alias', ['same', 'directory', 'hardlink', 'symlink'])
def test_report_cannot_overwrite_checkpoint(tmp_path: Path, alias: str) -> None:
    from native.bend_engine.neural_probe.checkpoint_probe import validate_report_destination
    checkpoint = tmp_path / 'trainer.pt'
    checkpoint.write_bytes(b'preserve checkpoint')
    report = checkpoint
    source = tmp_path if alias == 'directory' else checkpoint
    if alias in ('hardlink', 'symlink'):
        report = tmp_path / 'report.json'
        if alias == 'hardlink':
            report.hardlink_to(checkpoint)
        else:
            report.symlink_to(checkpoint)
    with pytest.raises(ValueError, match='must differ'):
        validate_report_destination(report, source)
    assert checkpoint.read_bytes() == b'preserve checkpoint'
    validate_report_destination(tmp_path / 'different.json', source)


@pytest.mark.parametrize('change', ['missing_arch', 'missing_resolved', 'history', 'features',
                                   'repfix_type', 'policy', 'topology', 'unknown', 'schema'])
def test_checkpoint_package_rejects_conflicting_metadata_before_execution(
    tmp_path: Path, change: str,
) -> None:
    from native.bend_engine.neural_probe.backend import package_manifest
    path = tmp_path / 'unused.pt2'
    path.write_bytes(b'not executable; metadata validation must not load it')
    arch = payload()['arch']
    cfg = cp.model_config_from_arch(arch)
    resolved = asdict(cfg)
    data = {**spec(), 'arch': arch, 'resolved_model_config': resolved,
            'torch_version': str(torch.__version__),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'channels': 175, 'batch': 1, 'policy_width': 1858, 'row_independent': True,
            **runtime_fingerprint('cpu', 0),
            **asdict(cp.Encoding(cfg.input_history_encoding, cfg.input_extra_features, cfg.history_rep_fix))}
    sidecar = path.with_suffix('.json')
    sidecar.write_text(json.dumps(data))
    assert package_manifest(path)[1].channels == 175
    if change == 'missing_arch':
        del data['arch']
    elif change == 'missing_resolved':
        del data['resolved_model_config']
    elif change == 'history':
        data['input_history_encoding'] = 'lc0_root_legacy_meta'
    elif change == 'features':
        data['input_extra_features'] = 'v1'
        data['channels'] = 146
    elif change == 'repfix_type':
        arch['history_rep_fix'] = 0
    elif change == 'policy':
        resolved['policy_encoding'] = 'not_compact'
    elif change == 'topology':
        resolved['num_layers'] += 1
    elif change == 'unknown':
        arch['unknown_architecture_field'] = True
    else:
        arch['_schema_version'] = True
    sidecar.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=r'architecture|configuration|encoding|schema|unknown'):
        package_manifest(path)


def test_noncompact_checkpoint_is_rejected_before_model_allocation(monkeypatch, tmp_path: Path) -> None:
    data = payload()
    data['arch']['policy_encoding'] = 'lc0_4672'
    path = tmp_path / 'trainer.pt'
    torch.save(data, path)
    def unexpected(_cfg):
        raise AssertionError('must not allocate unsupported model')
    monkeypatch.setattr(cp, 'build_model', unexpected)
    with pytest.raises(ValueError, match='policy encoding'):
        cp.load_checkpoint(path)


def test_in_place_checkpoint_change_is_rejected(monkeypatch, tmp_path: Path) -> None:
    # Retain the useful mutation control from the alternative #780 implementation.
    path = tmp_path / 'trainer.pt'
    torch.save(payload(), path)
    real_load = torch.load
    def changing(*args, **kwargs):
        result = real_load(*args, **kwargs)
        with path.open('ab') as stream:
            stream.write(b'changed during load')
        return result
    monkeypatch.setattr(torch, 'load', changing)
    with pytest.raises(ValueError, match='changed while loading'):
        cp.load_checkpoint(path)


def test_atomic_checkpoint_replacement_cannot_mix_identity_and_weights(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / 'trainer.pt'
    torch.save(payload(), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    replacement = tmp_path / 'replacement.pt'
    updated = payload()
    updated['model']['weight'] *= 2
    torch.save(updated, replacement)
    real_load = torch.load
    def replacing(*args, **kwargs):
        result = real_load(*args, **kwargs)
        replacement.replace(path)
        return result
    monkeypatch.setattr(torch, 'load', replacing)
    monkeypatch.setattr(cp, 'build_model', lambda cfg: torch.nn.Linear(2, 2))
    loaded = cp.load_checkpoint(path)
    assert loaded.identity['checkpoint_sha256'] == digest
    assert torch.equal(loaded.model.state_dict()['weight'], torch.ones(2, 2))
    assert hashlib.sha256(path.read_bytes()).hexdigest() != digest


# ---------------------------------------------------------------------------
# #808 (from #780): target-runtime fingerprints and native-vs-Python package
# parity on full padded batches. Both are checked BEFORE / DURING native use,
# never inferred from a package hash.
# ---------------------------------------------------------------------------


class _FakeNet(torch.nn.Module):
    def forward(self, x):
        b = x.shape[0]
        return {'policy': x.new_zeros(b, 1858), 'wdl': x.new_zeros(b, 3)}


def _export_fixture(monkeypatch, tmp_path: Path) -> Path:
    """Drive the REAL export_checkpoint with compilation stubbed out, so the
    sidecar it writes is the one under test (no hand-built manifest)."""
    import native.bend_engine.aoti_probe.build_test_package as build_pkg
    import torch._inductor
    monkeypatch.setattr(build_pkg, '_resolve_package_cxx', lambda: 'c++')
    monkeypatch.setattr(torch.export, 'export', lambda module, args: None)
    monkeypatch.setattr(torch._inductor, 'aoti_compile_and_package',
                        lambda graph, package_path: Path(package_path).write_bytes(b'stub package'))
    arch = payload()['arch']
    cfg = cp.model_config_from_arch(arch)
    encoding = cp.Encoding(cfg.input_history_encoding, cfg.input_extra_features, cfg.history_rep_fix)
    identity: dict[str, object] = {'checkpoint_sha256': 'a' * 64, 'checkpoint_name': 'trainer.pt', 'weights_key': 'model',
                'weights': 'fixture', 'arch': arch, 'resolved_model_config': asdict(cfg),
                'parameter_count': 0}
    package = tmp_path / 'checkpoint.pt2'
    cp.export_checkpoint(cp.LoadedCheckpoint(_FakeNet(), encoding, identity), package, batch=4)
    return package


def test_export_records_the_runtime_fingerprint_and_round_trips(monkeypatch, tmp_path: Path) -> None:
    from native.bend_engine.neural_probe.backend import package_manifest
    package = _export_fixture(monkeypatch, tmp_path)
    sidecar = json.loads(package.with_suffix('.json').read_text())
    assert {k: sidecar[k] for k in ('torch_cuda', 'cxx11_abi', 'cuda_capability')} == runtime_fingerprint('cpu', 0)
    assert sidecar['cuda_capability'] is None
    package_manifest(package)  # the exporter's own output is accepted
    sidecar['cxx11_abi'] = not sidecar['cxx11_abi']
    package.with_suffix('.json').write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match='C\\+\\+ ABI mismatch'):
        package_manifest(package)


@pytest.mark.parametrize('key', ['torch_cuda', 'cxx11_abi', 'cuda_capability'])
def test_v3_package_without_a_runtime_fingerprint_is_refused(key: str) -> None:
    data = {**spec(), **runtime_fingerprint('cpu', 0)}
    del data[key]
    with pytest.raises(ValueError, match='lacks target-runtime fingerprint'):
        validate_target_runtime(data)


@pytest.mark.parametrize(('key', 'value', 'match'), [
    ('cxx11_abi', 'flip', 'C\\+\\+ ABI mismatch'),
    ('cxx11_abi', 1, 'C\\+\\+ ABI mismatch'),
    ('cuda_capability', [8, 9], 'must not declare a CUDA capability'),
])
def test_cpu_package_runtime_mismatch_is_refused(key: str, value: object, match: str) -> None:
    data = {**spec(), **runtime_fingerprint('cpu', 0)}
    data[key] = (not data[key]) if value == 'flip' else value
    with pytest.raises(ValueError, match=match):
        validate_target_runtime(data)


def test_cpu_package_does_not_require_a_matching_cuda_build() -> None:
    """CPU packages link no CUDA code; the exact torch_version already pins
    the local build tag. Only the C++ ABI is a CPU compatibility fact."""
    data = {**spec(), **runtime_fingerprint('cpu', 0), 'torch_cuda': 'some-other-build'}
    validate_target_runtime(data)


def _fake_gpu(monkeypatch, capability=(12, 0), cuda='12.8') -> dict[str, object]:
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda index=None: capability)
    monkeypatch.setattr(torch.version, 'cuda', cuda)
    data = spec()
    data.update(device='cuda', dtype='bfloat16', device_index=0)
    return data


@pytest.mark.parametrize(('key', 'value', 'match'), [
    (None, None, None),
    ('torch_cuda', '12.4', 'CUDA toolkit mismatch'),
    ('cuda_capability', [8, 9], 'capability mismatch'),
    ('cuda_capability', None, 'capability mismatch'),
])
def test_cuda_package_requires_its_toolkit_and_gpu_capability(
    monkeypatch, key: str | None, value: object, match: str | None,
) -> None:
    data = _fake_gpu(monkeypatch)
    data.update(runtime_fingerprint('cuda', 0))
    assert data['cuda_capability'] == [12, 0]
    assert data['torch_cuda'] == '12.8'
    if key is None:
        validate_target_runtime(data)
        return
    data[key] = value
    with pytest.raises(ValueError, match=match):
        validate_target_runtime(data)


def test_cuda_package_on_a_host_without_that_gpu_is_refused_not_run(monkeypatch) -> None:
    data = _fake_gpu(monkeypatch)
    data.update(runtime_fingerprint('cuda', 0))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(ValueError, match=r'target mismatch.*no CPU fallback'):
        validate_target_runtime(data)


def test_legacy_batched_cpu_packages_keep_their_behaviour(tmp_path: Path) -> None:
    """v1/v2 CPU manifests never carried runtime fields and are not refused."""
    from native.bend_engine.neural_probe.backend import BATCH_FORMAT, package_manifest
    path = tmp_path / 'legacy.pt2'
    path.write_bytes(b'legacy')
    path.with_suffix('.json').write_text(json.dumps({
        'format': BATCH_FORMAT, 'batch': 4, 'row_independent': True, 'policy_width': 1858,
        'torch_version': str(torch.__version__), 'sha256': hashlib.sha256(b'legacy').hexdigest(),
        'input_history_encoding': 'lc0_root', 'input_extra_features': 'v2_threats',
        'history_rep_fix': False, 'channels': 175}))
    assert package_manifest(path)[0]['format'] == BATCH_FORMAT


def _padded_batch() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(808)
    x = np.zeros((4, 175, 8, 8), dtype=np.float32)
    x[:2] = rng.standard_normal((2, 175, 8, 8))  # two real rows, two zero-padded
    policy = rng.standard_normal((4, 1858)).astype(np.float32)
    wdl = rng.standard_normal((4, 3)).astype(np.float32)
    return x, policy, wdl


def test_package_parity_accepts_identical_full_batches() -> None:
    from native.bend_engine.neural_probe.batch_probe import assert_package_parity
    x, policy, wdl = _padded_batch()
    seen = []
    def reference(arg):
        seen.append(arg)
        return policy.copy(), wdl.copy()
    assert_package_parity(reference, x, policy, wdl)
    assert seen[0] is x, 'the reference must see the FULL padded batch'
    assert seen[0].shape[0] == 4


@pytest.mark.parametrize('where', ['padded-policy', 'padded-wdl', 'real-policy', 'one-ulp'])
def test_package_parity_refuses_any_differing_row_including_padding(where: str) -> None:
    from native.bend_engine.neural_probe.batch_probe import assert_package_parity
    x, policy, wdl = _padded_batch()
    expected_policy, expected_wdl = policy.copy(), wdl.copy()
    if where == 'padded-policy':
        expected_policy[3, 7] += 1.0
    elif where == 'padded-wdl':
        expected_wdl[2, 1] += 1.0
    elif where == 'real-policy':
        expected_policy[0, 0] += 1.0
    else:
        expected_policy[3, 0] = np.nextafter(expected_policy[3, 0], np.float32(np.inf))
    with pytest.raises(AssertionError, match='differs'):
        assert_package_parity(lambda _x: (expected_policy, expected_wdl), x, policy, wdl)


def test_package_parity_refuses_a_reference_that_drops_padded_rows() -> None:
    from native.bend_engine.neural_probe.batch_probe import assert_package_parity
    x, policy, wdl = _padded_batch()
    with pytest.raises(AssertionError, match='shape mismatch'):
        assert_package_parity(lambda _x: (policy[:2], wdl[:2]), x, policy, wdl)


def test_checkpoint_search_groups_refuse_to_run_without_the_package_reference() -> None:
    """group() refuses a v3 checkpoint evaluator without the reference BEFORE it
    touches binaries or peers, so a caller cannot silently drop the check."""
    from native.bend_engine.neural_probe.batch_probe import group

    class _Evaluator:
        def __init__(self) -> None:
            self.manifest = {'format': CHECKPOINT_FORMAT}
            self.batch = 4

    with pytest.raises(ValueError, match='requires the native-vs-Python package reference'):
        group(Path('/nonexistent'), None, _Evaluator(), torch.nn.Identity())  # pyright: ignore[reportArgumentType]


def test_flight_parity_counts_padded_rows_from_what_was_compared() -> None:
    from native.bend_engine.neural_probe.batch_probe import flight_package_parity
    x, policy, wdl = _padded_batch()
    seen: list[int] = []
    def reference(arg):
        seen.append(arg.shape[0])
        return policy.copy(), wdl.copy()
    assert flight_package_parity(reference, x, policy, wdl, real_rows=2, batch=4) == 2
    assert seen == [4], 'the reference must run on the full padded batch, not the real rows'


def test_flight_parity_catches_a_padded_row_difference() -> None:
    from native.bend_engine.neural_probe.batch_probe import flight_package_parity
    x, policy, wdl = _padded_batch()
    expected = policy.copy()
    expected[3, 5] += 1.0  # row 3 is padding (two real rows)
    with pytest.raises(AssertionError, match='differs'):
        flight_package_parity(lambda _x: (expected, wdl.copy()), x, policy, wdl, real_rows=2, batch=4)


def test_flight_parity_refuses_a_comparison_of_only_the_real_rows() -> None:
    """A caller that slices to the real rows must fail, not report padding it
    never compared."""
    from native.bend_engine.neural_probe.batch_probe import flight_package_parity
    x, policy, wdl = _padded_batch()
    with pytest.raises(AssertionError, match='not the full batch of 4'):
        flight_package_parity(lambda _x: (policy[:2].copy(), wdl[:2].copy()),
                              x[:2], policy[:2], wdl[:2], real_rows=2, batch=4)
