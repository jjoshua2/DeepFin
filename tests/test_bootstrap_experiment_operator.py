import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

SPEC = importlib.util.spec_from_file_location('bootstrap_operator', Path(__file__).parents[1] / 'scripts/bootstrap_experiment_operator.py')
assert SPEC is not None
assert SPEC.loader is not None
op = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(op)


def bank(tmp_path):
    item = {'id': 'test', 'out': str(tmp_path), 'games': 2, 'status': 'running'}
    rows = [{'kind': 'game', 'pair_id': 0, 'half': i, 'a_is_white': i == 0,
             'opening_fen': 'same', 'score_candidate': .5} for i in range(2)]
    (tmp_path / 'arena.games.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    result = {'games': 2, 'pairs': 1, 'truncated': False, 'score': .5}
    return item, result


def test_complete_bank_and_truncated_rejection(tmp_path):
    item, result = bank(tmp_path)
    op.validate_arena_bank(item, result)
    result['truncated'] = True
    with pytest.raises(ValueError, match='truncated'):
        op.validate_arena_bank(item, result)


def test_summary_cannot_hide_missing_game(tmp_path):
    item, result = bank(tmp_path)
    path = tmp_path / 'arena.games.jsonl'
    path.write_text(path.read_text().splitlines()[0]+'\n')
    with pytest.raises(ValueError, match='incomplete'):
        op.validate_arena_bank(item, result)


def test_duplicate_half_rejected(tmp_path):
    item, result = bank(tmp_path)
    path = tmp_path / 'arena.games.jsonl'
    path.write_text(path.read_text().splitlines()[0]+'\n'+path.read_text().splitlines()[0]+'\n')
    with pytest.raises(ValueError, match='duplicate'):
        op.validate_arena_bank(item, result)


def test_deadline_includes_termination_grace(tmp_path, monkeypatch):
    monkeypatch.setattr(op, 'LOOP', tmp_path)
    monkeypatch.setattr(op.time, 'time', lambda: 100)
    op.dump(tmp_path/'STATE.json', {'deadline_unix': 170})
    assert op.launch_budget({'max_seconds': 30}) == 30
    with pytest.raises(ValueError, match='deadline'):
        op.launch_budget({'max_seconds': 31})


def test_gpu_probe_failure_blocks(monkeypatch):
    def fail():
        raise subprocess.TimeoutExpired('nvidia-smi', 10)
    monkeypatch.setattr(op, 'gpu_apps', fail)
    assert op.gpu_busy().startswith('probe_failed:')


def test_dead_wrapper_never_frees_gpu_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(op, 'LOOP', tmp_path)
    monkeypatch.setattr(op, 'pid_alive', lambda pid: False)
    monkeypatch.setattr(op, 'gpu_apps', lambda: '')
    item = {'id': 'lost', 'status': 'running', 'out': str(tmp_path)}
    (tmp_path/'parent_outer.pid').write_text('123')
    op.harvest_arena(item, {'completed': []})
    assert item['status'] == 'needs_recovery'
    op.dump(tmp_path/'queue.json', {'items': [item]})
    assert op.gpu_busy() == 'unresolved_job:lost'


def test_atomic_write_retains_old_on_replace_failure(tmp_path, monkeypatch):
    path = tmp_path/'queue.json'
    op.dump(path, {'old': True})
    def fail(*_args):
        raise OSError('injected filesystem error')
    monkeypatch.setattr(op.os, 'replace', fail)
    with pytest.raises(OSError, match="injected"):
        op.dump(path, {'new': True})
    assert json.loads(path.read_text()) == {'old': True}
    assert list(tmp_path.iterdir()) == [path]


def test_uci_incomplete_bank_rejected(tmp_path):
    item = {'out': str(tmp_path), 'games': 2}
    (tmp_path/'match.games.jsonl').write_text(json.dumps({'kind': 'game', 'game_index': 0, 'score_a': 1})+'\n')
    with pytest.raises(ValueError, match='incomplete'):
        op.validate_match_bank(item, {'wins': 2, 'draws': 0, 'losses': 0})


def _runtime_script(runtime, script, *, draw_rule_flag):
    path = runtime/'scripts'/script
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('p.add_argument("--draw-rule", choices=DRAW_RULES)\n' if draw_rule_flag else 'p.parse_args()\n')


@pytest.mark.parametrize('draw_rule_flag', [False, True], ids=['pre_1604_runtime', 'post_1604_runtime'])
def test_arena_launch_caps_threads_and_persists_intent(tmp_path, monkeypatch, draw_rule_flag):
    loop = tmp_path/'loop'
    loop.mkdir()
    item = {'id': 'new', 'out': str(tmp_path/'out'), 'games': 2, 'sims': 1,
            'seed': 1, 'max_seconds': 100, 'status': 'queued',
            'candidate': 'candidate.pt', 'reference': 'reference.pt'}
    monkeypatch.setattr(op, 'LOOP', loop)
    monkeypatch.setattr(op, 'RUNTIME', tmp_path)
    _runtime_script(tmp_path, 'arena_standard.py', draw_rule_flag=draw_rule_flag)
    monkeypatch.setattr(op, 'gpu_apps', lambda: '')
    monkeypatch.setattr(op, 'mem_avail_gib', lambda: 64)
    monkeypatch.setattr(op, 'disk_free_gib', lambda _path: 200)
    op.dump(loop/'STATE.json', {'deadline_unix': op.time.time()+1000})
    op.dump(loop/'queue.json', {'items': [item]})
    class Child:
        pid = 12345
    def start(*_args, **_kwargs):
        assert op.load(loop/'queue.json')['items'][0]['status'] == 'launching'
        return Child()
    monkeypatch.setattr(op.subprocess, 'Popen', start)
    op.launch_arena(item)
    wrapper = (Path(str(item['out']))/'launch_parent.sh').read_text()
    assert 'TORCHINDUCTOR_COMPILE_THREADS=2' in wrapper
    assert 'OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2' in wrapper
    assert '--kill-after=30s 100s' in wrapper
    assert item['status'] == 'running'
    # #1604: an item registered without a rule reads as the legacy claimable
    # rule, written into the item's plan. A runtime that defines --draw-rule is
    # told it explicitly; the frozen pre-#1604 runtime has no such flag (its
    # argparse would refuse the launch) and plays only claimable.
    command = op.load(Path(str(item['out'])) / 'command.json')
    assert command['draw_rule'] == 'claimable'
    argv = command['command']
    if draw_rule_flag:
        assert argv[argv.index('--draw-rule') + 1] == 'claimable'
    else:
        assert '--draw-rule' not in argv


@pytest.mark.parametrize('script', ['arena_standard.py', 'match_vs_uci.py'])
def test_the_draw_rule_argument_follows_what_the_runtime_defines(tmp_path, monkeypatch, script):
    monkeypatch.setattr(op, 'RUNTIME', tmp_path)
    with pytest.raises(SystemExit, match='cannot read'):
        op.runtime_draw_rule_args({'id': 'x'}, script)          # no script: refused, not guessed
    _runtime_script(tmp_path, script, draw_rule_flag=False)
    assert op.runtime_draw_rule_args({'id': 'x'}, script) == []
    with pytest.raises(SystemExit, match='predates'):
        op.runtime_draw_rule_args({'id': 'x', 'draw_rule': 'threefold'}, script)
    _runtime_script(tmp_path, script, draw_rule_flag=True)
    for rule in ('claimable', 'threefold'):
        assert op.runtime_draw_rule_args({'id': 'x', 'draw_rule': rule}, script) == ['--draw-rule', rule]


@pytest.mark.parametrize('rule', ['claimable', 'threefold'])
def test_item_draw_rule_is_explicit_and_validated(rule):
    assert op.item_draw_rule({'id': 'x', 'draw_rule': rule}) == rule
    assert op.item_draw_rule({'id': 'x'}) == 'claimable'
    with pytest.raises(SystemExit, match='draw_rule'):
        op.item_draw_rule({'id': 'x', 'draw_rule': 'twofold'})


def test_registered_runner_and_qualification(tmp_path, monkeypatch):
    import hashlib
    import sys
    monkeypatch.setattr(op, 'LOOP', tmp_path)
    qualification = tmp_path/'qualified.json'
    spec = {'argv': [sys.executable, '-c',
        'import json,os,sys; assert os.environ["TORCHINDUCTOR_COMPILE_THREADS"]=="2"; '
        'open(sys.argv[1],"w").write(json.dumps({"status":"PASS"}))', str(qualification)],
        'cwd': str(tmp_path), 'env': {}, 'pins': [],
        'completion': {'path': str(qualification), 'status_key': 'status', 'expected': 'PASS'}}
    descriptor = tmp_path/'registered.json'
    descriptor.write_text(json.dumps(spec))
    item = {'id': 'label', 'command_file': str(descriptor),
        'command_sha256': hashlib.sha256(descriptor.read_bytes()).hexdigest(),
        'out': str(tmp_path), 'status': 'running'}
    assert op.registered_spec(item) == spec
    op.dump(tmp_path/'command.json', {'spec': spec, 'out': str(tmp_path), 'max_seconds': 5})
    assert op.run_registered(tmp_path/'command.json') == 0
    state = {'completed': []}
    op.harvest_registered(item, state)
    assert item['status'] == 'logged'
    assert state['completed'] == ['label']
    item['status'] = 'running'
    qualification.write_text('{"status":"FAIL"}')
    op.harvest_registered(item, state)
    assert item['status'] == 'failed'
    item['command_sha256'] = 'bad'
    with pytest.raises(ValueError, match='hash mismatch'):
        op.registered_spec(item)


def test_group_killed_even_when_leader_exits(monkeypatch):
    import signal
    clock = [0.0]
    signals = []
    class ExitedLeader:
        pid = 123
        def poll(self):
            return 0
        def wait(self):
            return 0
    monkeypatch.setattr(op.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(op.time, 'sleep', lambda seconds: clock.__setitem__(0, clock[0]+seconds))
    monkeypatch.setattr(op.os, 'killpg', lambda pid, sig: signals.append((pid, sig)))
    op.terminate_owned_group(ExitedLeader(), grace=.2)
    assert signals[0] == (123, signal.SIGTERM)
    assert signals[-1] == (123, signal.SIGKILL)


def test_disk_free_uses_target_filesystem(tmp_path, monkeypatch):
    seen = []
    class Usage:
        free = 5 * 2**30
    def disk_usage(path):
        seen.append(Path(path))
        return Usage()
    monkeypatch.setattr(op.shutil, 'disk_usage', disk_usage)
    assert op.disk_free_gib(tmp_path/'new-output') == 5
    assert seen == [tmp_path]


def test_failed_queue_item_blocks_later_launch(tmp_path, monkeypatch):
    loop = tmp_path/'loop'
    loop.mkdir()
    monkeypatch.setattr(op, 'LOOP', loop)
    monkeypatch.setattr(op, 'RUNTIME', tmp_path)
    op.dump(loop/'STATE.json', {'deadline_unix': op.time.time()+1000})
    op.dump(loop/'queue.json', {'items': [
        {'id': 'bad-harvest', 'kind': 'harvest_ceres', 'status': 'failed'},
        {'id': 'next', 'kind': 'arena', 'status': 'queued', 'out': str(tmp_path/'next')},
    ]})
    monkeypatch.setattr(op, 'launch_arena',
        lambda _item: pytest.fail('failed queue launched later work'))
    assert op.main() == 2
    queue = op.load(loop/'queue.json')
    assert queue['items'][1]['status'] == 'queued'


def test_disk_floor_checks_queued_output_path(tmp_path, monkeypatch):
    loop = tmp_path/'loop'
    loop.mkdir()
    out = tmp_path/'output-disk'/'run'
    out.parent.mkdir()
    monkeypatch.setattr(op, 'LOOP', loop)
    monkeypatch.setattr(op, 'RUNTIME', tmp_path)
    monkeypatch.setattr(op, 'gpu_apps', lambda: '')
    seen = []
    def disk_free(path):
        seen.append(Path(path))
        return 100
    monkeypatch.setattr(op, 'disk_free_gib', disk_free)
    op.dump(loop/'STATE.json', {'deadline_unix': op.time.time()+1000})
    op.dump(loop/'queue.json', {'items': [
        {'id': 'next', 'kind': 'arena', 'status': 'queued', 'out': str(out)},
    ]})
    assert op.main() == 2
    assert seen == [out]


def test_supervisor_propagates_failed_queue(tmp_path):
    loop = tmp_path/'loop'
    loop.mkdir()
    op.dump(loop/'STATE.json', {'deadline_unix': op.time.time()+1000})
    op.dump(loop/'queue.json', {'items': [
        {'id': 'bad-harvest', 'kind': 'harvest_ceres', 'status': 'failed'},
    ]})
    supervisor = Path(__file__).parents[1] / 'scripts' / 'supervise_bootstrap_queue.sh'
    result = subprocess.run(
        ['/bin/bash', str(supervisor), str(loop), str(tmp_path)],
        text=True, capture_output=True, check=False,
    )
    assert result.returncode == 2
    assert 'QUEUE_FAILED bad-harvest' in (loop/'supervisor.log').read_text()


def _uci_bank(tmp_path, rows):
    (tmp_path/'match.games.jsonl').write_text(''.join(json.dumps({'kind': 'game', **r})+'\n' for r in rows))


def test_uci_harvest_surfaces_engine_b_realised_nodes(tmp_path):
    """launch_match always enforces B's nodes externally; the realised count is reported."""
    item = {'out': str(tmp_path), 'games': 2, 'nodes_b': 1000}
    _uci_bank(tmp_path, [
        {'game_index': 0, 'score_a': 1, 'nodes_b': [6100, 6000, None]},
        {'game_index': 1, 'score_a': 0.5, 'nodes_b': [6400]},
    ])
    games = op.validate_match_bank(item, {'wins': 1, 'draws': 1, 'losses': 0})
    nodes = op.realised_node_summary(item, games)
    assert nodes == {
        'declared_nodes_b': 1000, 'enforced_nodes_b': True, 'realised_moves_b': 3,
        'realised_nodes_b_median': 6100, 'realised_nodes_b_max': 6400,
        'realised_over_declared_b': 6.1,
    }
    assert 'realised median 6100 (x6.1)' in op.match_nodes_flag(nodes)
    # A bank written before realised-node rows still says B was stopped externally.
    old = op.realised_node_summary(item, [{'game_index': 0, 'score_a': 1}])
    assert 'realised nodes not in this bank' in op.match_nodes_flag(old)
    # No declared B budget: nothing was enforced, nothing to flag.
    assert op.realised_node_summary({'games': 2}, games) is None
    assert op.match_nodes_flag(None) == ''
