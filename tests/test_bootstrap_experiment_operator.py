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


@pytest.mark.parametrize(('runtime_has_flag', 'rule', 'expected_args'), [
    (False, None, []),                                       # the frozen runtime: claimable, no flag
    (True, None, ['--draw-rule', 'claimable']),              # a #1604 runtime is told the legacy rule
    (True, 'threefold', ['--draw-rule', 'threefold']),
    (False, 'threefold', None),                              # refused, nothing launched
], ids=['pre_1604_claimable', 'post_1604_claimable', 'post_1604_threefold', 'pre_1604_threefold'])
def test_match_launch_passes_the_draw_rule_its_runtime_defines(tmp_path, monkeypatch, runtime_has_flag, rule,
                                                              expected_args):
    # MINOR 3 of the #1622 review: launch_match's wiring was untested. The
    # runtime's arena_standard.py says the OPPOSITE of its match_vs_uci.py, so a
    # launch that checked the wrong script would launch the wrong argv.
    loop = tmp_path/'loop'
    loop.mkdir()
    runtime = tmp_path/'runtime'
    item = {'id': 'm', 'out': str(tmp_path/'out'), 'games': 2, 'max_seconds': 100, 'status': 'queued',
            'qualified_uci_profile': True, 'engine_a': 'a', 'engine_b': 'b', 'openings': 'o.pgn',
            **({} if rule is None else {'draw_rule': rule})}
    monkeypatch.setattr(op, 'LOOP', loop)
    monkeypatch.setattr(op, 'RUNTIME', runtime)
    _runtime_script(runtime, 'match_vs_uci.py', draw_rule_flag=runtime_has_flag)
    _runtime_script(runtime, 'arena_standard.py', draw_rule_flag=not runtime_has_flag)
    monkeypatch.setattr(op, 'gpu_apps', lambda: '')
    monkeypatch.setattr(op, 'mem_avail_gib', lambda: 64)
    monkeypatch.setattr(op, 'disk_free_gib', lambda _path: 200)
    monkeypatch.setattr(op, 'log', lambda *_a, **_k: None)
    op.dump(loop/'STATE.json', {'deadline_unix': op.time.time()+1000})
    op.dump(loop/'queue.json', {'items': [item]})
    class Child:
        pid = 12345
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *_a, **_k: Child())
    command_path = Path(str(item['out']))/'command.json'
    if expected_args is None:
        with pytest.raises(SystemExit, match='predates'):
            op.launch_match(item)
        assert not command_path.exists()
        assert item['status'] == 'queued'
        return
    op.launch_match(item)
    assert item['status'] == 'running'
    command = op.load(command_path)
    assert command['draw_rule'] == (rule or 'claimable')
    argv = command['command']
    assert argv[:3] == ['/usr/bin/python3', '-m', 'scripts.match_vs_uci']
    got = argv[argv.index('--draw-rule'):argv.index('--draw-rule') + 2] if '--draw-rule' in argv else []
    assert got == expected_args


@pytest.mark.parametrize('item_rule', [None, 'claimable', 'threefold'])
def test_an_arena_bank_must_have_been_played_under_the_items_rule(tmp_path, item_rule):
    # MINOR 2 of the #1622 review: the launch reads the runtime's source to
    # choose --draw-rule, which can be fooled; the harvest reads back the rule
    # the arena wrote on its result row (absent = before #1604 = claimable).
    item, result = bank(tmp_path)
    if item_rule is not None:
        item['draw_rule'] = item_rule
    expected = item_rule or 'claimable'
    for played in (None, 'claimable', 'threefold'):
        row = dict(result) if played is None else {**result, 'draw_rule': played}
        if (played or 'claimable') == expected:
            op.validate_arena_bank(item, row)
        else:
            with pytest.raises(ValueError, match=f"draw_rule.*item asks for {expected}"):
                op.validate_arena_bank(item, row)
    # harvest_results_jsonl carries the row's rule as recorded; a pre-#1604 row
    # has none and stays without one (the check reads it as claimable), so the
    # logged result never shows an inferred rule as if recorded.
    results = tmp_path/'arena.results.jsonl'
    for recorded in ('threefold', 'claimable'):
        results.write_text(json.dumps({'games': 2, 'draw_rule': recorded})+'\n')
        assert op.harvest_results_jsonl(results)['draw_rule'] == recorded
    results.write_text(json.dumps({'games': 2})+'\n')
    harvested = op.harvest_results_jsonl(results)
    assert harvested is not None
    assert 'draw_rule' not in harvested


def test_a_pre_1604_arena_row_is_logged_without_an_inferred_rule(tmp_path, monkeypatch):
    # NIT 3 of the follow-up's review: absent != default. A claimable item whose
    # row predates the field passes the check and is logged without draw_rule.
    item, result = bank(tmp_path)
    (tmp_path/'parent_outer_terminal.json').write_text(json.dumps({'returncode': 0})+'\n')
    (tmp_path/'arena.results.jsonl').write_text(json.dumps({**result, 'elo': 0.0})+'\n')
    assert 'draw_rule' not in result
    events, lines = [], []
    monkeypatch.setattr(op, 'log', lambda event, **kw: events.append((event, kw)))
    monkeypatch.setattr(op, 'append_results', lines.append)
    state = {'completed': []}
    op.harvest_arena(item, state)
    logged: dict = {**item}  # the fixture's literal types do not cover the harvest's result
    assert logged['status'] == 'logged'
    assert 'draw_rule' not in logged['result']
    assert events[-1][0] == 'arena_logged'
    assert 'draw_rule' not in events[-1][1]
    assert len(lines) == 1


@pytest.mark.parametrize('kind', ['arena', 'match'])
def test_a_hand_edited_item_rule_fails_that_item_not_the_harvest_pass(tmp_path, monkeypatch, kind):
    # NIT 2 of the follow-up's review: item_draw_rule raises SystemExit (right
    # at launch), but inside a harvest it must fail the one item, not escape
    # the harvest's except and abort every later pass.
    events = []
    monkeypatch.setattr(op, 'log', lambda event, **kw: events.append((event, kw)))
    (tmp_path/'parent_outer_terminal.json').write_text(json.dumps({'returncode': 0})+'\n')
    if kind == 'arena':
        item, result = bank(tmp_path)
        (tmp_path/'arena.results.jsonl').write_text(json.dumps(result)+'\n')
        harvest = op.harvest_arena
    else:
        item = {'out': str(tmp_path), 'games': 2, 'status': 'running', 'id': 'm'}
        _uci_bank(tmp_path, [{'game_index': i, 'score_a': 1} for i in range(2)])
        monkeypatch.setattr(op, 'parse_match_log',
                            lambda _text: {'games': 2, 'wins': 2, 'draws': 0, 'losses': 0})
        harvest = op.harvest_match
    item['draw_rule'] = 'twofold'
    with pytest.raises(ValueError, match="draw_rule must be claimable or threefold, got 'twofold'"):
        op.require_realised_draw_rule(item, [{}], 'bank')
    state = {'completed': []}
    harvest(item, state)
    assert item['status'] == 'failed'
    assert state['completed'] == []
    assert events[-1][0] == f'{kind}_invalid_completion'
    assert "got 'twofold'" in events[-1][1]['reason']


def test_a_claimable_arena_item_that_played_threefold_is_failed_at_harvest(tmp_path, monkeypatch):
    # The silent case end to end: a runtime that defines --draw-rule in a way the
    # source check misses gets no flag, plays its threefold default, and the
    # completed run is failed, not logged as a claimable result.
    item, result = bank(tmp_path)
    (tmp_path/'parent_outer_terminal.json').write_text(json.dumps({'returncode': 0})+'\n')
    (tmp_path/'arena.results.jsonl').write_text(json.dumps({**result, 'draw_rule': 'threefold'})+'\n')
    events = []
    monkeypatch.setattr(op, 'log', lambda event, **kw: events.append((event, kw)))
    monkeypatch.setattr(op, 'append_results', lambda _line: pytest.fail('a mis-ruled bank was logged'))
    state = {'completed': []}
    op.harvest_arena(item, state)
    assert item['status'] == 'failed'
    assert state['completed'] == []
    assert events[-1][0] == 'arena_invalid_completion'
    assert 'item asks for claimable' in events[-1][1]['reason']


@pytest.mark.parametrize(('item_rule', 'rows', 'ok'), [
    (None, [{}, {}], True),                                            # pre-#1604 rows: claimable
    (None, [{'draw_rule': 'claimable'}, {'draw_rule': 'claimable'}], True),
    (None, [{'draw_rule': 'threefold'}, {'draw_rule': 'threefold'}], False),
    ('threefold', [{'draw_rule': 'threefold'}, {'draw_rule': 'threefold'}], True),
    ('threefold', [{}, {}], False),
    ('threefold', [{'draw_rule': 'threefold'}, {}], False),           # a mixed bank is refused
])
def test_a_uci_bank_must_have_been_played_under_the_items_rule(tmp_path, item_rule, rows, ok):
    item = {'out': str(tmp_path), 'games': 2, **({} if item_rule is None else {'draw_rule': item_rule})}
    _uci_bank(tmp_path, [{'game_index': i, 'score_a': 1, **r} for i, r in enumerate(rows)])
    if ok:
        op.validate_match_bank(item, {'wins': 2, 'draws': 0, 'losses': 0})
    else:
        with pytest.raises(ValueError, match='draw_rule'):
            op.validate_match_bank(item, {'wins': 2, 'draws': 0, 'losses': 0})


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
