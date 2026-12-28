"""Faults planted one at a time in the players that stay; every test named beside one must fail. This branch only.

    python -u tests/planted_players_stay.py <group>        (``plants``: only whether each finds its place)
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = "tests/test_players_stay.py"
PLAYERS, COLLECT, COMPILED = (f"chess_anti_engine/simple_rl/{x}.py" for x in ("players_ahead", "collect", "compiled_forward"))
STATE = "chess_anti_engine/selfplay/state.py"
CHECKS, BLOCK, VM = "scripts/run_checks.py", "scripts/run_block.py", "scripts/vm_checks.py"
EVERY = f"{T}::test_every_generation_of_a_crew_that_stays_is_that_of_fresh_processes"
MODULE, LEAN = f"{EVERY}[module]", f"{EVERY}[lean16_compiled]"
WAY, WAY_LEAN = (f"{T}::test_every_part_goes_the_whole_way_of_the_first[{x}]" for x in ("module", "lean16_compiled"))
FILE, BITS, COUNTS = (f"{T}::{x}" for x in ("test_a_net_is_compared_with_its_file_bit_by_bit", "test_the_same_bits", "test_the_counters_of_an_evaluator_start_again_with_each_generation"))
TENSOR = f"{T}::test_one_tensor_that_was_not_written_as_it_is_ends_the_player"
LOST = f"{T}::test_a_player_that_is_lost_or_hangs_at_any_stage"
NEVER = f"{T}::test_a_player_that_never_says_that_it_is_idle"
FORGETS, PAUSE, STOP, GIVEN, WORD = (f"{T}::{x}" for x in ("test_whoever_forgets_to_wait_for_them_is_told_all_the_same", "test_a_pause_is_no_hang", "test_a_stop_ends_a_generation_unsealed",
                                                           "test_what_they_cannot_be_given", "test_a_word_out_of_its_turn_ends_the_crew"))
IDLE, STAYED, HELD = f"{T}::test_the_audit_wants_the_word_of_every_player_that_stays", f"{T}::test_the_audit_knows_the_players_that_stay", \
    "tests/test_run_older_net.py::test_the_audit_knows_which_net_players_that_stay_held_before"
AHEAD, START = "tests/test_players_ahead.py", "tests/test_collect_compiled_forward.py::test_the_start_check_stops_a_bad_number_that_its_positions_do_not_use"
SIGNS, HEARS, READS, LOG, OWN, KEPT, TWICE = (f"{T}::{x}" for x in (
    "test_whoever_gives_signs_of_life_is_no_hang", "test_whoever_waits_for_players_hears_of_their_word", "test_nobody_waits_for_a_player_that_does_not_read_its_part",
    "test_the_log_of_a_generation_is_closed_after_it", "test_a_player_itself_refuses_a_later_part_that_is_not_its_own", "test_no_net_is_kept_after_its_generation",
    "test_a_word_out_of_its_turn_takes_the_seal_back"))
NUMBER = f"{AHEAD}::test_a_net_that_the_programs_were_not_made_for_is_refused"
COPY = "tests/test_vm.py::test_how_the_players_of_the_boundary_ended_is_part_of_the_copy"

TAKES = "        took = compiled_forward.takes(running, model)\n"
ANSWERS = "    record = compiled_forward.start(evaluator, forward_sizes(settings), boards, planes, exact, folder if alone else None)\n"
AGAIN = "    record = _own_network.__dict__.setdefault('said', None) or compiled_forward.start(evaluator, forward_sizes(settings), boards, planes, exact, folder if alone else None)\n" \
    "    _own_network.__dict__['said'] = record\n"  # what it answered when it was started, ever after
OTHER = '    if other:\n        raise NotCompiled(f"the running net did not'
PLAYS = "        collect._play_proc(mine, checkpoint_sha256=own, ahead=Loaded(evaluator, record, plays))\n"
GONE = "if c.exitcode is not None or s.proc in cut]"

# A fault that must change nothing: every draw that makes a game comes from the game's own stream, and none from the one that its batch shares.
SHARED = ("the stream that the batch shares runs on", COLLECT, [("                rng=np.random.default_rng(seed), stockfish=pool,\n",
                                                                "                rng=_play_proc.__dict__.setdefault('r', np.random.default_rng(seed)), stockfish=pool,\n")], [MODULE])

# name, file, [(what stands there, what stands there with the fault)], the tests that must fail (each of them)
Fault = tuple[str, str, list[tuple[str, str]], list[str]]
FAULTS: dict[str, list[Fault]] = {
    "weights": [
        ("the running net keeps its weights", COMPILED, [("            t.copy_(new[k])\n", "            pass\n")], [LEAN, TENSOR]),
        ("and nobody compares", COMPILED, [("            t.copy_(new[k])\n", "            pass\n"), (OTHER, OTHER.replace("if other:", "if False:"))], [LEAN, TENSOR]),
("and nobody asks for its answers either", COLLECT, [(TAKES, "        took = 30\n"), (ANSWERS, AGAIN)], [LEAN]),
        ("the net of the first part is played again", PLAYERS, [(PLAYS, "        first = locals().get('first', mine.checkpoint)\n        collect._play_proc(__import__('dataclasses').replace(mine, checkpoint=first), checkpoint_sha256=own, ahead=Loaded(evaluator, record, plays))\n")], [MODULE]),
        ("one comparison with the file is left out", COMPILED, [("    if other or not held:\n", "    if False:\n")], [FILE]),
        ("the file is not looked at", COLLECT, [('        compared["file"] = compiled_forward.as_in_the_file(model, Path(spec.checkpoint))\n', "        pass\n")], [MODULE, WAY, WAY_LEAN]),
        ("the running programs are not compared", COMPILED, [(OTHER, OTHER.replace("if other:", "if False:"))], [TENSOR]),
        ("the comparison takes two zeros for one", COMPILED, [("torch.equal(a.view(kind[a.element_size()]), b.view(kind[b.element_size()]))", "torch.equal(a, b)")], [BITS, f"{TENSOR}[the other zero]"]),
        ("the first tensors only", COMPILED, [("        other = [k for k, t in old.items() if not _same_bits(t, new[k])]\n", "        other = [k for k, t in list(old.items())[:5] if not _same_bits(t, new[k])]\n")], [TENSOR]),
("the answers are not asked for again", COLLECT, [(ANSWERS, AGAIN)], [LEAN]),
        ("the answers are never asked for", COLLECT, [(ANSWERS, "    record = {} if compared is not None else compiled_forward.start(evaluator, forward_sizes(settings), boards, planes, exact, None)\n")], [WAY_LEAN]),
    ],
    "streams": [
("each game's stream runs on", STATE, [("        self.game_rngs[i] = np.random.default_rng(\n            np.random.SeedSequence(int(self.game_rng_base), spawn_key=(index,)))\n",
                                                "        self.game_rngs[i] = SelfplayState_streams.setdefault(index, np.random.default_rng(\n            np.random.SeedSequence(int(self.game_rng_base), spawn_key=(index,))))\n"),
                                               ("def _unbound_game_rngs(", "SelfplayState_streams: dict = {}\n\n\ndef _unbound_game_rngs(")], [MODULE]),
        ("the games' streams are the first part's", COLLECT, [("game_rng_base=seed,", "game_rng_base=_play_proc.__dict__.setdefault('b', seed),")], [MODULE]),
        ("torch is seeded once", COLLECT, [("    torch.manual_seed(seed & 0xFFFFFFFF)  #", "    if ahead is None or ahead.plays < 2:\n        torch.manual_seed(seed & 0xFFFFFFFF)  #")], [WAY, WAY_LEAN]),
        ("the search calls run on", COLLECT, [("int(leaf_batch_counts()[0] - searches_before)", "int(leaf_batch_counts()[0])")], [MODULE]),
        ("the leaf batches run on", COLLECT, [("int(leaf_batch_counts()[1] - leaf_batches_before)", "int(leaf_batch_counts()[1])")], [MODULE]),
        ("the evaluator is not told to count anew", COLLECT, [("            compiled_forward.counts_anew(running)\n", "            pass\n")], [WAY_LEAN]),
        ("its chunks run on", COMPILED, [("    evaluator._eager_relations_forwards = evaluator._chunked_forwards = evaluator._forward_chunks = 0\n", "    evaluator._eager_relations_forwards = evaluator._chunked_forwards = 0\n")], [COUNTS]),
        ("its relations run on", COMPILED, [("    evaluator._eager_relations_forwards = evaluator._chunked_forwards = evaluator._forward_chunks = 0\n", "    evaluator._chunked_forwards = evaluator._forward_chunks = 0\n")], [COUNTS]),
        ("its replays run on", COMPILED, [("graphs.replays, graphs.captures, graphs.recaptures = 0, len(graphs._graphs), 0", "graphs.captures, graphs.recaptures = len(graphs._graphs), 0")], [COUNTS]),
        ("its captures are forgotten", COMPILED, [("graphs.recaptures = 0, len(graphs._graphs), 0", "graphs.recaptures = 0, 0, 0")], [COUNTS]),
        ("its recaptures run on", COMPILED, [("graphs.replays, graphs.captures, graphs.recaptures = 0, len(graphs._graphs), 0", "graphs.replays, graphs.captures = 0, len(graphs._graphs)")], [COUNTS]),
        ("its eager forwards run on", COMPILED, [("        graphs.eager_over_max_rows = graphs.eager_over_max_graphs = 0\n", "        graphs.eager_over_max_rows = 0\n")], [COUNTS]),
        ("its words go on into the first log", PLAYERS, [("        if output is not None:\n            writes_to(output)\n", "        if output is not None and not plays:\n            writes_to(output)\n")], [MODULE]),
        ("a file stays open in each generation", PLAYERS, [("        gc.collect()  # what", "        _main.__dict__.setdefault('kept', []).append(open('/dev/null'))\n        gc.collect()  # what")], [MODULE]),
        ("the net that it held is not said", PLAYERS, [('        record = {"net_sha256": own, "loading_seconds": 0.0}', '        record = {**record, "loading_seconds": 0.0}')], [MODULE]),
        ("which generation this is stays 1", PLAYERS, [("        plays += stays\n", "        plays = int(stays)\n")], [MODULE]),
        ("the sealed collect does not say it", COLLECT, [('        stats["stays"] = {"players": len(stayed), "plays": max(stayed)}\n', "        pass\n")], [MODULE]),
    ],
    "lost": [
        ("a player that has gone is not seen", PLAYERS, [("        if gone:\n            return f\"collect process(es) ended while they {'waited' if self.at_rest", "        if False:\n            return f\"collect process(es) ended while they {'waited' if self.at_rest")],
         [f"{LOST}[{x}-lost-module]" for x in ("waiting", "playing", "idle")]),
        ("one that ended with 0 has played its part", PLAYERS, [(GONE, "if c.exitcode]")], [f"{NEVER}[{x}-ends-module]" for x in ("False", "True")]),
        ("one that hangs at play is waited for", PLAYERS, [("            if quiet > SILENT_S:\n", "            if False:\n")], [f"{LOST}[playing-hangs-module]"]),
        ("one that hangs while it loads is waited for", PLAYERS, [("            if self.stays and not any(", "            if False and not any(")], [f"{LOST}[loading-hangs-module]"]),
        ("one that is late is waited for as at play", PLAYERS, [("            if s.proc in self._over and quiet > LATE_S:\n", "            if False:\n")], [f"{NEVER}[{x}-hangs-module]" for x in ("False", "True")]),
        ("the seal takes the last record away", PLAYERS, [("        self._over = {s.proc for s in self.given}  # the seal", "        pass  # the seal")], [f"{NEVER}[True-hangs-module]"]),
        ("the seal stays", COLLECT, [('                os.replace(gen_dir / "manifest.json", gen_dir / PLAYERS_FAILED)\n            raise RuntimeError(f"{why}, after', '                pass\n            raise RuntimeError(f"{why}, after')],
         [f"{NEVER}[True-{x}-module]" for x in ("fails", "ends", "hangs")]),
        ("nobody is stopped", COLLECT, [("    except BaseException:\n        crew.end()\n", "    except BaseException:\n")], [f"{NEVER}[False-fails-module]"]),
        ("nobody is stopped after the seal", COLLECT, [('The players are stopped", flush=True)\n            self.crew.end()\n', 'The players are stopped", flush=True)\n')], [f"{NEVER}[True-fails-module]"]),
        ("the look asks nobody", COLLECT, [("            if self.since is not None and (self.crew.lost() is not None or self.crew.at_rest):\n", "            if False:\n")], [FORGETS]),
        ("the time in which nobody looked counts", PLAYERS, [("        passed, self._looked = min(now - self._looked, LOOK_S), now\n", "        passed, self._looked = now - self._looked, now\n")], [PAUSE]),
        ("a pause is a hang", PLAYERS, [(" or collect.PAUSED_ACK in names else", " else")], [PAUSE]),
        ("a word out of its turn is taken", PLAYERS, [('            if spec.proc in self.idle or [word["generation"], word["plays"]] != [self.given[0].generation, self.turn]:\n'.replace("            if", "                    if", 1), "                    if False:\n")], [WORD]),
        ("it is idle before its last word is out", PLAYERS, [("        sys.stdout.flush()  # whoever", "        pass  # whoever"), ("that it has played: {word}\", flush=True)", "that it has played: {word}\")")], [MODULE]),
    ],
    "refused": [
        ("a crew at play is given more", PLAYERS, [("        if self.part is not None or not self.at_rest:\n", "        if False:\n")], [GIVEN, f"{LOST}[playing-lost-module]"]),
        ("other code is no matter", PLAYERS, [("        if (code := collect.code_identity()) != self.code:\n", "        if (code := {}) != {}:\n")], [GIVEN]),
("the old log goes on", PLAYERS, [("        if output is not None and self.logs.setdefault(os.path.realpath(output), self.turn + 1) <= self.turn:\n", "        if False:\n")], [GIVEN, LOG]),
        ("the leaf cache is let in", PLAYERS, [("        if stays and any(s.settings.gumbel_leaf_cache_entries for s in specs):\n", "        if False:\n")], [GIVEN]),
        ("what has begun stays begun", PLAYERS, [("            if self.at_rest:\n                self.part = None\n", "            if self.at_rest:\n")], [MODULE]),
        ("idle is written as ended", COLLECT, [("        write_json_atomic(gen_dir / PLAYERS_IDLE, {", "        write_json_atomic(gen_dir / PLAYERS_ENDED, {")], [MODULE]),
        ("a drained player is waited for", COLLECT, [("all(s.proc in crew.idle or _all_written(s) for s in specs)", "all(_all_written(s) for s in specs)"), ("crew.lost()) is None and not crew.at_rest and not", "crew.lost()) is None and not")], [STOP]),
        ("the audit takes any word", CHECKS, [("        require(said == {str(p): [self.g, plays] for p in range(self.PROCS)},", "        require(True,")], [IDLE]),
        ("the audit asks the ended of those that stay", CHECKS, [("        if plays is None:\n            codes", "        if True:\n            codes")], [IDLE]),
        ("the audit lets them stay in any run", CHECKS, [("        require(run_block.players_stay(self.start),", "        require(True,")], [STAYED, HELD]),
        ("the audit does not count them", CHECKS, [('        require(stays["players"] == len(own) == self.PROCS and all(p is not None and p["plays"] == stays["plays"] for p in own),\n', "        require(True,\n")], [STAYED]),
        ("the audit wants no comparison", CHECKS, [("        require(all(set(c) == due and min(c.values()) > 0 for c in compared),", "        require(True,")], [STAYED]),
        ("a collect that keeps silent", CHECKS, [("            require(not any(own),", "            require(True,")], [STAYED]),
        ("the net that they held is the one that is due", CHECKS, [("if older and not stayed else", "if older else")], [HELD]),
        ("the boundary's word is left behind", VM, [("    for name in (PLAYERS_ENDED, PLAYERS_IDLE):\n", "    for name in (PLAYERS_ENDED,):\n")], [f"{COPY}[players_idle.json]"]),
        ("no run asks for it", BLOCK, [('    return bool((start.get("block") or {}).get("stays"))\n', "    return False\n")], [STAYED, HELD]),
    ],
}


BESIDE = ("            leaving.takes(crew.children, specs, crew.passes_on, crew)\n", "            leaving.takes(crew.children, specs, None, crew)\n")
AFTER = ("        elif crew.passes_on is not None:\n            crew.passes_on()\n    except BaseException:\n        crew.end()\n", "    except BaseException:\n        crew.end()\n")
FAULTS["review"] = [  # the nine that the reviewer's run had not seen, as they stand there, and then one for each repair
    ("signs of life do not count: every play over the limit is a hang", PLAYERS,
     [("            quiet = 0.0 if signs != last or collect.PAUSED_ACK in names else quiet + passed\n", "            quiet = 0.0 if collect.PAUSED_ACK in names else quiet + passed\n")], [SIGNS]),
    ("whoever gives a part waits until it is taken", PLAYERS,
     [("            threading.Thread(target=_sends, args=(ours, (spec, self.checkpoint_sha256, self.output)), daemon=True).start()\n",
       "            _sends(ours, (spec, self.checkpoint_sha256, self.output))\n")], [READS]),
    ("the words of players that stay never reach the caller's log", COLLECT, [BESIDE, AFTER], [MODULE]),
    ("a tensor that the file does not have is let through", COMPILED,
     [("if k not in there or not _same_bits(t.cpu(), there[k].to(t.dtype))]", "if k in there and not _same_bits(t.cpu(), there[k].to(t.dtype))]")], [FILE]),
    ("a second word that it is idle is taken", PLAYERS, [("if spec.proc in self.idle or [word", "if [word")], [f"{TWICE}[False-module]", f"{TWICE}[True-module]"]),
    ("every net that was ever loaded is kept", COLLECT,
     [("    model_device = check_model_device(settings.device, next(model.parameters()).device)\n    if compared",
       "    model_device = check_model_device(settings.device, next(model.parameters()).device)\n    _own_network.__dict__.setdefault('kept', []).append(model)\n    if compared")], [KEPT]),
    ("only the first net is held against the digest that came with it", PLAYERS, [("        if own != sha256:\n", "        if own != sha256 and not plays:\n")], [f"{OWN}[net-module]"]),
    ("a player of a crew that stays is given the settings of another run after the first part", PLAYERS,
     [("        if loaded_by(mine) != loaded_by(spec):\n", "        if loaded_by(mine) != loaded_by(spec) and not plays:\n")], [f"{OWN}[settings-module]"]),
    ("whoever waits for the end of a play does not hear of a word", PLAYERS,
     [("        return [c.sentinel for c in self.children if c.exitcode is None] + idle\n", "        return [c.sentinel for c in self.children if c.exitcode is None]\n")], [HEARS]),
    ("their words are not passed on when the seal is beside them", COLLECT, [BESIDE], [MODULE]),
    ("their words are not passed on when the seal comes after them", COLLECT, [AFTER], [MODULE]),
    ("a weight that is no number is taken", COMPILED, [("torch.equal(a, b) and torch.equal(", "torch.equal(")], [NUMBER, BITS]),
    ("the start does not look at the net's own numbers", COMPILED, [(" if not t.isfinite().all()]:", " if False]:")], [f"{START}[nan]", f"{START}[inf]"]),
    ("a part given at its turn goes on in the old log", PLAYERS, [("            self._can_begin(self.output)\n", "            self._can_begin(None)\n")], [LOG]),
    ("a log that was named while they played is not known", PLAYERS, [("            self.logs.setdefault(os.path.realpath(output), out[\"plays\"])\n", "            pass\n")], [LOG]),
    ("a log goes by its name", PLAYERS, [("self.logs.setdefault(os.path.realpath(output), self.turn + 1)", "self.logs.setdefault(output, self.turn + 1)")], [LOG]),
    ("what was lost is forgotten", PLAYERS, [("        if not self.stays or self.why is None:\n", "        if True:\n")], [f"{TWICE}[True-module]"]),
    ("carried games are let in", PLAYERS, [("        if stays and any(s.settings.carry_games for s in specs):\n", "        if False:\n")], [GIVEN]),
]
NOTHING = {SHARED[0]}
FAULTS["streams"].append(SHARED)


def fails(test: str) -> tuple[bool, str]:
    """Whether the test fails, or hangs. One that is not found, or cannot be collected, is an error of this file or a fault too coarse to say anything."""
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "", test], cwd=ROOT, capture_output=True, text=True, check=False, timeout=420)
    except subprocess.TimeoutExpired:
        return True, "FAILED: it hangs"
    return r.returncode == 1, r.stdout


def main() -> int:
    chosen, bad = [f for k, group in FAULTS.items() if sys.argv[1] in (k, "plants") for f in group], []
    for name, file, edits, _ in chosen:
        text = (ROOT / file).read_text()
        if any(text.count(there) != 1 or there == fault for there, fault in edits):
            print(f"NOT PLANTED ({[text.count(there) for there, _ in edits]} places): {name}")
            bad.append(name)
    if bad or sys.argv[1] == "plants":
        print(f"{len(chosen)} faults, without a place: {bad}")
        return int(bool(bad))
    for test in sorted({t for *_, tests in chosen for t in tests}):
        failed, said = fails(test)
        print(f"without a fault: {'FAILS' if failed or '100%' not in said else 'passes'}  {test}", flush=True)
        if failed or "100%" not in said:
            print(said[-6000:])
            bad.append(f"without a fault: {test}")
    for name, file, edits, tests in chosen if not bad else ():
        path, begun = ROOT / file, time.monotonic()
        text = planted = path.read_text()
        for there, fault in edits:
            planted = planted.replace(there, fault)
        path.write_text(planted)
        try:
            for test in tests:
                failed, said = fails(test)
                lines = said.splitlines()
                if failed and any(x.startswith("ERROR ") for x in lines):
                    failed, name = False, f"{name} (it breaks the setup)"
                errors = [x[1:].strip()[:260] for x in lines if x.startswith("E  ")]
                at = [x[:150] for x in lines if x.startswith("> ")]
                inside = [x[:260] for x in lines if re.match(r"[\w.]*(Error|NotCompiled): ", x)]  # what ended a player
                why = " | ".join([*at[-1:], *errors[:2], *inside[-1:]]) or next((x[:260] for x in reversed(lines) if x.startswith(("FAILED", "ERROR"))), "no reason found")
                word = ("changes nothing, as it must" if not failed else "IT DOES CHANGE SOMETHING") if name in NOTHING else "seen" if failed else "NOT SEEN"
                print(f"{word}: {name}: {test.rpartition('::')[2]} ({time.monotonic() - begun:.0f} s) {why if failed else ''}", flush=True)
                if failed == (name in NOTHING):
                    bad.append(f"{name}: {test}")
                    print(said[-3000:])
        finally:
            path.write_text(text)
    print(f"{len(chosen)} faults, not seen or not planted: {bad}")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
