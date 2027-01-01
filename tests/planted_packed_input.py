"""Faults planted in the packed input row, one at a time; the tests must see each. This branch only."""
from __future__ import annotations

import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG, LIMIT_S = ROOT / "out.log", 1200
ROW, TREE, PACK, NET, EV, FORM, COLLECT, TURN, CHECKS, LOOP, TABLE, LOOK = (
    "chess_anti_engine/encoding/_packed_row_impl.h", "chess_anti_engine/mcts/_mcts_tree.c", "chess_anti_engine/encoding/packed_row.py", "chess_anti_engine/model/packed_forward.py",
    "chess_anti_engine/inference.py", "chess_anti_engine/simple_rl/compiled_forward.py", "chess_anti_engine/simple_rl/collect.py", "chess_anti_engine/selfplay/network_turn.py",
    "scripts/run_checks.py", "scripts/simple_rl_loop.py", "scripts/run_table.py", "chess_anti_engine/simple_rl/packed_check.py")
SLOW = "test_a_collect_plays_the_same_games_and_writes_the_same_rows"
FAULTS = [
    ("the setting is accepted and ignored", COLLECT, "compiled_forward.compiled(model, folder, settings.packed_input)", "compiled_forward.compiled(model, folder)"),
    ("autocast takes part in the unpacking", NET, "        with torch.autocast(x.device.type, enabled=False):  # as", "        if True:  # as"),
    ("the check runs the net as it is written", EV, "            out = _forward_no_grad(self.model, xt, device=self.device, use_amp=self._use_amp, amp_dtype=self._amp_dtype)\n            return out[UNPACKED]",
     "            out = _forward_no_grad(getattr(self.model, '_orig_mod', self.model), xt, device=self.device, use_amp=self._use_amp, amp_dtype=self._amp_dtype)\n            return out[UNPACKED]"),
    ("the check runs without play's autocast", EV, "use_amp=self._use_amp, amp_dtype=self._amp_dtype)\n            return out[UNPACKED]", "use_amp=False, amp_dtype=self._amp_dtype)\n            return out[UNPACKED]"),
    ("the check makes a program of its own", EV, "        if self.rows_run(len(words)) != len(words):\n", "        if False:\n"),
    ("the check does not wait for the caller", EV, "        self._side.wait_stream(caller)\n        with torch.cuda.stream(self._side):\n            yield\n", "        with torch.cuda.stream(self._side):\n            yield\n"),
    ("the check runs on the caller's stream", EV, "        with torch.cuda.stream(self._side):\n            yield\n", "        if True:\n            yield\n"),
    ("only the smallest program is looked at", FORM, "if unpacking is not None and wrong:", "if unpacking is not None and wrong and n == min(sizes):"),
    ("only the first batch is looked at", LOOK, "for first in range(0, len(self.words), rows):", "for first in (0,):"),
    ("the special boards are not looked at", LOOK, "[CBoard.from_board(b) for b in special().values()] + played(", "played("),
    ("the record does not say what was looked at", FORM, '{"unpacked_positions": _LOOKED_AT[net]} if net in _LOOKED_AT else {}', "{}"),
    ("the programs are looked at again for every net", FORM, "None if evaluator.model in _LOOKED_AT else Unpacking()", "Unpacking()"),
    ("who names no form is taken for one with planes", FORM, "        packed = (folder / PACKED_MARK).exists()\n", "        packed = False\n"),
    ("a player with planes takes a packed folder", FORM, "        return None if packed else", "        return None if True else"),
    ("a packed player takes a folder with planes", FORM, "    if not packed or not folder.exists() or", "    if True or not folder.exists() or"),
    ("a packed folder is not marked", FORM, "    if packed:\n        from chess_anti_engine.simple_rl.common import write_json_atomic\n", "    if False:\n        from chess_anti_engine.simple_rl.common import write_json_atomic\n"),
    ("the collect empties a folder of any form", COLLECT, "compiled_forward.empty_cache(folder, spec.settings.packed_input)", "compiled_forward.empty_cache(folder)"),
    ("a player with nothing left to play is refused", CHECKS, "(n > 0 or (n == 0 and nothing_left(p)))", "(n > 0)"),
    ("the same for what nothing reads", CHECKS, 'x["turns"] > 0 or nothing_left(p)', 'x["turns"] > 0'),
    ("any player that was killed had nothing left", CHECKS, ' and player.get("games_this_attempt") == 0', ""),
    ("a player need not have been killed for it", CHECKS, 'bool(player.get("resumes")) and ', ""),
    ("the loop drops the option", LOOP, "packed_input=a.packed_input,", ""),
    ("a player does not look at what its net was fed", COLLECT, "    if packed is not settings.packed_input or (played_games and (packed_run > 0) is not packed):\n", "    if False:\n"),
    ("a finished process is kept whatever it says", COLLECT, 'done.get("packed_input_realised", False) is not spec.settings.packed_input', "False"),
    ("the seal takes any record", COLLECT, 'any(r.get("packed_input_realised", False) is not settings.packed_input for r in records)', "False"),
    ("the record does not name the setting", COLLECT, '"forward_form", "forward_helpers", "drop_unread", "packed_input"):\n', '"forward_form", "forward_helpers", "drop_unread"):\n'),
    ("the setting goes with any forward", COLLECT, "        if settings.packed_input:\n", "        if False:\n"),
    ("any value is a setting", COLLECT, "    if type(settings.packed_input) is not bool:\n", "    if False:\n"),
    ("the rows on the processor are not counted", EV, "            if self._packed_rows:\n                self._packed_rows_run += bsz\n            spans", "            spans"),
    ("the cache takes the two forms for one net", EV, '"warm_steady_call_s", "_packed_rows_run",', '"warm_steady_call_s", "_packed_rows_run", "_packed_rows",'),
    ("the evaluator takes any words", EV, "elif x.ndim != 2 or x.shape[1] != _PACKED_ROW_WORDS or x.dtype != np.int64:", "elif x.ndim != 2:"),
    ("packed rows without a compiled net", EV, '    if compiled_sizes is None:\n        raise ValueError("a net that takes packed rows runs', '    if False:\n        raise ValueError("a net that takes packed rows runs'),
    ("the direct transport takes the net", EV, '        if self._packed_rows:\n            return "its net', '        if False:\n            return "its net'),
    ("no look at the unpacking before the first game", FORM, "if unpacking is not None and wrong:", "if False:"),
    ("the programs of the two forms are one", FORM, '    return {**cache_key(), "packed":', '    return cache_key() or {"packed":'),
    ("a player that stays takes the next net in the old form", FORM, "parts(held), parts(type(held)(model))", "parts(held), parts(FastForward(model))"),
    ("the count is not set to none for the next generation", FORM, " = evaluator._packed_rows_run = 0", " = 0"),
    ("any input is said to be in the words", PACK, "!= (HISTORY, FEATURES):", "== ():"),
    ("the storm is divided the other way", NET, "1.0 - (7 - torch.arange(8)).float() / 7.0", "torch.arange(8).float() / 7.0"),
    ("the clock is multiplied in place of divided", NET, ".clamp(max=100).float() / 100.0", ".clamp(max=100).float() * 0.01"),
    ("two kinds of men take each other's moves", NET, "(1, 2, 3, 4, 5, 0)", "(1, 3, 2, 4, 5, 0)"),
    ("more than four attackers show", NET, "(attackers.to(kind) * 0.25).clamp(max=1.0)", "(attackers.to(kind) * 0.25)"),
    ("the roots of a turn go as planes", TURN, "            if takes_packed_rows(eval_impl):", "            if False:"),
    ("a run passes whose players fed nothing packed", CHECKS, "type(n) is int and (n > 0 or", "n is None or (n >= 0 or"),
    ("a table may ask for it beside any forward", TABLE, 'check(not self.run_change.get("packed_input", False) or', "check(True or"),
    # from here on the C is built anew
    ("no en passant is file h", ROW, "(b->ep_square & 7) : 8) << 20", "(b->ep_square & 7) : 7) << 20"),
    ("the clock goes on after 100", ROW, "(b->halfmove_clock > 100 ? 100 : b->halfmove_clock)", "(b->halfmove_clock & 127)"),
    ("black's castling is white's", ROW, "our_q = white ? WQ_CASTLE : BQ_CASTLE", "our_q = WQ_CASTLE"),
    ("the history begins one ply late", ROW, "(b->hist_head - 1 - h +", "(b->hist_head - 2 - h +"),
    ("a short history is never filled", ROW, "if (b->hist_fill) memcpy", "if (0) memcpy"),
    ("a man on the en passant square counts once", ROW, "if (ep & f->occ[1 - s])", "if (0)"),
    ("a repetition is said of the ply before", ROW, "(hist_rep[h] != 0) << (h + 1)", "(hist_rep[h] != 0) << h"),
    ("discoveries while a check stands", ROW, "            if (gives_check)\n", "            if (0)\n"),
    ("the count of attackers runs over", ROW, "    c[0] |= overflow;\n    c[1] |= overflow;\n", "    (void)overflow;\n"),
    ("the storm counts the ranks", ROW, "closeness = 7 - abs(", "closeness = abs("),
    ("the cache digests all but the last word of a packed row", TREE, "lec_row_digest(dst, row_bytes, &key[1], &key[2]);", "lec_row_digest(dst, g->enc_form == ENC_ROW_PACKED ? row_bytes - 8 : row_bytes, &key[1], &key[2]);"),
    ("the cache digests the men of a packed row alone", TREE, "lec_row_digest(dst, row_bytes, &key[1], &key[2]);", "lec_row_digest(dst, g->enc_form == ENC_ROW_PACKED ? 96 : row_bytes, &key[1], &key[2]);"),
    ("the search packs any history", TREE, "        else if (input_history_lc0_root != 2)\n            why", "        else if (0)\n            why"),
]


def failed(which: str) -> set[str]:
    out = ROOT / "out.xml"
    out.unlink(missing_ok=True)
    began = time.monotonic()
    try:
        subprocess.run([sys.executable, "-u", "-m", "pytest", "-v", "--tb=short", "--show-capture=no", f"--junitxml={out}", "-k", which, "tests/test_packed_row.py"], cwd=ROOT, check=False, stdout=LOG.open("w"), timeout=LIMIT_S)
    except subprocess.TimeoutExpired:
        return {f"HANGS for {LIMIT_S} s in " + LOG.read_text().splitlines()[-1]}
    cases = list(ET.parse(out).getroot().iter("testcase"))
    print("seconds", round(time.monotonic() - began, 1), "tests", len(cases), flush=True)
    assert cases, LOG.read_text()[-3000:]
    return {str(c.get("name")) for c in cases if c.find("failure") is not None or c.find("error") is not None}


def build() -> None:
    subprocess.run(["uv", "sync", "--locked", "--extra", "dev", "--extra", "cpu", "--reinstall-package", "chess-anti-engine"], cwd=ROOT, check=True, capture_output=True)


part, parts = int(sys.argv[1]), int(sys.argv[2])
for which in (f"not {SLOW}", SLOW):
    if bad := failed(which):
        text = LOG.read_text()
        print(text[text.index("= FAILURES ="):][:9000])
        raise SystemExit(f"without a fault: {bad}")
missed = []
mine = FAULTS[part::parts]
for name, file, there, instead in mine:
    at = ROOT / file
    text = at.read_text()
    assert text.count(there) == 1, (name, text.count(there))
    at.write_text(text.replace(there, instead))
    in_c = file.endswith((".h", ".c"))
    if in_c:
        build()
    seen = failed(f"not {SLOW}")
    if not seen:        # the collect with torch's own compiler takes minutes: asked only where no other test sees it
        seen = failed(SLOW)
    at.write_text(text)
    if in_c:
        build()
    print("SEEN" if seen else "MISSED", name, sorted(seen), flush=True)
    missed += [] if seen else [name]
print("FAULTS", len(mine), "MISSED", missed)
raise SystemExit(bool(missed))
