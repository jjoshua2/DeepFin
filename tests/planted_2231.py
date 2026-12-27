"""Side branch of a review only: one planted fault, and the test that must fail. ``python tests/planted_2231.py NAME``."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL, TINY = "tests/test_beside_play_tool.py", "tests/vp_tiny.py"
KNOWN = "docs/experiments/source/2026-12-26-beside-play-whole-set/known.py.txt"
CLOCK = "docs/experiments/source/2026-12-24-compiled-forward-clock/clocktest.py.txt"
GAMES = f"{TOOL}::test_the_known_games_are_played_from_a_copy_of_new_programs"
WALK = "tests/test_run_older_net.py::test_a_line_takes_the_set_at_a_change_of_link_goes_on_with_it_and_goes_back"
LENIENT = '''    return {str(rel): sha(q) for q in sorted(src.rglob("*")) if q.is_file()
            if str(rel := q.relative_to(src)) in ("probe.npz", "run_config.json")
            or (rel.parts[0].startswith("gen_") and int(rel.parts[0][4:]) <= b and str(rel) != f"gen_{b:04d}/phase.json")}
'''
NUDGE = '''    digest, rows = usual(given)
    whole = torch.load(given / "net2.pt", map_location="cpu", weights_only=False)
    x = max((v for v in whole["model"].values() if v.is_floating_point() and v.ndim > 1), key=lambda v: v.numel())
    x.mul_(1.001)
    torch.save(whole, given / "net2.pt")
'''
FAULTS = {
    "none": (None, "", "", GAMES),
    "the program plays with another seed": (KNOWN, 'forward_form=ct.FORMS["F"], forward_helpers=False)', 'forward_form=ct.FORMS["F"], forward_helpers=False, seed=78)', GAMES),
    "the program plays the net before": (TOOL, '"net": "net2.pt"', '"net": "net1.pt"', GAMES),
    "one weight matrix differs by a thousandth": (TOOL, "    digest, rows = usual(given)\n", NUDGE, GAMES),
    "the program computes with two threads": (CLOCK, 'OMP_NUM_THREADS="1"', 'OMP_NUM_THREADS="2"', GAMES),
    "the usual collect computes with two threads": (TOOL, "        torch.set_num_threads(1)\n", "        torch.set_num_threads(2)\n", GAMES),
    "the program's side does not say its count": (TOOL, '"collect.proc_specs = specs\\n")', '"")', GAMES),
    "the lenient file list again": (TINY, '    """The real inventory, which refuses', LENIENT + '    """The real inventory, which refuses', WALK),
}


def main() -> int:
    name = sys.argv[1]
    file, there, fault, test = FAULTS[name]
    if file is not None:
        path = ROOT / file
        text = path.read_text()
        assert text.count(there) == 1, text.count(there)
        path.write_text(text.replace(there, fault))
    r = subprocess.run([sys.executable, "-m", "pytest", "--tb=short", "-p", "no:cacheprovider", "-m", "", test], cwd=ROOT, capture_output=True, text=True, check=False)
    lines = [x[:330] for x in r.stdout.splitlines() if x.startswith("E  ")]
    print("RESULT", name, "->", {0: "passes", 1: "fails"}.get(r.returncode, r.returncode), "|", " / ".join(lines[:2]))
    if "lenient" in name:
        print("\n".join(x[:260] for x in r.stdout.splitlines() if x.startswith(("E  ", "tests/", ">")))[-5000:])
    if r.returncode not in (0, 1) or not (lines or r.returncode == 0):
        print(r.stdout[-3000:], r.stderr[-1500:])
    return int((r.returncode == 0) != (name == "none"))


if __name__ == "__main__":
    sys.exit(main())
