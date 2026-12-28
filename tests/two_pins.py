"""The same tiny line with the whole set on, made at two pins, by the real supervisor, conductor, jobs and players of each (tests/block_tiny.py). This branch only.

    two_pins.py first <tree> <out>       the sealed tiny parent run and link 1, three generations in one block
    two_pins.py next <tree> <out>        link 2, which goes on from it, three more
    two_pins.py compare <out> <out> ..   every bit of the generations of both links, and which way each learn step read the ledger

Each command is a process of its own with the code of <tree> alone, so a line can change its pin between the links, as the real one does."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def ways(run: Path, base: int) -> list[str]:
    out = []
    for d in sorted((run / "A/loop").glob("gen_*")):
        if int(d.name[4:]) > base:
            said = json.loads((d / "train/manifest.json").read_text()).get("ledger_read")
            out.append("the old way" if said is None else said["way"] + (" and compared" if "equals" in said else ""))
    return out


def main() -> int:
    what = sys.argv[1]
    if what == "compare":
        outs = [Path(x) for x in sys.argv[2:]]
        said = [{k: json.loads((o / f"{k}.json").read_text()) for k in ("link1", "link2")} for o in outs]
        bad = 0
        for o, x in zip(outs, said, strict=True):
            for k in ("link1", "link2"):
                a, b = said[0][k]["bits"], x[k]["bits"]
                other = sorted(n for n in a.keys() | b.keys() if a.get(n) != b.get(n))
                metrics = [n for n in b if n.endswith("train/metrics.json")]
                print(f"{o.name} {k}: made by {x[k]['tree']}; {len(b)} files, {len(other)} other than {outs[0].name}'s {other[:4]}; "
                      f"{len(metrics)} metrics.json among them; ledger {x[k]['ways']}")
                bad += bool(other) or len(metrics) != 3
        print("EQUAL" if not bad else "NOT EQUAL")
        return int(bool(bad))
    tree, out = Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
    sys.path[0] = str(tree)
    os.chdir(tree)
    from unittest.mock import patch

    from chess_anti_engine.simple_rl import learn
    from tests import block_tiny as bt
    from tests import run_tiny as rt
    from tests import test_run_older_net as older
    from tests import vp_tiny
    from tests.test_collect_compiled_forward import DESIGN

    assert Path(learn.__file__).is_relative_to(tree)
    assert Path(bt.__file__).is_relative_to(tree)
    out.mkdir(exist_ok=True)
    with patch("tests.test_simple_rl_resume.TINY_ARCH", {**DESIGN, "num_layers": 1}), patch.object(vp_tiny, "RECIPE", [*vp_tiny.RECIPE, "--eval-chunk-rows", "96"]), \
            patch.object(vp_tiny, "N", {"A": 1, "B": 1, "H": 1}):
        if what == "first":
            (out / "vp").mkdir()
            with rt.sealed_vp(out / "vp") as vp:
                w = older._made(older._older(vp, out / "w", 3, trainer_first=True, beside=True), [0])
                table = json.loads(w.file.read_text())["tables"]["TB"]
                (out / "state.json").write_text(json.dumps({"vp": {"run": str(vp.run), "probe": vp.probe, "root": str(vp.root)}, "table": table, "run": str(w.run)}))
        else:
            s = json.loads((out / "state.json").read_text())
            with vp_tiny.opened():
                vp = SimpleNamespace(run=Path(s["vp"]["run"]), probe=s["vp"]["probe"], root=Path(s["vp"]["root"]))
                before = SimpleNamespace(at=out / "w", run=Path(s["run"]))
                w = older._made(older._next(before, vp, s["table"], 2, {}), [0])
        assert older._early(w) == [False, True, True], older._early(w)
        older._nets(w)
        link = "link1" if what == "first" else "link2"
        (out / f"{link}.json").write_text(json.dumps({"tree": tree.name, "bits": w.bits(), "ways": ways(w.run, w.base)}))
    print(f"{out.name} {link}: {len(w.generations())} generations at {tree.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
