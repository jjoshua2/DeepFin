"""Does a new pin play the last generation of a link once more, byte for byte? The proof on the card that the line's rule for later pins asks for.

    replay.py layout --links <folder of the links> --name <line> --generation <g> --to <empty folder>    lays the inputs out: reading only, no card, some seconds
    replay.py play --inputs <that folder> --pin <worktree> --out <new folder>                            about five minutes of the card. Its last line says SAME or OTHER

The generation is played from its own net (the one that its collect names), its own settings, seeds and openings, and with a copy of **the programs that the link itself compiled**. So
nothing is compiled anew, and other games cannot come from another making of the programs: here the first answer counts. The player, the driver and the gate are those of the known games
(known.py, clocktest.py, besideplay.py), unchanged. SAME: games.jsonl equal byte for byte, and the same digest of the rows."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import sys
from pathlib import Path

import clocktest as ct
import known as kn

SCRIPTS = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layout(a: argparse.Namespace) -> int:
    from scripts.simple_rl_collect_gates import content_digest

    g, name = a.generation, f"gen_{a.generation:04d}"
    own = [d for d in sorted(a.links.iterdir()) if re.fullmatch(rf"{a.name}-\d\d-\d{{8}}", d.name) and (d / "A/loop" / name / "phase.json").is_file()]  # a copied lineage has no receipt
    if len(own) != 1:
        raise SystemExit(f"{len(own)} links have sealed generation {g}")
    loop = own[0] / "A/loop"
    folder, before = loop / name / "collect", loop / f"gen_{g - 1:04d}/collect/manifest.json"
    programs = loop / "forward-cache"

    def must_be(path: Path, digest: str) -> None:
        if sha(path) != digest:
            raise SystemExit(f"{path} is not what was sealed")

    must_be(folder / "manifest.json", ct.load(loop / name / "phase.json")["collect_sha"])
    m = ct.load(folder / "manifest.json")
    net, openings = m["inputs"]["checkpoint"], m["inputs"]["train_openings"]
    must_be(Path(net["path"]), net["sha256"])
    must_be(Path(openings["path"]), openings["sha256"])
    if not (programs / "filled.json").is_file():
        raise SystemExit("the link has no compiled programs")
    a.to.mkdir(parents=True)
    for source, to in ((folder / "manifest.json", f"manifest_{g}.json"), (before, f"manifest_{g - 1}.json"), (Path(net["path"]), "net.pt"), (Path(openings["path"]), "train.jsonl")):
        shutil.copyfile(source, a.to / to)
    d = content_digest(folder)
    if d["games_sha256"] != sha(folder / "games.jsonl"):
        raise SystemExit("games.jsonl is read from another place")
    ct.write(a.to / "generations.json", {"generations": [{"generation": g, "net": "net.pt", "manifest": f"manifest_{g}.json", "previous_manifest": f"manifest_{g - 1}.json"}],
                                         "known": {"digest": d["content_sha256"], "rows": d["rows"], "games_sha256": d["games_sha256"]}, "programs": str(programs), "link": own[0].name})
    ct.say(f"laid out: {name} of {own[0].name}, {d['rows']} rows, played by {Path(net['path']).parents[1].name}'s {Path(net['path']).name}")
    return 0


def ends_with_its_starter() -> None:
    """replay.sh looks for a game that begins, and nobody does after its death, also not after a KILL, which it cannot pass on. So Linux then sends this process a TERM, and a TERM ends all
    that it has started: the cell and its players are in its own group, because replay.sh begins a new session for it. The players would outlive the cell alone."""
    starter = os.environ.pop("REPLAY_STARTER", None)
    if starter is None:  # by hand
        return
    if os.getpgrp() != os.getpid():
        raise SystemExit("not started: this process does not lead a group of its own")
    signal.signal(signal.SIGTERM, lambda *_: os.killpg(os.getpgrp(), signal.SIGKILL))
    import ctypes

    ctypes.CDLL(None).prctl(1, int(signal.SIGTERM), 0, 0, 0)  # PR_SET_PDEATHSIG
    if os.getppid() != int(starter):
        raise SystemExit("not started: replay.sh ended before this process began")


def play(a: argparse.Namespace) -> int:
    ends_with_its_starter()
    given = ct.load(a.inputs / "generations.json")
    if a.out.exists():
        raise SystemExit(f"{a.out} is there already: every try has a folder of its own")
    if a.rehearsal and Path("/dev/dxg").exists():
        raise SystemExit("a rehearsal runs only where the card does not exist")
    a.dry = str(a.inputs / "generations.json") if a.rehearsal else ""
    if not a.rehearsal and a.inputs.resolve() != (ct.BANK / "inputs").resolve():
        raise SystemExit(f"the player reads its inputs from {ct.BANK / 'inputs'}")
    d = ct.Driver(a)
    kn.bring(Path(given["programs"]), d.out / "K/forward-cache")
    if not d.child("known", [str(SCRIPTS / "known.py"), "cell", "--run", str(d.out / "K"), "--out", str(d.out / "known.json"), *(["--dry", a.dry] if a.dry else [])], 0.0, ct.CELL_LIMIT_S):
        ct.say("NO ANSWER: the cell did not end well, see", d.out / "logs")
        return 1
    said = kn.answer(ct.load(d.out / "known.json"), given["known"], d.made_by["pin"])
    said["generation"] = given["generations"][0]["generation"]
    said["games_equal"] = sha(d.out / "K" / f"gen_{said['generation']:04d}" / "collect/games.jsonl") == given["known"]["games_sha256"]
    said["same"] = said["same"] and said["games_equal"]
    ct.write(d.out / "answer.json", said)
    ct.say("SAME" if said["same"] else "OTHER", json.dumps(said, sort_keys=True))
    return 0 if said["same"] else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    x, y = sub.add_parser("layout"), sub.add_parser("play")
    x.add_argument("--links", type=Path, required=True)
    x.add_argument("--name", required=True)
    x.add_argument("--generation", type=int, required=True)
    x.add_argument("--to", type=Path, required=True)
    y.add_argument("--inputs", type=Path, required=True)
    y.add_argument("--pin", required=True)
    y.add_argument("--out", type=Path, required=True)
    y.add_argument("--minutes", type=float, default=15.0)
    y.add_argument("--rehearsal", action="store_true", help="on the CPU, with a tiny generation; refuses where a card exists")
    a = p.parse_args()
    return layout(a) if a.cmd == "layout" else play(a)


if __name__ == "__main__":
    sys.exit(main())
