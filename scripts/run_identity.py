"""The identity collect of an earlier link in place of a new one. Off unless a link's permit names it (``identity_played``).

The first job of a run plays a few registered games and compares them with those of a sealed run (``vn_control.identity_compare``). It asks
whether this machine still plays the same games with this code. Its answer goes by the code, the native modules, the interpreter with its
packages, the driver, the card, Stockfish, the tablebases and the reference, and by nothing of the line: no net, no opening and no setting of
the table. Where none of these is another one the answer is the one that is sealed. So a link may name the link that has asked last, and then:

- by the records, at the claim and in every recount: that run is sealed, lies beside this one, made the collect itself and passed; its pin,
  its native modules, its interpreter and its reference are this permit's;
- by the machine, at the claim: what that job saw of it when it began (``RUN_GROUND`` in its log) is there now. That is the boot, the driver's
  files, the interpreter's packages, the interpreter itself with the libraries of the system that it runs on, and Stockfish and every table where
  the registered recipe names them. An upgrade puts others in their places, under the same names and without a boot. A card is not changed
  without a boot.

Otherwise the claim is refused, and a permit without the name makes the collect. What the job could not look at stands as ``null`` in its log and is
never the same later: the job goes on, because its own collect does not need it. A boot in the middle of a link is as before: a resume does
not repeat the collect, and the next link cannot name it any more. **Not compared** are the variables of the environment, which a job has from the
shell that starts its link, and the content of a file whose place, size and time are the same.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from scripts.head_timing_collect import COLLECT_SHA, SOURCE
from scripts.tied_prepare import check, read, sha
from scripts.vm_control import boot_id

FIELD, SAYS = "identity_played", "RUN_GROUND "
SAME = ("bank", "revision", "native", "gpu_python", "vsc")  # of a permit: all that the collect goes by
#: What the native modules and torch take from the system. The interpreter alone does not load the last two. (Torch brings a libgomp of its own, too: ``packages``.)
LIBRARIES = ("libc.so.6", "libm.so.6", "libstdc++.so.6", "libgomp.so.1")
#: Asked of the interpreter itself, because only its own loader knows which files it gets: every library that it has open with these.
LOADED = '''import ctypes, sys
for x in sys.argv[1:]: ctypes.CDLL(x)
for x in sorted({x.split(None, 5)[5].strip() for x in open("/proc/self/maps") if ".so" in x}): print(x)'''


def _digest(x: Any) -> str:
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def _stat(path: Path) -> tuple[int, int]:
    return (at := path.stat()).st_size, at.st_mtime_ns


def _behind(path: Path) -> tuple[str, int, int]:
    """Place, size and time of the file itself, behind every link to it."""
    return (str(at := path.resolve(strict=True)), *_stat(at))


def _files(folder: Path) -> list[tuple[str, int, int]]:
    return sorted((p.name, *_stat(p)) for p in folder.iterdir())


def driver(root: Path = Path("/")) -> str:
    """A digest of the graphics driver that a process would find now. Nothing is asked of the card. Under WSL the host puts the driver's files there."""
    kernel, wsl = root / "proc/driver/nvidia/version", root / "usr/lib/wsl"
    if kernel.exists():
        return _digest(kernel.read_text())
    check((wsl / "lib").is_dir() and (wsl / "drivers").is_dir(), "no files of a graphics driver are where they are looked for")
    return _digest([_files(wsl / "lib"), sorted(p.name for p in (wsl / "drivers").glob("nv*"))])


def packages(python: Path) -> str:
    """A digest of the names, versions and installation times of all that is installed for the interpreter ``python`` of a virtual environment."""
    found = sorted((p.name, (p / "RECORD").stat().st_mtime_ns if (p / "RECORD").exists() else None) for p in python.parent.parent.glob("lib/python*/site-packages/*.dist-info"))
    check(len(found) > 0, f"no packages are found for {python}")
    return _digest(found)


def interpreter(python: Path) -> str:
    """A digest of place, size and time of the interpreter's own file, behind every link to it, and of each library that it runs on. It starts for that, without its packages."""
    asked = subprocess.run([str(python), "-I", "-S", "-c", LOADED, *LIBRARIES], capture_output=True, text=True, check=False, timeout=60)
    loaded = asked.stdout.splitlines()
    check(asked.returncode == 0 and all(any(Path(x).name.startswith(name) for x in loaded) for name in LIBRARIES), f"{python} does not say what it runs on (exit {asked.returncode}): {asked.stderr[-300:]}")
    return _digest([_behind(Path(x)) for x in (python, *loaded)])


def recipe(bank: str) -> dict[str, Any]:
    """The sealed settings from which the collect takes the places of Stockfish and of the tables (``head_timing_collect.argv``)."""
    manifest = Path(bank) / SOURCE / "collect/manifest.json"
    check(sha(manifest) == COLLECT_SHA, f"{manifest} is not the registered recipe")
    return read(manifest)["config"]["settings"]


def stockfish(file: str) -> str:
    """A digest of place, size and time of the program: every row of the collect has its label, and the labels are compared."""
    return _digest(_behind(Path(file)))


def tables(path: str) -> str:
    """The same of every table in each folder of ``path``, as ``StrictSelfplayTablebase`` lists them. A table more or less is seen, too."""
    return _digest([[_behind(p) for p in sorted(Path(folder).iterdir()) if p.suffix in (".rtbw", ".rtbz")] for folder in path.split(os.pathsep)])


def ground(python: str, bank: str) -> dict[str, str | None]:
    """What there is of the machine now. None: it could not be looked at, and the reason goes to the error output."""
    at, seen = Path(python), dict[str, str | None]()
    for name, look in {"boot": boot_id, "driver": driver, "packages": lambda: packages(at), "interpreter": lambda: interpreter(at),
                       "stockfish": lambda: stockfish(recipe(bank)["sf_path"]), "tables": lambda: tables(recipe(bank)["syzygy"])}.items():
        try:
            seen[name] = look()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"{FIELD}: the {name} cannot be looked at: {exc}", file=sys.stderr, flush=True)
            seen[name] = None
    return seen


def says(run: Path) -> None:
    """For the identity job, once the gate has let it in. It ends no job."""
    start = read(run / "start.json")
    print(SAYS + json.dumps(ground(start["gpu_python"], start["bank"]), sort_keys=True), flush=True)


def played(entry: Any, a: dict) -> dict:
    """What the start record holds of the collect that the permit ``a`` names, from that run's sealed records alone."""
    check(isinstance(entry, dict) and set(entry) == {"run", "end_sha256"}, f"{FIELD} fields")
    run = Path(str(entry["run"]))
    check(run.is_absolute() and run.parent == Path(a["run"]).parent and sha(run / "end.json") == entry["end_sha256"], f"{FIELD}: no sealed run beside this one, or its seal is another")
    start, end = read(run / "start.json"), read(run / "end.json")
    check(end["start"] == sha(run / "start.json"), f"{FIELD}: the start record of {run.name}")
    other = [k for k in SAME if start[k] != a[k]]
    check(not other, f"{FIELD}: {run.name} had another {', '.join(other)}")
    check(FIELD not in start and end["identity"].get("same") is True, f"{FIELD}: {run.name} did not make the collect itself")
    job = [j for j in end["jobs"] if j["name"].startswith("I_")][-1]
    record, log = (run / "jobs" / f"{job['name']}.{x}" for x in ("json", "log"))
    check(sha(record) == job["sha"] and sha(log) == read(record)["log"], f"{FIELD}: the job {job['name']} of {run.name}")
    said = [json.loads(x.removeprefix(SAYS)) for x in log.read_text().splitlines() if x.startswith(SAYS)]
    check(len(said) == 1, f"{FIELD}: the job {job['name']} of {run.name} does not say what it saw of the machine")
    return {**entry, "ground": said[0]}


def still(entry: dict, python: str) -> None:
    """For a claim, after ``played``: the machine is as that job saw it. What one of the two did not see, or does not name, is another."""
    now = ground(python, read(Path(entry["run"]) / "start.json")["bank"])  # that run's bank is this permit's
    other = sorted(k for k in {*now, *entry["ground"]} if now.get(k) is None or now[k] != entry["ground"].get(k))
    check(not other, f"{FIELD}: another {', '.join(other)} than when {Path(entry['run']).name} made the collect: it is due, by a permit without {FIELD}")
