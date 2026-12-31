"""A link that names the identity collect of an earlier one (scripts/run_identity.py): on the CPU by the real claim, supervisor, phase code and recount (tests/run_tiny.py), and what the
claim refuses."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from scripts import rl_run_phase, run_identity, run_table, vm_control, vp_operator
from scripts.tied_prepare import read, sha, write
from tests import run_tiny as rt

SEEN = {"boot": "b", "driver": "d", "packages": "p", "interpreter": "i", "stockfish": "s", "tables": "t"}
GROUND = run_identity.ground  # ``line`` has a stand-in in its place for as long as it is there


class Walk(rt.Walk):
    """Its identity job says what it sees of the machine. ``names``: the run whose identity collect its permit names."""

    def __init__(self, *a: Any, names: Path | None = None, **kw: Any) -> None:
        super().__init__(*a, **kw, permit={} if names is None else {run_identity.FIELD: {"run": str(names), "end_sha256": sha(names / "end.json")}})

    def sees(self) -> str:
        return run_identity.SAYS + json.dumps(SEEN) + "\n"


Sealed = Callable[..., tuple[dict[str, Any], dict[str, Any]]]


@pytest.fixture(autouse=True)
def few(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_table, "N_MIN", 1)


@pytest.fixture(scope="module")
def line(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SimpleNamespace]:
    """Three links of one generation. The first makes the identity collect, and the other two name it."""
    tmp = tmp_path_factory.mktemp("line")
    with rt.sealed_vp(tmp_path_factory.mktemp("vp").resolve()) as vp, patch.object(run_table, "N_MIN", 1), rt.around(vp), \
            patch.object(run_identity, "ground", lambda *_: dict(SEEN)):
        out = SimpleNamespace(tmp=tmp, vp=vp, table=rt.changed(rt.a_chain(vp.probe, n=1), ("chain", "links"), 4), runs=[], launched=[], counts=[])
        parent = vp.run
        for link in (1, 2, 3):
            with Walk(tmp, out.table, parent, link=link, names=out.runs[0] if out.runs else None) as w:
                w.command.only_a_claim(w.a)
                assert w.start() == 0
                out.counts.append(w.recount())
                out.launched.append(w.launched)
            out.runs.append(parent := w.run)
        yield out


def test_a_link_that_names_the_collect_of_an_earlier_one_makes_none(line: SimpleNamespace) -> None:
    assert line.launched == [["I", "A-5"], ["A-6"], ["A-7"]]
    named = {"run": str(line.runs[0]), "end_sha256": sha(line.runs[0] / "end.json"), "ground": SEEN}
    starts, ends = ([read(run / f"{x}.json") for run in line.runs] for x in ("start", "end"))
    assert [x.get(run_identity.FIELD) for x in starts] == [None, named, named]
    assert [x["identity"] for x in ends[1:]] == [named, named]
    assert ends[0]["identity"]["same"] is True
    assert [c["identity"] for c in line.counts] == [x["identity"] for x in ends]
    assert [sorted(p.name for p in (run / "identity").iterdir()) for run in line.runs] == [[vm_control.IDENTITY_LABEL], [], []]
    assert [[j["name"] for j in x["jobs"]] for x in ends] == [["I_a00_0", "A-5_a00_0"], ["A-6_a00_0"], ["A-7_a00_0"]]


def test_the_claim_looks_whether_the_machine_is_the_same(line: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """A verify or a resume does not: the machine may have been started again since."""
    now = dict(SEEN)
    monkeypatch.setattr(run_identity, "ground", lambda *_: dict(now))

    def claims(names: Path | None) -> None:
        w = Walk(line.tmp, line.table, line.runs[2], link=4, names=names)
        try:
            with w:  # it reads the permit
                w.command.only_a_claim(w.a)
        finally:
            for x in (w.permit, w.line_permit):
                x.unlink()

    with rt.around(line.vp):
        claims(line.runs[0])
        with pytest.raises(ValueError, match=f"{line.runs[2].name} did not make the collect itself"):
            claims(line.runs[2])
        for k in SEEN:
            now[k] = "another"
            with pytest.raises(ValueError, match=f"another {k} than when {line.runs[0].name} made the collect: it is due"):
                claims(line.runs[0])
            claims(None)  # a permit that names none asks for nothing
            now[k] = SEEN[k]


@pytest.mark.parametrize(("then", "now", "other"), [
    ({**SEEN, "driver": "2"}, SEEN, "driver"), ({**SEEN, "interpreter": "2", "boot": "2"}, SEEN, "boot, interpreter"), ({k: SEEN[k] for k in SEEN if k != "interpreter"}, SEEN, "interpreter"),
    (SEEN, {k: SEEN[k] for k in SEEN if k != "driver"}, "driver"), (SEEN, {**SEEN, "packages": None}, "packages"), ({**SEEN, "driver": None}, SEEN, "driver"),
    ({**SEEN, "driver": None}, {**SEEN, "driver": None}, "driver"), ({k: SEEN[k] for k in SEEN if k not in ("stockfish", "tables")}, SEEN, "stockfish, tables")])
def test_what_one_of_them_does_not_name_or_did_not_see_is_another(sealed: Sealed, monkeypatch: pytest.MonkeyPatch, then: dict[str, Any], now: dict[str, Any], other: str) -> None:
    """As the log of a job from before a part was looked at. Two that both saw nothing are not the same."""
    entry, _ = sealed()
    monkeypatch.setattr(run_identity, "ground", lambda *_: now)
    with pytest.raises(ValueError, match=f"identity_played: another {other} than when LL-01-20261231 made the collect"):
        run_identity.still({**entry, "ground": then}, "/py")
    monkeypatch.setattr(run_identity, "ground", lambda *at: dict(SEEN) if at == ("/py", "/bank") else {})
    run_identity.still({**entry, "ground": SEEN}, "/py")


@pytest.fixture
def sealed(tmp_path: Path) -> Sealed:
    def make(start: dict[str, Any] | None = None, end: dict[str, Any] | None = None, log: str = run_identity.SAYS + json.dumps(SEEN) + "\n") -> tuple[dict[str, Any], dict[str, Any]]:
        """(what a permit names, the permit) of a run whose records say this."""
        run = tmp_path / "LL-01-20261231"
        (run / "jobs").mkdir(parents=True)
        same = {"bank": "/bank", "revision": "a" * 40, "native": {"x": "1"}, "gpu_python": "/py", "vsc": "/vsc"}
        write(run / "start.json", {**same, **(start or {})})
        jobs = []
        for name, text in (("I_a00_0", "refused\n"), ("I_a00_1", "RUN_ADMITTED\n" + log), ("A-1_a00_0", "")):
            (run / f"jobs/{name}.log").write_text(text)
            write(run / f"jobs/{name}.json", {"log": sha(run / f"jobs/{name}.log")})
            jobs.append({"name": name, "sha": sha(run / f"jobs/{name}.json")})
        write(run / "end.json", {"start": sha(run / "start.json"), "identity": {"same": True}, "jobs": jobs, **(end or {})})
        return {"run": str(run), "end_sha256": sha(run / "end.json")}, {**same, "run": str(tmp_path / "LL-02-20261231")}
    return make


def test_what_the_records_must_say(sealed: Sealed) -> None:
    entry, a = sealed()
    assert run_identity.played(entry, a) == {**entry, "ground": SEEN}
    for k in ("bank", "revision", "native", "gpu_python", "vsc"):  # by name: a field that is taken out of the list there is missed here
        with pytest.raises(ValueError, match=f"LL-01-20261231 had another {k}"):
            run_identity.played(entry, {**a, k: "another"})
    for bad in (None, {**entry, "x": 1}, {"run": entry["run"]}):
        with pytest.raises(ValueError, match="identity_played fields"):
            run_identity.played(bad, a)
    for bad, of in (({**entry, "end_sha256": "0" * 64}, a), (entry, {**a, "run": "/elsewhere/LL-02-20261231"}), ({**entry, "run": "LL-01-20261231"}, a)):
        with pytest.raises(ValueError, match="no sealed run beside this one"):
            run_identity.played(bad, of)


@pytest.mark.parametrize(("make", "why"), [
    ({"start": {run_identity.FIELD: {}}}, "did not make the collect itself"), ({"end": {"identity": {"same": False}}}, "did not make the collect itself"),
    ({"end": {"identity": {}}}, "did not make the collect itself"), ({"end": {"start": "0" * 64}}, "the start record of"), ({"log": ""}, "does not say what it saw"),
    ({"log": 2 * (run_identity.SAYS + "{}\n")}, "does not say what it saw")])
def test_a_run_that_cannot_be_named(sealed: Sealed, make: dict[str, Any], why: str) -> None:
    entry, a = sealed(**make)
    with pytest.raises(ValueError, match=why):
        run_identity.played(entry, a)


@pytest.mark.parametrize("file", ["I_a00_1.log", "I_a00_1.json"])
def test_a_log_or_a_record_that_was_changed(sealed: Sealed, file: str) -> None:
    entry, a = sealed()
    path = Path(entry["run"]) / "jobs" / file
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="the job I_a00_1 of LL-01-20261231"):
        run_identity.played(entry, a)


def test_what_is_seen_of_the_machine(tmp_path: Path) -> None:
    """Of the driver its files, or the kernel's own word; of the interpreter all that is installed for it."""
    with pytest.raises(ValueError, match="no files of a graphics driver"):
        run_identity.driver(tmp_path)
    wsl = tmp_path / "usr/lib/wsl"
    for x in ("lib", "drivers/nv_one", "drivers/other"):
        (wsl / x).mkdir(parents=True)
    (wsl / "lib/libcuda.so.1").write_text("1")
    seen = [run_identity.driver(tmp_path)]
    assert run_identity.driver(tmp_path) == seen[0]
    (wsl / "drivers/another").mkdir()
    assert run_identity.driver(tmp_path) == seen[0]
    (wsl / "drivers/nv_two").mkdir()
    seen.append(run_identity.driver(tmp_path))
    os.utime(wsl / "lib/libcuda.so.1", (1, 1))
    seen.append(run_identity.driver(tmp_path))
    (tmp_path / "proc/driver/nvidia").mkdir(parents=True)
    (tmp_path / "proc/driver/nvidia/version").write_text("620")
    seen.append(run_identity.driver(tmp_path))
    (tmp_path / "proc/driver/nvidia/version").write_text("621")
    seen.append(run_identity.driver(tmp_path))
    assert len(set(seen)) == 5

    python, site = tmp_path / "venv/bin/python", tmp_path / "venv/lib/python3.13/site-packages"
    with pytest.raises(ValueError, match="no packages are found for"):
        run_identity.packages(python)
    (site / "torch-2.13.0.dist-info").mkdir(parents=True)
    (site / "torch-2.13.0.dist-info/RECORD").write_text("")
    seen = [run_identity.packages(python)]
    os.utime(site / "torch-2.13.0.dist-info/RECORD", (1, 1))  # the same version, installed again
    seen.append(run_identity.packages(python))
    (site / "numpy-2.4.0.dist-info").mkdir()
    seen.append(run_identity.packages(python))
    assert len(set(seen)) == 3


def test_another_file_in_the_place_of_the_interpreter_or_a_library_is_seen(tmp_path: Path) -> None:
    """As after an upgrade of the system: the same names, the same links to them, no boot. The interpreter is a stand-in, which says what it has loaded."""
    system, python = tmp_path.resolve() / "usr", tmp_path / "venv/bin/python"
    for x in ("bin", "lib"):
        (system / x).mkdir(parents=True)
    python.parent.mkdir(parents=True)
    python.symlink_to(system / "bin/python3")
    (system / "bin/python3").symlink_to("python3.10")
    libraries = [system / "lib" / x for x in ("libc.so.6", "libgomp.so.1.0.0", "libm.so.6", "libpython3.10.so.1.0", "libstdc++.so.6.0.30")]

    def installs(version: str, says: list[Path] = libraries, code: int = 0) -> None:
        (system / "bin/python3.10").write_text("\n".join(["#!/bin/sh", f"# {version}", *(f"echo '{x}'" for x in says), f"exit {code}"]) + "\n")
        (system / "bin/python3.10").chmod(0o755)
        os.utime(system / "bin/python3.10", (1, 1))  # of another size

    for x in libraries:
        x.write_text("1")
        os.utime(x, (1, 1))
    installs("3.10.12-1~22.04.15")
    seen = [run_identity.interpreter(python)]
    assert run_identity.interpreter(python) == seen[0]
    installs("3.10.12-1~22.04.18.1")
    seen.append(run_identity.interpreter(python))
    for x in libraries:
        x.write_text("2")
        os.utime(x, (2, 2))  # of the same size
        seen.append(run_identity.interpreter(python))
    assert len(set(seen)) == 7
    for say, code in (*(([x for x in libraries if x is not needed], 0) for needed in libraries if "python" not in needed.name), ([], 0), (libraries, 1)):
        installs("another", say, code)
        with pytest.raises(ValueError, match="does not say what it runs on"):
            run_identity.interpreter(python)


def _puts(path: Path, text: str = "1", time: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.utime(path, (time, time))


def _leads(link: Path, to: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    link.unlink(missing_ok=True)
    link.symlink_to(to)


@pytest.fixture
def places(sealed: Sealed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A bank whose recipe names a Stockfish by a link, and two folders of tables: one of them a link, and in the other one a table that is a link. What else a claim looks at stays as it is.
    ``claims`` is a claim that names a collect made with the files as they were."""
    at = tmp_path.resolve() / "machine"
    for x in ("engines/of-may", "engines/of-june", "store/KQvK.rtbw", "copy/KQvK.rtbw", "three/KQvK.rtbz", "six-of-may/KRBvKNP.rtbw", "six-of-may/KRBvKNP.rtbz", "six-of-june/KRBvKNP.rtbw", "six-of-june/KRBvKNP.rtbz"):
        _puts(at / x)
    for link, to in (("bin/stockfish", "engines/of-may"), ("three/KQvK.rtbw", "store/KQvK.rtbw"), ("six", "six-of-may")):
        _leads(at / link, at / to)
    manifest = at / "bank" / run_identity.SOURCE / "collect/manifest.json"
    _puts(manifest, json.dumps({"config": {"settings": {"sf_path": str(at / "bin/stockfish"), "syzygy": f"{at / 'three'}{os.pathsep}{at / 'six'}"}}}))
    monkeypatch.setattr(run_identity, "COLLECT_SHA", sha(manifest))
    for part in ("driver", "packages", "interpreter"):
        monkeypatch.setattr(run_identity, part, lambda *_, part=part: part)
    entry, _ = sealed(start={"bank": str(at / "bank")})
    then = GROUND("/py", str(at / "bank"))
    assert None not in then.values()
    monkeypatch.setattr(run_identity, "ground", GROUND)
    return SimpleNamespace(at=at, manifest=manifest, claims=lambda: run_identity.still({**entry, "ground": then}, "/py"))


@pytest.mark.parametrize(("swap", "other"), [
    (lambda at: _puts(at / "engines/of-may", "12"), "stockfish"), (lambda at: _puts(at / "engines/of-may", "2", 2), "stockfish"), (lambda at: _leads(at / "bin/stockfish", at / "engines/of-june"), "stockfish"),
    (lambda at: (at / "engines/of-may").unlink(), "stockfish"),
    *((lambda at, x=x: _puts(at / x, "12"), "tables") for x in ("store/KQvK.rtbw", "three/KQvK.rtbz", "six-of-may/KRBvKNP.rtbw", "six-of-may/KRBvKNP.rtbz")),
    *((lambda at, x=x: _puts(at / x, "2", 2), "tables") for x in ("store/KQvK.rtbw", "three/KQvK.rtbz", "six-of-may/KRBvKNP.rtbw", "six-of-may/KRBvKNP.rtbz")),
    (lambda at: _leads(at / "three/KQvK.rtbw", at / "copy/KQvK.rtbw"), "tables"), (lambda at: _leads(at / "six", at / "six-of-june"), "tables"),
    (lambda at: _puts(at / "three/KRvK.rtbw"), "tables"), (lambda at: (at / "three/KQvK.rtbz").unlink(), "tables"), (lambda at: (at / "store/KQvK.rtbw").unlink(), "tables"),
    (lambda at: (at / "six").unlink(), "tables"), (lambda at: _leads(at / "six", at / "engines"), "tables")])
def test_another_stockfish_or_another_table_is_seen_by_the_claim(places: SimpleNamespace, swap: Callable[[Path], None], other: str) -> None:
    """At the same place, which is all that the registered recipe names: another size, another time, a link that leads to another file with the same ones, one more, one that is gone.
    The collect's answer goes by both: its rows have Stockfish's labels, and it plays with the tables."""
    places.claims()
    swap(places.at)
    with pytest.raises(ValueError, match=f"identity_played: another {other} than when LL-01-20261231 made the collect"):
        places.claims()


def test_what_is_no_table_does_not_matter_and_another_recipe_does(places: SimpleNamespace) -> None:
    _puts(places.at / "three/readme.txt")
    places.claims()
    _puts(places.manifest, places.manifest.read_text() + " ")
    with pytest.raises(ValueError, match="another stockfish, tables than when"):
        places.claims()


def test_what_this_interpreter_runs_on() -> None:
    """The real one: its own file, not the environment's link to it, and the libraries of the system."""
    python = Path(sys.prefix) / "bin/python"
    said = subprocess.run([str(python), "-I", "-S", "-c", run_identity.LOADED, *run_identity.LIBRARIES], capture_output=True, text=True, check=True).stdout.splitlines()
    assert all(Path(x).is_file() and Path(x).resolve() == Path(x) for x in said), said
    assert all(any(Path(x).name.startswith(name) for x in said) for name in ("libc.so.6", "libm.so.6", "libstdc++.so.6", "libgomp.so.1")), said
    assert run_identity.interpreter(python) == run_identity.interpreter(python.resolve())


def test_what_cannot_be_looked_at_ends_no_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A machine without the driver's files where they are looked for, as every one without a card. The collect itself does not need to know."""
    looks = run_identity.driver
    monkeypatch.setattr(run_identity, "driver", lambda: looks(tmp_path))
    monkeypatch.setattr(run_identity, "ground", GROUND)
    seen = run_identity.ground(str(tmp_path / "none/bin/python"), str(tmp_path / "none"))
    assert {k: v is None for k, v in seen.items()} == {"boot": False, "driver": True, "packages": True, "interpreter": True, "stockfish": True, "tables": True}
    out, err = capsys.readouterr()
    assert out == ""  # before-permit's answer is read from there
    assert [x.split(":")[1] for x in err.splitlines()] == [f" the {k} cannot be looked at" for k in ("driver", "packages", "interpreter", "stockfish", "tables")]
    write(tmp_path / "start.json", {"gpu_python": str(tmp_path / "none/bin/python"), "bank": str(tmp_path / "none")})
    run_identity.says(tmp_path)
    assert json.loads(capsys.readouterr().out.removeprefix(run_identity.SAYS)) == seen


def test_this_interpreter_has_packages() -> None:
    assert run_identity.packages(Path(sys.prefix) / "bin/python") == run_identity.packages(Path(sys.prefix) / "bin/python")


def test_only_the_identity_job_says_it_and_only_when_it_is_let_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    write(tmp_path / "start.json", {"gpu_python": "/py", "bank": "/bank"})
    did: list[Any] = []

    def gate(*a: Any, **kw: Any) -> None:
        did.append((a, kw))
        print("RUN_ADMITTED", flush=True)

    monkeypatch.setattr(rl_run_phase, "gate", gate)
    monkeypatch.setattr(run_identity, "ground", lambda python, bank: {"boot": python, "tables": bank})
    rl_run_phase._admits_the_identity(tmp_path, False)
    assert did == [((tmp_path, False), {"identity": True})]
    assert capsys.readouterr().out == f'RUN_ADMITTED\n{run_identity.SAYS}{{"boot": "/py", "tables": "/bank"}}\n'

    def refuses(*_a: Any, **_kw: Any) -> None:
        raise SystemExit(8)

    monkeypatch.setattr(rl_run_phase, "gate", refuses)
    with pytest.raises(SystemExit):
        rl_run_phase._admits_the_identity(tmp_path)
    assert capsys.readouterr().out == ""


def test_the_operator_names_it(line: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    with rt.around(line.vp), Walk(line.tmp / "operator", line.table, line.runs[1], link=3) as w:
        a = read(w.permit)
        monkeypatch.setattr(vp_operator.vo_operator, "before_permit", lambda args, checks, control, more: seen.append(more) or {})
        monkeypatch.setattr(vp_operator.vo_operator, "report", lambda out: 0)
        monkeypatch.setattr(sys, "argv", ["operator", "--line-permit", str(w.line_permit), "--identity-played", str(line.runs[0]), "--programs", "/p/forward-cache", "before-permit", "--run", str(w.run), "--bank", a["bank"],
                                          "--gpu-python", "/py", "--vsc", a["vsc"], "--parent", a["parent"]["run"], "--end-sha256", a["parent"]["end_sha256"]])
        assert vp_operator.main() == 0
    assert seen[0]["programs"] == "/p/forward-cache"
    assert seen[0][run_identity.FIELD] == {"run": str(line.runs[0]), "end_sha256": sha(line.runs[0] / "end.json")}
