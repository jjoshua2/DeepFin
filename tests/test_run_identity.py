"""A link that names the identity collect of an earlier one (scripts/run_identity.py): on the CPU by the real claim, supervisor, phase code and recount (tests/run_tiny.py), and what the
claim refuses."""
from __future__ import annotations

import json
import os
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

SEEN = {"boot": "b", "driver": "d", "packages": "p"}


class Walk(rt.Walk):
    """Its identity job says what it sees of the machine. ``names``: the run whose identity collect its permit names."""

    def __init__(self, *a: Any, names: Path | None = None, **kw: Any) -> None:
        super().__init__(*a, **kw)
        if names is not None:
            permit = {**read(self.permit), run_identity.FIELD: {"run": str(names), "end_sha256": sha(names / "end.json")}}
            self.permit.unlink()
            write(self.permit, permit)

    def sees(self) -> str:
        return run_identity.SAYS + json.dumps(SEEN) + "\n"


@pytest.fixture(autouse=True)
def few(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_table, "N_MIN", 1)


@pytest.fixture(scope="module")
def line(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SimpleNamespace]:
    """Three links of one generation. The first makes the identity collect, and the other two name it."""
    tmp = tmp_path_factory.mktemp("line")
    with rt.sealed_vp(tmp_path_factory.mktemp("vp").resolve()) as vp, patch.object(run_table, "N_MIN", 1), rt.around(vp), \
            patch.object(run_identity, "ground", lambda _: dict(SEEN)):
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
    monkeypatch.setattr(run_identity, "ground", lambda _: dict(now))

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


Sealed = Callable[..., tuple[dict[str, Any], dict[str, Any]]]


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
    for k in run_identity.SAME:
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


def test_this_interpreter_has_packages() -> None:
    assert run_identity.packages(Path(sys.prefix) / "bin/python") == run_identity.packages(Path(sys.prefix) / "bin/python")


def test_only_the_identity_job_says_it_and_only_when_it_is_let_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    write(tmp_path / "start.json", {"gpu_python": "/py"})
    did: list[Any] = []

    def gate(*a: Any, **kw: Any) -> None:
        did.append((a, kw))
        print("RUN_ADMITTED", flush=True)

    monkeypatch.setattr(rl_run_phase, "gate", gate)
    monkeypatch.setattr(run_identity, "ground", lambda python: {"boot": python})
    rl_run_phase._admits_the_identity(tmp_path, False)
    assert did == [((tmp_path, False), {"identity": True})]
    assert capsys.readouterr().out == f'RUN_ADMITTED\n{run_identity.SAYS}{{"boot": "/py"}}\n'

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
        monkeypatch.setattr(sys, "argv", ["operator", "--line-permit", str(w.line_permit), "--identity-played", str(line.runs[0]), "before-permit", "--run", str(w.run), "--bank", a["bank"],
                                          "--gpu-python", "/py", "--vsc", a["vsc"], "--parent", a["parent"]["run"], "--end-sha256", a["parent"]["end_sha256"]])
        assert vp_operator.main() == 0
    assert seen[0][run_identity.FIELD] == {"run": str(line.runs[0]), "end_sha256": sha(line.runs[0] / "end.json")}
