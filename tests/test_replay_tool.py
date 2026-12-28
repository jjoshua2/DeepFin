"""This branch only: the coordinator's replay of a link's last generation, for real on the processor (as test_the_known_games_are_played_from_a_copy_of_new_programs)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scripts.tied_prepare import read, sha, write
from tests._child_env import gpu_free_env

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"known.py": "2026-12-26-beside-play-whole-set/known.py.txt", "besideplay.py": "2026-12-26-beside-play-whole-set/besideplay.py.txt",
           "clocktest.py": "2026-12-24-compiled-forward-clock/clocktest.py.txt"}


def ends_with_a_killed_starter(tmp_path: Path, args: list[str], scripts: Path) -> None:
    """As replay.sh starts it. The real players run when the shell is killed, and nothing of the whole group is left."""
    env = {**gpu_free_env(dict(os.environ)), "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"}
    script = 'REPLAY_STARTER=$$ setsid "$@" > "$OUT" 2>&1 < /dev/null & echo $! > "$PID"; wait'
    shell = subprocess.Popen(["bash", "-c", script, "starter", sys.executable, "-B", str(scripts / "replay.py"), *args], env={**env, "OUT": str(tmp_path / "killed.log"), "PID": str(tmp_path / "pid")})

    def members(group: int) -> list[int]:
        found = []
        for d in Path("/proc").iterdir():
            if d.name.isdigit():
                try:
                    fields = (d / "stat").read_text().rsplit(")", 1)[1].split()
                except OSError:
                    continue
                if int(fields[2]) == group and fields[0] != "Z":
                    found.append(int(d.name))
        return found

    begun, group = time.monotonic(), 0
    players: list[Path] = []
    while len(players) < 2:  # both have their nets and play
        assert time.monotonic() < begun + 120, (tmp_path / "killed.log").read_text()[-2000:]
        assert shell.poll() is None, (tmp_path / "killed.log").read_text()[-2000:]
        time.sleep(0.05)
        group = int((tmp_path / "pid").read_text() or 0) if (tmp_path / "pid").exists() else 0
        log = tmp_path / "killed/logs/known.log"
        players = [Path("x")] * log.read_text().count("stamp collect_net_ready") if log.exists() else []
    there = members(group)
    assert len(there) >= 4, there  # replay.py, the cell, two players
    shell.kill()
    shell.wait()
    begun = time.monotonic()
    while members(group):
        assert time.monotonic() < begun + 10, members(group)
        time.sleep(0.02)
    print(f"killed starter: {len(there)} processes were gone after {time.monotonic() - begun:.2f} s")


@pytest.mark.skipif(Path("/dev/dxg").exists(), reason="the program refuses a rehearsal where a card exists")
def test_a_replay_says_same_for_the_same_games_and_other_for_others(tmp_path, monkeypatch):
    import torch

    from chess_anti_engine.simple_rl import collect
    from tests.simple_rl_helpers import quiet_stockfish
    from tests.test_collect_compiled_forward import _collect, _settings

    monkeypatch.setattr(collect, "_open_stockfish", quiet_stockfish)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for g in (1, 2, 3):
            _collect(tmp_path, _settings(eval_chunk_rows=96, games=2), g)
    finally:
        torch.set_num_threads(threads)
    link, scripts, pin = tmp_path / "links/TB-01-20261231", tmp_path / "bank/scripts", tmp_path / "pin"
    for d in (link / "A", scripts, pin):
        d.mkdir(parents=True)
    (link / "A/loop").symlink_to(tmp_path / "run")
    (tmp_path / "links/TB-02-20261231/A/loop").mkdir(parents=True)  # the next link holds copies without receipts
    for g in (2, 3):
        write(tmp_path / f"run/gen_{g:04d}/phase.json", {"collect_sha": sha(tmp_path / f"run/gen_{g:04d}/collect/manifest.json")})
    for name, source in SOURCES.items():
        shutil.copyfile(ROOT / "docs/experiments/source" / source, scripts / name)
    shutil.copyfile(ROOT / "tests/replay_tool.py", scripts / "replay.py")
    (pin / "sitecustomize.py").write_text(f"import sys\nsys.path.append({str(ROOT)!r})\nfrom chess_anti_engine.simple_rl import collect\nfrom tests.simple_rl_helpers import quiet_stockfish\n"
                                          "collect._open_stockfish = quiet_stockfish\n")
    who = ["-c", "user.name=a", "-c", "user.email=a@example.invalid", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "the pin"]):
        subprocess.run(["git", "-C", str(pin), *who, *args], check=True, capture_output=True)

    def runs(*args: str) -> subprocess.CompletedProcess[str]:
        env = {**gpu_free_env(dict(os.environ)), "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"}
        return subprocess.run([sys.executable, "-B", str(scripts / "replay.py"), *args], env=env, capture_output=True, text=True, timeout=900, check=False)

    inputs = tmp_path / "bank/inputs"
    laid = ["layout", "--links", str(tmp_path / "links"), "--name", "TB", "--generation"]
    assert "0 links have sealed generation 1" in runs(*laid, "1", "--to", str(inputs)).stderr  # no receipt
    done = runs(*laid, "3", "--to", str(inputs))
    assert done.returncode == 0, done.stdout + done.stderr
    assert sorted(p.name for p in inputs.iterdir()) == ["generations.json", "manifest_2.json", "manifest_3.json", "net.pt", "train.jsonl"]

    def plays(out: str) -> tuple[int, dict, str]:
        done = runs("play", "--inputs", str(inputs), "--pin", str(pin), "--out", str(tmp_path / out), "--rehearsal")
        logs = "".join(p.read_text()[-3000:] for p in (tmp_path / out / "logs").glob("*.log"))
        assert (tmp_path / out / "answer.json").exists(), done.stdout + done.stderr + logs
        return done.returncode, read(tmp_path / out / "answer.json"), done.stdout.splitlines()[-1]

    code, said, last = plays("one")
    print(json.dumps(said))
    assert (code, said["same"], said["games_equal"], said["generation"], said["as_asked"], said["programs_from_disk_and_players_ended"]) == (0, True, True, 3, True, True), said
    assert " SAME " in last
    assert "is there already" in runs("play", "--inputs", str(inputs), "--pin", str(pin), "--out", str(tmp_path / "one"), "--rehearsal").stderr
    ends_with_a_killed_starter(tmp_path, ["play", "--inputs", str(inputs), "--pin", str(pin), "--out", str(tmp_path / "killed"), "--rehearsal"], scripts)
    shutil.copyfile(tmp_path / "net2.pt", inputs / "net.pt")  # other games
    code, said, last = plays("two")
    assert (code, said["same"]) == (1, False), said
    assert " OTHER " in last
    write_over = json.loads((inputs / "generations.json").read_text())
    (tmp_path / "run/gen_0003/collect/manifest.json").write_text("{}")
    assert "is not what was sealed" in runs(*laid, "3", "--to", str(tmp_path / "again")).stderr
    assert write_over["link"] == "TB-01-20261231"
