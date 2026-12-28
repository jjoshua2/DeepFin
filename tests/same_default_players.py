"""Side branch only: what today's path leaves behind, under two trees of the same repository.

    python tests/same_default_players.py makes <folder>       (with the tree that is checked out)
    python tests/same_default_players.py compares <one> <other>
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def makes(root: Path) -> None:
    from chess_anti_engine.simple_rl import collect
    from chess_anti_engine.simple_rl.players_ahead import Crew, Part
    from tests.simple_rl_helpers import quiet_stockfish
    from tests.test_collect_compiled_forward import _checkpoint, _collect, _settings

    collect._open_stockfish = quiet_stockfish
    import inspect
    print("tree:", collect.code_identity()["package_sha256"], "a crew takes", list(inspect.signature(Crew.__init__).parameters), "from", collect.__file__, file=sys.__stderr__, flush=True)
    for form in ("module", "lean16_compiled"):
        at = root / form
        at.mkdir(parents=True)
        settings = _settings(forward_form=form, forward_helpers=form == "module", eval_chunk_rows=96, full_prob=0.5, fast_sims=4)
        _collect(at, settings, 1)
        nets = [at / "net1.pt", *(_checkpoint(at / f"net{k}.pt", k) for k in (2, 3))]
        for g, way in ((2, "now"), (3, "loaded"), (4, "early"), (5, "beside")):
            asks: dict[str, Any] = {"gen_dir": at / f"run/gen_{g:04d}/collect", "generation": g, "checkpoint": nets[g % 3], "train_jsonl": at / "train.jsonl", "settings": settings}
            log = at / f"{way}.log"
            log.touch()
            if way == "now":
                collect.collect_generation(**asks)
                continue
            with Crew.of(at / f"run/gen_{g - 1:04d}/collect", g - 1, nets[(g - 1) % 3], settings) as crew:
                assert crew.lost() is None
                crew.output = str(log)
                if way == "early":
                    asks["gen_dir"].parent.mkdir()
                    crew.begins(Part.drawn(**asks))
                (at / f"{way}.says.json").write_text(json.dumps(crew.says(str(log))))
                if way == "beside":
                    with collect.Leaving() as leaving:
                        collect.collect_generation(**asks, crew=crew, leaving=leaving)
                        leaving.gone()
                else:
                    collect.collect_generation(**asks, crew=crew)


def flat(x: Any, at: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(x, dict):
        for k in x:
            yield from flat(x[k], f"{at}.{k}")
        if not x:
            yield at, "{}"
    elif isinstance(x, list):
        yield f"{at}#", len(x)
        for i, y in enumerate(x):
            yield from flat(y, f"{at}[{i}]")
    else:
        yield at, x


def compares(one: Path, other: Path) -> int:
    from scripts.simple_rl_collect_gates import content_digest

    names = [sorted(str(p.relative_to(r)) for p in r.rglob("*") if p.is_file() and "forward-cache" not in p.parts) for r in (one, other)]
    print("files:", len(names[0]), "the same names" if names[0] == names[1] else f"OTHER NAMES {sorted(set(names[0]) ^ set(names[1]))[:20]}")
    keys, values = [], {}
    for name in names[0]:
        if name.endswith((".json", ".jsonl")):
            texts = [(r / name).read_text() for r in (one, other)]
            texts = [x.replace(str(r), "ROOT") for x, r in zip(texts, (one, other), strict=True)]
            a, b = (dict(flat([json.loads(x) for x in y.splitlines()] if name.endswith(".jsonl") else json.loads(y))) for y in texts)
            if list(a) != list(b):
                keys.append((name, sorted(set(a) ^ set(b))[:10] or "another order"))
            for k in a:
                if k in b and (type(a[k]) is not type(b[k]) or a[k] != b[k]):
                    values.setdefault(re.sub(r"\[\d+\]", "[]", k), [name, a[k], b[k], 0])[3] += 1
        elif name.endswith(".log"):
            words = [re.sub(r"\d+(\.\d+)?(e-?\d+)?", "N", (r / name).read_text()).replace(str(r), "ROOT").splitlines() for r in (one, other)]
            print(f"log {name}: {len(words[0])} and {len(words[1])} lines,", "the same words" if sorted(words[0]) == sorted(words[1]) else f"OTHER WORDS {sorted(set(words[0]) ^ set(words[1]))[:6]}")
    print("keys and their order:", "the same in every file" if not keys else f"OTHER {keys}")
    print("values that differ, by key (first file, one, other, how often):")
    for k, v in sorted(values.items()):
        print("   ", k, str(v)[:300])
    good = names[0] == names[1] and not keys
    for gen in sorted(one.glob("*/run/gen_*/collect")):
        a, b = (content_digest(r / gen.relative_to(one)) for r in (one, other))
        same = all(a[k] == b[k] for k in ("content_sha256", "games_sha256", "rows"))
        good &= same
        print(gen.relative_to(one), "rows and games the same" if same else "OTHER ROWS OR GAMES", a["rows"], a["content_sha256"][:16])
    return int(not good)


if __name__ == "__main__":
    if sys.argv[1] == "makes":
        with contextlib.redirect_stderr(io.StringIO()):
            makes(Path(sys.argv[2]))
        sys.exit(0)
    sys.exit(compares(Path(sys.argv[2]), Path(sys.argv[3])))
