"""Which test files a change set can affect, from a static map of the repository.

Standard library only. ``scripts/validate.py`` calls :func:`impact_deselection`
once per pull-request validation and skips the test files it returns; every
doubt runs everything. The map is an over-approximation, built fresh from the
checked-out tree on every call:

* A node is every ``.py``/``.sh`` file under ``chess_anti_engine/``,
  ``scripts/``, ``tests/`` and ``tools/``.
* A file depends on what it imports anywhere in its body (lazy imports inside
  functions included), on every repository module or file its string literals
  name (``chess_anti_engine.uci.engine``, ``scripts/foo.py``, ``_fake_engine.py``,
  a bare quoted script name, ``"uci.engine"`` for a module under the package),
  and on the directories it reads: a string that names an existing repository
  directory, or a glob in one. A test file that walks directories relative to
  its own ``__file__``, or lists them with ``git ls-files``/``git grep``, reads
  all of them and every top-level ``*.md``. A string naming a package also
  depends on its ``__main__.py`` (``python -m pkg``, ``runpy.run_module``).
  Comments and docstrings are not read; a shell script, or Python the tokenizer
  cannot read, is read word by word.
* pytest runs a ``conftest.py`` around every test under its directory, so those
  tests depend on what it imports.
* ``import a.b.c`` executes ``a`` and ``a.b`` too. A change to ``a/__init__.py``
  itself therefore reaches every importer of ``a.b.c``; what ``a/__init__.py``
  imports in turn reaches only the files that use those names (``from a import
  name`` follows a package's re-export to the module that defines ``name``; a
  star import binds everything).
* The package ``chess_anti_engine`` never depends on ``tests/``, and its string
  literals make it depend on a ``scripts/`` or ``tools/`` file only when it loads
  files by path (``runpy``, ``spec_from_file_location``) or a literal is exactly
  that file's path, or its file name beside its directory's name: it names
  scripts in registries and messages without running them. Its string literals
  never read ``docs/``. Scripts, tools and test helpers do not depend on the test
  files their strings name, only on those they import.

A test file is affected when it changed, or when anything it depends on changed,
followed transitively. Change sets the map cannot reason about run everything:
build and dependency files, ``.github/``, C sources, data and config files, any
other file under the source directories, any ``conftest.py``,
``tests/serial_phase.py``, ``tests/__init__.py`` and the two files that hold
this rule. ``docs/`` and top-level ``*.md`` changes reach only the files that
read them.

Known gaps, all caught by the full suite that runs on every push to main: a
module name built at run time from parts the map cannot see, a change that
affects a test only through import-time side effects of a module the test
reaches through a package ``__init__``'s other imports, and a dependency through
a file outside the source directories that the test reads without naming it.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
import io
from pathlib import Path
import re
import tokenize

SOURCE_DIRS = ("chess_anti_engine", "scripts", "tests", "tools")
# Directories a file can read by name. A change under one reaches its readers.
READABLE_DIRS = ("chess_anti_engine", "scripts", "tests", "tools", "docs", "configs", "data")
# Paths whose change can reach any test, or that hold this rule.
_RUNS_EVERYTHING = re.compile(
    r"^(?:\.github/|setup\.(?:py|cfg)$|pyproject\.toml$|uv\.lock$|\.python-version$|pytest\.ini$|tox\.ini$"
    r"|scripts/validate\.py$|scripts/test_impact\.py$|tests/serial_phase\.py$|tests/__init__\.py$)"
    r"|(?:^|/)conftest\.py$"
)
TEST_FILE = re.compile(r"^tests/(?:.*/)?(?:test_\w*|\w*_test)\.py$")
_DOTTED = re.compile(r"\b(?:chess_anti_engine|scripts|tests|tools)(?:\.\w+)+")
_REPO_PATH = re.compile(r"\b((?:chess_anti_engine|scripts|tests|tools)(?:/[\w.-]+)+)")
_FILE_NAME = re.compile(r"\b([\w-]+\.(?:py|sh))\b")
_QUOTES = re.compile(r"^[rRbBuUfF]{0,2}('''|\"\"\"|'|\")")
_TRAVERSAL = re.compile(
    r"\b(?:walk_packages|iter_modules|rglob|iterdir|scandir|listdir|glob)\(|(?<!\bast)\.walk\("
    r"|\bls-files\b|[\"']git[\"'],\s*[\"']grep[\"']|\bgit grep\b"
)
_DOCS_IN_TEXT = re.compile(r"(?:^|[\s\"'(/])docs/")
_RELATIVE_DOTTED = re.compile(r"\w+(?:\.\w+)+")
_LOADS_BY_PATH = re.compile(r"\b(?:spec_from_file_location|run_path|runpy)\b")
# Tokens after which a NAME starts a statement.
_STATEMENT_START = frozenset({tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT})
_SKIPPED = frozenset({tokenize.NL, tokenize.COMMENT})
_FSTRING_MIDDLE = getattr(tokenize, "FSTRING_MIDDLE", None)  # CPython >= 3.12


def module_name(rel: str) -> str | None:
    """``a/b/c.py`` -> ``a.b.c``, ``a/b/__init__.py`` -> ``a.b``; None for other files."""
    if not rel.endswith(".py"):
        return None
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) or None


def _unquote(token: str) -> str:
    match = _QUOTES.match(token)
    if match is None:
        return token
    quote = match.group(1)
    body = token[match.end():]
    return body[: -len(quote)] if body.endswith(quote) else body


def scan_python(text: str) -> tuple[list[tuple[ast.stmt, bool]], list[str]] | None:
    """``([(import statement, at top level)], [string literal bodies])``, or None if untokenizable.

    A string that is a whole statement (a docstring) is not returned, and
    comments are never read.
    """
    try:
        tokens = [tok for tok in tokenize.generate_tokens(io.StringIO(text).readline) if tok.type not in _SKIPPED]
    except (tokenize.TokenError, SyntaxError, ValueError):
        return None
    imports: list[tuple[ast.stmt, bool]] = []
    strings: list[str] = []
    depth = 0
    count = len(tokens)
    index = 0
    while index < count:
        token = tokens[index]
        previous = tokens[index - 1] if index else None
        if token.type == tokenize.INDENT:
            depth += 1
        elif token.type == tokenize.DEDENT:
            depth -= 1
        elif token.type == tokenize.STRING:
            following = tokens[index + 1].type if index + 1 < count else tokenize.ENDMARKER
            alone = (previous is None or previous.type in _STATEMENT_START) and following in (
                tokenize.NEWLINE, tokenize.ENDMARKER)
            if not alone:
                strings.append(_unquote(token.string))
        elif token.type == _FSTRING_MIDDLE:
            strings.append(token.string)
        elif token.type == tokenize.NAME and token.string in ("import", "from") and (
                previous is None or previous.type in _STATEMENT_START or previous.string in (":", ";")):
            end = index
            while end < count and tokens[end].type != tokenize.NEWLINE and tokens[end].string != ";":
                end += 1
            source = " ".join(tok.string for tok in tokens[index:end])
            try:
                statement = ast.parse(source).body[0]
            except (SyntaxError, ValueError, IndexError):
                strings.append(source)  # unparsable: its dotted names still count
            else:
                imports.append((statement, depth == 0 and (previous is None or previous.string != ":")))
            index = end
            continue
        index += 1
    return imports, strings


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


class ImpactMap:
    """Dependency edges between the repository's source files (see the module docstring).

    ``virtual`` names files that no longer exist (a pull request deleted or
    renamed them) so that their former importers still depend on them.
    """

    def __init__(self, root: Path, virtual: Iterable[str] = (), read: Callable[[Path], str] = _read_text) -> None:
        self.files = sorted(
            path.relative_to(root).as_posix()
            for top in SOURCE_DIRS if (root / top).is_dir()
            for path in (root / top).rglob("*")
            if path.suffix in (".py", ".sh") and path.is_file() and "__pycache__" not in path.parts
        )
        self.texts = {rel: read(root / rel) for rel in self.files}
        self.known = set(self.files) | {rel for rel in virtual if rel.endswith((".py", ".sh"))}
        self.modules = {name: rel for rel in sorted(self.known) if (name := module_name(rel))}
        self.by_name: dict[str, set[str]] = {}
        self.by_stem: dict[str, set[str]] = {}
        for rel in self.known:
            base = rel.rsplit("/", 1)[-1]
            if base not in ("__init__.py", "conftest.py"):
                self.by_name.setdefault(base, set()).add(rel)
            if rel.startswith(("scripts/", "tools/")) and base != "__init__.py":
                self.by_stem.setdefault(base.rsplit(".", 1)[0], set()).add(rel)
        self.dirs = {
            path.relative_to(root).as_posix()
            for top in READABLE_DIRS if (root / top).is_dir()
            for path in (root / top, *(root / top).rglob("*"))
            if path.is_dir() and "__pycache__" not in path.parts
        }
        self.scans = {rel: scan_python(self.texts[rel]) for rel in self.files if rel.endswith(".py")}
        self.reexports = {rel: self._reexports(rel) for rel in self.files if rel.endswith("__init__.py")}
        # full: a change to the target, or to anything it depends on, reaches the file.
        # touch: only a change to the target file itself does (a parent package's
        # __init__ executed on the way to a submodule).
        self.full: dict[str, set[str]] = {}
        self.touch: dict[str, set[str]] = {}
        self.reads: dict[str, set[str]] = {}
        imported: dict[str, set[str]] = {}
        for rel in self.files:
            full, touch, reads, imported[rel] = self._edges(rel)
            if rel.startswith("chess_anti_engine/"):
                full = {dep for dep in full if not dep.startswith("tests/")}
                touch = {dep for dep in touch if not dep.startswith("tests/")}
                # Its own name is a logger or resource lookup; docs/ appears only in messages.
                reads -= {"chess_anti_engine", "docs"}
            full.discard(rel)
            self.full[rel], self.touch[rel], self.reads[rel] = full, touch - full - {rel}, reads
        # pytest runs a conftest.py's code (its imports, autouse fixtures and hooks)
        # around every test under its directory, so those tests depend on what it
        # imports. A conftest change itself runs everything; the files its strings
        # name (phase lists, messages) are not imports of every test.
        for conftest in (rel for rel in self.files if rel.rsplit("/", 1)[-1] == "conftest.py"):
            scope = conftest[: -len("conftest.py")]
            runs = {dep for dep in imported[conftest] if not TEST_FILE.match(dep)} - {conftest}
            for rel in self.files:
                if rel.startswith(scope) and TEST_FILE.match(rel):
                    self.full[rel] |= runs - {rel}
                    self.touch[rel] |= self.touch[conftest] - self.full[rel] - {rel}
        self.dependents_full: dict[str, set[str]] = {}
        self.dependents_touch: dict[str, set[str]] = {}
        for rel in self.files:
            for dep in self.full[rel]:
                self.dependents_full.setdefault(dep, set()).add(rel)
            for dep in self.touch[rel]:
                self.dependents_touch.setdefault(dep, set()).add(rel)

    # -- import resolution -------------------------------------------------

    def _package(self, rel: str) -> str:
        name = module_name(rel) or ""
        return name if rel.endswith("__init__.py") else name.rpartition(".")[0]

    def _absolute(self, rel: str, node: ast.ImportFrom) -> str:
        base = node.module or ""
        if not node.level:
            return base
        parts = self._package(rel).split(".") if self._package(rel) else []
        if node.level > 1:
            parts = parts[: max(len(parts) - (node.level - 1), 0)]
        return ".".join([*parts, *([base] if base else [])])

    def _reexports(self, rel: str) -> dict[str, str] | None:
        """``name -> module`` bound by a package ``__init__``'s top-level from-imports.

        None when a star import (or an unreadable file) makes the names unknowable.
        """
        scan = self.scans.get(rel)
        if scan is None:
            return None
        bound: dict[str, str] = {}
        for statement, top_level in scan[0]:
            if top_level and isinstance(statement, ast.ImportFrom):
                base = self._absolute(rel, statement)
                for alias in statement.names:
                    if alias.name == "*":
                        return None
                    sub = f"{base}.{alias.name}"
                    bound[alias.asname or alias.name] = sub if sub in self.modules else base
        return bound

    def _add_module(self, name: str, full: set[str], touch: set[str]) -> None:
        """Importing ``name``: its own file fully, its parent packages' files by touch.

        A name that is not a module (an attribute of a package) depends fully on
        the deepest package that exists.
        """
        parts = name.split(".")
        parents = [self.modules[prefix] for prefix in (".".join(parts[:end]) for end in range(1, len(parts)))
                   if prefix in self.modules]
        touch.update(parents)
        own = self.modules.get(name)
        if own is not None:
            full.add(own)
        elif parents:
            full.add(parents[-1])

    def _add_from(self, base: str, name: str, full: set[str], touch: set[str]) -> None:
        sub = f"{base}.{name}"
        if sub in self.modules:
            self._add_module(sub, full, touch)
            return
        package = self.modules.get(base)
        bound = self.reexports.get(package) if package else None
        if package and bound is not None and bound.get(name, base) != base:
            self._add_module(base, set(), touch)
            touch.add(package)
            self._add_module(bound[name], full, touch)
            return
        self._add_module(base, full, touch)

    def _add_bare(self, name: str, here: str, full: set[str]) -> None:
        """A bare import resolves to a sibling (a script run by filename) or a scripts/tools module."""
        for candidate in (f"{here}/{name}.py", f"scripts/{name}.py", f"tools/{name}.py"):
            if candidate in self.known:
                full.add(candidate)

    # -- edges ---------------------------------------------------------------

    def _edges(self, rel: str) -> tuple[set[str], set[str], set[str], set[str]]:
        """``(full, touch, reads, imported)``; ``imported`` is the part of ``full`` that import statements give."""
        full: set[str] = set()
        touch: set[str] = set()
        here = rel.rsplit("/", 1)[0]
        scan = self.scans.get(rel)
        if scan is None:  # a shell script, or Python that cannot be tokenized: read every word
            strings = [self.texts[rel]]
        else:
            statements, strings = scan
            for statement, _top_level in statements:
                if isinstance(statement, ast.Import):
                    for alias in statement.names:
                        self._add_module(alias.name, full, touch)
                        self._add_bare(alias.name.split(".")[0], here, full)
                elif isinstance(statement, ast.ImportFrom):
                    base = self._absolute(rel, statement)
                    if base:
                        if not statement.level:
                            self._add_bare(base.split(".")[0], here, full)
                        for alias in statement.names:
                            self._add_from(base, alias.name, full, touch)
                    else:  # `from . import x` at the top of a source directory
                        for alias in statement.names:
                            self._add_bare(alias.name, here, full)
        imported = set(full)
        reads: set[str] = set()
        named: set[str] = set()
        for text in strings:
            self._string_edges(text, named, touch, reads)
        if rel.startswith("chess_anti_engine/") and not _LOADS_BY_PATH.search(self.texts[rel]):
            # The package names scripts in registries and messages, which runs none of
            # them. A literal that is exactly a script's path, or its file name in a
            # file that also names its directory, builds a path to run it
            # (REPO_ROOT / "scripts" / "arena_standard.py").
            whole = {text.strip().strip("/") for text in strings}
            named = {dep for dep in named if not dep.startswith(("scripts/", "tools/")) or dep in whole
                     or (dep.rsplit("/", 1)[-1] in whole and dep.split("/", 1)[0] in whole)}
        elif not TEST_FILE.match(rel):
            # A script or test helper naming a test file (a suite or phase list, a hint
            # in a message) does not run differently when that test changes; the test
            # itself runs. Importing from a test file is a dependency.
            named = {dep for dep in named if not TEST_FILE.match(dep)}
        full |= named
        if rel.startswith("tests/") and "__file__" in self.texts[rel] and _TRAVERSAL.search(self.texts[rel]):
            reads.update(READABLE_DIRS)
        return full, touch, reads, imported

    def _string_edges(self, text: str, full: set[str], touch: set[str], reads: set[str]) -> None:
        for match in _DOTTED.finditer(text):
            parts = match.group(0).split(".")
            for end in range(len(parts), 0, -1):
                name = ".".join(parts[:end])
                if name in self.modules:
                    self._add_module(name, full, touch)
                    if f"{name}.__main__" in self.modules:  # `python -m pkg`, runpy.run_module("pkg")
                        self._add_module(f"{name}.__main__", full, touch)
                    break
        for match in _REPO_PATH.finditer(text):
            path = match.group(1).rstrip(".")
            stem = path[:-4] if path.endswith(".pyi") else path
            for candidate in (stem, f"{stem}.py", f"{stem}.sh"):
                if candidate in self.known:
                    full.add(candidate)
                    if (name := module_name(candidate)) is not None:
                        self._add_module(name, full, touch)
        for match in _FILE_NAME.finditer(text):
            full.update(self.by_name.get(match.group(1), ()))
        stripped = text.strip()
        if stripped in self.by_stem:  # import_module("scripts." + NAME) and the like
            full.update(self.by_stem[stripped])
        if _RELATIVE_DOTTED.fullmatch(stripped) and f"chess_anti_engine.{stripped}" in self.modules:
            # import_module(f"chess_anti_engine.{name}") over a list of "pkg.module" names
            self._add_module(f"chess_anti_engine.{stripped}", full, touch)
        self._dir_reads(stripped, reads)

    def _dir_reads(self, text: str, reads: set[str]) -> None:
        """A string naming an existing repository directory, or a glob under one; docs/ anywhere."""
        candidate = text.strip("/")
        if candidate.startswith("./"):
            candidate = candidate[2:]
        top = candidate.split("/", 1)[0]
        if top in READABLE_DIRS and (top == "docs" or candidate in self.dirs or "*" in candidate):
            reads.add(top)
        elif _DOCS_IN_TEXT.search(text):
            reads.add("docs")

    # -- queries -------------------------------------------------------------

    def mentions(self, rel: str, text: str) -> bool:
        """Whether ``rel`` names ``text`` in a string literal (anywhere, for a shell script).

        The package only names repository documents in messages, never reads them.
        """
        if rel.startswith("chess_anti_engine/"):
            return False
        scan = self.scans.get(rel)
        if scan is None:
            return text in self.texts[rel]
        return any(text in literal for literal in scan[1])

    def affected(self, seeds: Iterable[str], touched_dirs: Iterable[str] = ()) -> set[str]:
        """Every file a change to ``seeds`` (files) or under ``touched_dirs`` can reach."""
        seeds = set(seeds)
        dirs = set(touched_dirs)
        start = seeds | {rel for rel in self.files if self.reads[rel] & dirs}
        for seed in seeds:
            start |= self.dependents_touch.get(seed, set())
        out = set(start)
        frontier = list(start)
        while frontier:
            for rel in self.dependents_full.get(frontier.pop(), ()):
                if rel not in out:
                    out.add(rel)
                    frontier.append(rel)
        return out


def classify_changes(changed: Iterable[str]) -> tuple[set[str], set[str], str | None]:
    """``(seed files, touched directories or top-level *.md names, None)``, or a reason to run everything."""
    seeds: set[str] = set()
    dirs: set[str] = set()
    paths = sorted({path.strip().replace("\\", "/") for path in changed if path.strip()})
    if not paths:
        return seeds, dirs, "no changed files"
    for path in paths:
        if _RUNS_EVERYTHING.search(path):
            return seeds, dirs, f"{path} may affect any test"
        top = path.split("/", 1)[0]
        if path.startswith("docs/"):
            dirs.add("docs")
        elif "/" not in path and path.endswith(".md"):
            dirs.add(path)
        elif top in SOURCE_DIRS and path.endswith((".py", ".sh", ".pyi")):
            seeds.add(path[:-1] if path.endswith(".pyi") else path)
            dirs.add(top)
        else:
            return seeds, dirs, f"{path} is not a source file the map follows"
    return seeds, dirs, None


def impact_deselection(
    changed: Iterable[str], root: Path, read: Callable[[Path], str] = _read_text,
    main_only: Iterable[str] = (),
) -> tuple[frozenset[str] | None, str]:
    """Test files (``tests/**/test_*.py``, ``*_test.py``) that ``changed`` cannot affect.

    A test file in ``main_only`` is deselected too unless the change set touches
    it directly: the file itself, or a source file it depends on with nothing
    in between (what it imports or names, the packages those imports execute,
    and what its ``conftest.py`` imports). A directory it reads, ``docs/`` and
    top-level ``*.md`` files included, is not a direct dependency. ``(None, reason)`` when the change set needs every test.
    """
    seeds, dirs, reason = classify_changes(changed)
    if reason is not None:
        return None, reason
    try:
        impact = ImpactMap(root, virtual=seeds, read=read)
    except (OSError, RecursionError, ValueError) as exc:
        return None, f"cannot read the tree: {exc}"
    top_md = {name for name in dirs if name.endswith(".md")}
    affected = impact.affected(seeds, dirs - top_md)
    if top_md:
        readers = {rel for rel in impact.files if any(impact.mentions(rel, name) for name in top_md)
                   or impact.reads[rel] >= set(READABLE_DIRS)}  # walks the whole checkout
        affected |= impact.affected(readers)
    tests = [rel for rel in impact.files if TEST_FILE.match(rel)]
    held = {rel for rel in main_only if rel in affected and TEST_FILE.match(rel)
            and rel not in seeds and not (impact.full.get(rel, set()) | impact.touch.get(rel, set())) & seeds}
    deselected = frozenset(rel for rel in tests if rel not in affected or rel in held)
    reason = f"{len(seeds)} changed source files; {len(tests) - len(deselected)} of {len(tests)} test files affected"
    if held:
        reason += f", {len(held)} more left to main as main-only"
    return deselected, reason
