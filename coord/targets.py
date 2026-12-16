"""Code-location targets: gold locations from patches, and canonical forms of agent-proposed targets.

Entity IDs follow the dependency graph's format: ``path/to/file.py:Qual.Name``
(e.g. ``django/db/models/query.py:QuerySet.filter``). A bare ``path/to/file.py``
denotes a file-level target.
"""

import ast
import re
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Unified diff parsing
# ---------------------------------------------------------------------------

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class Hunk:
    old_start: int
    # Old-side text of the hunk (context and removed lines), used to locate it in the file
    old_text: List[str] = field(default_factory=list)
    # Lines of the ORIGINAL file that the hunk removes or replaces
    removed_lines: Set[int] = field(default_factory=set)
    # Added blocks as (old line they follow, added lines); 0 means the top of the file
    insertions: List[Tuple[int, List[str]]] = field(default_factory=list)

    def shifted(self, offset: int) -> "Hunk":
        return Hunk(
            old_start=self.old_start + offset,
            old_text=self.old_text,
            removed_lines={n + offset for n in self.removed_lines},
            insertions=[(after + offset, added) for after, added in self.insertions],
        )


def locate_hunk(hunk: Hunk, source_lines: List[str], max_offset: int = 2000) -> Optional[int]:
    """Offset that makes the hunk's old text match the file, nearest to the header's line first.

    Gold patches do not always carry exact line numbers for the base commit; `git apply` tolerates
    that by matching context, and so do we. None if the text is not found.
    """
    n = len(hunk.old_text)
    start = hunk.old_start - 1
    if n == 0:
        return 0
    for delta in range(0, max_offset + 1):
        for sign in ((0,) if delta == 0 else (-1, 1)):
            p = start + sign * delta
            if 0 <= p <= len(source_lines) - n and source_lines[p:p + n] == hunk.old_text:
                return p - start
    return None


@dataclass
class FileChange:
    old_path: Optional[str]  # None for a newly created file
    new_path: Optional[str]  # None for a deleted file
    hunks: List[Hunk] = field(default_factory=list)

    @property
    def removed_lines(self) -> Set[int]:
        return set().union(*(h.removed_lines for h in self.hunks)) if self.hunks else set()

    @property
    def insertions(self) -> List[Tuple[int, List[str]]]:
        return [ins for h in self.hunks for ins in h.insertions]

    @property
    def touched_old_lines(self) -> Set[int]:
        """Removed lines plus, for each insertion, the old line it follows."""
        return self.removed_lines | {max(after, 1) for after, _ in self.insertions}

    @property
    def path(self) -> str:
        return self.old_path or self.new_path or ""

    @property
    def is_new_file(self) -> bool:
        return self.old_path is None


def _strip_prefix(path: str) -> Optional[str]:
    path = path.strip().split("\t")[0]
    if path == "/dev/null":
        return None
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def parse_patch(patch: str) -> List[FileChange]:
    changes: List[FileChange] = []
    current: Optional[FileChange] = None
    old_line = 0
    lines = patch.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            current = FileChange(old_path=_strip_prefix(line[4:]), new_path=_strip_prefix(lines[i + 1][4:]))
            changes.append(current)
            i += 2
            continue
        m = _HUNK_RE.match(line)
        if m and current is not None:
            old_line = int(m.group(1))
            hunk = Hunk(old_start=old_line)
            current.hunks.append(hunk)
            i += 1
            insertion: Optional[Tuple[int, List[str]]] = None
            while i < len(lines) and not lines[i].startswith(("@@", "diff ", "--- ")):
                body = lines[i]
                if body.startswith("-"):
                    hunk.removed_lines.add(old_line)
                    hunk.old_text.append(body[1:])
                    old_line += 1
                    insertion = None
                elif body.startswith("+"):
                    if insertion is None:
                        insertion = (old_line - 1, [])
                        hunk.insertions.append(insertion)
                    insertion[1].append(body[1:])
                elif body.startswith("\\"):
                    pass  # "\ No newline at end of file"
                else:
                    hunk.old_text.append(body[1:] if body.startswith(" ") else body)
                    old_line += 1
                    insertion = None
                i += 1
            continue
        i += 1
    return changes


# ---------------------------------------------------------------------------
# Mapping lines to enclosing entities
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Scope:
    qualname: str
    start: int
    end: int
    is_function: bool


def _scopes(source: str) -> List[_Scope]:
    tree = ast.parse(source)
    scopes: List[_Scope] = []

    def visit(node: ast.AST, prefix: List[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + [child.name]
                start = min([d.lineno for d in child.decorator_list] + [child.lineno])
                scopes.append(
                    _Scope(
                        qualname=".".join(name),
                        start=start,
                        end=child.end_lineno or child.lineno,
                        is_function=not isinstance(child, ast.ClassDef),
                    )
                )
                visit(child, name)
            else:
                visit(child, prefix)

    visit(tree, [])
    return scopes


def _pick(containing: List[_Scope], outermost_function: bool) -> Optional[str]:
    functions = [s for s in containing if s.is_function]
    pool = functions or containing
    if not pool:
        return None
    pick = min if outermost_function and functions else max
    return pick(pool, key=lambda s: s.start).qualname


def enclosing_entity(scopes: List[_Scope], line: int, outermost_function: bool = False) -> Optional[str]:
    """Function containing `line`; if none, innermost class; None at module level.

    By default the innermost function is returned (``Class.method.helper``). With
    `outermost_function`, a def nested inside another def resolves to the enclosing one
    (``Class.method``), which is the granularity of moatless spans.
    """
    return _pick([s for s in scopes if s.start <= line <= s.end], outermost_function)


def _indent(text: str) -> int:
    return len(text) - len(text.lstrip())


def _docstring_lines(tree: ast.AST) -> Set[int]:
    lines: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                lines.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return lines


class _FileScopes:
    """Maps the lines a patch touches in one file to entities, ignoring non-code lines."""

    def __init__(self, source: str):
        tree = ast.parse(source)
        self.lines = source.splitlines()
        self.scopes = _scopes(source)
        self.docstrings = _docstring_lines(tree)

    def _text(self, line: int) -> str:
        return self.lines[line - 1] if 1 <= line <= len(self.lines) else ""

    def _blank_or_comment(self, line: int) -> bool:
        stripped = self._text(line).strip()
        return not stripped or stripped.startswith("#")

    def ignorable(self, line: int) -> bool:
        """Blank, comment and docstring lines change no behavior and name no target."""
        return self._blank_or_comment(line) or line in self.docstrings

    def removed_line_entity(self, line: int, outermost_function: bool) -> Optional[str]:
        return enclosing_entity(self.scopes, line, outermost_function)

    def insertion_entity(self, after: int, added: List[str], outermost_function: bool,
                         replaced_lines: Set[int] = frozenset()) -> Tuple[bool, Optional[str]]:
        """(counts, entity) for an added block. Code is placed by its indentation: it belongs to the
        innermost scope around the preceding code line whose header is less indented than the code."""
        code = [a for a in added if a.strip() and not a.strip().startswith("#")]
        if not code:
            return False, None
        if after in self.docstrings and after + 1 in self.docstrings:
            return False, None  # text added inside a docstring
        if after in replaced_lines:
            run = []
            line = after
            while line in replaced_lines:
                run.append(line)
                line -= 1
            code_lines = [n for n in run if not self.ignorable(n)]
            if code_lines:
                # Replacement: the added lines stand in for the removed ones, which name the entity
                return True, self.removed_line_entity(code_lines[0], outermost_function)
            if any(n in self.docstrings for n in run):
                return False, None  # docstring rewritten
            # Only blank/comment lines replaced: place the new code by indentation below
        if all(a.lstrip().startswith("@") for a in code):
            # Decorators added above an existing def/class belong to it
            below = after + 1
            while below <= len(self.lines) and self._blank_or_comment(below):
                below += 1
            return True, self.removed_line_entity(below, outermost_function)
        anchor = after
        while anchor >= 1 and self._blank_or_comment(anchor):
            anchor -= 1
        if anchor < 1:
            return True, None
        k = _indent(code[0])
        containing = [
            s for s in self.scopes
            if s.start <= anchor <= s.end and _indent(self._text(s.start)) < k
        ]
        return True, _pick(containing, outermost_function)

    def added_definitions(self, after: int, added: List[str]) -> List[str]:
        """Qualnames of classes/functions the block defines at module or class level (they exist only
        after the patch, so they can't be gold entities, but an agent may name them)."""
        code = [a for a in added if a.strip() and not a.strip().startswith("#")]
        if not code:
            return []
        anchor = after
        while anchor >= 1 and self._blank_or_comment(anchor):
            anchor -= 1
        names = []
        for line in code:
            m = _DEF_RE.match(line)
            if not m:
                continue
            k = _indent(line)
            containers = [
                s for s in self.scopes
                if s.start <= anchor <= s.end and _indent(self._text(s.start)) < k
            ]
            container = max(containers, key=lambda s: s.start) if containers else None
            if container is None:
                names.append(m.group(1))
            elif not container.is_function:
                names.append(f"{container.qualname}.{m.group(1)}")
        return names


_DEF_RE = re.compile(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")


@dataclass
class GoldLocations:
    files: Set[str] = field(default_factory=set)
    # "path:Qual.Name" for every touched function (or class body, when outside any function)
    entities: Set[str] = field(default_factory=set)
    # Files with edits outside any class or function (imports, module constants)
    module_level_files: Set[str] = field(default_factory=set)
    new_files: Set[str] = field(default_factory=set)
    # Files whose source could not be read or parsed; only file-level gold is known for them
    unparsed_files: Set[str] = field(default_factory=set)
    # "path:Qual.Name" of classes/functions the patch newly defines (not in `entities`)
    added_entities: Set[str] = field(default_factory=set)
    # Hunks placed by context because their header line numbers did not match the file
    shifted_hunks: int = 0
    # Hunks whose context was not found in the file (header line numbers used as-is)
    unlocated_hunks: int = 0

    @property
    def is_multi_file(self) -> bool:
        return len(self.files) > 1


def git_source_at(repo_dir: str, commit: str) -> Callable[[str], Optional[str]]:
    """A `get_source` for gold_locations that reads files from a local clone at `commit`."""

    def get_source(path: str) -> Optional[str]:
        proc = subprocess.run(
            ["git", "-C", repo_dir, "show", f"{commit}:{path}"],
            capture_output=True,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout.decode("utf-8", errors="replace")

    return get_source


def gold_locations(patch: str, get_source: Callable[[str], Optional[str]],
                   outermost_function: bool = False) -> GoldLocations:
    """Gold locations of a patch. `get_source(path)` returns the file at the base commit, or None."""
    gold = GoldLocations()
    for change in parse_patch(patch):
        path = change.path
        if not path:
            continue
        gold.files.add(path)
        if change.is_new_file:
            gold.new_files.add(path)
            continue
        if not path.endswith(".py"):
            continue
        source = get_source(path)
        try:
            file_scopes = _FileScopes(source) if source is not None else None
        except SyntaxError:
            file_scopes = None
        if file_scopes is None:
            gold.unparsed_files.add(path)
            continue
        hits: List[Optional[str]] = []
        for raw_hunk in change.hunks:
            offset = locate_hunk(raw_hunk, file_scopes.lines)
            if offset is None:
                gold.unlocated_hunks += 1
                offset = 0
            elif offset:
                gold.shifted_hunks += 1
            hunk = raw_hunk.shifted(offset)
            for line in sorted(hunk.removed_lines):
                if not file_scopes.ignorable(line):
                    hits.append(file_scopes.removed_line_entity(line, outermost_function))
            for after, added in hunk.insertions:
                counts, entity = file_scopes.insertion_entity(after, added, outermost_function, hunk.removed_lines)
                if counts:
                    hits.append(entity)
                gold.added_entities.update(f"{path}:{q}" for q in file_scopes.added_definitions(after, added))
        for entity in hits:
            if entity is None:
                gold.module_level_files.add(path)
            else:
                gold.entities.add(f"{path}:{entity}")
    return gold


# ---------------------------------------------------------------------------
# Canonicalization of agent-proposed targets
# ---------------------------------------------------------------------------


def split_entity(entity_id: str) -> Tuple[str, Optional[str]]:
    if ":" in entity_id:
        path, qual = entity_id.split(":", 1)
        return path, qual or None
    return entity_id, None


def entity_file(entity_id: str) -> str:
    return split_entity(entity_id)[0]


@dataclass
class CanonicalTarget:
    raw: str
    canonical: Optional[str]
    # exact | normalized | path_suffix | qualname | dotted_module | file_only | unmatched
    method: str


_CALL_PARENS = re.compile(r"\(.*?\)\s*$")


def _normalize(raw: str) -> str:
    s = raw.strip().strip("`'\" ")
    s = s.replace("::", ":")
    s = _CALL_PARENS.sub("", s)  # "foo.bar()" -> "foo.bar"
    s = re.sub(r"\s+", "", s)
    s = s.lstrip("./")
    return s


class TargetCanonicalizer:
    """Maps free-form target strings onto known entity IDs (chain entities, or the whole repo graph)."""

    def __init__(self, known_entities: Iterable[str]):
        self.known: Set[str] = set(known_entities)
        self.files: Set[str] = {entity_file(e) for e in self.known}
        self._by_qual: Dict[str, List[str]] = {}
        self._by_last: Dict[str, List[str]] = {}
        for e in self.known:
            _, qual = split_entity(e)
            if qual:
                self._by_qual.setdefault(qual, []).append(e)
                self._by_last.setdefault(qual.split(".")[-1], []).append(e)

    def _match_file(self, path: str) -> Optional[str]:
        if path in self.files:
            return path
        hits = [f for f in self.files if f.endswith("/" + path) or path.endswith("/" + f)]
        return hits[0] if len(hits) == 1 else None

    def canonicalize(self, raw: str) -> CanonicalTarget:
        if raw in self.known:
            return CanonicalTarget(raw, raw, "exact")
        s = _normalize(raw)
        if not s:
            return CanonicalTarget(raw, None, "unmatched")
        if s in self.known:
            return CanonicalTarget(raw, s, "normalized")

        path, qual = split_entity(s)
        if path.endswith(".py"):
            file_match = self._match_file(path)
            if file_match and qual:
                candidate = f"{file_match}:{qual}"
                if candidate in self.known:
                    return CanonicalTarget(raw, candidate, "path_suffix")
                in_file = [e for e in self._by_last.get(qual.split(".")[-1], []) if entity_file(e) == file_match]
                if len(in_file) == 1:
                    return CanonicalTarget(raw, in_file[0], "path_suffix")
            if file_match:
                return CanonicalTarget(raw, file_match, "file_only")
            return CanonicalTarget(raw, None, "unmatched")

        # No file path: "Class.method", "method", or "pkg.module.Class.method"
        name = qual or path
        hits = self._by_qual.get(name, [])
        if len(hits) == 1:
            return CanonicalTarget(raw, hits[0], "qualname")
        parts = name.split(".")
        for k in range(1, len(parts)):
            module_path = "/".join(parts[:k]) + ".py"
            file_match = self._match_file(module_path)
            if file_match:
                candidate = f"{file_match}:{'.'.join(parts[k:])}"
                if candidate in self.known:
                    return CanonicalTarget(raw, candidate, "dotted_module")
        last = self._by_last.get(parts[-1], [])
        if not hits and len(last) == 1:
            return CanonicalTarget(raw, last[0], "qualname")
        return CanonicalTarget(raw, None, "unmatched")

