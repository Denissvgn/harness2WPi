# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check what a reflection cites against the files it was given, without a model call.

A reflection describes every harness edit in a row of its own and may end with a lesson for the
library. Both cite runs. For each row, `check` asks whether the runs it lists exist, whether they
had the edit, and whether the text it quotes is in such a run but not in the runs it is compared
with.

`contradicted` is reserved for what the files clearly rule out: a lesson, or a claim that an edit
helped or hurt, that rests only on runs that never ran or did not have the edit, or on a component
nobody wrote. Anything less clear is `unverified`, because a wrong warning would make later tasks
ignore a good lesson. `verified` means that a citation holds, not that its conclusion is right.
"""

from __future__ import annotations

import difflib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from . import context
from . import tree as harness_tree
from ._ew_quotes import normalize_quote_text
from .tree import SurfaceSpec, Tree

REPORT = "evidence_check.json"
TABLE = "edits_by_run.md"
REPORT_VERSION = 1
WARNING = "the run files contradict the evidence for this lesson. Do not rely on it."
QUOTES_LEFT_OUT = "(only quotes, which stay with the run)"

VERDICTS = ("helped", "hurt", "no observed effect", "confounded")
CLAIMS = ("helped", "hurt")
MIN_WORDS, MIN_CHARS = 4, 16
NO_QUOTE = ("none", "n/a", "no quote")
# A model stuck in a loop can repeat a line thousands of times, and runs can be very long.
MAX_ROWS, MAX_NAMES, MAX_QUOTES, MAX_QUOTE_LINES = 200, 100, 100, 5

_KINDS = ("base", "inv", "dom", "agg", "c")
_RUN = rf"(?:{'|'.join(_KINDS)})[0-9]+"
_LABEL = re.compile(rf"(?<![A-Za-z0-9]){_RUN}(?![A-Za-z0-9])", re.I)
_LIST = re.compile(
    r"(?:[\s,;/&+|.、，；`*_'\"“”\[\]]"
    rf"|(?:and|only|both|runs?|candidates?|{_RUN})(?![^\W_]))*",
    re.I,
)
_ALWAYS_ON = re.compile(r"always.?on|prompt|memory|guard|rule|trigger|line\b")
# Words that say nothing about which file is meant.
_NEUTRAL = set("the a and new both all skill skills script scripts agent agents file files".split())

_MARKS = r"[*`_]{0,4}"  # bounded, because two unbounded runs side by side take quadratic time
_KEY = re.compile(
    r"^[^\w\n]*(?:\d+[.)][^\w\n]*)?(component|candidates|change|observed|verdict)"
    rf"{_MARKS}(?:\s*\d+)?{_MARKS}\s*[:：]{_MARKS}\s*(.*)$",
    re.I,
)
_QUOTE_KEY = re.compile(
    r"(?<![^\W_])quotes?\d*(?![^\W_])[*`_\"']{0,4}([^:：|\n]{0,40}?)[*`_\"']{0,4}\s{0,9}[:：|]"
    r"[*`_\"']*\s*",
    re.I,
)
_QUOTED_RUN = re.compile(
    rf"\W*{_RUN}(?:\.md)?`?\s{{0,9}}(?:\([^)\n]*\))?\s{{0,9}}(?:[:：|→\])】）]|--|=>|[-–—] )", re.I
)
_HEADING = re.compile(r"\s*(?:#|\*\*[^*]+\*\*\s*$|\d+[.)]\s)")
_QUOTE = re.compile(
    rf"^\W*({_RUN})(?:\.md)?`?(?:\s*\([^)\n]*\))?\s*(?:[:：→\])】）]|--|=>|[-–—])\s*(.+)$",
    re.I | re.S,
)
_TRIM = " \t\n.…*_`\"'“”‘’«»<>"
# Chinese, Japanese, Thai, Lao, Burmese and Khmer are written without spaces between words.
_SPACELESS = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff]")


# What the reflection was given


def run_labels(root: Path) -> list[str]:
    """Every run the reflection was shown: base first, then inv, dom, and agg or c."""
    names = [p.stem for p in (root / "rollouts").glob("*.md")]
    return sorted((x for x in names if re.fullmatch(_RUN, x)), key=_order)


def _order(label: str) -> tuple[int, int]:
    kind = label.rstrip("0123456789")
    return _KINDS.index(kind), int(label[len(kind) :])


def _trees(root: Path, surface: SurfaceSpec) -> tuple[Tree, dict[str, Tree]]:
    """The original harness, and the harness of every candidate run."""
    pool = {x: root / "pool" / x / "harness" for x in run_labels(root) if not x.startswith("base")}
    return harness_tree.read_tree(surface, root / "base_harness"), {
        x: harness_tree.read_tree(surface, path) for x, path in pool.items() if path.is_dir()
    }


def edits_between(surface: SurfaceSpec, before: Tree, after: Tree) -> dict[str, set[str]]:
    """The changed files grouped into edits, each named after its main file.

    A skill, its trigger line and the scripts only it calls are one edit, because `tree.validate`
    does not accept the skill without them.
    """
    changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    skills = {
        p.split("/")[-2]: p
        for p in changed
        if p.startswith(f"{surface.skill_dir}/") and p.endswith("/SKILL.md")
    }
    edits = {
        p: {x for x in changed if x.startswith(p.removesuffix("SKILL.md"))} for p in skills.values()
    }
    for script in sorted(p for p in changed - before.keys() if p.startswith("scripts/")):
        callers = [
            p
            for p, text in after.items()
            if script in text and p != script and p not in surface.always_on
        ]
        if len(callers) == 1 and callers[0] in edits:
            edits[callers[0]].add(script)
    for path in sorted(changed - set().union(*edits.values())):
        owners = _trigger_owners(path, before, after, skills) if path in surface.always_on else []
        for skill in owners:
            edits[skill].add(path)
        if not owners:
            edits[path] = {path}
    return edits


def _trigger_owners(path: str, before: Tree, after: Tree, skills: dict[str, str]) -> list[str]:
    """The changed skills an always-on file names, if naming them is all that changed in it."""
    old, new = before.get(path, "").splitlines(), after.get(path, "").splitlines()
    lines = [x for x in set(old) ^ set(new) if x.strip()]
    named = [_named(x, skills.values()) for x in lines]
    return sorted(set().union(*named)) if named and all(named) else []


def _named(text: str, paths: Iterable[str]) -> set[str]:
    """The files a text names for certain: by path, by file name, or as a skill or agent."""
    text = text.lower().replace("\\", "/")
    return {p for p in paths if any(_mentions(x, text) for x in _names(p.lower()))}


def _alluded(text: str, paths: Iterable[str]) -> set[str]:
    """Every file a text could possibly mean, even in passing or by a part of its path."""

    def spaced(x: str) -> str:
        return re.sub(r"[\W_]+", " ", x.lower())

    text = f" {spaced(text)} "
    return {p for p in paths if any(f" {spaced(x)} " in text for x in _names(p.lower())[1:] if x)}


def _beside_names(text: str, paths: Iterable[str]) -> str:
    """The words of a text that are neither a path nor the name of a file, a skill or a run."""
    names = _NEUTRAL.union(*(_names(p.lower()) for p in paths))
    words = [x.strip("./-") for x in re.findall(r"[\w./-]+|[^\x00-\x7f]+", text.lower(), re.A)]
    return " ".join(
        x
        for x in words
        if re.search(r"[^\W\d_]", x)
        and x not in names
        and not re.search(r"[./_]", x)
        and not _LABEL.fullmatch(x)
    )


def _names(path: str) -> tuple[str, ...]:
    folder, _, file = path.rpartition("/")
    if folder and file in ("skill.md", "agent.md"):
        name = folder.rpartition("/")[2]
        return path, folder, f"skills/{name}" if "skills/" in folder else folder, name
    return path, file, file.rpartition(".")[0]


def _mentions(name: str, text: str) -> bool:
    """Whether a text means this file or skill, and not a common word or a part of a path."""
    escaped = re.escape(name)
    if not name:
        return False
    if "/" in name:
        return bool(re.search(rf"(?<![\w-]){escaped}(?![\w-])", text, re.A))
    whole = rf"(?<![\w./-]){escaped}(?![\w/-]|\.\w)"
    if re.search(r"[-_.\d]", name):
        return bool(re.search(whole, text, re.A))
    # A plain word, such as the skill `report`, counts only where it is marked as a name.
    kind = r"(?:skill|agent|script|file)"
    marked = rf"[`'\"“‘]{escaped}[`'\"”’]|{whole}\s+{kind}|\b{kind}\s+{whole}"
    return text.strip(" `*'\"") == name or bool(re.search(marked, text, re.A))


# What the reflection wrote


def _split_quote(line: str, rows: bool) -> tuple[str, str] | None:
    """What a line says before a quote, and the quote with its run; None if it has no quote.

    In some tasks a quote is an offer, so the word alone means little: a run must come with it.
    Only in `rows` does a line that starts with just `quote:` count without one.
    """
    m = _QUOTE_KEY.search(line)
    if not m:
        return None
    before, note, quote = line[: m.start()], m.group(1), line[m.end() :]
    lead = re.sub(r"^\W*\d+[.)]", "", before)
    beside = [x for part in (note, lead) for x in _LABEL.findall(part)]
    starts = len(re.findall(r"\w+", lead)) <= 2 and ":" not in lead
    if starts and beside and not _QUOTED_RUN.match(quote):  # "quote (inv1):", "inv1 quote:"
        return "", f"{beside[0]} | {quote}"
    if starts and _QUOTED_RUN.match(quote):
        return "", quote
    if starts and rows and not lead.strip(" \t*`_>-•\"'") and not re.search(r"[^\W\d]", note):
        return "", quote
    if before.rstrip()[-1:] in ";,|" and _QUOTED_RUN.match(quote):  # "verdict: helped; quote:"
        return before.rstrip(" ;,|"), quote
    return None


def _fields(text: str, *, rows: bool = True) -> Iterator[tuple[str, str, str | None]]:
    """Each line of an answer, the field it belongs to, and its value where a field starts.

    What follows a quote belongs to it, or to the field `rest` after a blank line, up to the next
    field. A quoted passage can have a line such as `Verdict: approved`, so there a key which the
    row already has is no field, unless a heading above it starts a row without a `component`.
    """
    lines = text.splitlines()
    current, given = "", set()
    for n, line in enumerate(lines, 1):
        quoted = _split_quote(line, rows)
        if quoted and not quoted[0]:
            current = "quote"
            yield line, current, quoted[1].strip()
            continue
        head = quoted[0] if quoted else line
        value = None
        m = _KEY.match(head)
        key = m.group(1).lower() if m else ""
        in_quote = current in ("quote", "rest")
        if m and (not in_quote or key == "component" or key not in given):
            current, value = key, m.group(2).strip()
            given = {key} if key == "component" else given | {key}
        elif in_quote and _HEADING.match(head) and _starts_row(lines[n : n + 3]):
            current, given = "", set()
        elif in_quote and not head.strip():
            current = "rest"
        yield head, current, value
        if quoted:
            current = "quote"
            yield quoted[1], current, quoted[1].strip()


def _starts_row(lines: list[str]) -> bool:
    """Whether the first of these lines with text is a field, but not the `component`."""
    m = _KEY.match(next((x for x in lines if x.strip()), ""))
    return bool(m) and m.group(1).lower() != "component"


def parse_rows(text: str) -> list[dict]:
    """The rows of an answer; a field may continue on the lines below its key."""
    rows: list[dict] = []
    declined = False
    for line, key, value in _fields(text):
        if key in ("", "rest"):
            continue
        if value is not None:
            if key == "component" or not rows or (key == "candidates" and key in rows[-1]):
                if len(rows) == MAX_ROWS:
                    break
                rows.append({"quotes": []})
            declined = key == "quote" and value.lower().strip(" .-") in NO_QUOTE
            if key != "quote":
                rows[-1][key] = value
            elif not declined:
                rows[-1]["quotes"].append(value)
        elif line.strip() and key != "quote":
            rows[-1][key] = f"{rows[-1][key]} {line.strip()}".strip()
        elif line.strip() and not declined:
            rows[-1]["quotes"][-1] += "\n" + line.strip()
    return [r for r in rows if r.get("component")]


def without_quotes(text: str, *, rows: bool = True) -> str:
    """The text without its quote lines, or unchanged if it has none."""
    lines = [(line, key) for line, key, _ in _fields(text, rows=rows)]
    kept = [line for line, key in lines if key not in ("quote", "rest")]
    return "\n".join(kept).strip() if len(kept) < len(lines) else text


def _plain(text: str) -> str:
    """A field without its remarks in brackets."""
    kept, depth = [], 0
    for part in re.split(r"([(（)）])", text):
        if part and part in "(（":
            depth += 1
        elif part and part in ")）":
            depth = max(0, depth - 1)
        elif not depth:
            kept.append(part)
    return " ".join(kept)


def _without_last_note(text: str) -> str:
    """A quote without the remark in brackets that may follow it."""
    start = text.rfind("(")
    end = text.find(")", max(start, 0))
    is_last = 0 <= start < end and not re.search(r"\w", text[end:])
    return text[:start].rstrip() if is_last else text


def _listed(text: str) -> tuple[list[str], bool]:
    """The runs a field lists, and whether that is all it says.

    A field that says more than a list does lists nothing, as in "all but dom1". A remark in
    brackets may take a run back, as in "dom1 (skipped it)".
    """
    runs = _plain(text)
    listed = list(dict.fromkeys(_LABEL.findall(runs))) if _LIST.fullmatch(runs) else []
    return listed, runs == text


@dataclass
class _Quote:
    """A quoted passage, the run it should be in, and the runs that should not have it.

    `texts` starts with the passage as written. Shorter ones follow, because a remark on the line
    below a quote looks like a part of it.
    """

    texts: list[str]
    run: str = ""
    others: list[str] = field(default_factory=list)
    problem: str = ""

    def judge(self, found: set[tuple[str, str]]) -> str:
        """Why the quote proves nothing, or "" when it holds."""
        if self.problem:
            return self.problem
        text = next((x for x in self.texts if (self.run, x) in found), None)
        if text is None:
            return f"quote_not_in:{self.run}"
        if any((x, text) in found for x in self.others):
            return "quote_shows_no_difference"
        return ""


@dataclass
class _Row:
    """One described edit: what it is about, what it claims, and which runs really had it."""

    component: str
    verdict: str
    files: set[str]  # the harness files it is about
    parts: set[str]  # the parts it names that no run ever had
    had: list[str]
    why: list[str]
    ruled_out: bool
    quotes: list[_Quote]
    status: str = ""

    def report(self, found: set[tuple[str, str]]) -> dict:
        problems = [q.judge(found) for q in self.quotes]
        self.status = "unverified"
        if self.ruled_out:
            self.status = "contradicted" if self.verdict in CLAIMS else "unverified"
        elif "" in problems and not self.parts:
            self.status = "verified"
        return {
            "component": self.component,
            "verdict": self.verdict,
            "status": self.status,
            "why": self.why + [p for p in problems if p],
            "carried_by": self.had,
            "quotes": len(self.quotes),
        }


class _Checker:
    """The facts about one reflection's runs, and the tests its answer is put to.

    A claim is proven only by what it names for certain, but contradicted only if nothing it could
    possibly mean fits the files. So every name is read twice: by `_named` and by `_alluded`.
    """

    def __init__(self, root: Path, surface: SurfaceSpec, answer: list[dict]):
        base, trees = _trees(root, surface)
        self.root, self.surface, self.labels = root, surface, run_labels(root)
        self.bases = [x for x in self.labels if x.startswith("base")]
        self.sequential = any(x.startswith("c") for x in self.labels)
        self.edits = {x: edits_between(surface, base, tree) for x, tree in trees.items()}
        self.files = set(base).union(*trees.values())
        folders = (surface.skill_dir, "scripts", "sub_agents", surface.plugin_dir)
        places = "|".join(re.escape(x) for x in folders if x)
        # The end excludes patterns such as scripts/check_*.py, which stand for several files.
        self._part = re.compile(
            rf"(?<![\w-])({places})/([\w-][\w.-]*)(?![\w.*{{\[<?$…-])", re.I | re.A
        )
        self._used = self._look_up(answer)

    def _look_up(self, answer: list[dict]) -> set[str]:
        """Which of the unknown runs and parts an answer names the files of the runs mention."""
        fields = [x for row in answer for x in (row.get("candidates", ""), *row["quotes"])]
        words = {x for text in fields for x in _LABEL.findall(text) if self._is_unknown(x)}
        parts = {x for row in answer for x in self._parts(row["component"])}
        words |= parts | {x.rpartition("/")[2] for x in parts}
        left = dict.fromkeys(sorted(words)[:MAX_NAMES])
        used = words - left.keys()  # too many to look up, so none of these counts as made up
        for path in _given_files(self.root) if left else ():
            text = _read(path).lower()
            for word in [x for x in left if x in text]:
                # A bare name can be an everyday word, except in the notes on what was tried.
                name = "/" in word or "." in word or not any(x.endswith(f"/{word}") for x in parts)
                if (name or path.parent.name == "decisions") and _whole_word(word, text):
                    used.add(word)
                    del left[word]
        return used

    def _is_unknown(self, label: str) -> bool:
        """Whether this has the exact form of a run label, for a run that is not there.

        Invoice numbers (INV1001), cells (C5) and base64 only look similar.
        """
        form = r"base[1-9]|(?:inv|dom|agg)[1-9]\d?" + (r"|c[1-9]\d?" if self.sequential else "")
        return label not in self.labels and bool(re.fullmatch(form, label))

    def made_up(self, label: str) -> bool:
        """Whether this names a run that never ran, and is not a word the runs use themselves."""
        return self._is_unknown(label) and label not in self._used

    @cached_property
    def _known(self) -> list[str]:
        folders = (self.root / "base_harness", *self.root.glob("pool/*/harness"))
        return sorted({p.name.lower() for folder in folders for p in folder.rglob("*")})

    def _parts(self, component: str) -> set[str]:
        """The skills, scripts and so on a text names that no run had, not even nearly."""
        found = set()
        component = component.replace("\\", "/")
        for m in self._part.finditer(component):
            folder, name = m.group(1).lower(), m.group(2).rstrip(".").lower()
            # `scripts/helpers` and `skills/both new ones` describe files; they do not name one.
            if folder in ("scripts", self.surface.plugin_dir):
                exact = "." in name and name not in harness_tree.RESERVED_SCRIPTS
            else:
                exact = not re.match(r"\s+\w", component[m.end() : m.end() + 9])
            pattern = name in _NEUTRAL or name[-1:] in "_-"
            if exact and not pattern and not self._is_near(name):
                found.add(f"{folder}/{name}")
        return found

    def _is_near(self, name: str) -> bool:
        """Whether a file or folder in the harnesses has this name, a similar or a longer one."""
        stem = re.compile(rf"(?:^|[-_.]){re.escape(name.rpartition('.')[0] or name)}")
        near = difflib.get_close_matches(name, self._known, 1, 0.8)
        return bool(near) or any(stem.search(x) for x in self._known)

    def _surely_lacks(self, label: str, could: list[str]) -> bool:
        """Whether a run can neither have had an edit that `could` runs have, nor withdrawn it.

        One that builds on other runs may have left out what they had, which is an edit, too. A
        run that changed nothing had its proposal rejected, so a row may describe what it tried.
        """
        if not self.edits.get(label) or label in could:
            return False
        kind, number = _order(label)
        first_hand = _KINDS[kind] in ("inv", "dom") and (number == 1 or not self.sequential)
        return first_hand or not could

    def row(self, fields: dict) -> _Row:
        """What the files say about one row, before its quotes are looked up."""
        component, main = fields["component"], _plain(fields["component"])
        always_on = set(self.surface.always_on)
        parts = {x for x in self._parts(main) if not self._used & {x, x.rpartition("/")[2]}}
        named = in_main = _named(main, self.files)
        if not in_main:  # a remark in brackets can say what the row is about
            named = _named(component, self.files) - (always_on if parts else set())
        # Only a row of nothing but names is held to them. Other words may describe a rule in an
        # always-on file, as in "a reminder to re-read, instead of the skill netting".
        only_names = not _beside_names(main, self.files)
        hinted = _ALWAYS_ON.search(_beside_names(component, self.files))
        alluded = self._alluded(component, bool(hinted) or not only_names)
        about = named - always_on or named
        had, could = self._runs_with(about), self._runs_with(named | alluded)
        listed, plain = _listed(fields.get("candidates", ""))
        runs = [x.lower() for x in listed]
        shown = [x for x in had if not runs or x in runs]
        unknown = [x for x in listed if self.made_up(x)]
        without = [x for x in runs if x in self.edits and x not in had]
        lacking = [x for x in runs if in_main and self._surely_lacks(x, could)]
        quotes = [self._read_quote(x, had, shown) for x in fields["quotes"]]
        written = fields.get("verdict", "").strip()
        verdict = next((v for v in VERDICTS if written.lower().strip("*` ").startswith(v)), "")

        why = [f"unknown_candidate:{','.join(unknown)}"] if unknown else []
        if parts:
            why.append("unknown_component")
        elif not named:
            why.append("component_not_recognised")
        elif without:
            why.append(f"component_not_changed_by:{','.join(without)}")
        if not listed:
            why.append("no_plain_list_of_candidates")
        if not verdict:
            why.append("unknown_verdict")
        if not quotes:
            why.append("no_quote")
        return _Row(
            component=component,
            verdict=verdict or written,
            files=about,
            parts=parts,
            had=had,
            why=why,
            ruled_out=bool(parts and only_names and not named and not alluded - always_on)
            or bool(listed and plain and len(unknown) + len(lacking) == len(listed)),
            quotes=quotes,
        )

    def _alluded(self, text: str, hinted: bool) -> set[str]:
        """The wide reading; `hinted` adds the always-on files, which are rarely named.

        In it, .agents/skills/ and sub_agents/ are folders, and no hint at AGENTS.md.
        """
        text = text.lower().replace(self.surface.skill_dir, "skills").replace("sub_agents/", " ")
        always_on = self.files & set(self.surface.always_on) if hinted else set()
        return _alluded(text, self.files) | always_on

    def _runs_with(self, files: set[str]) -> list[str]:
        """The runs that changed one of these files."""
        return sorted(
            x for x, edits in self.edits.items() if any(files & e for e in edits.values())
        )

    def _read_quote(self, raw: str, had: list[str], shown: list[str]) -> _Quote:
        """A quote of a row whose edit `had` runs have, of which it lists `shown`."""
        head, bar, text = raw.partition("|")
        source = _LABEL.findall(head) if bar else []
        if not source:
            m = _QUOTE.match(raw)
            source, text = ([m.group(1)], m.group(2)) if m else ([], raw)
        run = next((x.lower() for x in source if x.lower() in self.labels), "")
        lines = text.strip().splitlines()[:MAX_QUOTE_LINES]
        whole = ["\n".join(lines[:n]) for n in range(len(lines), 0, -1)]
        texts = [x.strip(_TRIM) for w in whole for x in (w, _without_last_note(w))]
        texts = [x for x in dict.fromkeys(texts) if _long_enough(x)]
        # A passage that names its own run is true of that run alone, so it proves nothing.
        telling = [x for x in texts if run not in map(str.lower, _LABEL.findall(x))]
        if not run:
            ghost = next((x for x in source if self.made_up(x)), "")
            problem = f"unknown_quote_run:{ghost}" if ghost else "quote_no_run"
        elif run not in self.bases and run not in had:
            problem = f"quote_run_without_edit:{run}"
        elif run not in (*self.bases, *shown) or not shown:
            problem = "quote_not_about_a_listed_run"
        elif not texts:
            problem = "quote_too_short"
        else:
            problem = "" if telling else "quote_names_its_run"
        return _Quote(telling, run, shown if run in self.bases else self.bases, problem)

    def lesson(self, text: str, rows: list[_Row]) -> dict:
        """What the rows a lesson rests on say about it."""
        named, low = _named(text, self.files), text.lower()
        hinted = _ALWAYS_ON.search(low) and not named & set(self.surface.always_on)
        alluded = self._alluded(text, bool(hinted))

        def names_part(row: _Row) -> bool:
            return any(_mentions(y, low) for x in row.parts for y in (x, x.rpartition("/")[2]))

        rest = [r for r in rows if r.files & named or names_part(r)]
        claims = [r.status for r in rest if r.verdict in CLAIMS]
        others = [r.status for r in rows if r.verdict in CLAIMS and r.files & alluded]
        # Prose has many honest ways to mention a run that is not there, so this is only a note.
        unknown = sorted(x for x in set(_LABEL.findall(text)) if self._is_unknown(x))
        why = [f"mentions_unknown_run:{x}" for x in unknown]
        if not rest:
            why.append("names_no_edit_row")
        elif not claims:
            why.append("no_row_claims_an_effect")
        if claims and {*claims, *others} == {"contradicted"}:
            status = "contradicted"
        else:
            status = "supported" if set(claims) == {"verified"} else "inference"
        return {"status": status, "rests_on": len(rest), "why": why}


# Looking up quotes


def _long_enough(quote: str) -> bool:
    """Whether a quote is long enough not to be found by chance."""
    spaceless = len(_SPACELESS.findall(quote))
    words = len(_SPACELESS.sub(" ", quote).split()) + spaceless // 2
    return words >= MIN_WORDS and len(quote) + spaceless >= MIN_CHARS


def _given_files(root: Path) -> Iterator[Path]:
    """Every text file the reflection could read, without what it wrote itself."""
    yield root / "task.md"
    for folder in ("rollouts", "deliverables", "decisions", "source", "base_harness", "pool"):
        for path in sorted((root / folder).rglob("*")):
            # A candidate's `rollout.md` and `produced.md` repeat what the first two folders have.
            repeated = folder == "pool" and path.parent.parent.name == "pool"
            if context.is_text(path) and not repeated:
                yield path


def _whole_word(word: str, text: str) -> bool:
    return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])", text))


def _run_files(root: Path, label: str) -> Iterator[Path]:
    """The text files that show one run, the same kinds for base runs and candidates."""
    yield root / "rollouts" / f"{label}.md"
    yield root / "deliverables" / f"{label}.md"
    # Only the converted texts: `raw/` and `images/` below hold the binary originals.
    yield from sorted((root / "deliverables" / label).glob("*.*"))


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def find_quotes(root: Path, wanted: Mapping[str, set[str]]) -> set[tuple[str, str]]:
    """The (run, quote) pairs that occur, of the quotes wanted for each run.

    One run can be millions of characters long, so each file is read once and dropped again.
    """
    found: set[tuple[str, str]] = set()
    for label, quotes in wanted.items():
        left = {q: normalize_quote_text(q) for q in quotes}
        for path in _run_files(root, label):
            if not left:
                break
            for view in _views(_read(path)):
                hits = [q for q, needle in left.items() if _occurs(needle, view)]
                found.update((label, q) for q in hits)
                for q in hits:
                    del left[q]
    return found


def _views(text: str) -> Iterator[str]:
    """The text folded for comparison, and once more as it reads without JSON escapes."""
    yield normalize_quote_text(text)
    if "\\" in text:  # tool arguments are JSON; a copied command may have been unescaped
        text = text.replace('\\"', '"').replace("\\n", "\n").replace("\\t", "\t")
        yield normalize_quote_text(text)


def _occurs(needle: str, text: str) -> bool:
    i = text.find(needle) if needle else -1
    while i >= 0:
        if _whole(text, i, i + len(needle)):
            return True
        i = text.find(needle, i + 1)
    return False


def _whole(text: str, i: int, j: int) -> bool:
    """False when text[i:j] starts or ends inside a word or a number."""
    if _joined(text[i - 1 : i], text[i]) or _joined(text[j - 1], text[j : j + 1]):
        return False
    if text[j - 1].isdigit() and re.match(r"[.,]\d", text[j : j + 2]):
        return False
    return not (text[i].isdigit() and re.search(r"\d[.,]$", text[max(0, i - 2) : i]))


def _joined(a: str, b: str) -> bool:
    """Whether two neighbouring characters belong to one word."""
    return a.isalnum() and b.isalnum() and not (_SPACELESS.match(a) or _SPACELESS.match(b))


# The report, and what it means for the library


def check(root: Path, surface: SurfaceSpec, experience: Mapping | None) -> dict:
    """Compare the rows in `root/edits.md`, and the lesson, with the files under `root`."""
    answer = parse_rows(_read(root / "edits.md"))
    experience = experience or {}
    lesson = f"{experience.get('lesson', '')}\n{experience.get('evidence', '')}"
    checker = _Checker(root, surface, answer)
    rows = [checker.row(fields) for fields in answer]
    quotes = [q for row in rows for q in row.quotes if not q.problem]
    for quote in quotes[MAX_QUOTES:]:
        quote.problem = "too_many_quotes"
    wanted: dict[str, set[str]] = defaultdict(set)
    for quote in quotes[:MAX_QUOTES]:
        for label in (quote.run, *quote.others):
            wanted[label].update(quote.texts)
    found = find_quotes(root, wanted)
    return {
        "version": REPORT_VERSION,
        "rows": [row.report(found) for row in rows],
        "lesson": checker.lesson(lesson, rows) if experience else None,
        "edits": {
            label: {name: sorted(files) for name, files in sorted(edits.items())}
            for label, edits in checker.edits.items()
        },
    }


_REASONS = {
    "unknown_candidate": "there was no run {}",
    "unknown_component": "no run had this file",
    "component_not_changed_by": "{} did not have this edit",
    "unknown_quote_run": "it quotes {}, which did not run",
}


def warning_lines(report: Mapping) -> list[str]:
    """The lines a library entry shows when the files contradict what it cites; usually none."""
    lines = []
    lesson = report.get("lesson") or {}
    if lesson.get("status") == "contradicted":
        lines.append(f"- **warning**: {WARNING}")
    for row in report["rows"]:
        if row["status"] == "contradicted":
            why = [r.partition(":") for r in row["why"]]
            said = [_REASONS[k].format(x.replace(",", " and ")) for k, _, x in why if k in _REASONS]
            had = f". Runs that had it: {', '.join(row['carried_by'])}" if row["carried_by"] else ""
            lines.append(f"- {row['component']}: {'; '.join(dict.fromkeys(said))}{had}")
    return lines


def review(
    root: Path,
    surface: SurfaceSpec,
    experience: Mapping,
    *,
    warn: bool,
    quoted: bool = False,
    name: str = "",
) -> dict:
    """Write the report, and return the experience as the library should store it.

    `warn` adds a warning if the files contradict the experience. Weak evidence gets no mark,
    because a later improver reads any mark as a reason not to use the entry. `quoted` removes
    the quotes the reflection was asked for, which are not meant for later tasks. A failure here
    is printed and costs nothing else.
    """
    stored = dict(experience)
    if quoted:
        for key, text in stored.items():
            stored[key] = without_quotes(text, rows=key == "edits") or QUOTES_LEFT_OUT
    try:
        report = check(root, surface, experience)
        text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        (root / REPORT).write_text(text, encoding="utf-8")
        lines = warning_lines(report) if experience else []
        if lines:
            what = "its lesson" if WARNING in lines[0] else "a row of its answer"
            print(f"  [evidence] {name}: the run files contradict {what}; {root / REPORT}")
        if lines and warn:
            stored["check"] = "\n".join(lines)
    except Exception as exc:
        print(f"  [evidence] {name}: check skipped: {type(exc).__name__}: {exc}", flush=True)
    return stored


# What the reflection is told beforehand


TABLE_NOTE = (
    "context/edits_by_run.md lists every edit found by comparing each candidate harness with "
    "context/base_harness/, and which runs had it and which did not. It was computed from the "
    "files. Compare the runs with an edit to the runs without it. A skill, its trigger line and "
    "the scripts only it calls are ONE edit there, because a harness is not accepted without "
    "them, so do not call such an edit `confounded` for that reason alone.\n\n"
)


def edit_table(root: Path, surface: SurfaceSpec) -> str:
    """Which runs had each edit, as a Markdown table; "" when no candidate changed anything."""
    base, trees = _trees(root, surface)
    edits = {label: edits_between(surface, base, tree) for label, tree in trees.items()}
    files: dict[str, set[str]] = defaultdict(set)
    for groups in edits.values():
        for name, group in groups.items():
            files[name] |= group
    if not files:
        return ""
    out = ["# Edits by run", "", "| Edit | Files | Runs with it | Runs without it |"]
    out.append("|---|---|---|---|")
    for name in sorted(files):
        # A script can belong to one skill in some runs and be shared by two in others, where it is
        # an edit of its own. A trigger line, however, is no edit of the file it is in.
        whole = name not in surface.always_on
        runs = [
            x for x, e in edits.items() if name in e or whole and name in set().union(*e.values())
        ]
        own = sorted(f for f in files[name] if f == name or f not in surface.always_on)
        forms = {tuple(trees[x].get(f, "") for f in own) for x in runs}
        having = ", ".join(runs) + (" (not the same text in each)" if len(forms) > 1 else "")
        lacking = ", ".join(x for x in run_labels(root) if x not in runs) or "none"
        out.append(f"| {name} | {', '.join(sorted(files[name]))} | {having} | {lacking} |")
    return "\n".join(out) + "\n"


def write_edit_table(root: Path, surface: SurfaceSpec, *, name: str = "") -> None:
    """Give the reflection the table. A failure here is printed, and it does without."""
    try:
        if table := edit_table(root, surface):
            (root / TABLE).write_text(table, encoding="utf-8")
    except Exception as exc:
        print(f"  [evidence] {name}: table skipped: {type(exc).__name__}: {exc}", flush=True)
