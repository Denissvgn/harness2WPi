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

"""Check what the library lessons of existing runs cite against the run files.

Reads only, and makes no model call. It works on any output folder, whichever level of
HARNESS2_LIBRARY_EVIDENCE the runs used, so it also shows which warnings `flag` would have given.

    python3 -m harness2.cli.evidence runs/lab
    python3 -m harness2.cli.evidence runs/lab --json > evidence.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path

from ..core import citations
from ..core import tree as harness_tree
from ..core.library import has_experience
from ..substrate.codex import CODEX_SURFACE
from ..substrate.opencode import OPENCODE_SURFACE
from . import _common as C


def _is_reflection(path: Path) -> bool:
    if not re.fullmatch(r"(agg|seq)\d+", path.name):
        return False
    try:
        return (path / "adoption.json").is_file()
    except OSError:
        return True  # not readable, which `audit` finds out and `main` reports


def _skipping(folder: Path | str, why: object) -> None:
    print(f"  ! skipping {folder}: {why}", file=sys.stderr, flush=True)


def find_reflections(root: Path) -> Iterator[Path]:
    """Every reflection folder at or below `root`: .../<run>/<task>/reflection/<mode><k>."""
    if _is_reflection(root):
        yield root
        return
    seen = set()

    def unreadable(exc: OSError) -> None:
        path = Path(exc.filename)  # a deeper one is some agent's own
        if path.name == "reflection" or len(path.relative_to(root).parts) < 3:
            _skipping(path, exc)

    for folder, names, _ in os.walk(root, followlinks=True, onerror=unreadable):
        path, real = Path(folder), os.path.realpath(folder)
        if len(path.relative_to(root).parts) > 1:  # below here, a link is some agent's own
            names[:] = [x for x in names if not (path / x).is_symlink()]
        if real in seen:  # a link back to a folder that was already searched
            names.clear()
            continue
        seen.add(real)
        found = [path / x for x in sorted(names) if _is_reflection(path / x)]
        yield from found
        if found:
            names.clear()
        elif any(_is_reflection(x) for x in (path / "reflection").glob("*")):
            names[:] = ["reflection"]  # the rest of a task folder is large and holds none
        else:
            names.sort()


def audit(folder: Path) -> dict:
    """One reflection's report, with where it is and what became of its answer."""
    surfaces = (OPENCODE_SURFACE, CODEX_SURFACE)
    base = folder / "base_harness"
    surface = next((s for s in surfaces if harness_tree.is_tree(s, base)), None)
    if surface is None:
        raise ValueError("base_harness/ is missing or not a harness")
    saved = folder.parents[1] / "selection" / folder.name / "selection.json"
    selection = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
    experience = selection.get("experience") if isinstance(selection, dict) else None
    experience = experience if isinstance(experience, dict) else {}
    report = citations.check(folder, surface, experience)
    if has_experience(experience):
        answer = "with a lesson"
    else:
        answer = "with rows only" if (folder / "edits.md").is_file() else "empty"
    return {
        "path": str(folder),
        "run": str(folder.parents[2]),
        "task": folder.parents[1].name,
        "mode": C.mode_label(folder.name[:3]),
        "k": int(folder.name[3:]),
        "answer": answer,
        "warnings": citations.warning_lines(report) if experience else [],
        "shown": bool(experience.get("check")),
        **report,
    }


def render(run: str, rows: Sequence[dict]) -> str:
    """The printable summary of one run's reflections."""

    def counts(values, order: Sequence[str]) -> str:
        n = Counter(values)
        other = sum(n.values()) - sum(n[x] for x in order)
        return ", ".join([f"{n[x]} {x}" for x in order] + ([f"{other} other"] if other else []))

    edits = [row for r in rows for row in r["rows"]]
    lessons = [r["lesson"]["status"] for r in rows if r["lesson"]]
    lines = [
        run,
        f"  reflections  {len(rows)}: "
        + counts((r["answer"] for r in rows), ("with a lesson", "with rows only", "empty")),
        f"  lessons      {len(lessons)}: "
        + counts(lessons, ("supported", "inference", "contradicted")),
        f"  edits        {len(edits)}: "
        + counts((x["verdict"] for x in edits), citations.VERDICTS),
        f"  evidence     {len(edits)}: "
        + counts((x["status"] for x in edits), ("verified", "unverified", "contradicted")),
    ]
    for r in rows:
        if r["warnings"]:
            shown = "shown in the library" if r["shown"] else "not shown in the library"
            lines += ["", f"  WARNING  {r['task']} ({r['mode']} k={r['k']}), {shown}"]
            lines += [f"    {x.replace('**', '')}" for x in r["warnings"]]
            lines.append(f"    {r['path']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="harness2.cli.evidence", description=__doc__, formatter_class=C.HelpFormatter
    )
    p.add_argument("root", nargs="+", type=Path, help="a run output folder, or any folder in it")
    p.add_argument("--json", action="store_true", help="print every reflection's report as JSON")
    args = p.parse_args(argv)

    rows: list[dict] = []
    for folder in dict.fromkeys(x for r in args.root for x in find_reflections(r.resolve())):
        try:
            rows.append(audit(folder))
        except (OSError, ValueError, RecursionError) as exc:
            _skipping(folder, exc)
    if not rows:
        print(f"error: no reflections below {', '.join(map(str, args.root))}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0
    runs = dict.fromkeys(r["run"] for r in rows)
    print("\n\n".join(render(run, [r for r in rows if r["run"] == run]) for run in runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
