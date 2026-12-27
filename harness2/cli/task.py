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

"""Have Pi do one task in your own project, then have a second session check and repair it.

Your project is only read. The result is a patch, and the last lines say how to apply it.
See docs/PI.md for the settings.

    harness2-task --project ~/src/app --task "Add a --json option to the list command"
    harness2-task --project ~/src/app --task-file request.md --check "make test"
    harness2-task --resume runs/tasks/20261227-201500-app
"""

from __future__ import annotations

import argparse
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from .. import config, pi_task


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="harness2-task",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--task", metavar="TEXT", help="what Pi is to do")
    what.add_argument("--task-file", type=Path, metavar="FILE", help="the same, from a text file")
    what.add_argument(
        "--resume", type=Path, metavar="FOLDER", help="go on with a task that was interrupted"
    )
    p.add_argument(
        "--project", type=Path, metavar="FOLDER", help="your project (default: this folder)"
    )
    p.add_argument(
        "--rules",
        type=Path,
        metavar="FILE",
        help="the project's rules, shown to both sessions (default: its AGENTS.md or CLAUDE.md)",
    )
    p.add_argument(
        "--check",
        action="append",
        metavar="COMMAND",
        help="run this after each session, in the project and without network; repeatable",
    )
    p.add_argument("--no-review", action="store_true", help="leave out the second session")
    p.add_argument("--minutes", type=int, help="limit for each session, 1 to 60 (default: 50)")
    p.add_argument(
        "--output",
        type=Path,
        metavar="FOLDER",
        help="a new folder for all files (default: runs/tasks/<time>-<project>)",
    )
    return p


def _prepare(args: argparse.Namespace, p: argparse.ArgumentParser) -> Path:
    """Check the options, copy the project, and return the task's folder."""
    project = (args.project or Path(".")).expanduser().resolve()
    if not project.is_dir():
        p.error(f"--project: {project} is not a folder")
    request = args.task or ""
    if args.task_file is not None:
        try:
            request = args.task_file.expanduser().read_text(encoding="utf-8")
        except UnicodeDecodeError:
            p.error(f"--task-file: {args.task_file} is not UTF-8 text")
    if not request.strip():
        p.error("the task is empty")
    minutes = 50 if args.minutes is None else args.minutes
    if not 1 <= minutes <= 60:
        p.error("--minutes takes a number from 1 to 60")
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{project.name or 'project'}"
    folder = (args.output or config.RUNS / "tasks" / name).expanduser().resolve()
    if folder == project or folder in project.parents:
        p.error("--output: choose a folder that does not contain the project")
    beside = folder.with_name(folder.name + "-lab-x")  # where the lab works for a while
    if project in folder.parents and not pi_task.is_ignored(project, beside):
        p.error("--output: choose a folder outside the project, or below one that Git ignores")
    if folder.exists():
        p.error(f"--output: {folder} exists already; go on with it by --resume, or choose another")
    pi_task.prepare(
        folder,
        project,
        request,
        rules=args.rules and args.rules.expanduser(),
        checks=args.check or (),
        review=not args.no_review,
        minutes=minutes,
    )
    return folder


def report(folder: Path, summary: dict) -> str:
    """What became of the task, for the end of the output."""
    sessions = summary["sessions"]
    last = "review" if "review" in sessions else "first"
    told = (folder / last / "report.md").read_text(encoding="utf-8", errors="replace").strip()
    if not told:
        told = "The last session left no report."
        if last == "review":
            told += f" That of the first one is {folder / 'first/report.md'}"
    lines = [told, "", "-" * 72]
    lines.append(f"Result   {folder}")
    changed, patch, project = summary["changed"], folder / "change.patch", summary["project"]
    lines.append(f"Changed  {', '.join(changed) or 'nothing'}")
    for label, names in (
        ("Missing  (ignored by Git, or left out by the lab)", summary["not_in_patch"]),
        ("Unseen   (not shown to Pi)", summary["left_out"]),
    ):
        if names:
            more = f" and {len(names) - 10} more" if len(names) > 10 else ""
            lines.append(f"{label} {', '.join(names[:10])}{more}")
    if not summary["complete"]:
        lines.append(f"Warning  the last session did not finish ({sessions[last]['reason']}).")
        if last == "review":
            lines.append(f"         The change before it is {folder / 'first/change.patch'}")
    for check in sessions[last]["checks"]:
        lines.append(f"Check    {pi_task.verdict(check)}: {check['command']}")
    if changed:
        command = shlex.join(pi_task.apply_command(Path(project), patch))
        if pi_task.applies(Path(project), patch):
            lines.append(f"Apply    {command}")
        else:
            lines.append(f"Apply    the patch does not fit the project as it is now: {command}")
    return pi_task.printable("\n".join(lines))


def _interrupt(*_: object) -> None:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    p = _parser()
    args = p.parse_args(argv)
    given = (args.project, args.rules, args.check, args.no_review, args.minutes, args.output)
    if args.resume and any(x is not None and x is not False for x in given):
        p.error("--resume keeps the options of the task and takes no others")
    # Let the lab clean up after these, as after Ctrl-C.
    before = {name: signal.signal(name, _interrupt) for name in (signal.SIGTERM, signal.SIGHUP)}
    try:
        return _run(args, p)
    finally:
        for name, handler in before.items():
            signal.signal(name, handler)


def _run(args: argparse.Namespace, p: argparse.ArgumentParser) -> int:
    folder = None
    try:
        lab = pi_task.Lab.from_settings()
        folder = args.resume.expanduser().resolve() if args.resume else _prepare(args, p)
        print(f"Task folder: {folder}", flush=True)
        summary = pi_task.run(folder, lab, say=lambda line: print(line, flush=True))
    except (
        KeyboardInterrupt,
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        stopped, said = isinstance(exc, KeyboardInterrupt), getattr(exc, "stderr", None)
        why = "interrupted" if stopped else said.decode("utf-8", "replace") if said else str(exc)
        print(f"\nerror: {why.strip()}", file=sys.stderr)
        if folder and (folder / "task.json").is_file():
            print(f"Go on with: harness2-task --resume {shlex.quote(str(folder))}", file=sys.stderr)
        return 130 if stopped else 1
    print(f"\n{report(folder, summary)}")
    checks = summary["sessions"]["review" if "review" in summary["sessions"] else "first"]["checks"]
    return 0 if summary["complete"] and all(check["passed"] is True for check in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
