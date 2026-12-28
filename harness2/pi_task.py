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

"""Let Pi do one task on a copy of a project, then let a second session check and repair it.

Each session runs through the runner of a pi-agent-test-env installation, "the lab". It starts Pi
in a container that reaches nothing but the model. The project is only read: the result is a
patch. All there is about a task is in one folder, so that an interrupted task can go on:

    task.json, request.md, rules.md   what was asked for
    start/                            the project as it was
    first/, review/                   one folder per session: its prompt, its steps, its report,
                                      the project after it, and what it changed
    change.patch, summary.json        the result

A session's folder gets its name when the session is over, so what has one is never repeated.
"""

from __future__ import annotations

import fcntl
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import config

MAX_TURNS = 100  # the most the lab allows in one session, like the next two
MAX_TOKENS = 10_000_000
MAX_PROMPT = 128 * 1024  # bytes
ATTEMPTS = 3  # for a session that the lab or the model server breaks off
PAUSE = 30  # seconds between two attempts
LOCK_WAIT = 3600  # seconds, the most the lab allows; it runs one session at a time
CHECK_SECONDS = 900
CLEANUP_SECONDS = 180  # how long an interrupted lab may take to remove its containers
LONG_CHANGE = "CHANGE-UNDER-REVIEW.diff"

# The lab leaves these names out of its copy, so Pi never sees them. Nobody misses the first ones.
QUIET = {".git", ".DS_Store", "__pycache__", "node_modules", ".venv", "venv"}
PRIVATE = (
    *(".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*", ".npmrc", ".netrc"),
    *(".ssh", ".aws", ".kube", ".pi", ".agents", ".pi-runtime", ".pi-lab"),
)

RULES = """<project_context>
Project-specific instructions and guidelines:

<project_instructions path="{path}">
{rules}

</project_instructions>
</project_context>

"""

NOTES = """

Practical notes: your working directory is a copy of the project, without its Git history. The \
session ends after {minutes} minutes or {turns} turns (one turn is one message with its tool \
calls), finished or not. There is no network. Commands can take many times as long here as \
elsewhere, above all a complete test suite: run single test files instead, and put `timeout 300` \
in front of whatever may take long. No test is protected: if an existing test contradicts what is \
asked for, adapt it in the same change."""

NOTES_MACOS = """ The working directory and `$TMPDIR` do not enforce file permissions here (a file \
with mode 000 can still be read); `/tmp` does, but nothing can be executed there."""

NOTES_LEFT_OUT = """ These paths of the project are not in your copy, because they can hold \
secrets, are links, or are repositories of their own: {names}. If the task needs a change there, \
say so in your final message and do not create them."""

NOTES_CHECKS = """ After the session, these commands run in the project and have to pass: \
{commands}."""

# The instruction of the ten reviews that docs/PI.md reports on, word for word except for one
# addition about a file of that project.
REVIEW = """A colleague was given the request below and has already made the change in your \
working directory. Nobody has checked it so far. Check the change against the request and repair \
what is wrong.

<request>
{request}
</request>

This is what the colleague changed:

<change>
{change}
</change>

Go about it like this:

1. Write down every demand of the request, sentence by sentence: what has to happen, what must \
never happen, every case and every exception, defaults, messages, exit codes, order, and what has \
to stay as it was. One sentence often holds several demands. Take the words literally.
2. Try out every demand on the changed code, the way a user would: call the command or the \
function with an input that would expose a mistake, and compare the result with the words of the \
request. Take the expected result from the request, never from the code. Reading the code is not \
enough, and the tests that came with the change can contain the same misunderstanding as the \
code. Write these tries as one script in `$TMPDIR`, with one line of output per demand, so that \
you can repeat them.
3. For every demand, also try the input that a colleague in a hurry would not have thought of.
4. Repair every deviation with the smallest edit that does it, and add a test to the project that \
fails without this repair. Then run your script and the affected tests again. Leave everything as \
it is that already does what the request says: no restructuring, no extra features, no new wording.
5. If the change was left unfinished or does not keep a rule of the project yet, finish that as \
well.

Your final message lists every demand, how you tried it, and the result: correct, repaired, or \
still open."""

CHANGE_IN_FILE = """(It is too long for this message. All of it is in the file `{file}` in your \
working directory, which is not part of the change. In short:)

{files}"""


class TaskError(RuntimeError):
    """The task cannot go on; the message says why."""


# ------------------------------------------------------------------------------ the project's files


def _git(folder: Path, *args: str, **variables: str) -> bytes:
    """Run Git in `folder`; with `variables`, apart from the user's own Git settings."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    if variables:
        env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", **variables}
    return subprocess.run(
        ["git", *args], cwd=folder, env=env, check=True, capture_output=True
    ).stdout


def _names(output: bytes) -> list[str]:
    return [os.fsdecode(name) for name in output.split(b"\0") if name]


def is_private(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in PRIVATE)


def project_files(project: Path) -> list[str]:
    """What belongs to the project. In a Git checkout, that is everything Git does not ignore."""
    if any((folder / ".git").exists() for folder in (project, *project.parents)):
        listed = ("ls-files", "-z", "--cached", "--others", "--exclude-standard")
        if found := _names(_git(project, *listed)):  # none in a folder that Git ignores as a whole
            return sorted(set(found))

    def fail(exc: OSError) -> None:
        raise exc

    found = []
    for folder, names, files in os.walk(project, onerror=fail):
        here = Path(folder)
        whole = [n for n in names if is_private(n) or (here / n).is_symlink()]
        names[:] = [n for n in names if n not in QUIET and n not in whole]
        found += [str((here / n).relative_to(project)) for n in (*files, *whole)]
    return sorted(found)


def is_ignored(project: Path, path: Path) -> bool:
    try:
        _git(project, "check-ignore", "-q", str(path))
    except (OSError, subprocess.CalledProcessError):
        return False
    return True


def copy_project(project: Path, target: Path) -> list[str]:
    """Copy the project and return the paths that Pi will not see although they belong to it."""
    left_out = set()
    target.mkdir(parents=True)
    for name in project_files(project):
        source, parts = project / name, Path(name).parts
        if QUIET.intersection(parts):
            continue
        private = next((i for i, part in enumerate(parts) if is_private(part)), None)
        if private is not None:
            left_out.add("/".join(parts[: private + 1]))
        elif source.is_symlink() or source.is_file():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target / name, follow_symlinks=False)
            if source.is_symlink():  # kept here, so that it does not count as deleted
                left_out.add(name)
        elif source.is_dir():  # a repository inside this one
            left_out.add(name.rstrip("/") + "/")
    return sorted(left_out)


@dataclass(frozen=True)
class Change:
    """The difference between two states of the project."""

    patch: bytes  # for `git apply`
    text: str  # the same for reading, without the contents of binary files
    files: list[str]
    ignored: list[str]  # new, but ignored by the project's own .gitignore: not in the patch


def compare(old: Path, new: Path) -> Change:
    with tempfile.TemporaryDirectory() as tmp:
        _git(Path(tmp), "init", "-q", GIT_DIR=f"{tmp}/.git")
        info = Path(tmp) / ".git/info"
        info.mkdir(exist_ok=True)
        # Compare bytes, whatever the project's .gitattributes say.
        (info / "attributes").write_text("* -text -filter -ident -working-tree-encoding !diff\n")

        def git(tree: Path, *args: str) -> bytes:
            return _git(tree, *args, GIT_DIR=f"{tmp}/.git", GIT_WORK_TREE=str(tree))

        git(old, "add", "--all", "--force", ".")
        a = git(old, "write-tree").decode().strip()
        git(new, "add", "--all", ".")
        b = git(new, "write-tree").decode().strip()
        listed = ("ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory")
        ignored = _names(git(new, *listed))
        # Of a folder that ignores itself, as the caches of ruff and pytest do, Git names the
        # folder and then all that is in it.
        folders = tuple(name for name in ignored if name.endswith("/"))
        plain = ("--no-color", "--no-ext-diff", "--src-prefix=a/", "--dst-prefix=b/")
        return Change(
            patch=git(new, "diff", *plain, "--binary", "--full-index", a, b),
            text=git(new, "diff", *plain, a, b).decode("utf-8", "replace"),
            files=_names(git(new, "diff", "--name-only", "--no-renames", "-z", a, b)),
            ignored=[x for x in ignored if not any(x != f and x.startswith(f) for f in folders)],
        )


def apply_command(project: Path, patch: Path) -> list[str]:
    """The Git command that brings the patch into the project."""
    try:
        inside = _git(project, "rev-parse", "--show-toplevel", "--show-prefix").decode().split("\n")
    except (OSError, subprocess.CalledProcessError):
        inside = [str(project), ""]
    folder = [f"--directory={inside[1].rstrip('/')}"] if inside[1] else []
    return ["git", "-C", inside[0], "apply", *folder, str(patch)]


def applies(project: Path, patch: Path) -> bool:
    """Whether the patch still fits the project as it is now."""
    command = apply_command(project, patch)
    try:
        _git(project, *command[1:4], "--check", *command[4:])
    except (OSError, subprocess.CalledProcessError):
        return False
    return True


# ------------------------------------------------------------------------------ sessions in the lab


@dataclass(frozen=True)
class Lab:
    runner: Path
    session: str | None = None
    image: str | None = None

    @classmethod
    def from_settings(cls) -> Lab:
        root = Path(config.require("HARNESS2_PI_LAB", needed_by="tasks with Pi")).expanduser()
        for runner in (root / "scripts/pi_lab.py", root / "skill/scripts/pi_lab.py"):
            if runner.is_file():
                session, image = config.env("HARNESS2_PI_SESSION"), config.env("HARNESS2_PI_IMAGE")
                return cls(runner.resolve(), session, image)
        raise config.ConfigError(f"HARNESS2_PI_LAB: no scripts/pi_lab.py in {root}")

    def command(self, project: Path, plan: Path, results: Path) -> list[str]:
        options = {
            "--project": project,
            "--plan": plan,
            "--results-dir": results,
            "--network": "endpoint-only",
            "--lock-wait-seconds": LOCK_WAIT,
            "--session": self.session,
            "--image": self.image,
        }
        given = [str(x) for option, value in options.items() if value for x in (option, value)]
        return [sys.executable, str(self.runner), "run", *given]

    def start(self, project: Path, plan: Path, results: Path, log: Path) -> None:
        """Run the lab until it is over. When interrupted, let it remove its containers first."""
        with log.open("wb") as output:
            process = subprocess.Popen(
                self.command(project, plan, results),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                env={**config.scrub_env(), "PYTHONDONTWRITEBYTECODE": "1"},  # leave no trace there
                start_new_session=True,  # it gets one interrupt, from here, and not a second one
            )
            try:
                process.wait()
            except BaseException:
                process.terminate()  # like Ctrl-C for the lab, but works in the background too
                try:
                    process.wait(CLEANUP_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise


def plan_for(prompt: str, checks: Sequence[str], minutes: int) -> dict:
    return {
        "schema": 1,
        "name": "harness2-task",
        "required_paths": [],
        "protected_paths": [],
        "setup": [],
        "agents": [
            {
                "name": "pi",
                "cwd": ".",
                "prompt": prompt,
                "tools": ["read", "bash", "edit", "write", "grep", "find", "ls"],
                "require_tools": [],
                "access": "rw",
                "timeout_seconds": minutes * 60,
                "max_turns": MAX_TURNS,
                "max_total_tokens": MAX_TOKENS,
            }
        ],
        "checks": [
            {
                "name": f"check-{i}",
                "cwd": ".",
                "argv": ["bash", "-c", command],
                "network": "none",
                "timeout_seconds": CHECK_SECONDS,
            }
            for i, command in enumerate(checks or ["true"], 1)  # the lab insists on one
        ],
    }


def _read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _complaint(log: Path, result: dict) -> str:
    """What the lab says about its own failure, or the end of its output."""
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    told = [x for x in lines if x.startswith(("BLOCKED", "INTERNAL", "Remedy:", "Held by"))]
    if verdict := result.get("verdict"):
        named = ("outcome", "reason", "phase")
        told.append(", ".join(f"{name}: {verdict.get(name)}" for name in named))
    return "\n".join(told or [x for x in lines if x.strip()][-3:]) or "it said nothing"


def _steps(run: Path) -> str:
    """What Pi did, one event per line, without the growing drafts of each message."""
    found = sorted(run.glob("agent-1-pi/segments/*/stdout.jsonl"), key=lambda f: f.stat().st_mtime)
    lines = []
    for path in found:
        with path.open(encoding="utf-8", errors="replace") as steps:
            lines += [x for x in steps if not x.startswith('{"type":"message_update"')]
    return "".join(lines)


def outcome(result: dict) -> str:
    """'finished', 'unfinished' (at a limit), 'broken off' (try again), or 'refused' (don't)."""
    told = result.get("verdict") or {}
    if told.get("attribution") in ("endpoint", "infrastructure"):
        return "broken off"
    if told.get("attribution") not in ("none", "model"):
        return "refused"
    name, reason = told.get("outcome"), told.get("reason")
    if name in ("pass", "pass_recovered", "pass_assisted", "check_failed"):
        return "finished"
    return "finished" if (name, reason) == ("agent_incomplete", "completed") else "unfinished"


def take_over(before: Path, run: Path, after: Path) -> None:
    """Write the project after a session: the files before it, and what the lab saw change."""
    if not (run / "changes.json").is_file():
        raise TaskError(f"the lab did not record what the session changed ({run})")
    shutil.copytree(before, after, symlinks=True)
    changed = [name for name in _read(run / "changes.json") if name != LONG_CHANGE]
    for name in changed:
        # Pi does not see links. If it made a folder where one is, never go through the link.
        for folder in reversed(Path(name).parents):
            if (after / folder).is_symlink():
                (after / folder).unlink()
        path = after / name
        if path.is_symlink() or path.is_file():
            path.unlink()
            for folder in list(Path(name).parents)[:-1]:  # a file may take the place of a folder
                if any((after / folder).iterdir()):
                    break
                (after / folder).rmdir()
    for name in changed:
        source, path = run / "workspace" / name, after / name
        if source.is_symlink() or source.is_file():
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, path, follow_symlinks=False)


def _passed(row: dict) -> bool | None:
    """Whether a check passed; None if the lab did not run it."""
    code = (row.get("process") or {}).get("exit_code")
    return None if code is None else code == 0


def session(
    folder: Path,
    before: Path,
    prompt: str,
    task: dict,
    lab: Lab,
    say: Callable[[str], None],
    extra: dict[str, str] | None = None,
) -> dict:
    """One Pi session on the project in `before`. Everything about it ends up in `folder`."""
    part = folder.with_name(folder.name + ".part")
    for attempt in range(1, ATTEMPTS + 1):
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        (part / "prompt.md").write_text(prompt, encoding="utf-8")
        # Containers mount what is in here. On a Mac, Docker does not find a folder that was renamed
        # or deleted and is there again under its old name, so this one is outside of `part`, and
        # its name is never used twice.
        task_folder = folder.parent
        with tempfile.TemporaryDirectory(
            prefix=f"{task_folder.name}-lab-", dir=task_folder.parent
        ) as tmp:
            project, plan, results = before, Path(tmp) / "plan.json", Path(tmp) / "results"
            if extra:
                project = Path(tmp) / "project"
                shutil.copytree(before, project, symlinks=True)
                for name, text in extra.items():  # for Pi to read, not part of the project
                    (project / name).write_text(text, encoding="utf-8")
            plan.write_text(json.dumps(plan_for(prompt, task["checks"], task["minutes"])))
            lab.start(project, plan, results, part / "lab.log")
            runs = [p.parent for p in results.glob("*/result.json") if not p.parent.is_symlink()]
            result = _read(runs[0] / "result.json") if runs else {}
            state = outcome(result)
            if runs:
                (part / "lab-result.json").write_text(json.dumps(result, indent=1))
            if state in ("finished", "unfinished"):
                take_over(before, runs[0], part / "project")
                report = runs[0] / "agent-1-pi/final.txt"
                (part / "report.md").write_bytes(report.read_bytes() if report.is_file() else b"")
                (part / "steps.jsonl").write_text(_steps(runs[0]), encoding="utf-8")
        if state in ("finished", "unfinished"):
            break
        complaint = _complaint(part / "lab.log", result)
        if state == "refused":
            raise TaskError(f"the lab refused the session.\n{complaint}")
        if attempt == ATTEMPTS:
            raise TaskError(f"the session was broken off {ATTEMPTS} times.\n{complaint}")
        say(f"  broken off, not by Pi ({(result.get('verdict') or {}).get('reason')}); once more")
        time.sleep(PAUSE)

    change = compare(before, part / "project")
    for name in change.ignored:  # build leftovers and the like
        path = part / "project" / name
        shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
    (part / "change.patch").write_bytes(change.patch)
    stages = (result.get("usage_summary") or {}).get("stages") or []
    usage = next((x for x in stages if x.get("kind") == "agent"), {})
    ran = {row.get("name"): row for row in result.get("checks") or []}
    omitted = [x["path"] for x in (result.get("changes") or {}).get("omitted") or []]
    omitted = [name for name in omitted if not QUIET.intersection(Path(name).parts)]
    done = {
        "finished": state == "finished",
        "reason": (result.get("verdict") or {}).get("reason"),
        "minutes": round((usage.get("wall_seconds") or 0) / 60, 1),
        "turns": usage.get("turns"),
        "attempts": attempt,
        "changed": change.files,
        "omitted": sorted({*change.ignored, *omitted}),
        "checks": [
            {"command": command, "passed": _passed(ran.get(f"check-{i}") or {})}
            for i, command in enumerate(task["checks"], 1)
        ],
    }
    (part / "session.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    part.rename(folder)
    return done


# ------------------------------------------------------------------------------ the task


def notes(task: dict) -> str:
    """What both sessions need to know about where they work."""
    minutes = max(1, task["minutes"] - task["minutes"] // 10)  # leave time for the last words
    text = NOTES.format(minutes=minutes, turns=MAX_TURNS)
    if sys.platform == "darwin":
        text += NOTES_MACOS
    if left_out := [f"`{printable(name)}`" for name in task["left_out"]]:
        more = [f"and {len(left_out) - 50} more"] if len(left_out) > 50 else []
        text += NOTES_LEFT_OUT.format(names=", ".join(left_out[:50] + more))
    if task["checks"]:
        commands = ", ".join(f"`{command}`" for command in task["checks"])
        text += NOTES_CHECKS.format(commands=commands)
    return text


def first_prompt(folder: Path, task: dict) -> str:
    return _rules(folder, task) + _text(folder / "request.md") + notes(task)


def review_prompt(folder: Path, task: dict, change: Change) -> tuple[str, dict[str, str]]:
    """The prompt of the review, and the file for the change if it is too long for the prompt."""
    request = _text(folder / "request.md")

    def prompt(shown: str) -> str:
        return _rules(folder, task) + REVIEW.format(request=request, change=shown) + notes(task)

    whole = prompt(change.text.strip() or "(nothing)")
    if len(whole.encode()) <= MAX_PROMPT:
        return whole, {}
    listed = "\n".join(f"- {name}" for name in change.files[:200])
    if len(change.files) > 200:
        listed += f"\n- and {len(change.files) - 200} more"
    short = CHANGE_IN_FILE.format(file=LONG_CHANGE, files=listed)
    return prompt(short), {LONG_CHANGE: change.text}


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError as exc:
        raise TaskError(f"{path.name} is not UTF-8 text: {exc}") from None


def _rules(folder: Path, task: dict) -> str:
    if not task["rules"]:
        return ""
    return RULES.format(path=task["rules"], rules=_text(folder / "rules.md"))


def prepare(
    folder: Path,
    project: Path,
    request: str,
    *,
    rules: Path | None = None,
    checks: Sequence[str] = (),
    review: bool = True,
    minutes: int = 50,
) -> None:
    """Write down the task and copy the project. Nothing runs yet."""
    folder.mkdir(parents=True)
    try:
        left_out = copy_project(project, folder / "start")
        if rules is None:  # Pi reads these by itself, but not in the lab
            usual = (project / name for name in ("AGENTS.md", "CLAUDE.md"))
            rules = next((path for path in usual if path.is_file()), None)
        if rules is not None:
            shutil.copyfile(rules, folder / "rules.md")
        (folder / "request.md").write_text(request.strip() + "\n", encoding="utf-8")
        task = {
            "schema": 1,
            "project": str(project),
            "rules": rules.name if rules is not None else None,
            "checks": list(checks),
            "review": review,
            "minutes": minutes,
            "left_out": left_out,
        }
        size = len(first_prompt(folder, task).encode())
        if size > MAX_PROMPT * 3 // 4:  # the review needs room for the change or its short form
            raise TaskError(f"task and rules are too long for one prompt: {size} bytes")
        (folder / "task.json").write_text(json.dumps(task, indent=1), encoding="utf-8")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def run(folder: Path, lab: Lab, say: Callable[[str], None] = print) -> dict:
    """Do what is left to do for the task in `folder`, and write its result."""
    if _read(folder / "task.json").get("schema") != 1:
        raise TaskError(f"{folder} holds no task of this command")
    with (folder / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise TaskError(f"another harness2-task is working on {folder}") from None
        return _run(folder, lab, say)


def _run(folder: Path, lab: Lab, say: Callable[[str], None]) -> dict:
    task = _read(folder / "task.json")
    start, first, review = folder / "start", folder / "first", folder / "review"
    steps = [("first", "Pi does the task")] + [("review", "a second session checks it")] * bool(
        task["review"]
    )
    sessions = {}
    for number, (name, what) in enumerate(steps, 1):
        done = _read(folder / name / "session.json")
        if not done:
            say(f"Session {number} of {len(steps)}: {what} (at most {task['minutes']} minutes)")
            if name == "first":
                done = session(first, start, first_prompt(folder, task), task, lab, say)
            else:
                change = compare(start, first / "project")
                prompt, extra = review_prompt(folder, task, change)
                done = session(review, first / "project", prompt, task, lab, say, extra)
        say(f"  {describe(done)}")
        sessions[name] = done

    last = folder / steps[-1][0]
    change = compare(start, last / "project")
    (folder / "change.patch").write_bytes(change.patch)
    summary = {
        "schema": 1,
        "project": task["project"],
        "complete": sessions[last.name]["finished"],
        "changed": change.files,
        "not_in_patch": sorted({name for done in sessions.values() for name in done["omitted"]}),
        "left_out": task["left_out"],
        "sessions": sessions,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def describe(done: dict) -> str:
    """One line about a session that is over."""
    files = len(done["changed"])
    how = "finished" if done["finished"] else f"stopped before its end ({done['reason']})"
    turns = f" and {done['turns']} turns" if done["turns"] is not None else ""
    changed = f"{files} file{'s' * (files != 1)} changed" if files else "nothing changed"
    checks = [f"check {verdict(check)}: {check['command']}" for check in done["checks"]]
    return "; ".join([f"{how} after {done['minutes']:g} minutes{turns}", changed, *checks])


def printable(text: str) -> str:
    """The text without control characters, and with escapes for what is not valid Unicode."""
    text = text.encode("utf-8", "backslashreplace").decode("utf-8").replace("\r\n", "\n")
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "\N{REPLACEMENT CHARACTER}", text)


def verdict(check: dict) -> str:
    return {True: "passed", False: "FAILED", None: "not run"}[check["passed"]]
