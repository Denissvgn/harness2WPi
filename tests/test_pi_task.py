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

"""harness2-task from its options to the patch, with a stand-in for the lab instead of Pi."""

import contextlib
import fcntl
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from harness2 import pi_task
from harness2.cli import task as cli

# Does what the lab's runner does as far as harness2-task can tell: it works on its own copy of the
# project, without links and private files, and writes down what changed. What "Pi" does in call N
# is in script.json; what it was given goes to calls/N.json.
FAKE_LAB = r"""
import argparse, hashlib, json, os, shutil, signal, stat, sys, time, uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
signal.signal(signal.SIGTERM, signal.default_int_handler)
p = argparse.ArgumentParser()
p.add_argument("op", choices=["run"])
for name in ("project", "plan", "results-dir", "network", "lock-wait-seconds", "session", "image"):
    p.add_argument("--" + name)
a = p.parse_args()
script = json.loads((HERE / "script.json").read_text())
calls = HERE / "calls"
number = len(list(calls.glob("*.json")))
step = script[number]
plan = json.loads(Path(a.plan).read_text())
root = Path(a.results_dir) / str(uuid.uuid4())
work = root / "workspace"
private = {".env", ".env.example", ".npmrc"}


def skip(folder, names):
    return [n for n in names if n in private or (Path(folder) / n).is_symlink()]


def state():
    out = {}
    for f in sorted(work.rglob("*")):
        name = str(f.relative_to(work))
        if f.is_symlink():
            out[name] = "symlink:" + os.readlink(f)
        elif f.is_file():
            mode = stat.S_IMODE(f.stat().st_mode)
            out[name] = f"{mode:04o}:" + hashlib.sha256(f.read_bytes()).hexdigest()
    return out


seen = {"argv": sys.argv[1:], "plan": plan, "env": dict(os.environ)}
if not step.get("no_run"):
    shutil.copytree(a.project, work, ignore=skip)
    before = state()
    seen["files"] = {n: (work / n).read_text(errors="replace") for n in before}
(calls / f"{number}.json").write_text(json.dumps(seen))
print(step.get("says", ""), file=sys.stderr, flush=True)
if step.get("waits"):
    try:
        time.sleep(60)
    except KeyboardInterrupt:
        time.sleep(0.3)
        (HERE / "cleaned-up").write_text("yes")
        sys.exit(130)
if step.get("no_run"):
    sys.exit(2)
for name in step.get("removes", []):
    (work / name).unlink()
    if (work / name).parent != work and not any((work / name).parent.iterdir()):
        (work / name).parent.rmdir()
for name, text in step.get("writes", {}).items():
    f = work / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(text.encode("latin-1"))
for name, target in step.get("links", {}).items():
    os.symlink(target, work / name)
for name in step.get("executable", []):
    (work / name).chmod(0o755)
after = state()
names = sorted(n for n in {**before, **after} if before.get(n) != after.get(n))
changes = {n: {"before": before.get(n), "after": after.get(n)} for n in names}
(root / "changes.json").write_text(json.dumps(changes))
(root / "agent-1-pi").mkdir()
(root / "agent-1-pi/final.txt").write_text(step.get("report", f"report {number}"))
if step.get("events"):
    (root / "agent-1-pi/segments/1").mkdir(parents=True)
    (root / "agent-1-pi/segments/1/stdout.jsonl").write_text("\n".join(step["events"]) + "\n")
verdict = {"outcome": "pass", "attribution": "none", "reason": "completed"}
codes = step.get("codes", [0] * len(plan["checks"]))
result = {
    "verdict": {**verdict, **step.get("verdict", {})},
    "usage_summary": {"stages": [{"kind": "agent", "wall_seconds": 90, "turns": 7}]},
    "checks": [
        {"name": c["name"], "process": {"exit_code": code}} for c, code in zip(plan["checks"], codes)
    ],
    "changes": {"omitted": [{"path": x} for x in step.get("omitted", [])]},
}
(root / "result.json").write_text(json.dumps(result))
(Path(a.results_dir) / "latest").symlink_to(root)
"""

LIMIT = {"outcome": "turn_limit", "attribution": "model", "reason": "turn_limit"}
OFFLINE = {"outcome": "endpoint_error", "attribution": "endpoint", "reason": "error"}


def _in_the_foreground() -> None:
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def _in_the_background() -> None:  # of a script, where Ctrl-C is ignored
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def files(root: Path) -> dict[str, object]:
    """Every file, link and permission below `root`, except Git's own."""
    found = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root)
        if ".git" in name.parts:
            continue
        if path.is_symlink():
            found[str(name)] = os.readlink(path)
        elif path.is_file():
            found[str(name)] = (path.read_bytes(), bool(path.stat().st_mode & 0o100))
    return found


class PiTaskTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = self.root / "app"
        self.out = self.root / "out"
        self.lab = self.root / "lab/skill/scripts"
        (self.lab / "calls").mkdir(parents=True)
        (self.lab / "pi_lab.py").write_text(FAKE_LAB)
        self.write("main.py", "print('one')\n")
        self.write("lib/util.py", "x = 1\n")
        settings = {
            "HARNESS2_PI_LAB": str(self.root / "lab"),
            "HARNESS2_PI_SESSION": "pl-test",
            "HARNESS2_PI_IMAGE": "",
        }
        for patch in (
            mock.patch.dict(os.environ, settings),
            mock.patch.object(pi_task, "PAUSE", 0),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def write(self, name: str, text: str) -> Path:
        path = self.project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def git(self, *args: str, cwd: Path | None = None) -> str:
        command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
        done = subprocess.run(command, cwd=cwd or self.project, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout

    def command(self, *args: str, script: list[dict]) -> tuple[int, str, str]:
        """Run harness2-task; `script` says what Pi does in each session."""
        (self.lab / "script.json").write_text(json.dumps(script))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def task(self, *args: str, script: list[dict]) -> tuple[int, str, str]:
        given = ("--project", str(self.project), "--task", "Say two.", "--output", str(self.out))
        return self.command(*given, *args, script=script)

    def call(self, number: int) -> dict:
        return json.loads((self.lab / f"calls/{number}.json").read_text())

    def prompt(self, number: int) -> str:
        return self.call(number)["plan"]["agents"][0]["prompt"]

    def calls(self) -> int:
        return len(list((self.lab / "calls").glob("*.json")))

    def summary(self) -> dict:
        return json.loads((self.out / "summary.json").read_text())

    # ------------------------------------------------------------------ the usual course of things

    def test_a_second_session_repairs_the_change_and_the_patch_fits_the_project(self):
        before = files(self.project)
        code, out, err = self.task(
            script=[
                {"writes": {"main.py": "print('tow')\n", "new/a.txt": "a\n"}, "report": "Done."},
                {"writes": {"main.py": "print('two')\n"}, "report": "Repaired: a typo."},
            ]
        )
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(files(self.project), before)
        self.assertIn("Repaired: a typo.", out)
        self.assertIn("Changed  main.py, new/a.txt", out)
        self.assertEqual((self.out / "first/report.md").read_text(), "Done.")
        self.assertNotIn("new/a.txt", (self.out / "review/change.patch").read_text())
        # The command that the output ends with is all it takes.
        apply = out.strip().splitlines()[-1].removeprefix("Apply    ")
        subprocess.run(apply, shell=True, check=True)
        self.assertEqual(files(self.project), files(self.out / "review/project"))
        self.assertEqual((self.project / "main.py").read_text(), "print('two')\n")

    def test_what_the_sessions_are_told(self):
        self.write("AGENTS.md", "Use {braces} and tabs.")
        self.task(script=[{"writes": {"main.py": "print('{request}')\n"}}, {}])
        first, review = self.prompt(0), self.prompt(1)
        for prompt in (first, review):
            self.assertIn(
                '<project_instructions path="AGENTS.md">\nUse {braces} and tabs.\n', prompt
            )
            self.assertIn("Say two.", prompt)
            self.assertIn("after 45 minutes or 100 turns", prompt)
            self.assertIn("put `timeout 300` in front of whatever may take long", prompt)
        self.assertLess(first.index("tabs."), first.index("Say two."))
        self.assertNotIn("colleague", first)
        self.assertIn("<request>\nSay two.\n</request>", review)
        self.assertIn("-print('one')\n+print('{request}')", review)
        self.assertEqual(self.call(1)["files"]["main.py"], "print('{request}')\n")

    def test_how_the_lab_is_called(self):
        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "secret", "PI_API_KEY": "for the lab"}):
            self.task("--minutes", "20", script=[{}, {}])
        call = self.call(0)
        argv = call["argv"]
        self.assertEqual(argv[argv.index("--network") + 1], "endpoint-only")
        self.assertEqual(argv[argv.index("--session") + 1], "pl-test")
        self.assertNotIn("--image", argv)
        self.assertEqual(call["plan"]["agents"][0]["timeout_seconds"], 1200)
        self.assertEqual(call["env"]["PI_API_KEY"], "for the lab")
        self.assertNotIn("GITHUB_TOKEN", call["env"])

    def test_rules_from_another_file_and_no_review(self):
        self.write("AGENTS.md", "from the project")
        rules = self.root / "page.md"
        rules.write_text("from the page")
        code, out, _ = self.task(
            "--rules", str(rules), "--no-review", script=[{"writes": {"main.py": "2\n"}}]
        )
        self.assertEqual((code, self.calls()), (0, 1))
        self.assertIn("from the page", self.prompt(0))
        self.assertNotIn("from the project", self.prompt(0))
        self.assertIn("Session 1 of 1", out)
        self.assertIn("+2", (self.out / "change.patch").read_text())

    def test_nothing_changed(self):
        code, out, _ = self.task(script=[{}, {}])
        self.assertEqual(code, 0)
        self.assertIn("<change>\n(nothing)\n</change>", self.prompt(1))
        self.assertIn("Changed  nothing", out)
        self.assertNotIn("Apply", out)

    # ------------------------------------------------------------------ which files take part

    def test_a_git_project_without_its_ignored_and_private_files(self):
        self.git("init", "-q")
        self.write(".gitignore", "build/\nsecrets.txt\n*.log\n")
        self.write("gone.py", "deleted, but not committed\n")
        self.write("kept.log", "tracked although ignored\n")
        self.git("add", "-A", "-f")
        self.git("commit", "-qm", "x")
        (self.project / "gone.py").unlink()
        self.write("secrets.txt", "ignored")
        self.write("build/a.o", "ignored")
        self.write(".env.example", "KEY=\n")
        self.write("untracked.py", "y = 1\n")
        inner = self.project / "inner"
        inner.mkdir()
        self.git("init", "-q", cwd=inner)
        (inner / "z.py").write_text("another repository")
        code, out, _ = self.task(
            script=[
                {
                    "writes": {"main.py": "2\n", "build/b.o": "new", "kept.log": "changed\n"},
                    "omitted": ["node_modules", "sub/.npmrc", "lib/__pycache__"],
                },
                {},
            ]
        )
        self.assertEqual(code, 0)
        seen = {".gitignore", "kept.log", "lib/util.py", "main.py", "untracked.py"}
        self.assertEqual(set(self.call(0)["files"]), seen)
        self.assertEqual(set(self.call(1)["files"]), seen)  # nor what the first session built
        for prompt in (self.prompt(0), self.prompt(1)):
            self.assertIn("not in your copy", prompt)
            self.assertIn("`.env.example`, `inner/`", prompt)
        self.assertEqual(self.summary()["changed"], ["kept.log", "main.py"])
        self.assertEqual(self.summary()["not_in_patch"], ["build/", "sub/.npmrc"])
        self.assertIn("(not shown to Pi) .env.example, inner/", out)
        self.assertFalse((self.out / "start/.env.example").exists())
        self.assertFalse((self.out / "start/secrets.txt").exists())

    def test_caches_that_ignore_themselves_are_cleaned_up(self):
        """As ruff, pytest and mypy leave them, also where the project has no .gitignore."""
        cache = {
            "lib/.ruff_cache/.gitignore": "*\n",
            "lib/.ruff_cache/0.17/123": "x",
            "lib/.ruff_cache/CACHEDIR.TAG": "x",
        }
        code, out, err = self.task(script=[{"writes": {"main.py": "2\n", **cache}}, {}])
        self.assertEqual((code, err), (0, ""), out)
        folder = Path(out.partition("Task folder: ")[2].partition("\n")[0])
        self.assertFalse((folder / "first/project/lib/.ruff_cache").exists())
        self.assertNotIn("ruff", (folder / "change.patch").read_text())
        self.assertIn("left out by the lab) lib/.ruff_cache/\n", out)

    def test_the_task_folder_may_be_below_an_ignored_folder_of_the_project(self):
        self.git("init", "-q")
        self.write(".gitignore", "/runs/\n/out/\n")
        before = files(self.project)
        self.out = self.project / "runs/tasks/one"
        code, _, _ = self.task(script=[{"writes": {"main.py": "2\n"}}, {}])
        self.assertEqual((code, self.summary()["changed"]), (0, ["main.py"]))
        self.assertEqual([p.name for p in self.out.parent.iterdir()], ["one"])
        self.assertNotIn("runs/tasks/one/request.md", self.call(0)["files"])
        after = {k: v for k, v in files(self.project).items() if not k.startswith("runs/")}
        self.assertEqual(after, before)
        self.out = self.project / "out"  # ignored, but the lab's folder beside it would not be
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
            cli.main(["--task", "x", "--project", str(self.project), "--output", str(self.out)])
        self.assertIn("below one that Git ignores", err.getvalue())

    def test_a_folder_below_a_git_checkout(self):
        self.write("README.md", "top\n")
        self.git("init", "-q")
        self.git("add", "-A")
        self.project = self.project / "lib"
        code, out, _ = self.task(script=[{"writes": {"util.py": "x = 2\n"}}, {}])
        self.assertEqual((code, set(self.call(0)["files"])), (0, {"util.py"}))
        subprocess.run(out.strip().splitlines()[-1][9:], shell=True, check=True)
        self.assertEqual((self.project / "util.py").read_text(), "x = 2\n")

    def test_a_project_without_git(self):
        self.write(".venv/bin/python", "")
        self.write("node_modules/m/index.js", "")
        self.write(".ssh/config", "private")
        self.write("deep/er/a.txt", "a")
        self.task(script=[{}, {}])
        self.assertEqual(set(self.call(0)["files"]), {"main.py", "lib/util.py", "deep/er/a.txt"})
        self.assertEqual(self.summary()["left_out"], [".ssh"])

    def test_every_kind_of_change_is_in_the_patch(self):
        self.git("init", "-q")
        self.write("old.txt", "old\n")
        self.write("tool.sh", "echo\n")
        self.write("folder/a.txt", "a\n")
        self.write("emptied/deep/a.txt", "a\n")
        self.write("crlf.txt", "one\r\n")
        self.write("noend.txt", "no line break")
        self.write(".gitattributes", "*.txt text eol=lf\n*.py -diff\n")
        script = [
            {
                "removes": ["old.txt", "folder/a.txt", "emptied/deep/a.txt", "lib/util.py"],
                "writes": {
                    "folder": "a file now\n",
                    "picture.bin": "\x00\xff\x01",
                    "crlf.txt": "two\r\n",
                    "noend.txt": "still none",
                    "with space é.txt": "x\n",
                    "main.py": "print(2)\n",
                    "lib/util.py/inside.txt": "a folder now\n",
                    "lib/other.py": "",
                },
                "links": {"to-main": "main.py"},
                "executable": ["tool.sh"],
            },
            {},
        ]
        code, out, _ = self.task(script=script)
        self.assertEqual(code, 0)
        self.assertIn("+print(2)", self.prompt(1))  # whatever .gitattributes say
        self.assertFalse((self.out / "first/project/emptied").exists())
        subprocess.run(out.strip().splitlines()[-1][9:], shell=True, check=True)
        self.assertEqual(files(self.project), files(self.out / "review/project"))
        self.assertEqual((self.project / "crlf.txt").read_bytes(), b"two\r\n")
        self.assertEqual((self.project / "picture.bin").read_bytes(), b"\x00\xff\x01")
        self.assertEqual(os.readlink(self.project / "to-main"), "main.py")
        self.assertTrue(os.access(self.project / "tool.sh", os.X_OK))

    def test_never_through_a_link_that_leads_out_of_the_project(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "a.txt").write_text("mine")
        (self.project / "docs").symlink_to(outside)
        (self.project / "note.txt").symlink_to(outside / "a.txt")
        code, _, _ = self.task(
            script=[{"writes": {"docs/a.txt": "Pi's", "docs/b.txt": "b", "note.txt": "n"}}, {}]
        )
        self.assertEqual(code, 0)
        self.assertIn("`docs`, `note.txt`", self.prompt(0))
        self.assertEqual(files(outside), {"a.txt": (b"mine", False)})
        result = self.out / "review/project"
        self.assertEqual((result / "docs/a.txt").read_text(), "Pi's")
        self.assertFalse((result / "docs").is_symlink())
        self.assertFalse((result / "note.txt").is_symlink())

    def test_links_that_pi_leaves_alone_stay(self):
        (self.project / "link").symlink_to("main.py")
        self.task(script=[{"writes": {"main.py": "2\n"}}, {}])
        self.assertEqual(self.summary()["changed"], ["main.py"])
        self.assertTrue((self.out / "review/project/link").is_symlink())

    # ------------------------------------------------------------------ when something goes wrong

    def test_a_session_that_the_lab_breaks_off_is_repeated(self):
        broken = {"verdict": OFFLINE, "writes": {"main.py": "half"}}
        code, out, _ = self.task(
            script=[broken, {"writes": {"main.py": "2\n"}}, broken, broken, {"report": "Fine."}]
        )
        self.assertEqual((code, self.calls()), (0, 5))
        self.assertEqual(out.count("broken off, not by Pi (error)"), 3)
        self.assertEqual(self.call(4)["files"]["main.py"], "2\n")
        self.assertEqual(self.summary()["sessions"]["review"]["attempts"], 3)
        # Docker on a Mac does not find a folder whose name was in use before.
        results = [self.call(n)["argv"] for n in range(5)]
        results = [Path(argv[argv.index("--results-dir") + 1]) for argv in results]
        self.assertEqual(len({path.parent for path in results}), 5)
        self.assertFalse([path for path in results if self.out in path.parents])
        self.assertEqual({p.name for p in self.root.iterdir()}, {"app", "lab", "out"})

    def test_after_three_breaks_the_task_can_go_on_later(self):
        first = {"writes": {"main.py": "2\n"}, "report": "First."}
        broken = {"verdict": OFFLINE, "says": "BLOCKED [x]: no answer\nRemedy: wait"}
        code, _, err = self.task(script=[first, broken, broken, broken])
        self.assertEqual(code, 1)
        self.assertIn("broken off 3 times.\nBLOCKED [x]: no answer\nRemedy: wait", err)
        self.assertIn(f"harness2-task --resume {self.out}", err)
        self.write("main.py", "changed in the meantime\n")
        script = [first, broken, broken, broken, {"writes": {"b.py": "b\n"}}]
        code, out, _ = self.command("--resume", str(self.out), script=script)
        self.assertEqual((code, self.calls()), (0, 5))
        self.assertEqual(self.summary()["changed"], ["b.py", "main.py"])
        self.assertIn("does not fit the project as it is now", out)
        # Once it is over, --resume only tells the result again.
        code, _, _ = self.command("--resume", str(self.out), script=script)
        self.assertEqual((code, self.calls()), (0, 5))

    def test_what_the_lab_says_when_the_model_server_fails(self):
        step = {"verdict": {**OFFLINE, "phase": "agent"}, "says": "{}"}
        _, _, err = self.task(script=[step] * 3)
        self.assertIn("3 times.\noutcome: endpoint_error, reason: error, phase: agent\n", err)

    def test_one_command_at_a_time_works_on_a_task(self):
        self.task(script=[{}, {}])
        with (self.out / ".lock").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            code, _, err = self.command("--resume", str(self.out), script=[])
        self.assertEqual(code, 1)
        self.assertIn("another harness2-task is working on", err)

    def test_reports_are_shown_without_control_characters(self):
        report = "\x1b[2JFine\u00a0é 👩\u200d💻\n\tand\x07 more"
        _, out, _ = self.task(script=[{}, {"report": report}])
        self.assertIn("\ufffd[2JFine\u00a0é 👩\u200d💻\n\tand\ufffd more\n", out)
        self.assertEqual((self.out / "review/report.md").read_text(), report)

    def test_the_steps_of_a_session_are_kept_without_drafts(self):
        lines = ['{"type":"turn_start"}', '{"type":"message_update","x":1}', '{"type":"turn_end"}']
        self.task(script=[{"events": lines}, {}])
        kept = (self.out / "first/steps.jsonl").read_text().splitlines()
        self.assertEqual(kept, [lines[0], lines[2]])
        self.assertEqual((self.out / "review/steps.jsonl").read_text(), "")

    def test_a_refusal_is_not_repeated(self):
        says = "noise\nBLOCKED [needs-confirmation]: confirm first\nRemedy: env confirm"
        refused = {"attribution": "configuration", "outcome": "blocked", "reason": "x"}
        for step in ({"no_run": True, "says": says}, {"verdict": refused, "says": says}):
            with self.subTest(step=step):
                self.out = self.root / f"out{self.calls()}"
                code, _, err = self.task(script=[step] * 2)
                self.assertEqual(code, 1)
                self.assertIn("refused the session.\nBLOCKED [needs-confirmation]", err)
                self.assertNotIn("noise", err)
        self.assertEqual(self.calls(), 2)

    def test_a_first_session_at_a_limit_is_reviewed_all_the_same(self):
        code, out, _ = self.task(script=[{"verdict": LIMIT, "writes": {"main.py": "2\n"}}, {}])
        self.assertEqual(code, 0)
        self.assertIn("stopped before its end (turn_limit) after 1.5 minutes and 7 turns", out)
        self.assertNotIn("Warning", out)

    def test_a_review_at_a_limit_is_reported(self):
        cut_off = {"verdict": LIMIT, "report": ""}
        code, out, _ = self.task(script=[{"writes": {"main.py": "2\n"}}, cut_off])
        self.assertEqual(code, 1)
        self.assertIn(f"left no report. That of the first one is {self.out}/first/report.md", out)
        self.assertFalse(self.summary()["complete"])
        self.assertIn("Warning  the last session did not finish (turn_limit).", out)
        self.assertIn(f"The change before it is {self.out}/first/change.patch", out)

    def test_checks_count_after_the_last_session(self):
        checks = ("--check", "make test && echo ok", "--check", "make lint")
        for number, (codes, code, words) in enumerate(
            (
                ([[1, 0], [0, 0]], 0, "passed: make test && echo ok"),
                ([[0, 0], [0, 2]], 1, "FAILED: make lint"),
                ([[0, 0], [0]], 1, "not run: make lint"),
            )
        ):
            with self.subTest(codes=codes):
                self.out = self.root / f"out{number}"
                for old in (self.lab / "calls").glob("*"):
                    old.unlink()
                got, out, _ = self.task(*checks, script=[{"codes": x} for x in codes])
                self.assertEqual(got, code)
                self.assertIn(f"Check    {words}", out)
        argv = [check["argv"] for check in self.call(0)["plan"]["checks"]]
        self.assertEqual(argv, [["bash", "-c", x] for x in ("make test && echo ok", "make lint")])
        for number in (0, 1):
            told = "have to pass: `make test && echo ok`, `make lint`."
            self.assertTrue(self.prompt(number).endswith(told))

    def test_a_change_too_long_for_the_prompt_goes_into_a_file(self):
        text = "".join(f"line {i} é\n" for i in range(12000))
        code, _, _ = self.task(script=[{"writes": {"big.txt": text}}, {"writes": {"a.txt": "a"}}])
        self.assertEqual(code, 0)
        self.assertLess(len(self.prompt(1).encode()), pi_task.MAX_PROMPT)
        self.assertIn(f"in the file `{pi_task.LONG_CHANGE}`", self.prompt(1))
        self.assertIn("- big.txt", self.prompt(1))
        self.assertIn("+line 11999", self.call(1)["files"][pi_task.LONG_CHANGE])
        self.assertEqual(self.summary()["changed"], ["a.txt", "big.txt"])
        self.assertFalse((self.out / "review/project" / pi_task.LONG_CHANGE).exists())

    def test_wrong_options_and_settings(self):
        def refused(*args: str, code: int, words: str) -> None:
            with self.subTest(args=args):
                try:
                    got, _, err = self.command(*args, script=[])
                except SystemExit as exc:
                    got, err = exc.code, stderr.getvalue()
                self.assertEqual(got, code)
                self.assertIn(words, err)

        project = ("--project", str(self.project))
        latin = self.root / "latin.txt"
        latin.write_bytes(b"Caf\xe9")
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            real = self.command

            def command(*args, script):  # argparse writes to sys.stderr and leaves
                (self.lab / "script.json").write_text(json.dumps(script))
                with contextlib.redirect_stdout(io.StringIO()):
                    return cli.main(list(args)), "", stderr.getvalue()

            self.command = command
            refused("--task", " ", *project, code=2, words="the task is empty")
            refused("--task-file", str(latin), *project, code=2, words="not UTF-8 text")
            refused("--task", "x", "--project", "/none", code=2, words="is not a folder")
            refused("--task", "x", *project, "--minutes", "61", code=2, words="from 1 to 60")
            refused("--resume", str(self.out), "--no-review", code=2, words="takes no others")
            refused("--resume", str(self.root), code=1, words="holds no task of this command")
            for output, words in (
                (self.root, "does not contain the project"),
                (self.project / "out", "outside the project"),
                (self.root / "lab", "exists already"),
            ):
                refused("--task", "x", *project, "--output", str(output), code=2, words=words)
            out = ("--output", str(self.out))
            refused("--task", "x", *project, *out, "--rules", str(latin), code=1, words="not UTF-8")
            refused("--task", "x" * 100_000, *project, *out, code=1, words="too long for one")
            for value, words in (
                ("", "HARNESS2_PI_LAB is required"),
                ("/none", "no scripts/pi_lab"),
            ):
                with mock.patch.dict(os.environ, {"HARNESS2_PI_LAB": value}):
                    refused("--task", "x", *project, *out, code=1, words=words)
            self.command = real
            self.assertNotIn("Go on with", stderr.getvalue())
        self.assertFalse(self.out.exists())
        self.assertEqual(self.calls(), 0)

    def test_an_interrupted_lab_may_clean_up_and_the_task_can_go_on(self):
        script = [{"waits": True}, {"writes": {"main.py": "2\n"}}, {}]
        (self.lab / "script.json").write_text(json.dumps(script))
        command = [sys.executable, "-m", "harness2.cli.task", "--project", str(self.project)]
        for name, before in (
            (signal.SIGINT, _in_the_foreground),
            (signal.SIGTERM, _in_the_background),
        ):
            with self.subTest(signal=name):
                for old in (self.lab / "calls").glob("*"):
                    old.unlink()
                out = self.root / name.name
                process = subprocess.Popen(
                    [*command, "--task", "Say two.", "--output", str(out)],
                    cwd=Path(__file__).resolve().parents[1],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    preexec_fn=before,
                )
                deadline = time.time() + 20
                while not self.calls() and time.time() < deadline:
                    time.sleep(0.05)
                time.sleep(0.2)
                process.send_signal(name)
                _, err = process.communicate(timeout=20)
                self.assertEqual(process.returncode, 130, err)
                self.assertIn("error: interrupted\nGo on with: harness2-task --resume", err)
                self.assertTrue((self.lab / "cleaned-up").is_file())
                (self.lab / "cleaned-up").unlink()
                code, _, _ = self.command("--resume", str(out), script=script)
                self.assertEqual(code, 0)

    def test_the_verdicts_of_the_lab(self):
        for outcome, attribution, reason, state in (
            ("pass", "none", "completed", "finished"),
            ("check_failed", "model", "completed", "finished"),
            ("agent_incomplete", "model", "completed", "finished"),
            ("agent_incomplete", "model", "error", "unfinished"),
            ("token_limit", "model", "token_limit", "unfinished"),
            ("agent_timeout", "model", "timeout", "unfinished"),
            ("infrastructure_fault", "infrastructure", "cleanup_error", "broken off"),
            ("endpoint_unreachable", "endpoint", "endpoint-unreachable", "broken off"),
            ("setup_failed", "configuration", "x", "refused"),
            ("cancelled", "operator", "cancelled", "refused"),
        ):
            told = {"outcome": outcome, "attribution": attribution, "reason": reason}
            with self.subTest(told=told):
                self.assertEqual(pi_task.outcome({"verdict": told}), state)
        self.assertEqual(pi_task.outcome({}), "refused")

    def test_the_guide_shows_the_current_help(self):
        guide = Path(__file__).resolve().parents[1] / "docs/PI.md"
        text = " ".join(guide.read_text(encoding="utf-8").split())
        for action in cli._parser()._actions:
            for option in action.option_strings:
                if option.startswith("--") and option != "--help":
                    with self.subTest(option=option):
                        self.assertIn(f"`{option}", text)
        self.assertIn(pi_task.REVIEW.split("\n3. ")[1].split("\n")[0], text)


if __name__ == "__main__":
    unittest.main()
