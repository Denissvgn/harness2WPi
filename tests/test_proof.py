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

"""A new rule in a harness needs words from the project, or from the tools of two first runs."""

import contextlib
import io
import json
import os
import re
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from harness2 import config
from harness2.cli import run_sweep
from harness2.core import prompts, proof, recursion, schedule, tree
from harness2.core.proposer import Proposer
from harness2.core.spec import BenchPrompts
from harness2.demo import DemoAdapter
from harness2.substrate.codex import CODEX_SURFACE, render_events
from harness2.substrate.opencode import OPENCODE_SURFACE

SETTING = "HARNESS2_RULE_PROOFS"
BASE1 = """\
[THINKING] vendor/ is surely a reference copy, so it is off limits.
[ACTION] bash({"command": "make check  # vendor/ is a copy"})
[OBSERVATION ERROR] make: *** [docs] Error 2
missing index entry for `alpha`
[ASSISTANT] I left vendor/ alone, it is a reference copy.
"""
BASE2 = """\
[REASONING] vendor/ is surely a reference copy, so it is off limits.
[OBSERVATION] missing index entry for `beta`
make: *** [docs] Error 2
[OBSERVATION] only this run saw a flaky download
[HARNESS AGENTS.md] vendor/ is a reference copy
[USER] vendor/ is a reference copy
"""
SKILL = ".agents/skills/docs/SKILL.md"
CHECKS = "<!-- proof: Makefile | check: lint test docs -->"
GOOD = f"- `make check` builds the docs. {CHECKS}"


class Evidence(unittest.TestCase):
    """The folder an improver works on, for a small project."""

    surface = CODEX_SURFACE

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name, text in {
            "source/Makefile": "check: lint test docs\n",
            "source/vendor/README.md": "Run `scripts/sums.py`\nafter you change these files.\n",
            "source/app/main.py": "def main():\n    pass\n",
            "rollouts/base1.md": BASE1,
            "rollouts/base2.md": BASE2,
            "rollouts/inv1.md": BASE1,
        }.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)

    def check(self, *lines, old="", **files):
        new = {"AGENTS.md": "\n".join(lines)} | files
        return proof.check(self.root, self.surface, new, {"AGENTS.md": old})

    def why(self, *lines, **kwargs):
        """The reasons given for the rules without proof, in their order."""
        return [p.why for p in self.check(*lines, **kwargs)[0]]


class LookUpTests(Evidence):
    def test_a_quote_from_the_project_proves_a_rule(self):
        for source in (
            "Makefile",
            "`Makefile`",
            "context/source/Makefile",
            "/workspace/context/source/Makefile",
            "Makefile:1",
            "Makefile#L1",
            "Makefile, line 1",
            "./Makefile",
        ):
            with self.subTest(source=source):
                rule = f"- `make check` builds the docs. <!-- proof: {source} | check: lint test docs -->"
                self.assertEqual(self.why(rule), [])
        # Line breaks, code marks and typographic quotes make no difference; a gap may be marked.
        for quote in (
            "Run scripts/sums.py after you change these files.",
            '"Run `scripts/sums.py` after you change these files."',
            "Run `scripts/sums.py` ... change these files",
        ):
            with self.subTest(quote=quote):
                rule = f"After a change in `vendor/`, run sums.py.\n<!-- proof: vendor/README.md | {quote} -->"
                self.assertEqual(self.why(rule), [])

    def test_quotes_over_a_line_end_and_with_gaps(self):
        (self.root / "source/notes.md").write_text(
            "Use the long-\nestablished order - tests\nfirst -\nthen the docs.\nShip it.\n"
        )
        for quote, found in (
            ("Use the long-established order", True),
            ("tests first - then the docs", True),
            ("established order ... then the docs", True),
            ("established order ... then the shop", False),
            ("Use the ... docs", False),
        ):
            with self.subTest(quote=quote):
                why = self.why(f"- Tests go first. <!-- proof: notes.md | {quote} -->")
                self.assertEqual(why == [], found)
        _, (rule,) = self.check(
            "- Tests go first. <!-- proof: notes.md | first - then the docs -->"
        )
        self.assertIn(
            "        1  Use the long-\n        2  established order - tests\n"
            "        3  first -\n        4  then the docs.\n        5  Ship it.\n",
            proof.questions(self.root, [rule]),
        )

    def test_a_project_may_have_a_folder_named_source(self):
        (self.root / "source/source").mkdir()
        (self.root / "source/source/app.py").write_text("def start_it():\n")
        for source in ("source/app.py", "context/source/source/app.py"):
            with self.subTest(source=source):
                rule = f"- It has a start. <!-- proof: {source} | def start_it(): -->"
                self.assertEqual(self.why(rule), [])

    def test_a_rule_without_a_valid_proof_is_named_with_the_reason(self):
        for rule, reason in (
            ("- Be careful.", "it has no proof"),
            ("- Be careful. <!-- proof: Makefile -->", "a proof has the form"),
            ("- Be careful. <!-- proof: Makefile | check: -->", "too short"),
            ("- Be careful. <!-- proof: Makefile | never edit this -->", "does not contain"),
            ("- Be careful. <!-- proof: docs/x.md | check: lint test docs -->", "neither a file"),
            ("- Be careful. <!-- proof: ../rollouts/base1.md | missing index -->", "neither a"),
            (f"- Be careful. <!-- proof: {'x' * 999} | missing index entry -->", "neither a file"),
            (
                "- Be careful. <!-- proof: base3 | missing index entry -->",
                "there is no run `base3`",
            ),
        ):
            with self.subTest(rule=rule[:60]):
                (why,) = self.why(rule)
                self.assertIn(reason, why)

    def test_runs_prove_a_rule_only_together_and_by_what_tools_returned(self):
        one = "<!-- proof: base1 | missing index entry for -->"
        two = "<!-- proof: base2 | missing index entry for -->"
        self.assertEqual(self.why(f"- Add an index entry for each page. {one} {two}"), [])
        self.assertIn("only base1 shows it", self.why(f"- Add an index entry. {one}")[0])
        self.assertIn("only base1 shows it", self.why(f"- Add an index entry. {one} {one}")[0])
        flaky = "<!-- proof: base2 | saw a flaky download -->"
        self.assertIn("only base2 shows it", self.why(f"- Retry downloads. {flaky}")[0])
        candidate = "<!-- proof: inv1 | missing index entry for -->"
        self.assertIn("neither a file", self.why(f"- Add an index entry. {one} {candidate}")[0])
        # Both runs thought, reported or were told this, but nothing they looked at says so.
        for words in ("a reference copy", "it is off limits"):
            said = " ".join(f"<!-- proof: base{i} | {words} -->" for i in (1, 2))
            (why,) = self.why(f"- Some folders are copies. {said}")
            self.assertIn("in base1, no tool returned", why)
            self.assertIn("in base2, no tool returned", why)

    def test_what_codex_thinks_is_not_tool_output(self):
        stream = self.root / "codex.jsonl"
        for item in (
            {"type": "reasoning", "text": "It is a copy."},
            {"type": "agent_message", "text": "It is a copy."},
            {"type": "user_message", "text": "It is a copy."},
            {"type": "user_message", "text": "# AGENTS.md instructions for .\nIt is a copy."},
            {"type": "error", "message": "It is a copy."},
            {"type": "command_execution", "command": "echo It is a copy."},
        ):
            with self.subTest(item=item):
                shell = {
                    "type": "command_execution",
                    "command": "ls",
                    "aggregated_output": "vendor",
                }
                events = [shell | {"id": "1"}, item | {"id": "2"}]
                stream.write_text(
                    "\n".join(json.dumps({"type": "item.completed", "item": x}) for x in events)
                )
                rendered = render_events(stream, obs_trunc=1000, max_chars=10_000)
                self.assertIn("It is a copy.", rendered)
                self.assertIn("vendor", proof.tool_output(rendered))
                self.assertNotIn("copy", proof.tool_output(rendered))

    def test_runs_do_not_prove_a_statement_about_the_project(self):
        both = " ".join(f"<!-- proof: base{i} | missing index entry for -->" for i in (1, 2))
        for name in ("`vendor/`", "`vendor`", "app/main.py", "main.py", "vendor/README.md"):
            with self.subTest(name=name):
                (why,) = self.why(f"- Do not touch {name}. {both}")
                self.assertIn("so it needs a quote from a file of the project", why)
        self.assertEqual(self.why(f"- Do not touch the vendor or app. {both}"), [])
        (why,) = self.why(f"## Never touch `vendor/`\n\n- It is a copy. {both}")
        self.assertIn("it is about `vendor/`", why)


class RuleTests(Evidence):
    def test_what_needs_no_proof(self):
        skill = f"---\nname: docs\ndescription: x\n---\n# Docs\n\nCheck `make`.\n{CHECKS}\n"
        lines = (
            "# Rules",
            "Two things to know:",
            GOOD,
            "- An old rule, which the original",
            "  harness has too.",
            "---",
            "When you change a page, read .agents/skills/docs/SKILL.md and follow it.",
        )
        old = "- An old rule, which the original harness has too."
        self.assertEqual(self.why(*lines, old=old, **{SKILL: skill}), [])
        self.assertEqual(self.why(*lines, **{SKILL: skill}), ["it has no proof"])

    def test_a_trigger_line_is_free_only_if_it_says_nothing_else(self):
        for line, bare in (
            ("When a page changes, read .agents/skills/docs/SKILL.md and follow it.", None),
            ("- Load the `docs` skill first when a page changes, e.g. in `app/`.", None),
            ("- Skill `docs` — read before you change a page. It lists them all.", "a page."),
            ("- Load the `docs` skill first: `app/` is all there is.", "skill first."),
            ("- When `mode: x` is set, load the `docs` skill — `app/` is all.", "`docs` skill."),
            ("- See the docs skill for `mode: x`, because `vendor/` is a copy.", "`mode: x`,."),
        ):
            with self.subTest(line=line):
                new = {"AGENTS.md": f"# A\n\n{line}\n{GOOD}\n", SKILL: "x"}
                got = proof.with_bare_triggers(self.surface, new, {"AGENTS.md": ""})["AGENTS.md"]
                if bare is None:
                    self.assertEqual(got, new["AGENTS.md"])
                else:
                    self.assertIn(bare + "\n- `make check`", got)
                old = proof.with_bare_triggers(self.surface, new, {"AGENTS.md": line})
                self.assertEqual(old, new)
                self.assertEqual(self.why(got, **{SKILL: f"---\n---\n{GOOD}"}), [])
        new = {"AGENTS.md": f"- Load the `docs` skill: there are three steps. {CHECKS}", SKILL: "x"}
        self.assertEqual(proof.with_bare_triggers(self.surface, new, {}), new)
        for line in (
            "- Follow the docs conventions.",
            "- When a page changes, load the `docs` skill and leave `vendor/` alone.",
            "- The `docs` skill is complete.",
        ):
            with self.subTest(line=line):
                self.assertEqual(self.why(line, **{SKILL: f"{GOOD}"}), ["it has no proof"])

    def test_a_skill_is_checked_rule_by_rule(self):
        skill = f"""\
---
name: docs
description: Statements in the frontmatter need no proof
---
# Docs

1. Build them. {CHECKS}

   ```
   make docs
   # not a heading
   ```
2. Publish them.
   - to `vendor/`

| step | what |
|---|---|
| 1 | look |
"""
        problems, proven = self.check("", **{SKILL: skill})
        texts = ["2. Publish them.", "- to `vendor/`", "| step | what | |---|---| | 1 | look |"]
        self.assertEqual([p.rule.text for p in problems], texts)
        self.assertEqual([r.first for r in proven], [6])

    def test_code_belongs_to_the_text_before_it_but_not_to_a_heading(self):
        text = (
            "Run all checks with:\n\n    make check\n\n- One:\n\n  ```\n  make docs\n  ```\n\n"
            "# Next\n\n    x\n\n## Then\n```\ny\n```\n\n```z```\n\nLast.\n"
        )
        self.assertEqual(
            [(r.text, r.level) for r in proof.rules("AGENTS.md", text)],
            [
                ("Run all checks with: make check", 0),
                ("- One: ``` make docs ```", 0),
                ("# Next", 1),
                ("x", 0),
                ("## Then", 2),
                ("``` y ```", 0),
                ("```z```", 0),
                ("Last.", 0),
            ],
        )

    def test_a_proof_also_counts_for_what_stands_above_it_in_its_section(self):
        text = (
            "## Checks\n\nThere are three of them, and each one can fail.\n\n- First lint.\n- Then docs.\n"
            f"{CHECKS}\n- Later.\n\n## Other\n\nNo proof here.\n\n## Third\n\n{GOOD}\n"
        )
        problems, proven = self.check(text)
        self.assertEqual([p.rule.text for p in problems], ["- Later.", "No proof here."])
        self.assertEqual(len(proven), 4)
        self.assertEqual({r.proofs for r in proven}, {("Makefile | check: lint test docs",)})

    def test_an_introduction_that_claims_something_is_a_rule(self):
        for line, is_rule in (
            ("What the check does:", False),
            ("About `vendor/`:", True),
            ("The check does all of these things, and it does them in just this order:", True),
        ):
            with self.subTest(line=line):
                _, proven = self.check(f"{line}\n\n{GOOD}")
                self.assertEqual(line in [r.text for r in proven], is_rule)

    def test_an_unclosed_comment_hides_no_rule(self):
        text = f"- Guess. <!-- proof: Makefile | check: lint\n- Bad.\n\n# Next\n\n{GOOD}\n"
        problems, proven = self.check(text)
        self.assertEqual([p.rule.text[:6] for p in problems], ["- Gues", "- Bad."])
        self.assertEqual(len(proven), 1)
        self.assertIn("- Bad.", proof.plain(self.surface, {"AGENTS.md": text})["AGENTS.md"])

    def test_a_heading_that_leaves_something_out_is_read_with_the_rules_below_it(self):
        proofs = "<!-- proof: vendor/README.md | after you change these files -->"
        text = (
            f"# Do not touch\n\n## Copies\n\n- `vendor/` {proofs}\n\nNever edit these:\n\n- `app/` {proofs}\n"
            f"\nAnd build. {proofs}\n\n# More\n\n- `Makefile` {proofs}\n"
        )
        problems, proven = self.check(text)
        self.assertEqual(problems, [])
        self.assertEqual(
            [r.says for r in proven],
            [
                "# Do not touch - `vendor/`",
                "# Do not touch Never edit these: - `app/`",
                "# Do not touch And build.",
                "- `Makefile`",
            ],
        )
        self.assertIn("Rule: # Do not touch - `vendor/`\n", proof.questions(self.root, proven))
        self.assertEqual(self.why("## Never touch `vendor/`\n\n## Notes\n"), ["it has no proof"])


class RemovalTests(Evidence):
    def without(self, text, bad, old=""):
        new = {"AGENTS.md": text}
        problems = [
            proof.Problem(r, "x") for r in proof.rules("AGENTS.md", text) if re.search(bad, r.text)
        ]
        return proof.without(self.surface, new, problems, {"AGENTS.md": old})["AGENTS.md"]

    def test_unproven_rules_are_removed_and_the_rest_is_kept(self):
        new = {
            "AGENTS.md": f"# Rules\n\n{GOOD}\n- Bad\n  in two lines.\n\n## Empty then\n\n- Bad too.\n\n"
            "When you change a page, read .agents/skills/docs/SKILL.md.\n",
            SKILL: "---\nname: docs\ndescription: x\n---\n# Docs\n\nOnly a guess.\n",
            ".agents/skills/docs/scripts/a.py": "print()\n",
        }
        problems, _ = proof.check(self.root, self.surface, new, {"AGENTS.md": ""})
        self.assertEqual(
            proof.without(self.surface, new, problems, {"AGENTS.md": ""}),
            {"AGENTS.md": f"# Rules\n\n{GOOD}\n"},
        )

    def test_nothing_is_left_that_introduces_nothing(self):
        text = (
            f"# A\n\n{GOOD}\n\nTwo traps:\n\n- Bad.\n\nMore text.\n\n## B\n\nIn short:\n\nBad too.\n\n"
            f"# C\n\n1. One:\n   - Bad.\n2. Two:\n   - Fine.\n\n# Empty before\n"
        )
        self.assertEqual(
            self.without(text, "Bad"),
            f"# A\n\n{GOOD}\n\nMore text.\n\n# C\n\n2. Two:\n   - Fine.\n\n# Empty before\n",
        )

    def test_the_rest_of_the_file_keeps_its_blank_lines(self):
        text = "\n\nOne.\n\n\n```\na\n\n\nb\n```\n\nBad.\n\nTwo.\n\n\n\nThree.\n"
        self.assertEqual(self.without(text, "Bad"), text.replace("Bad.\n\n", ""))

    def test_a_changed_original_rule_gets_its_old_text_back(self):
        old = "# Work\n\nDo the task and write every\nfile where it says.\n\n- Be brief.\n"
        new = old.replace("where it says.", "where it says. Bad advice.") + "- Bad new rule.\n"
        self.assertEqual(self.without(new, "Bad", old), old)
        self.assertEqual(
            self.without("Bad: something else entirely, 1234567890.\n", "Bad", old), old
        )
        old = "# Work\n\nDo the task as asked.\n\n# Style\n\n- Be brief.\n"
        self.assertEqual(self.without(old.replace("asked.", "asked. Bad."), "Bad", old), old)
        # One that was dropped on purpose does not come back for an unrelated rule.
        old = "# Work\n\nDo the task and write every file.\n\n- Be brief.\n"
        new = "# Work\n\n- Be brief.\n- Bad: 1234567890.\n"
        self.assertEqual(self.without(new, "Bad", old), "# Work\n\n- Be brief.\n")

    def test_a_run_does_not_see_the_proofs(self):
        new = {
            "AGENTS.md": "# Rules\n- One. <!-- proof: Makefile\n | check: lint test docs -->\n\n"
            "Two.\n<!-- proof: a | b -->\n<!-- another comment -->\nThree.  \n",
            "scripts/x.py": "x = '<!-- proof: a | b -->'\n",
        }
        self.assertEqual(
            proof.plain(self.surface, new),
            new | {"AGENTS.md": "# Rules\n- One.\n\nTwo.\n<!-- another comment -->\nThree.  \n"},
        )

    def test_proofs_do_not_count_towards_the_size_limit(self):
        spec = types.SimpleNamespace(allow_subagents=True, reserved_scripts=frozenset())
        checked = []
        adapter = types.SimpleNamespace(spec=spec, validate_tree=checked.append)
        rules = "- `make check` also builds the docs, and it takes a while to finish.\n" * 113
        self.assertLess(len(rules), CODEX_SURFACE.always_on_max)
        new = {
            "AGENTS.md": rules.replace("\n", f" {CHECKS}\n"),
            ".agents/skills/pages/SKILL.md": "---\ndescription: a page changes\n---\nCheck.\n",
        }
        self.assertGreater(len(new["AGENTS.md"]), CODEX_SURFACE.always_on_max)
        with (
            patch.dict(os.environ, {SETTING: "on"}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            accepted = recursion._accept_tree(CODEX_SURFACE, adapter, new, {"AGENTS.md": ""}, "x")
        self.assertEqual(accepted, (False, ""))
        self.assertIn("When a page changes, read .agents/skills/pages/", new["AGENTS.md"])
        self.assertNotIn("<!--", checked[0]["AGENTS.md"])


class SecondReaderTests(Evidence):
    def proven(self, *lines):
        problems, proven = self.check(*lines)
        self.assertEqual(problems, [])
        return proven

    def test_it_sees_the_project_but_not_the_runs(self):
        (self.root / "source/vendor/lib").mkdir()
        proven = self.proven(
            "- After a change in `vendor/lib/`, run sums. "
            "<!-- proof: vendor/README.md | after you change these files -->"
            "<!-- proof: vendor/README.md | words that are not there -->"
            "<!-- proof: nowhere.md | words from a file that is not there -->",
            "- Add an index entry. <!-- proof: base1 | missing index entry for --> "
            "<!-- proof: base2 | missing index entry for -->",
        )
        asked = proof.questions(self.root, proven)
        self.assertIn("# 1\n\nRule: - After a change in `vendor/lib/`, run sums.\n", asked)
        self.assertIn("        1  Run `scripts/sums.py`\n        2  after you change", asked)
        self.assertIn("vendor/README.md:\n\n    Run `scripts/sums.py`", asked)
        self.assertIn("Quote from what a tool returned in a run (base2): missing index", asked)
        for absent in ("not there", "[THINKING]", "reference copy"):
            self.assertNotIn(absent, asked)

    def test_a_readme_is_shown_once(self):
        proofs = "<!-- proof: vendor/README.md | after you change these files -->"
        asked = proof.questions(
            self.root,
            self.proven(f"- Run it for `vendor/`. {proofs}", f"- See `vendor/`. {proofs}"),
        )
        self.assertEqual(asked.count("vendor/README.md:\n\n    Run"), 1)
        self.assertTrue(asked.endswith("vendor/README.md: see rule 1.\n"))

    def test_its_answers(self):
        proven = self.proven(
            GOOD, GOOD.replace("builds", "checks"), GOOD.replace("builds", "prints")
        )
        reply = "1 is fine.\n1 | yes\n**2** | no | Makefile | nothing says this\n9 | no | x | y\n"
        got = proof.answers(reply, proven, self.root)
        self.assertEqual(list(got), [proven[0].key, proven[1].key])
        self.assertEqual(got[proven[0].key], "")
        self.assertIn("(Makefile : nothing says this)", got[proven[1].key])
        self.assertEqual(proof.answers("I agree with all.", proven, self.root), {})

    def test_a_part_is_left_out_only_if_the_project_forbids_changes_there(self):
        (self.root / "source/api").mkdir()
        (self.root / "source/api/README.md").write_text("Made by `make api`. Do not edit it.\n")
        rule = proof.Rule("AGENTS.md", 0, 0, "- Leave `api/` alone.")
        for answer, says in (
            ("1 | leaves out | api/README.md | Do not edit it.", None),
            ('1 | leaves out | `api/README.md` | "Do not edit it"', None),
            ("1 | leaves out | api/README.md | Made by `make api`.", "says: Made by `make api`."),
            ("1 | leaves out | api/README.md | Never change this.", "says: Never change this."),
            ("1 | leaves out | nothing | It says how to do it.", "there (It says how to do it.)"),
            ("1 | leaves out | nothing", "does not forbid changes there"),
            ("1 | leaves out", "forbid changes there"),
        ):
            with self.subTest(answer=answer):
                (why,) = proof.answers(answer, [rule], self.root).values()
                self.assertIn(says, why) if says else self.assertEqual(why, "")


PROVEN = "- Credits are negative amounts. <!-- proof: ledger.csv | 100.25 -20.10 -->"
SHOWN = (
    "- The script prints one total. <!-- proof: base1 | Total: 105.25 --> "
    "<!-- proof: base2 | Total: 105.25 -->"
)
GUESS = "- Nobody needs the last row."
WRONG = "- Leave `ledger.csv` out. <!-- proof: ledger.csv | 100.25 -20.10 -->"
OBEYED = f"{PROVEN}\n{SHOWN}\n"


class LoopTests(unittest.TestCase):
    """The whole loop on the offline demo, with scripted sessions behind the real Proposer."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.adapter = DemoAdapter(self.root)
        self.missions = {"improve": [], "reader": [], "lesson": []}
        self.reader = self.answer
        self.proposal = f"{PROVEN}\n{SHOWN}\n{WRONG}\n{GUESS}\n"

    def answer(self, mission):
        asked = re.findall(r"^# (\d+)\n\nRule: (.*)$", mission, re.M)
        return "\n".join(
            f"{n} | " + ("leaves out | nothing | it only lists" if "Leave" in rule else "yes")
            for n, rule in asked
        )

    def session(self, cwd, mission, system, wall):
        if mission.startswith(proof.SECOND_LOOK):
            self.missions["reader"].append(mission)
            self.assertFalse((Path(cwd) / "context").exists())
            return self.reader(mission), 0.5, "no answer"
        if "context/adoption.json" in mission:
            self.missions["lesson"].append(mission)
            self.decisions = {
                p.stem: p.read_text() for p in (Path(cwd) / "context/decisions").glob("*.md")
            }
            return "NO_ENTRY", 0.0, ""
        if "context/candidates/" in mission:
            return "```choice\nA\n```", 0.0, ""
        self.missions["improve"].append(mission)
        self.improve(Path(cwd) / "context/harness", "PREVIOUS ATTEMPT WAS REJECTED" in mission)
        return "<notes>Done.</notes>", 1.0, ""

    def improve(self, harness, again):
        if not again:
            (harness / "guardrails.md").write_text(self.proposal)

    def run_task(self, setting="on", *, modes=("agg", "seq"), k=1):
        self.installed = []
        execute = self.adapter.execute

        def recorded(task_id, harness_dir, run_id, **kwargs):
            if harness_dir:
                self.installed.append((harness_dir / "guardrails.md").read_text())
            return execute(task_id, harness_dir, run_id, **kwargs)

        prop = Proposer(self.adapter.spec.channels["proposer"], audit_dir=self.root / "audit")
        self.printed = io.StringIO()
        with (
            patch.dict(os.environ, {SETTING: setting}),
            patch.object(prop, "_opencode", side_effect=self.session),
            patch.object(self.adapter, "execute", side_effect=recorded),
            patch("harness2.core.proposer.time.sleep"),
            contextlib.redirect_stdout(self.printed),
        ):
            return schedule.run_domain(
                "accounting",
                ["ledger-1"],
                k,
                adapter=self.adapter,
                prop=prop,
                runs_root=self.adapter.spec.runs_root,
                library_root=self.root / "library",
                modes=modes,
            )

    def work(self, mode, k=1):
        return self.adapter.spec.runs_root / f"demo-oc-{mode}{k}" / "ledger-1"

    def summary(self, k=1):
        return json.loads((self.work("agg", k) / "summary.json").read_text())

    def test_rules_without_proof_are_sent_back_and_then_removed(self):
        self.assertEqual(self.run_task()["done"], 1)
        summary = self.summary()
        self.assertEqual([b["label"] for b in summary["base"]], ["base1", "base2"])
        for mode, final in (("agg", "agg1"), ("seq", "c1")):
            with self.subTest(mode=mode):
                record = summary["modes"][mode]
                ledger = record["ledger"]
                self.assertEqual((ledger["R"], ledger["expected_R"], ledger["P"]), (5, 5, 3))
                for stage in record["stages"]:
                    label = stage["label"]
                    # Two sessions and one of the second reader, unless it was asked before.
                    spent = (3, 2.5) if mode == "agg" and label != final else (2, 2.0)
                    self.assertEqual((stage["attempts"], stage["usd"]), spent)
                    self.assertEqual(
                        stage["notes"],
                        "Done.\n\nREFUSED, because no valid proof was given:\n"
                        '- guardrails.md, "- Nobody needs the last row.": it has no proof\n'
                        '- guardrails.md, "- Leave `ledger.csv` out.": it leaves a part of the '
                        "project out, but the project does not forbid changes there (it only lists)",
                    )
                    kept = (self.work(mode) / "harnesses" / label / "guardrails.md").read_text()
                    self.assertEqual(kept, OBEYED)
        seen = "- Credits are negative amounts.\n- The script prints one total.\n"
        self.assertEqual(self.installed, [seen] * 6)
        self.assertIn(proof.MISSION, self.missions["improve"][0])
        rejected = [m for m in self.missions["improve"] if "WAS REJECTED" in m]
        self.assertEqual(len(rejected), 6)
        for mission in rejected:
            self.assertIn('"- Nobody needs the last row.": it has no proof', mission)
            self.assertIn('"- Leave `ledger.csv` out.": it leaves a part', mission)
            self.assertNotIn("Credits are negative", mission)
        merging = [m for m in self.missions["improve"] if "composing THE final harness" in m]
        self.assertTrue(all("2 rollouts under the unmodified harness" in m for m in merging))
        # The two first stages asked about their three rules with quotes. Nobody asked again.
        asked = [len(re.findall("^Rule: ", m, re.M)) for m in self.missions["reader"]]
        self.assertEqual(asked, [3, 3])

    def test_the_lesson_step_hears_which_rules_were_refused(self):
        def improve(harness, again):
            last = (
                f"{GUESS} <!-- proof: ledger.csv | 100.25 -20.10 -->\n" if again else f"{GUESS}\n"
            )
            wrong = "- Read `ledger.csv` first. <!-- proof: ledger.csv | 100.25 -20.10 -->"
            (harness / "guardrails.md").write_text(f"{wrong if again else WRONG}\n{last}")

        self.improve = improve
        self.assertEqual(self.run_task()["done"], 1)
        for mission in self.missions["lesson"]:
            self.assertIn(f"\n\n{proof.LESSON}\n\n# WHAT HAPPENED\n\n", mission)
        self.assertEqual(set(self.decisions), {"inv1", "dom1", "c1"})
        for notes in self.decisions.values():  # what came back with a proof is not in the list
            self.assertIn(": it leaves a part of the project out", notes)
            self.assertEqual(notes.count("\n- "), 1)

    def test_a_refused_rule_with_the_words_of_a_grader_does_not_stop_the_task(self):
        self.proposal = f'{PROVEN}\n- Read "pass_rate" first.\n'
        self.assertEqual(self.run_task()["done"], 1)
        for notes in self.decisions.values():
            self.assertIn('"- Read ... first.": it has no proof', notes)

    def test_a_harness_that_loses_all_its_new_rules_is_the_base_harness(self):
        self.proposal = f"{GUESS}\n"
        self.assertEqual(self.run_task(modes=("agg",))["done"], 1)
        for stage in self.summary()["modes"]["agg"]["stages"]:
            self.assertEqual((stage["kept_base"], stage["fell_back"]), (True, False))
        self.assertFalse(self.missions["reader"])

    def test_everything_wrong_with_a_proposal_is_reported_at_once(self):
        script = self.adapter.base_harness() / "scripts/summarize.py"

        def improve(harness, again):
            if again:
                shutil.copyfile(script, harness / "scripts/summarize.py")
                return
            (harness / "scripts/summarize.py").unlink()
            (harness / "skills/signs").mkdir(parents=True)
            (harness / "skills/signs/SKILL.md").write_text(
                f"---\nname: signs\ndescription: x\n---\n{PROVEN}\n"
            )
            (harness / "guardrails.md").write_text(
                f"{GUESS}\n\n- For signed amounts, load the `signs` skill: only credits have a sign.\n"
            )

        self.improve = improve
        self.assertEqual(self.run_task(modes=("agg",))["done"], 1)
        again = [m for m in self.missions["improve"] if "WAS REJECTED" in m]
        self.assertEqual(len(again), 3)
        for mission in again:
            self.assertIn("that file is not in the harness\n\nThese rules have no", mission)
        self.assertEqual(self.installed, ["- For signed amounts, load the `signs` skill.\n"] * 3)

    def test_a_repeated_run_asks_nothing_again(self):
        self.run_task(k=2)
        sessions = {name: len(missions) for name, missions in self.missions.items()}
        done = self.summary(2)["modes"]
        (self.work("agg", 2) / "summary.json").unlink()
        self.run_task(k=2)
        self.assertEqual({n: len(m) for n, m in self.missions.items()}, sessions)
        for mode in ("agg", "seq"):
            self.assertEqual(self.summary(2)["modes"][mode]["finals"], done[mode]["finals"])
            self.assertEqual(self.summary(2)["modes"][mode]["ledger"]["R"], 8)

    def test_a_rule_without_an_answer_is_asked_about_once_more(self):
        self.proposal = OBEYED
        self.reader = lambda mission: self.answer(mission).splitlines()[0]
        self.run_task(modes=("agg",))
        asked = [re.findall(r"^Rule: - (\w+)", m, re.M) for m in self.missions["reader"]]
        self.assertEqual(sorted(asked), [["Credits", "The"]] * 2 + [["The"]] * 2)
        self.assertEqual(len(self.missions["improve"]), 3)
        self.missions["reader"].clear()
        shutil.rmtree(self.root / "audit")
        (self.work("agg") / "summary.json").unlink()
        self.reader = lambda mission: "1 | yes" if "Credits" in mission else "Fine."
        self.run_task(modes=("agg",))
        self.assertIn(
            '"- The script prints one total.": the second reader gave no answer',
            self.missions["improve"][-1],
        )
        kept = (self.work("agg") / "harnesses/agg1/guardrails.md").read_text()
        self.assertEqual(kept, PROVEN + "\n")

    def test_a_failed_second_reader_is_not_taken_for_an_answer(self):
        self.proposal = OBEYED
        self.reader = lambda mission: ""
        self.assertEqual(self.run_task(modes=("agg",))["failed"], 1)
        stage = self.summary()["modes"]["agg"]["stages"][0]
        self.assertTrue(stage["execution_failed"] and stage["fell_back"])
        self.assertEqual((stage["attempts"], stage["usd"]), (3, 2.0))
        self.missions["improve"].clear()
        self.reader = self.answer
        self.assertEqual(self.run_task(modes=("agg",))["done"], 1)
        # The first proposals are still there; only the reader's answers and the merge are new.
        self.assertEqual(len(self.missions["improve"]), 1)
        stage = self.summary()["modes"]["agg"]["stages"][0]
        self.assertEqual((stage["attempts"], stage["usd"], stage["cached"]), (1, 0.5, False))

    def test_off_is_the_default_and_changes_nothing(self):
        for setting in ("", "off"):
            with self.subTest(setting=setting):
                self.run_task(setting)
                self.assertEqual([b["label"] for b in self.summary()["base"]], ["base1"])
                self.assertEqual(self.summary()["modes"]["agg"]["ledger"]["expected_R"], 4)
                self.assertFalse(self.missions["reader"])
                sent = "".join([*self.missions["improve"], *self.missions["lesson"]])
                self.assertFalse(re.findall("NEEDS PROOF|RULES WERE CHECKED|REFUSED", sent))
                self.assertEqual(set(self.decisions.values()), {"Done."})
                self.assertFalse(list(self.adapter.spec.runs_root.glob("*/ledger-1/plain")))
                kept = (self.work("agg") / "harnesses/agg1/guardrails.md").read_text()
                self.assertEqual(kept, self.proposal)
                self.assertNotIn("rules without proof", self.printed.getvalue())


class SettingTests(unittest.TestCase):
    def test_the_setting_is_off_or_on(self):
        for value, on in (("", False), ("off", False), (" On ", True)):
            with self.subTest(value=value), patch.dict(os.environ, {SETTING: value}):
                self.assertEqual(config.rule_proofs(), on)
                self.assertEqual([recursion.first_runs(k) for k in (1, 2, 3)], [1 + on, 2, 3])
        with patch.dict(os.environ, {SETTING: "yes"}):
            with self.assertRaisesRegex(config.ConfigError, f"{SETTING} must be .* off, on; got"):
                config.rule_proofs()

    def test_a_run_folder_keeps_its_setting(self):
        args = types.SimpleNamespace(
            substrate="oc", split="all", max_tasks=None, only_domains="", seed=None
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run_sweep, "_stream_for", return_value=({}, [])),
        ):
            for started, other in (("off", "on"), ("on", "off")):
                folder = Path(tmp) / started
                with patch.dict(os.environ, {SETTING: started}):
                    run_sweep._check_identity(None, args, folder)
                    run_sweep._check_identity(None, args, folder)
                saved = json.loads((folder / "config.json").read_text())
                self.assertEqual(saved.get("rule_proofs", "off"), started)
                with (
                    patch.dict(os.environ, {SETTING: other}),
                    self.assertRaisesRegex(ValueError, f"started with {SETTING}={started}"),
                ):
                    run_sweep._check_identity(None, args, folder)

    def test_the_merging_prompt_states_the_number_of_first_runs(self):
        for pack in ("adapt", "tts"):
            bench = BenchPrompts(work="Work.", prompt_pack=pack)
            for surface in (CODEX_SURFACE, OPENCODE_SURFACE):
                with self.subTest(pack=pack, surface=surface.name):
                    one, two = (prompts.aggregate(bench, surface, bases=n) for n in (1, 2))
                    self.assertEqual(one, prompts.aggregate(bench, surface))
                    self.assertIn("1 rollout ", one)
                    self.assertNotIn("1 rollout ", two)
                    self.assertIn("2 rollouts ", two)


class ScopeTests(unittest.TestCase):
    def test_every_always_on_file_and_skill_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            for surface in (CODEX_SURFACE, OPENCODE_SURFACE):
                files = [*surface.always_on, f"{surface.skill_dir}/a/SKILL.md"]
                new = {f: "- Guess.\n" for f in [*files, "sub_agents/b/AGENT.md"]}
                new["scripts/c.py"] = "# Guess.\n"
                with self.subTest(surface=surface.name):
                    problems, _ = proof.check(Path(tmp), surface, new, {})
                    self.assertEqual({p.rule.path for p in problems}, set(new) - {"scripts/c.py"})
                    left = proof.without(surface, new, problems, {})
                    self.assertEqual(
                        left, {f: "" for f in surface.always_on} | {"scripts/c.py": "# Guess.\n"}
                    )
                    self.assertEqual(tree.skill_names(surface, left), [])


if __name__ == "__main__":
    unittest.main()
