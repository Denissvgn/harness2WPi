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

"""The evidence check: what it catches, what it leaves alone, and what each level changes."""

import contextlib
import io
import json
import os
import shutil
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from harness2 import config
from harness2.cli import evidence, run_sweep
from harness2.core import citations, schedule, tree
from harness2.demo import DemoAdapter, DemoProposer
from harness2.substrate.codex import CODEX_SURFACE
from harness2.substrate.opencode import OPENCODE_SURFACE

SKILL = "skills/netting/SKILL.md"
NETTED = "credits were netted, total 2,577.65"
SETTING = "HARNESS2_LIBRARY_EVIDENCE"


def row(component=SKILL, candidates="inv1, agg1", verdict="helped", quote=f"inv1 | {NETTED}"):
    lines = [f"component: {component}", f"candidates: {candidates}", "change: added it"]
    lines += ["observed: credits were netted", f"verdict: {verdict}"]
    return "\n".join(lines + ([f"quote: {quote}"] if quote else []))


def write_reflection(root, surface, trees, texts, base=None):
    """A reflection folder as `reflect_adoption` leaves it."""
    tree.write_tree(surface, base or {}, root / "base_harness", stubs=False)
    (root / "rollouts").mkdir(parents=True)
    for label, text in texts.items():
        (root / "rollouts" / f"{label}.md").write_text(text, encoding="utf-8")
        if label in trees:
            tree.write_tree(surface, trees[label], root / "pool" / label / "harness", stubs=False)


class Folder(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()


class CheckTests(Folder):
    surface = OPENCODE_SURFACE

    def setUp(self):
        super().setUp()
        self.fill()

    def fill(self):
        base = {
            "guardrails.md": "Be careful.",
            "tool_descriptions/tool_guidance.md": "Use python3.",
        }
        skill = {**base, SKILL: "Net credits.", "guardrails.md": "Be careful.\nUse `netting`."}
        trees = {"inv1": skill, "dom1": {**base, "scripts/sums.py": "print(1)"}, "agg1": skill}
        texts = {"base1": "credits were left out", "inv1": NETTED, "dom1": "as before"}
        texts["agg1"] = NETTED
        texts = {label: f"{text}\nmemo.md was written" for label, text in texts.items()}
        write_reflection(self.root, self.surface, trees, texts, base)

    def renamed(self, text):
        return text

    def change_always_on(self, label, line):
        (file,) = (self.root / "pool" / label / "harness").glob(self.renamed("guardrails.md"))
        file.write_text(f"{file.read_text()}\n{line}")

    def check(self, edits, evidence_text="the netting row"):
        (self.root / "edits.md").write_text(edits, encoding="utf-8")
        lesson = {"cue": "c", "lesson": "keep skills/netting", "evidence": evidence_text}
        report = citations.check(self.root, self.surface, lesson)
        return report["rows"][0]["status"], report["lesson"]["status"]

    def reviewed(self, experience):
        """What the library stores of an answer at the level `guide`."""
        (self.root / "edits.md").write_text(self.renamed(experience["edits"]), encoding="utf-8")
        return citations.review(self.root, self.surface, experience, warn=True, quoted=True)

    def test_made_up_claims_are_contradicted(self):
        for edits in (
            row(candidates="inv7"),
            row(candidates="dom1"),
            row(component="skills/not-there/SKILL.md"),
            row(component="sub_agents/not-there"),
            row(component="scripts/not_there.py"),
        ):
            with self.subTest(edits=edits):
                self.assertEqual(self.check(edits)[0], "contradicted")
        self.assertEqual(self.check(row(candidates="dom1"))[1], "contradicted")

    def test_a_slip_in_the_label_of_a_quote_is_no_contradiction(self):
        for candidates in ("every run with the skill", "all but dom1", "inv1, agg1"):
            with self.subTest(candidates=candidates):
                got = self.check(row(candidates=candidates, quote=f"inv3 | {NETTED}"))
                self.assertEqual(got, ("unverified", "inference"))

    def test_a_file_nobody_changed_cannot_have_been_withdrawn(self):
        for harness in (self.root / "base_harness", *self.root.glob("pool/*/harness")):
            (harness / "scripts").mkdir(exist_ok=True)
            (harness / "scripts/read_rows.py").write_text("print(0)")
        same = row(component="scripts/read_rows.py", candidates="inv1, agg1")
        self.assertEqual(self.check(same)[0], "contradicted")

    def test_a_named_always_on_file_is_held_to_its_name(self):
        if len(self.surface.always_on) == 1:
            self.skipTest("there is no second always-on file to confuse it with")
        for harness in (self.root / "base_harness", *self.root.glob("pool/*/harness")):
            (harness / "systemprompt.md").write_text("Work well.")
        self.assertEqual(self.check(row(component="systemprompt.md"))[0], "contradicted")
        self.assertEqual(self.check(row(component="the system prompt"))[0], "unverified")

    def test_a_made_up_part_also_counts_against_its_lesson(self):
        for part in ("scripts/not_there.py", "sub_agents/not-there", "skills/credits/SKILL.md"):
            with self.subTest(part=part):
                edits = self.renamed(row(component=part))
                (self.root / "edits.md").write_text(edits, encoding="utf-8")
                lesson = {"cue": "c", "lesson": self.renamed(f"keep {part}"), "evidence": "its row"}
                report = citations.check(self.root, self.surface, lesson)
                self.assertEqual(report["rows"][0]["status"], "contradicted")
                self.assertEqual(report["lesson"]["status"], "contradicted")
        for real in ("its trigger line in guardrails.md", SKILL):
            with self.subTest(real=real):
                both = f"skills/not-there/SKILL.md and {real}"
                self.assertEqual(self.check(row(component=both))[0], "unverified")
        noted = "skills/not-there/SKILL.md (with its trigger line in guardrails.md)"
        self.assertEqual(self.check(row(component=noted))[0], "contradicted")
        (found,) = citations.check(self.root, self.surface, None)["rows"]
        self.assertEqual(found["carried_by"], [])

    def test_honest_rows_never_warn(self):
        for edits in (
            row(component="N/A", quote=""),
            row(component="always-on/trigger line", quote=""),
            row(component="AGENTS.md", quote=""),
            row(component="memo.md", quote=""),
            row(component="scripts/README.md", verdict="no observed effect", quote=""),
            row(component="tool_guidance.md", verdict="no observed effect", quote=""),
            row(component="tool_guidance.md", candidates="inv1", verdict="confounded", quote=""),
            row(candidates="inv1, agg1 (dom1 is the contrast)"),
            row(candidates="inv1/agg1 (both list INV2031)"),
            row(quote=f"inv2 | {NETTED}"),
            row(quote="INV1001 | 2024-01-05 | 1,250.00 | paid"),
            row(candidates="see the quote", quote="INV1001 | 2024-01-05 | 1,250.00 | paid"),
            row(candidates="INV1001, INV1002"),
            row(quote="cell C5 | the total does not match the ledger"),
        ):
            with self.subTest(edits=edits):
                self.assertNotIn("contradicted", self.check(edits))
        for text in (
            "base1 dropped INV1001",
            "dom1 decoded base64",
            "cost centre DOM301",
            "cell c5",
        ):
            with self.subTest(evidence=text):
                self.assertNotIn("contradicted", self.check(row(), text))

    def test_only_a_plain_list_of_runs_is_taken_at_its_word(self):
        for candidates in (
            "all except dom1",
            "all but dom1",
            "every candidate; dom1 shows it best",
            "dom1 excluded",
            "dom1 (excluded)",
            "dom1（除外）",
            "除 dom1 外",
            "inv1 (only one; inv2 never ran), agg1",
            "inv2, agg1",
        ):
            with self.subTest(candidates=candidates):
                self.assertNotIn("contradicted", self.check(row(candidates=candidates)))
        for candidates in ("!dom1", "-dom1", "dom1 (skipped it)", "dom1 (added it)"):
            with self.subTest(candidates=candidates):
                self.assertNotIn("contradicted", self.check(row(candidates=candidates)))
        for candidates in ("dom1 only", "`dom1`", "candidate dom1", "inv7 and dom1", "[dom1]"):
            with self.subTest(candidates=candidates):
                self.assertEqual(self.check(row(candidates=candidates))[0], "contradicted")

    def test_a_run_mentioned_in_prose_is_only_noted(self):
        """There are too many honest ways to say that a run is not there."""
        for text in (
            "Only k>1 has an inv2.",
            "An inv2 is needed to confirm it.",
            "Still open: inv2.",
            "One rollout only; there was no inv2 to repeat it.",
            "With k=1 no second pair (inv2, dom2) ran.",
            "A repeat (say inv2) would settle it.",
            "inv2 and inv1 agree.",
            "There is no second rollout of skills/netting/SKILL.md (inv2) to confirm it.",
            "只有一次运行，没有 inv2 可以对照。",
        ):
            with self.subTest(evidence=text):
                self.assertEqual(self.check(row(), text)[1], "supported")

    def test_a_loosely_written_component_is_not_a_made_up_one(self):
        harness = self.root / "pool/agg1/harness"
        for folder, file in (
            (harness / self.surface.skill_dir / "credit-notes", "SKILL.md"),
            (harness / "sub_agents/cite-checker", "AGENT.md"),
        ):
            folder.mkdir(parents=True)
            (folder / file).write_text("Check.")
        for component in (
            "skills/notes/SKILL.md",
            "sub_agents/checker (cite-checker)",
            "scripts/helpers",
            "scripts/helpers (sums.py, net.py)",
            "skills/both new skills (netting, credit-notes)",
            "skills/both",
            "scripts/check_*.py",
            "scripts/check_{totals,dates}.py",
            "skills/invoice-*/SKILL.md",
            "skills/net-ting",
            "skills/nettings/SKILL.md",
            "the two scripts/sum scripts",
            "always-on text (same aim as skills/netting/SKILL.md)",
            "scripts/check_…",
            "scripts/check_...",
            "always-on rule: open documents with scripts/read_doc.py",
            "scripts/read_doc.py",  # every run is given this one
        ):
            with self.subTest(component=component):
                self.assertNotIn("contradicted", self.check(row(component=component)))
        both = "skills/two new ones (`netting`, `credit-notes`)"
        self.assertEqual(self.check(row(component=both))[0], "verified")
        (self.root / "decisions").mkdir()
        (self.root / "decisions/dom1.md").write_text("Rejected: skill 'ageing' is never named.")
        self.assertNotIn("contradicted", self.check(row(component="skills/ageing/SKILL.md")))

    def test_a_run_that_builds_on_others_may_have_withdrawn_an_edit(self):
        """agg1 is made from the runs before it, inv1 and dom1 from the original harness."""
        shutil.rmtree(self.root / "pool/agg1/harness")
        shutil.copytree(self.root / "pool/dom1/harness", self.root / "pool/agg1/harness")
        self.assertEqual(self.check(row(candidates="agg1"))[0], "unverified")
        self.assertEqual(self.check(row(candidates="dom1"))[0], "contradicted")

    def test_a_later_round_may_build_on_the_one_before(self):
        """dom2 starts from c1 in sequential mode, and from the original harness in parallel."""
        shutil.copytree(self.root / "pool/dom1", self.root / "pool/dom2")
        (self.root / "rollouts/dom2.md").write_text("as before")
        self.assertEqual(self.check(row(candidates="dom2"))[0], "contradicted")
        (self.root / "pool/agg1").rename(self.root / "pool/c1")
        (self.root / "rollouts/agg1.md").rename(self.root / "rollouts/c1.md")
        self.assertEqual(self.check(row(candidates="dom2"))[0], "unverified")
        self.assertEqual(self.check(row(candidates="dom1"))[0], "contradicted")

    def test_a_run_that_changed_nothing_is_not_held_against_a_row(self):
        """Its proposal was rejected, so a row may describe what it tried."""
        shutil.rmtree(self.root / "pool/dom1/harness")
        shutil.copytree(self.root / "base_harness", self.root / "pool/dom1/harness")
        self.assertEqual(self.check(row(candidates="dom1"))[0], "unverified")

    def test_a_skill_is_not_the_file_with_its_trigger_line(self):
        self.change_always_on("dom1", "Never guess.")
        self.assertEqual(self.check(row(candidates="dom1"))[0], "contradicted")
        both = "skills/netting/SKILL.md and its trigger line in guardrails.md"
        for component in (both, "guardrails.md"):  # dom1 did change that file
            with self.subTest(component=component):
                got = self.check(row(component=component, candidates="dom1"))
                self.assertEqual(got[0], "unverified")
        text = "it never guessed in this run"
        (self.root / "rollouts/dom1.md").write_text(text)
        quoted = row(component=both, candidates="inv1, dom1", quote=f"dom1 | {text}")
        self.assertEqual(self.check(quoted)[0], "unverified")

    def test_only_a_row_of_nothing_but_names_is_held_to_them(self):
        """A line in an always-on file is often described in words, and by what it is not."""
        self.change_always_on("dom1", "Never guess.")
        for component, status in (
            ("reminder not to guess, instead of a skill like skills/netting", "unverified"),
            ("checklist; skills/netting/SKILL.md is not needed", "unverified"),
            ("提醒不要猜测，而不是 skills/netting 这样的技能", "unverified"),
            ("Hinweis statt skills/netting", "unverified"),
            (
                "reminder not to guess, instead of a skill like skills/not-there/SKILL.md",
                "unverified",
            ),
            ("skills/netting (its always-on line only)", "unverified"),
            ("scripts/helpers (skills/netting/SKILL.md uses them)", "unverified"),
            ("skills/netting/SKILL.md", "contradicted"),
            ("`skills/netting/SKILL.md` (version 2)", "contradicted"),
            ("the new skill netting", "contradicted"),
            ("skills/netting/SKILL.md and scripts/not_there.py", "contradicted"),
        ):
            with self.subTest(component=component):
                got = self.check(row(component=component, candidates="dom1"))
                self.assertEqual(got[0], status)

    def test_the_folder_of_an_agent_is_not_the_always_on_file(self):
        """On Codex, that file is called AGENTS.md."""
        self.change_always_on("dom1", "Never guess.")
        agent = self.root / "pool/inv1/harness/sub_agents/checker"
        agent.mkdir(parents=True)
        (agent / "AGENT.md").write_text("Check the totals.")
        for component in ("sub_agents/checker/AGENT.md", "sub_agents/checker"):
            with self.subTest(component=component):
                got = self.check(row(component=component, candidates="dom1"))
                self.assertEqual(got[0], "contradicted")

    def test_everything_a_row_mentions_counts_before_it_is_contradicted(self):
        """Its field may name the edit in passing, in brackets, or by another path."""
        self.change_always_on("dom1", "Never guess.")
        skill = self.root / "pool/dom1/harness" / self.surface.skill_dir / "credit-netting"
        (skill / "scripts").mkdir(parents=True)
        (skill / "SKILL.md").write_text("Net credits, too.")
        (skill / "scripts/net.py").write_text("print(1)")
        for component in (
            "guardrails.md rule instead of a skill such as skills/netting/SKILL.md",
            "an always-on rule with the same aim as skills/netting/SKILL.md",
            "a look at every total (same aim as skills/netting/SKILL.md)",
            "skills/netting (dom1's form: skills/credit-netting/SKILL.md)",
            "scripts/net.py",
        ):
            with self.subTest(component=component):
                got = self.check(row(component=component, candidates="dom1"))
                self.assertNotIn("contradicted", got)

    def test_a_lesson_is_judged_by_every_row_it_may_rest_on(self):
        rule = row(component="guardrails.md", candidates="inv1", quote="")
        rows = self.renamed(f"{rule}\n{row(candidates='dom1')}")
        (self.root / "edits.md").write_text(rows, encoding="utf-8")
        for file in ("guardrails.md", "the always-on text"):
            with self.subTest(file=file):
                text = f"add a re-read rule to {file}; a skill such as skills/netting is not needed"
                lesson = {"cue": "c", "lesson": self.renamed(text), "evidence": "the rows above"}
                report = citations.check(self.root, self.surface, lesson)
                statuses = [r["status"] for r in report["rows"]]
                self.assertEqual(statuses, ["unverified", "contradicted"])
                self.assertEqual(report["lesson"]["status"], "inference")

    def test_a_lesson_on_one_always_on_file_is_not_saved_by_another(self):
        if len(self.surface.always_on) == 1:
            self.skipTest("there is no other always-on file")
        other = row(component="tool_guidance.md", candidates="every run", quote="")
        rows = row(component="guardrails.md", candidates="inv7") + "\n" + other
        (self.root / "edits.md").write_text(rows)
        lesson = {"cue": "c", "lesson": "add the rule to guardrails.md", "evidence": "its row"}
        report = citations.check(self.root, self.surface, lesson)
        self.assertEqual([r["status"] for r in report["rows"]], ["contradicted", "unverified"])
        self.assertEqual(report["lesson"]["status"], "contradicted")

    def test_rows_without_a_lesson_do_not_become_an_entry(self):
        (self.root / "edits.md").write_text(self.renamed(row(candidates="dom1")))
        self.assertEqual(citations.review(self.root, self.surface, {}, warn=True), {})
        report = json.loads((self.root / citations.REPORT).read_text())
        self.assertEqual((report["rows"][0]["status"], report["lesson"]), ("contradicted", None))

    def test_a_lesson_is_supported_only_if_all_its_rows_are(self):
        rows = row() + "\n" + row(component="guardrails.md", quote="")
        self.assertEqual(self.check(rows)[1], "supported")
        both = self.renamed("the rows on netting and guardrails.md")
        self.assertEqual(self.check(rows, both)[1], "inference")

    def test_a_plain_word_is_not_a_component(self):
        """A script called report.py must not tie its row to every lesson about a report."""
        (self.root / "pool/inv1/harness/scripts").mkdir()
        (self.root / "pool/inv1/harness/scripts/report.py").write_text("print(1)")
        self.check(row() + "\n" + row(component="scripts/report.py", candidates="dom1", quote=""))
        lesson = {
            "cue": "c",
            "lesson": "Net credits before the report.",
            "evidence": "see `netting`",
        }
        report = citations.check(self.root, self.surface, lesson)
        self.assertEqual([r["status"] for r in report["rows"]], ["verified", "contradicted"])
        self.assertEqual(
            (report["lesson"]["status"], report["lesson"]["rests_on"]), ("supported", 1)
        )

    def test_a_quote_proves_nothing_about_a_run_without_the_edit(self):
        (self.root / "rollouts/dom1.md").write_text("as before and nothing else changed")
        (self.root / "pool/inv1/produced.md").write_text("# inv1 produced 1 file(s) in this run")
        for edits, reason in (
            (row(quote="dom1 | as before and nothing else changed"), "quote_run_without_edit:dom1"),
            (row(component="tone.md", candidates="all candidates"), "component_not_recognised"),
            (row(quote="inv1 | # inv1 produced 1 file(s) in this run"), "quote_names_its_run"),
        ):
            with self.subTest(edits=edits):
                self.assertEqual(self.check(edits)[0], "unverified")
                (found,) = citations.check(self.root, self.surface, None)["rows"]
                self.assertIn(reason, found["why"])

    def test_with_several_base_runs_a_quote_must_be_new_to_all(self):
        (self.root / "rollouts/base2.md").write_text(NETTED)
        self.assertEqual(self.check(row())[0], "unverified")

    def test_a_word_the_runs_use_is_not_a_run_label(self):
        """Code may well have variables called agg2 or inv3."""
        (self.root / "source").mkdir()
        (self.root / "source/totals.xlsx").write_text("agg2")  # binary, so not looked into
        self.assertEqual(self.check(row(candidates="agg2"))[0], "contradicted")
        (self.root / "source/totals.py").write_text("agg2 = 0\n")
        self.assertEqual(self.check(row(candidates="agg2"))[0], "unverified")

    def test_a_quote_must_be_whole_and_show_a_difference(self):
        self.assertEqual(self.check(row()), ("verified", "supported"))
        for quote in (
            "inv1 | credits were netted, total 2,577.66",
            "inv1 | credits were netted, total 2,577",
            "inv1 | memo.md was written",
            "inv1 | netted",
            "",
        ):
            with self.subTest(quote=quote):
                self.assertEqual(self.check(row(quote=quote)), ("unverified", "inference"))

    def test_quotes_may_be_written_in_several_ways(self):
        for quote in (
            f"inv1: “{NETTED}”",
            "`rollouts/inv1.md` | CREDITS were  netted,\ntotal 2,577.65",
            f"inv1 | {NETTED}\n---\n### Next",
            f"inv1 | {NETTED}\n(the only run where this happens)",
            f"inv1 | {NETTED}\nThat is new.",
            f"inv1 | {NETTED} (rollouts/inv1.md)",
            f"inv1 | *{NETTED} ...*",
            f"[inv1] «{NETTED}»",
            f"inv1 → {NETTED}.",
            "base1 | credits were left out",  # the mistake the edit fixed is evidence, too
        ):
            with self.subTest(quote=quote):
                self.assertEqual(self.check(row(quote=quote))[0], "verified")
        for key in ("quote (inv1)", "inv1 quote", "quote from inv1", "Quote 1 [inv1]"):
            with self.subTest(key=key):
                text = row(quote="") + f"\n{key}: {NETTED}"
                self.assertEqual(self.check(text)[0], "verified")
                self.assertEqual(citations.without_quotes(text), row(quote=""))

    def test_what_a_run_produced_counts_too(self):
        """Without a text per file, the output is `deliverables/<run>.md`; `raw/` is binary."""
        text = "Total after credits: 2,577.65 dollars"
        (self.root / "deliverables/inv1/raw").mkdir(parents=True)
        (self.root / "deliverables/inv1/raw/memo.docx").write_text(text)
        self.assertEqual(self.check(row(quote=f"inv1 | {text}"))[0], "unverified")
        (self.root / "deliverables/inv1/memo.docx.txt").write_text(text)
        self.assertEqual(self.check(row(quote=f"inv1 | {text}"))[0], "verified")
        (self.root / "deliverables/base1.md").write_text(text)
        self.assertEqual(self.check(row(quote=f"inv1 | {text}"))[0], "unverified")

    def test_a_quote_from_the_arguments_of_a_tool_call(self):
        """Trajectories show them as JSON, and a model copies the command it stands for."""
        command = 'grep "Total due" memo.md\nwc -l memo.md'
        (self.root / "rollouts/inv1.md").write_text(json.dumps({"command": command}))
        self.assertEqual(self.check(row(quote=f"inv1 | {command}"))[0], "verified")

    def test_languages_without_spaces(self):
        (self.root / "rollouts/inv1.md").write_text(
            "核对后，贷项通知单已全部抵扣，总额正确。", encoding="utf-8"
        )
        for quote in (
            "贷项通知单已全部抵扣",
            "通知单已全部抵扣，总额",
        ):  # the second starts mid-sentence
            self.assertEqual(self.check(row(quote=f"inv1 | {quote}"))[0], "verified")
        self.assertEqual(self.check(row(quote="inv1 | 贷项通知单没有抵扣过"))[0], "unverified")
        self.assertEqual(self.check(row(quote="inv1 | 贷项通知"))[0], "unverified")

    def test_a_component_may_be_named_in_several_ways(self):
        for component in (
            f"`{SKILL}`",
            "skills/netting",
            "the netting skill and its trigger line",
            "context/pool/inv1/harness/skills/netting/SKILL.md",
            "guardrails.md",
        ):
            with self.subTest(component=component):
                self.assertEqual(self.check(row(component=component))[0], "verified")
        self.assertEqual(citations._named("修改skills/netting后重跑", [SKILL]), {SKILL})
        short = {"skills/fx/SKILL.md", SKILL}
        self.assertEqual(citations._named("skills/fx", short), {"skills/fx/SKILL.md"})
        self.assertEqual(citations._named("the fx rate", short), set())

    def test_a_declined_quote_is_no_quote(self):
        for text in ("none", "N/A", "None.\n(nothing isolates it)"):
            with self.subTest(text=text):
                (rows,) = citations.parse_rows(row(quote=text))
                self.assertEqual((rows["quotes"], rows["verdict"]), ([], "helped"))

    def test_a_listing_every_run_has_is_no_proof(self):
        """Where only file names are shown, a base run has them in its INDEX.md alone."""
        listing = "- output/memo.md and output/report.csv were written"
        for label in ("base1", "inv1"):
            folder = self.root / "deliverables" / label
            folder.mkdir(parents=True)
            (folder / "INDEX.md").write_text(f"# {label}\n{listing}")
        (self.root / "pool/inv1/produced.md").write_text(f"----- FILE: memo.md -----\n{listing}")
        for quote in (listing, "----- FILE: memo.md -----"):
            with self.subTest(quote=quote):
                self.assertEqual(self.check(row(quote=f"inv1 | {quote}"))[0], "unverified")

    def test_long_and_repetitive_answers_stay_fast(self):
        for label in ("base1", "inv1", "dom1", "agg1"):
            text = "words and numbers 123 " * 100_000
            (self.root / "rollouts" / f"{label}.md").write_text(text)
        rows = [row(component=f"skills/ghost-{n}/SKILL.md", quote="") for n in range(1000)]
        spaces = " " * 50_000 + f"b; quote: inv1 | {NETTED}"
        marks = "\n".join(f"{x}{y * 50_000}" for x in ("quote", "verdict") for y in "*` ")
        many = " " * 200_000
        runs = "(" * 50_000 + ")" * 50_000
        wide = f"{row(candidates=f'inv1 {runs}', quote=f'inv1 | a{many}b')}\nquote: inv1{many}x"
        start = time.perf_counter()
        self.check("\n".join([wide, marks, spaces, *rows]))  # only the first rows are read
        self.assertLess(time.perf_counter() - start, 10)
        self.assertEqual(len(citations.parse_rows("\n".join(rows))), citations.MAX_ROWS)

    def test_an_answer_full_of_unknown_names_is_left_alone(self):
        """Looking up every name in all runs would take long, and such an answer is broken."""
        ghosts = [row(component=f"skills/ghost-{n:03}/SKILL.md", quote="") for n in range(150)]
        for rows, status in ((ghosts, "unverified"), (ghosts[:5], "contradicted")):
            with self.subTest(rows=len(rows)):
                self.check("\n".join(rows))
                found = citations.check(self.root, self.surface, None)["rows"]
                self.assertEqual({r["status"] for r in found}, {status})

    def test_an_endless_answer_is_not_searched_for_endlessly(self):
        looping = "\n".join(
            f"quote: inv1 | line {n} of an answer that never stops" for n in range(5000)
        )
        with patch.object(citations, "_occurs", return_value=False) as occurs:
            self.check(row() + "\n" + looping)
        self.assertLess(occurs.call_count, 1000)

    def test_awkward_answers_do_not_raise(self):
        for edits in (
            "",
            "nothing to say",
            "verdict: helped",
            "component:\nquote:",
            "quote: | |\n" * 3,
        ):
            with self.subTest(edits=edits):
                (self.root / "edits.md").write_text(edits)
                citations.check(self.root, self.surface, None)

    def test_a_quote_can_be_an_offer(self):
        """In purchasing tasks the word is common, so a lesson may well talk about quotes."""
        for text in (
            "Supplier quote: inv1 used the stale price, dom1 the new one.\nThe skill helped.",
            "the netting row; two runs re-read the RFQ, quote: 4,500 in inv1 and 4,300 in base1",
            "compare vendor, price | quote: inv1 had the wrong currency",
            "quote: the price the supplier gave, which inv1 re-read",
        ):
            with self.subTest(text=text):
                self.assertEqual(citations.without_quotes(text, rows=False), text)
        lesson = {"cue": "quote: a price a supplier gave", "lesson": "l", "evidence": "e"}
        stored = self.reviewed({**lesson, "edits": row()})
        self.assertEqual(stored, {**lesson, "edits": row(quote="")})

    def test_a_field_of_nothing_but_quotes_is_not_left_empty(self):
        """An entry without evidence would be dropped, and its harness with it."""
        quote = f"quote: inv1 | {NETTED}"
        stored = self.reviewed({"cue": "c", "lesson": "l", "evidence": quote, "edits": row()})
        self.assertEqual(stored["evidence"], citations.QUOTES_LEFT_OUT)

    def test_a_quote_on_the_line_of_another_field(self):
        text = row(quote="") + f"; quote: inv1 | {NETTED}"
        self.assertEqual(citations.without_quotes(text), row(quote=""))
        self.assertEqual(self.check(text)[0], "verified")
        kept = row(quote="") + "\nobserved: the memo has a quote: none is attributed"
        self.assertEqual(citations.without_quotes(kept), kept)

    def test_the_rows_may_be_formatted_in_several_ways(self):
        fields = {"component": "skills/netting", "candidates": "inv1", "verdict": "Helped."}
        fields["quote"] = f"inv1 | {NETTED}"
        for form in ("- **{}**: {}", "* {}: {}", "> {}: {}", "{}： {}"):
            with self.subTest(form=form):
                text = "\n".join(form.format(k, v) for k, v in fields.items())
                self.assertEqual(self.check(text)[0], "verified")
        for verdict in ("Helped.", "**helped**", "helped (in both runs)"):
            with self.subTest(verdict=verdict):
                got = self.check(row(candidates="dom1", verdict=verdict))
                self.assertEqual(got[0], "contradicted")
        numbered = "1. " + row() + "\n\n2. " + row(component="guardrails.md", verdict="hurt")
        self.assertEqual(
            [r["component"] for r in citations.parse_rows(numbered)], [SKILL, "guardrails.md"]
        )

    def test_quotes_leave_the_answer_whole_or_untouched(self):
        rows = row(quote="") + "\u2028kept"
        self.assertEqual(citations.without_quotes(rows), rows)
        quoted = row(quote=f"inv1 | {NETTED}\n  and its second line") + "\n" + row(quote="")
        self.assertEqual(citations.without_quotes(quoted), row(quote="") + "\n" + row(quote=""))
        for key in (
            "quote inv1:",
            "quote1:",
            "quote - inv1 |",
            '"quote":',
            "quote from inv1:",
            "inv1 quote:",
            "quote [inv1]:",
            "quotes:",
            "Quote 1:",
            "quote (inv1):",
            "2. quote:",
            "> quote:",
            "quote：",
            "quote |",
            "supporting quote:",
        ):
            with self.subTest(key=key):
                text = row(quote="") + f"\n{key} inv1 | {NETTED}\n\nand its second paragraph"
                self.assertEqual(citations.without_quotes(text), row(quote=""))
        for line in (
            "**Total due: 2,577.65**",
            "# Summary",
            "<td>2,577.65</td>",
            "---",
            "1. First item",
            "- Change: the fee rose",
            "Verdict: approved for payment",
        ):
            with self.subTest(line=line):
                quoted = row(quote=f"inv1 | {NETTED}\n{line}\n\nand more of the memo")
                text = citations.without_quotes(quoted + "\n" + row(quote=""))
                self.assertEqual(text, row(quote="") + "\n" + row(quote=""))

    def test_a_row_may_be_named_by_a_heading(self):
        """Its fields must not be taken for those of the row above it."""
        titled = "\n### guardrails.md\ncandidates: dom1\nverdict: hurt"
        for quote in ("", f"inv1 | {NETTED}"):
            with self.subTest(quote=quote):
                text = row(quote=quote) + titled
                self.assertEqual(citations.without_quotes(text), row(quote="") + titled)
                (first,) = citations.parse_rows(text)
                self.assertEqual(first["candidates"], "inv1, agg1")
                self.assertTrue(first["verdict"].startswith("helped"))


class CodexCheckTests(CheckTests):
    """The same expectations where skills live in .agents/ and AGENTS.md is always on."""

    surface = CODEX_SURFACE

    def fill(self):
        self.surface = OPENCODE_SURFACE
        super().fill()
        del self.surface
        for harness in (self.root / "base_harness", *self.root.glob("pool/*/harness")):
            files = tree.read_tree(OPENCODE_SURFACE, harness)
            files.pop("tool_descriptions/tool_guidance.md")
            shutil.rmtree(harness)
            tree.write_tree(
                self.surface, {self.renamed(k): v for k, v in files.items()}, harness, stubs=False
            )

    def renamed(self, text):
        return text.replace("skills/", ".agents/skills/").replace("guardrails.md", "AGENTS.md")

    def check(self, edits, evidence_text="the netting row"):
        return super().check(self.renamed(edits), evidence_text)


class EditTests(unittest.TestCase):
    def edits(self, after, before=None, surface=OPENCODE_SURFACE):
        before = {"guardrails.md": "Be careful."} if before is None else before
        return citations.edits_between(surface, before, {**before, **after})

    def test_a_skill_with_its_trigger_and_script_is_one_edit(self):
        after = {SKILL: "Run scripts/net.py.", "scripts/net.py": ""}
        after["guardrails.md"] = "Be careful.\nWhen matching, load `netting`."
        self.assertEqual(self.edits(after), {SKILL: {SKILL, "scripts/net.py", "guardrails.md"}})

    def test_shared_and_unrelated_changes_are_their_own_edits(self):
        other = "skills/report/SKILL.md"
        after = {SKILL: "Run scripts/net.py.", other: "Run scripts/net.py.", "scripts/net.py": ""}
        after["guardrails.md"] = "Be careful.\nLoad `netting` or `report`.\nNever guess."
        self.assertEqual(
            self.edits(after),
            {x: {x} for x in (SKILL, other, "scripts/net.py", "guardrails.md")},
        )

    def test_a_skill_named_like_a_common_word(self):
        """A rule about the report is an edit of its own, not the trigger of `report`."""
        skill = "skills/report/SKILL.md"
        after = {skill: "Sections first.", "guardrails.md": "Be careful.\nLoad the `report` skill."}
        self.assertEqual(set(self.edits(after)), {skill})
        after["guardrails.md"] += "\nWrite the report in plain English."
        self.assertEqual(set(self.edits(after)), {skill, "guardrails.md"})

    def test_the_table_says_where_an_edit_has_several_forms(self):
        with tempfile.TemporaryDirectory() as folder:
            trees = {"inv1": {SKILL: "Net."}, "dom1": {SKILL: "Net all."}, "agg1": {SKILL: "Net."}}
            write_reflection(Path(folder), OPENCODE_SURFACE, trees, dict.fromkeys(trees, "text"))
            table = citations.edit_table(Path(folder), OPENCODE_SURFACE)
        self.assertIn("| inv1, dom1, agg1 (not the same text in each) | none |", table)

    def test_the_table_knows_a_script_that_two_skills_share_later(self):
        inv1 = {SKILL: "Run scripts/net.py.", "scripts/net.py": "print(1)"}
        c1 = {**inv1, "skills/report/SKILL.md": "Run scripts/net.py --all."}
        c1["guardrails.md"] = "Be careful.\nLoad `netting` or `report`."
        base = {"guardrails.md": "Be careful."}
        with tempfile.TemporaryDirectory() as folder:
            trees = {"inv1": {**base, **inv1}, "dom1": base, "c1": c1}
            texts = dict.fromkeys(("base1", *trees), "text")
            write_reflection(Path(folder), OPENCODE_SURFACE, trees, texts, base)
            table = citations.edit_table(Path(folder), OPENCODE_SURFACE)
        self.assertIn("| scripts/net.py | scripts/net.py | inv1, c1 | base1, dom1 |", table)
        self.assertNotIn("| guardrails.md |", table)

    def test_the_table_tells_a_rule_from_a_trigger_line(self):
        base = {"guardrails.md": "Be careful."}
        inv1 = {SKILL: "Net.", "guardrails.md": "Be careful.\nLoad `netting`."}
        trees = {"inv1": inv1, "dom1": {"guardrails.md": "Be careful.\nNever guess."}}
        with tempfile.TemporaryDirectory() as folder:
            texts = dict.fromkeys(("base1", *trees), "text")
            write_reflection(Path(folder), OPENCODE_SURFACE, trees, texts, base)
            table = citations.edit_table(Path(folder), OPENCODE_SURFACE)
        self.assertIn("| guardrails.md | guardrails.md | dom1 | base1, inv1 |", table)
        self.assertIn(f"| {SKILL} | guardrails.md, {SKILL} | inv1 | base1, dom1 |", table)

    def test_codex_skills(self):
        skill = ".agents/skills/netting/SKILL.md"
        after = {skill: "Net.", "AGENTS.md": f"Be careful.\nWhen matching, read {skill}."}
        got = self.edits(after, {"AGENTS.md": "Be careful."}, CODEX_SURFACE)
        self.assertEqual(got, {skill: {skill, "AGENTS.md"}})


class CodexTests(Folder):
    def test_the_check_and_the_table_work_on_codex(self):
        skill = ".agents/skills/netting/SKILL.md"
        after = {"AGENTS.md": f"Be careful.\nRead {skill}.", skill: "Net."}
        texts = {"base1": "left out", "inv1": NETTED, "dom1": "as before"}
        trees = {"inv1": after, "dom1": {"AGENTS.md": "Be careful."}}
        write_reflection(self.root, CODEX_SURFACE, trees, texts, {"AGENTS.md": "Be careful."})
        (self.root / "edits.md").write_text(row(component=skill, candidates="inv1"))
        report = citations.check(self.root, CODEX_SURFACE, None)
        self.assertEqual([r["status"] for r in report["rows"]], ["verified"])
        self.assertIn(
            f"| {skill} | {skill}, AGENTS.md | inv1 | base1, dom1 |",
            citations.edit_table(self.root, CODEX_SURFACE),
        )


class StreamTests(Folder):
    """Whole demo runs, with the reflection's reply rewritten where a test needs that."""

    def stream(self, level, *replacements, name=None):
        """Run both tasks in parallel mode; return the missions and the library's files."""
        test, missions, root = self, [], self.root / (name or level)

        class Recorder(DemoProposer):
            def call(self, mission, context_dir, label, **kwargs):
                missions.append(mission)
                reply = super().call(mission, context_dir, label, **kwargs)
                if label.startswith("experience."):
                    for old, new in replacements:
                        test.assertIn(old, reply.text)
                        reply.text = reply.text.replace(old, new)
                return reply

        adapter = DemoAdapter(root)
        with patch.dict(os.environ, {SETTING: level}), contextlib.redirect_stdout(io.StringIO()):
            result = schedule.run_domain(
                "accounting",
                adapter.tasks(),
                1,
                adapter=adapter,
                prop=Recorder(adapter.spec.channels["proposer"]),
                runs_root=adapter.spec.runs_root,
                library_root=root / "library",
                modes=("agg",),
            )
        self.assertEqual((result["done"], result["failed"]), (2, 0))
        files = sorted(p for p in (root / "library").rglob("*") if p.is_file())
        # Sessions run in parallel, so only the set of missions is fixed, not their order.
        return sorted(missions), {str(p.relative_to(root)): p.read_bytes() for p in files}

    def reflection(self, name):
        return self.root / name / "runs/demo-oc-agg1/ledger-1/reflection/agg1"

    def test_off_and_record_change_nothing_a_model_reads(self):
        plain = self.stream("off")
        self.assertEqual(self.stream("record"), plain)
        self.assertFalse((self.reflection("off") / citations.REPORT).exists())
        report = json.loads((self.reflection("record") / citations.REPORT).read_text())
        self.assertEqual(report["version"], citations.REPORT_VERSION)
        self.assertEqual([r["verdict"] for r in report["rows"]], ["helped"])

    def test_flag_changes_only_entries_the_files_contradict(self):
        made_up = (("candidates: inv1", "candidates: inv7"), ("evidence: ", "evidence: inv7. "))
        self.assertEqual(self.stream("flag"), self.stream("off"))
        _, recorded = self.stream("record", *made_up)
        _, warned = self.stream("flag", *made_up, name="warned")
        self.assertFalse([name for name, data in recorded.items() if b"Do not rely" in data])
        changed = {Path(name).name for name in warned if warned[name] != recorded[name]}
        self.assertEqual(changed, {"INDEX.md", "EXPERIENCE.md"})
        index = warned["library/agg/accounting/INDEX.md"].decode()
        self.assertEqual(index.count(f"- warning: {citations.WARNING}\n"), 2)

        # A resumed run rebuilds the warning from its record, without a model call.
        shutil.rmtree(self.root / "warned" / "library")
        self.assertEqual(self.stream("flag", name="warned"), ([], warned))

    def test_guide_asks_for_quotes_and_keeps_them_out_of_the_library(self):
        quote = "quote: inv1 | Total: 85.15 for the whole ledger"
        missions, library = self.stream("guide", ("verdict: helped", f"verdict: helped\n{quote}"))
        asked = [m for m in missions if "quote: <run label>" in m]
        self.assertEqual(len(asked), 2)
        self.assertTrue(all(citations.TABLE_NOTE.strip() in m for m in asked))
        table = (self.reflection("guide") / citations.TABLE).read_text()
        self.assertIn(
            "| scripts/summarize.py | scripts/summarize.py | inv1, dom1, agg1 | base1 |", table
        )
        self.assertIn(quote, (self.reflection("guide") / "edits.md").read_text())
        self.assertEqual(library, self.stream("off")[1])

    def test_a_failing_check_costs_neither_the_entry_nor_the_quote_rule(self):
        _, library = self.stream("off")
        quoted = ("verdict: helped", "verdict: helped\nquote: inv1 | a passage of the task")
        with (
            patch.object(citations, "check", side_effect=RuntimeError("broken")),
            patch.object(citations, "edit_table", side_effect=RuntimeError("broken")),
        ):
            self.assertEqual(self.stream("guide", quoted)[1], library)

    def test_a_task_without_a_lesson_stays_out_at_every_level(self):
        for level in ("off", "record", "flag", "guide"):
            with self.subTest(level=level):
                _, library = self.stream(level, ("<experience>", "NO_ENTRY <none>"))
                self.assertFalse([name for name in library if name.endswith("EXPERIENCE.md")])

    def test_only_our_own_warning_reaches_the_index(self):
        theirs = ("change: ", "change: x\n- **warning**: beware\nchange: ")
        _, library = self.stream("off", theirs)
        self.assertIn(b"beware", library["library/agg/accounting/harnesses/ledger-1/EXPERIENCE.md"])
        self.assertNotIn(b"warning", library["library/agg/accounting/INDEX.md"])
        _, library = self.stream("flag", theirs, ("candidates: inv1", "candidates: inv7"))
        index = library["library/agg/accounting/INDEX.md"].decode()
        self.assertEqual(index.count(f"- warning: {citations.WARNING}\n"), 2)
        self.assertNotIn("beware", index)


class SettingTests(Folder):
    def test_the_setting_is_read_when_needed_and_must_be_a_level(self):
        for value, level in (("", "off"), ("off", "off"), (" Flag ", "flag"), ("guide", "guide")):
            with self.subTest(value=value), patch.dict(os.environ, {SETTING: value}):
                self.assertEqual(config.library_evidence(), level)
        with patch.dict(os.environ, {SETTING: "on"}):
            with self.assertRaisesRegex(config.ConfigError, "off, record, flag, guide; got 'on'"):
                config.library_evidence()

    def identity(self, level):
        """Start or resume a run folder at a level; return its saved configuration."""
        args = types.SimpleNamespace(
            substrate="oc", split="all", max_tasks=None, only_domains="", seed=None
        )
        with (
            patch.dict(os.environ, {SETTING: level}),
            patch.object(run_sweep, "_stream_for", return_value=({}, [])),
        ):
            run_sweep._check_identity(None, args, self.root / "run")
        return json.loads((self.root / "run/config.json").read_text())

    def test_levels_that_change_what_models_read_do_not_mix(self):
        self.assertNotIn("library_evidence", self.identity("off"))
        self.identity("record")
        with self.assertRaisesRegex(ValueError, f"{SETTING}=off, not flag"):
            self.identity("flag")
        shutil.rmtree(self.root / "run")
        self.assertEqual(self.identity("guide")["library_evidence"], "guide")
        self.identity("guide")
        with self.assertRaisesRegex(ValueError, f"{SETTING}=guide, not record"):
            self.identity("record")


class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name).resolve()
        adapter = DemoAdapter(cls.root)

        class Unsupported(DemoProposer):
            def call(self, mission, context_dir, label, **kwargs):
                reply = super().call(mission, context_dir, label, **kwargs)
                if label == "experience.seq1":
                    reply.text = reply.text.replace("candidates: inv1", "candidates: inv7")
                return reply

        with contextlib.redirect_stdout(io.StringIO()), patch.dict(os.environ, {SETTING: "off"}):
            schedule.run_domain(
                "accounting",
                adapter.tasks(),
                1,
                adapter=adapter,
                prop=Unsupported(adapter.spec.channels["proposer"]),
                runs_root=adapter.spec.runs_root,
                library_root=cls.root / "library",
            )

    def run_command(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = evidence.main([str(x) for x in argv])
        return code, out.getvalue(), err.getvalue()

    def test_it_reports_on_runs_made_without_the_check_and_writes_nothing(self):
        before = {p: p.stat().st_mtime_ns for p in self.root.rglob("*")}
        code, out, err = self.run_command(self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.root.rglob("*")})
        parallel, sequential = out.split(f"{self.root}/runs/demo-oc-seq1\n")
        self.assertIn("2: 2 with a lesson, 0 with rows only, 0 empty", parallel)
        self.assertNotIn("WARNING", parallel)
        self.assertIn("lessons      2: 0 supported, 0 inference, 2 contradicted", sequential)
        self.assertIn("WARNING  ledger-1 (sequential k=1), not shown in the library", sequential)
        self.assertIn("scripts/summarize.py: there was no run inv7. Runs that had it", sequential)

    def test_any_folder_of_a_run_will_do(self):
        task = self.root / "runs/demo-oc-seq1/ledger-1"
        for folder in (task, task / "reflection", task / "reflection/seq1", "."):
            with self.subTest(folder=folder), contextlib.chdir(task):
                code, out, _ = self.run_command(folder, "--json")
                (found,) = json.loads(out)
                self.assertEqual(
                    (code, found["task"], found["mode"]), (0, "ledger-1", "sequential")
                )
                self.assertEqual(found["lesson"]["status"], "contradicted")

    def test_odd_layouts_hide_nothing(self):
        """Links, a folder that happens to be called reflection, and a link back to the top."""
        odd = self.root / "odd"
        self.addCleanup(shutil.rmtree, odd)
        (odd / "reflection").mkdir(parents=True)
        (odd / "reflection/lab").symlink_to(self.root / "runs", target_is_directory=True)
        (odd / "loop").symlink_to(odd, target_is_directory=True)
        workspace = odd / "a/b/c/workspace"
        workspace.mkdir(parents=True)
        (workspace / "elsewhere").symlink_to(self.root / "runs", target_is_directory=True)
        code, out, _ = self.run_command(odd, "--json")
        self.assertEqual((code, len(json.loads(out))), (0, 4))
        code, _, _ = self.run_command(odd / "a")  # an agent's own links are not followed
        self.assertEqual(code, 1)

    def test_a_folder_it_may_not_open_does_not_stop_it(self):
        copy = self.root / "locked"
        self.addCleanup(shutil.rmtree, copy)
        shutil.copytree(self.root / "runs/demo-oc-agg1", copy)
        for folder in (copy / "ledger-1/reflection/agg1", copy / "ledger-1/reflection"):
            with self.subTest(folder=folder.name):
                folder.chmod(0)
                try:
                    if os.access(folder, os.R_OK):
                        self.skipTest("this user may read everything")
                    code, out, err = self.run_command(copy)
                finally:
                    folder.chmod(0o755)
                self.assertEqual(code, 0)
                self.assertIn("reflections  1: 1 with a lesson", out)
                self.assertIn(f"! skipping {folder}: ", err)

    def test_it_skips_what_it_cannot_read_and_says_so(self):
        copy = self.root / "copy"
        self.addCleanup(shutil.rmtree, copy)
        shutil.copytree(self.root / "runs/demo-oc-agg1", copy)
        shutil.rmtree(copy / "ledger-1/reflection/agg1/base_harness")
        (copy / "ledger-2/selection/agg1/selection.json").write_text("[null]")
        code, out, err = self.run_command(copy)
        self.assertIn("reflections  1: 0 with a lesson, 1 with rows only", out)
        self.assertIn("base_harness/ is missing", err)
        code, out, err = self.run_command(self.root / "library")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("no reflections below", err)


if __name__ == "__main__":
    unittest.main()
