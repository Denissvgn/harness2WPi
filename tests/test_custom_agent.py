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

"""An agent and a project from outside this package, as docs/ADAPTERS.md describes them."""

import contextlib
import dataclasses
import io
import tempfile
import types
import unittest
from pathlib import Path

from harness2.core import prompts, schedule
from harness2.core.proposer import Proposer, ProposerError
from harness2.core.spec import BenchPrompts, ChannelSpec
from harness2.core.tree import SurfaceSpec, SurfaceText
from harness2.demo import DemoAdapter
from harness2.substrate.opencode import OPENCODE_SURFACE

TEXT = SurfaceText(
    surface_md="# THE ONE FILE\n\nThe harness is RULES.md.",
    inv="# HOW IT WORKS\n\nWatch how a {deliverable} is made in this {domain}.\n\n{levers}",
    dom="# WHAT IT KNOWS\n\nWatch what a {deliverable} needs.\n\n{levers}",
)
SURFACE = SurfaceSpec(
    name="mine",
    always_on=("RULES.md",),
    always_on_max=4_000,
    always_on_cap_reason="it is read on every run",
    skill_dir="skills",
    skill_name_rule="overrides_dir",
    trigger_hint="Name `{name}` in RULES.md.",
    autotrigger_file="RULES.md",
    trigger_line="- When {desc}, read skills/{name}/SKILL.md.\n",
    subagent_requires_mode=False,
    plugin_dir=None,
    hooks_file=None,
    text=TEXT,
)
RULES = 'Add up, with both signs. Leave out the "pass_rate" in notes.json.\n'
LESSON = """\
<edits>
component: RULES.md
candidates: inv1
change: asks for signed sums
observed: the total included the credits
verdict: helped
</edits>

<experience>
cue: When a ledger holds credits
lesson: Say in RULES.md that both signs count, and leave deterministic_eval_summary alone.
evidence: the RULES.md row
confidence: low
</experience>"""


class Project(DemoAdapter):
    """A project of somebody who brings an agent of their own, and no grader."""

    def __init__(self, root: Path, **spec: object):
        super().__init__(root)
        self.substrate = types.SimpleNamespace(name="mine", surface=lambda: SURFACE)
        channel = ChannelSpec("custom", "my-model")
        self.spec = dataclasses.replace(
            self.spec,
            install_mode="custom",
            channels={"proposer": channel, "selector": channel},
            prompts=BenchPrompts(work="Add up ledgers.", deliverable_word="sum"),
            **spec,
        )
        base = self.base_harness()
        for path in sorted(base.rglob("*"), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
        (base / "RULES.md").write_text("Add up.\n")
        # Words of a grader, which a project can hold for reasons of its own.
        (self.task_files("ledger-1") / "notes.json").write_text('{"pass_rate": 0.5}')

    def validate_tree(self, harness):
        pass

    def execute(self, task_id, harness_dir, run_id, *, timeout=None):
        run = self.root / "executions" / run_id
        run.mkdir(parents=True, exist_ok=True)
        rules = ((harness_dir or self.base_harness()) / "RULES.md").read_text()
        (run / "answer.txt").write_text(f"Total under: {rules}")
        (run / "trajectory.md").write_text("[ACTION] add\n[OBSERVATION]\n85.15\n")
        return run


class Sessions(Proposer):
    """Scripted sessions in place of an agent that starts in a way of its own."""

    def session(self, cwd, mission, system, wall, label):
        self.seen.append((label, mission, wall))
        if label.startswith("experience."):
            return LESSON, 0.0, ""
        if label.startswith("select."):
            return "<why>It is right.</why>\n```choice\nA\n```", 0.0, ""
        (cwd / "context/harness/RULES.md").write_text(RULES)
        return "<notes>Both signs count.</notes>", 0.5, ""


class CustomAgentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_loop(self, k: int = 1, **spec: object):
        adapter = Project(self.root, **spec)
        prop = Sessions(adapter.spec.channels["proposer"], audit_dir=self.root / "audit")
        prop.seen = self.seen = []
        self.printed = io.StringIO()
        with contextlib.redirect_stdout(self.printed):
            return schedule.run_domain(
                "ledgers",
                ["ledger-1"],
                k,
                adapter=adapter,
                prop=prop,
                runs_root=adapter.spec.runs_root,
                library_root=self.root / "library",
                modes=("agg",),
            )

    def test_the_whole_loop_with_an_agent_from_outside(self):
        result = self.run_loop(graded=False)
        self.assertEqual((result["done"], result["failed"]), (1, 0), self.printed.getvalue())
        self.assertEqual(
            sorted(label for label, *_ in self.seen),
            ["agg1.a1", "dom1.a1", "experience.agg1", "inv1.a1"],
        )
        missions = {label.split(".")[0]: mission for label, mission, _ in self.seen}
        self.assertIn("Watch how a sum is made in this domain.", missions["inv1"])
        self.assertIn("Watch what a sum needs.", missions["dom1"])
        for label in ("inv1", "dom1", "agg1"):
            self.assertIn(TEXT.surface_md, missions[label])
            self.assertNotIn("guardrails.md", missions[label])
        (entry,) = (self.root / "library/agg/ledgers/harnesses").iterdir()
        self.assertEqual((entry / "harness/RULES.md").read_text(), RULES)
        self.assertIn("leave deterministic_eval_summary", (entry / "EXPERIENCE.md").read_text())

    def test_a_choice_between_several_results(self):
        result = self.run_loop(k=2, graded=False)
        self.assertEqual((result["done"], result["failed"]), (1, 0), self.printed.getvalue())
        self.assertEqual(sum(label.startswith("select.") for label, *_ in self.seen), 1)

    def test_with_a_grader_its_words_still_stop_the_task(self):
        for spec in ({}, {"graded": True}):
            with self.subTest(spec=spec):
                result = self.run_loop(**spec)
                self.assertEqual(result["failed"], 1)
                self.assertIn(
                    "grader verdict would enter model context", result["tasks"][0]["error"]
                )
                self.assertEqual(self.seen, [])

    def test_a_custom_channel_needs_a_session_of_its_own(self):
        prop = Proposer(ChannelSpec("custom", "my-model"), attempts=1)
        with self.assertRaisesRegex(ProposerError, r'Proposer has no session\(\) for "custom"'):
            prop.call("Hello", None, "x")

    def test_the_text_of_a_surface_in_both_prompt_packs(self):
        own = dataclasses.replace(SURFACE, text=dataclasses.replace(TEXT, tts_surface="# SHORTER"))
        for pack, surface, wanted in (
            ("adapt", own, TEXT.surface_md),
            ("tts", own, "# SHORTER"),
            ("tts", SURFACE, TEXT.surface_md),
        ):
            with self.subTest(pack=pack, wanted=wanted):
                bench = BenchPrompts(work="Work.", prompt_pack=pack)
                for text in (
                    prompts.propose(bench, "INV", surface),
                    prompts.aggregate(bench, surface),
                ):
                    self.assertIn(wanted, text)
        with self.assertRaisesRegex(ValueError, "no prompt surface for 'mine'"):
            prompts.aggregate(BenchPrompts(work="Work."), dataclasses.replace(SURFACE, text=None))
        # The agents of this package keep theirs.
        self.assertIsNone(OPENCODE_SURFACE.text)

    def test_own_words_on_what_is_worth_writing_down(self):
        for pack, usual in (("adapt", "GROUND IT IN THIS WORKSPACE"), ("tts", "DO NOT MEMORIZE")):
            for dim in ("INV", "DOM"):
                with self.subTest(pack=pack, dim=dim):
                    bench = BenchPrompts(work="Work.", prompt_pack=pack)
                    self.assertIn(usual, prompts.propose(bench, dim, SURFACE))
                    own = dataclasses.replace(bench, grounding="\n# FOR THE NEXT ONE {as it is}\n")
                    text = prompts.propose(own, dim, SURFACE)
                    self.assertIn("\n\n# FOR THE NEXT ONE {as it is}\n\n", text)
                    self.assertNotIn(usual, text)
        with self.assertRaisesRegex(ValueError, "BenchPrompts.grounding must describe the WORK"):
            BenchPrompts(work="Work.", grounding="Aim for a high score.")


if __name__ == "__main__":
    unittest.main()
