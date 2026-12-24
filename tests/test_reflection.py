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

"""What the reflection reads about each edit, and what is kept of its reply."""

import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from harness2.core import schedule, selection
from harness2.demo import DemoAdapter, DemoProposer

SCRIPT = "scripts/summarize.py"
REMOVED = "-total = sum((amount for amount in amounts if amount > 0)"


class ReflectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.adapter = DemoAdapter(self.root)
        self.library = self.root / "library/agg/accounting"
        self.entry = self.library / "harnesses/ledger-1/EXPERIENCE.md"

    def run_stream(self, *replacements, extra_in=()):
        """Run both modes and return the session labels.

        Each (old, new) pair is replaced in every reflection reply. The stages named in
        `extra_in` also add a script, so the adopted harness differs from the other candidates.
        """
        test, labels = self, []

        class Proposer(DemoProposer):
            def call(self, mission, context_dir, label, **kwargs):
                labels.append(label)
                reply = super().call(mission, context_dir, label, **kwargs)
                if label.startswith("experience."):
                    for old, new in replacements:
                        test.assertIn(old, reply.text)
                        reply.text = reply.text.replace(old, new)
                elif reply.workspace and Path(context_dir).name.split(".")[0] in extra_in:
                    (reply.workspace / "scripts/extra.py").write_text("print(1)\n")
                return reply

        result = schedule.run_domain(
            "accounting",
            self.adapter.tasks(),
            1,
            adapter=self.adapter,
            prop=Proposer(self.adapter.spec.channels["proposer"]),
            runs_root=self.adapter.spec.runs_root,
            library_root=self.root / "library",
        )
        self.assertEqual(result["failed"], 0)
        return labels

    def test_reflection_diffs_are_against_the_original_harness(self):
        self.run_stream(extra_in=("agg1", "c1"))
        for mode, adopted in (("agg", "agg1"), ("seq", "c1")):
            work = self.adapter.spec.runs_root / f"demo-oc-{mode}1/ledger-1"
            for folder in (f"reflection/{mode}1", f"reflection/{mode}1.experience"):
                for label in ("inv1", "dom1", adopted):
                    with self.subTest(folder=folder, label=label):
                        diff = (work / folder / "pool" / label / "harness.diff").read_text()
                        self.assertIn(f"--- base_harness/{SCRIPT}\n+++ {label}/{SCRIPT}\n", diff)
                        self.assertIn(REMOVED, diff)
                        self.assertEqual("scripts/extra.py" in diff, label == adopted)
            # A session that edits a harness still compares with the harness it edits.
            for label in ("inv1", "dom1"):
                with self.subTest(mode=mode, stage=adopted, label=label):
                    diff = (
                        work / "context" / adopted / "pool" / label / "harness.diff"
                    ).read_text()
                    self.assertIn(f"--- current/{SCRIPT}\n+++ {label}/{SCRIPT}\n", diff)

    def test_every_edits_block_is_kept(self):
        row = "component: guardrails.md\ncandidates: dom1\nverdict: confounded"
        self.run_stream(("</edits>", f"</edits>\n\n<edits>\n{row}\n</edits>"))
        reflection = self.adapter.spec.runs_root / "demo-oc-agg1/ledger-1/reflection/agg1"
        for path in (reflection / "edits.md", self.entry):
            with self.subTest(path=path.name):
                self.assertIn(f"component: {SCRIPT}\n", path.read_text())
                self.assertIn(row, path.read_text())

    def test_two_blocks_may_describe_two_edits_of_one_file(self):
        row = f"component: {SCRIPT}\ncandidates: dom1\nverdict: hurt"
        self.run_stream(("</edits>", f"</edits>\n\n<edits>\n{row}\n</edits>"))
        self.assertIn("verdict: helped", self.entry.read_text())
        self.assertIn(row, self.entry.read_text())

    def test_rows_after_the_lesson_count_if_they_are_new(self):
        late = "component: guardrails.md\ncandidates: dom1\nverdict: hurt"
        self.run_stream(("</experience>", f"</experience>\n\n<edits>\n{late}\n</edits>"))
        self.assertIn(late, self.entry.read_text())

    def test_a_redraft_is_not_kept_beside_the_first_version(self):
        rows = [
            f"component: {x}\ncandidates: inv1\nverdict: helped" for x in (SCRIPT, "guardrails.md")
        ]
        draft, final = "\n".join(rows), "\n".join(rows).replace("helped", "hurt")
        self.run_stream(
            ("<edits>", f"<edits>\n{draft}\n</edits>\n<edits>\n{final}\n</edits>\n<edits>")
        )
        self.assertIn(draft, self.entry.read_text())
        self.assertNotIn("verdict: hurt", self.entry.read_text())

    def test_an_answer_given_twice_is_stored_once(self):
        again = f"<edits>\ncomponent: {SCRIPT}\nverdict: hurt\n</edits>"
        self.run_stream(("</experience>", f"</experience>\n\n{again}"))
        self.assertEqual(self.entry.read_text().count("component: "), 1)
        self.assertNotIn("verdict: hurt", self.entry.read_text())

    def test_a_field_may_run_over_several_lines(self):
        self.run_stream(
            ("credits and debits", "credits\n  and debits"),
            ("lesson: ", "lesson:\n"),
            ("evidence: ", "evidence:\n- inv1 and dom1 agree\n- "),
            ("confidence: high", "confidence: high\n\nand"),
        )
        entry = self.entry.read_text()
        self.assertIn("- **cue**: When a ledger includes credits and debits\n", entry)
        self.assertIn("- **lesson**: Include both signs when summing", entry)
        self.assertIn("- **evidence**: - inv1 and dom1 agree\n  - The scripts/summarize", entry)
        self.assertIn("- **confidence**: high\n  and for this observed", entry)
        index = (self.library / "INDEX.md").read_text()
        self.assertIn("- cue:     When a ledger includes credits and debits\n", index)

        # A resumed run rebuilds the same entry from the saved record, without a model call.
        shutil.rmtree(self.root / "library")
        self.assertEqual(self.run_stream(), [])
        self.assertEqual(self.entry.read_text(), entry)

    def test_an_example_of_the_format_does_not_hide_the_answer(self):
        """The text of a session starts with whatever the model said before it answered."""
        plan = "I will answer with <edits>...</edits> and <experience></experience>.\n\n<edits>"
        self.run_stream(("<edits>", plan))
        self.assertIn(f"## What each edit did\ncomponent: {SCRIPT}\n", self.entry.read_text())
        self.assertIn("- **lesson**: Include both signs", self.entry.read_text())

    def test_the_format_repeated_before_the_answer_is_not_part_of_it(self):
        template = (
            "component: <name as it appears in the harness tree>\n"
            "candidates: <the labels that carried this edit>\n"
            "verdict: <helped|hurt|no observed effect|confounded>"
        )
        self.run_stream(("<edits>", f"<edits>\n{template}\n</edits>\n\n<edits>"))
        self.assertIn(f"## What each edit did\ncomponent: {SCRIPT}\n", self.entry.read_text())

    def test_the_reasoning_behind_the_selection_is_not_the_format(self):
        """The prompt quotes it, and it may name the same component in the same way."""
        select = selection.trivial_selection

        def with_reasoning(*args, **kwargs):
            sel = select(*args, **kwargs)
            sel.why = f"component: {SCRIPT}\ncue: When a ledger includes credits and debits\n"
            return sel

        with patch.object(selection, "trivial_selection", with_reasoning):
            self.run_stream()
        self.assertIn(f"## What each edit did\ncomponent: {SCRIPT}\n", self.entry.read_text())

    def test_the_format_repeated_after_declining_is_no_lesson(self):
        template = (
            "cue: <the shape of situation this applies to>\n"
            "lesson: <the transferable operation, naming the component>\n"
            "evidence: <the edit rows this rests on, and the execution contrast>\n"
        )
        self.run_stream(
            ("<experience>", f"NO_ENTRY\n\n<experience>\n{template}</experience>\n\n<none>")
        )
        self.assertFalse(self.entry.exists())

    def test_an_example_after_declining_is_no_lesson(self):
        """The first block misses a field, the reply declines, and then shows what might have been."""
        example = "<experience>\ncue: c\nlesson: l\nevidence: e\n</experience>"
        self.run_stream(
            ("evidence: ", ""), ("</experience>", f"</experience>\nNO_ENTRY\n\nE.g. {example}")
        )
        self.assertFalse(self.entry.exists())

    def test_a_decline_may_come_with_its_reason(self):
        example = "<experience>\ncue: c\nlesson: l\nevidence: e\n</experience>"
        declined = "Not <experience>...</experience>.\nNO_ENTRY: nothing isolates it.\n\nE.g. "
        self.run_stream(("<experience>", f"{declined}{example}\n\n<none>"))
        self.assertFalse(self.entry.exists())

    def test_a_remark_that_mentions_the_tags_adds_nothing(self):
        self.run_stream(("</edits>", "</edits>\nThat closes the `<edits>` block (`</edits>`)."))
        self.assertIn("verdict: helped\n\n## Transferable lesson", self.entry.read_text())

    def test_numbered_rows_are_kept(self):
        first = "1. component: guardrails.md\n   candidates: dom1\n   verdict: hurt"
        self.run_stream(("<edits>", f"<edits>\n{first}\n</edits>\n\n<edits>"))
        self.assertIn("1. component: guardrails.md", self.entry.read_text())
        self.assertIn(f"component: {SCRIPT}\n", self.entry.read_text())

    def test_a_reply_that_never_stops_is_read_quickly(self):
        start = time.perf_counter()
        rows = f"component: {SCRIPT}\n{'-' * 50_000}\n{'- ' * 25_000}\nverdict: helped"
        self.assertEqual(selection._edit_rows(f"<edits>\n{rows}\n</edits>"), rows)
        unfinished = "<experience>\ncue: c\n</experience>\nOnce more.\n" * 8_000
        self.assertEqual(selection._first_lesson(unfinished, ""), {})
        self.assertLess(time.perf_counter() - start, 5)

    def test_a_missing_field_still_means_no_entry(self):
        self.run_stream(("evidence: ", ""))
        self.assertFalse(self.entry.exists())

    def test_a_reply_in_the_requested_format_is_stored_as_before(self):
        self.run_stream()
        self.assertIn(
            "## What each edit did\n"
            "component: scripts/summarize.py\n"
            "candidates: inv1\n"
            "change: dropped the positive-only filter from the amount sum\n"
            "observed: the probe total included the credits the base run omitted\n"
            "verdict: helped\n"
            "\n"
            "## Transferable lesson\n"
            "- **cue**: When a ledger includes credits and debits\n"
            "- **lesson**: Include both signs when summing in scripts/summarize.py.\n"
            "- **evidence**: The scripts/summarize.py row -- removing the positive-only filter "
            "changed the probe total to include the credits omitted by the base trajectory.\n"
            "- **confidence**: high for this observed arithmetic contrast\n",
            self.entry.read_text(),
        )


if __name__ == "__main__":
    unittest.main()
