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

"""A quoted value in a skill's or sub-agent's frontmatter counts like the unquoted one."""

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from harness2 import config
from harness2.benchmarks import jobbench
from harness2.core import tree
from harness2.substrate.codex import CODEX_SURFACE
from harness2.substrate.opencode import OPENCODE_SURFACE, compose_prompt

NAME = "variance-sign"
DESC = "amounts have mixed signs"
QUOTES = ('"', "'")


def harness(surface, frontmatter, *, agent=None, body=f"Use {NAME}."):
    """A harness with one skill, and with one sub-agent if `agent` is given."""
    out = {path: "" for path in surface.always_on}
    out[surface.always_on[0]] = body
    out[f"{surface.skill_dir}/{NAME}/SKILL.md"] = f"---\n{frontmatter}\n---\nKeep both.\n"
    if agent is not None:
        out["sub_agents/scout/AGENT.md"] = f"---\n{agent}\n---\nFind files.\n"
    return out


def lab_render():
    """The LAB runner's render.py. It imports LAB's own code, so a stub stands in for that."""
    lab = types.ModuleType("harness.run")
    lab.DEFAULT_SKILLS, lab.SKILLS_DIR, lab.SYSTEM_PROMPT_PREAMBLE = [], Path(), ""
    lab.load_skills = None
    spec = importlib.util.spec_from_file_location(
        "lab_render", config.THIRD_PARTY / "lab_runner/opencode/render.py"
    )
    module = importlib.util.module_from_spec(spec)
    stubs = {"harness": types.ModuleType("harness"), "harness.run": lab, "lab_render": module}
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class UnquoteTests(unittest.TestCase):
    def test_text_without_a_quoted_value_is_unchanged(self):
        for text in (
            f"name: {NAME}\ndescription: {DESC}\nmode: subagent",
            'description: say "hello"',
            "description: don't strip this",
            "description: the user's 'draft'",
            'description: "a" and "b"',
            "description: 'a' 'b'",
            f'name: "{NAME}',
            f"name: {NAME}'",
            f"name: \"{NAME}'",
            f'name: " {NAME} "',
            f'name: "{NAME}"#1',
            'description: ""\nmode: \'\'',
            f'title: "{NAME}"',
            f'  name: "{NAME}"',
        ):
            with self.subTest(text=text):
                self.assertEqual(tree.unquote_frontmatter(text), text)

    def test_quotes_and_the_escapes_inside_them_are_removed(self):
        for quoted, plain in (
            ('name: "a"\ndescription: \'b\'', "name: a\ndescription: b"),
            ("description: 'the user''s draft'", "description: the user's draft"),
            (r'description: "say \"hello\", not C:\\"', 'description: say "hello", not C:\\'),
            ('mode: "subagent"  # note', "mode: subagent  # note"),
            ('description:\n  "on the next line"', "description:\n  on the next line"),
        ):
            with self.subTest(quoted=quoted):
                self.assertEqual(tree.unquote_frontmatter(quoted), plain)


class ValidationTests(unittest.TestCase):
    def test_quoted_name_and_description_are_accepted(self):
        for surface in (OPENCODE_SURFACE, CODEX_SURFACE):
            for q in QUOTES:
                with self.subTest(surface=surface.name, quote=q):
                    skill = f"name: {q}{NAME}{q}\ndescription: {q}{DESC}{q}"
                    self.assertEqual(tree.validate(surface, harness(surface, skill))["skills"], 1)

    def test_a_quoted_name_that_does_not_match_is_rejected(self):
        for surface in (OPENCODE_SURFACE, CODEX_SURFACE):
            for name in ("other", f"{NAME}-2", f"{NAME}."):
                for q in QUOTES:
                    with self.subTest(surface=surface.name, name=name, quote=q):
                        skill = f"name: {q}{name}{q}\ndescription: {DESC}"
                        with self.assertRaisesRegex(ValueError, f"`name: {NAME}`"):
                            tree.validate(surface, harness(surface, skill))

    def test_an_empty_quoted_description_is_rejected(self):
        for q in QUOTES:
            for surface in (OPENCODE_SURFACE, CODEX_SURFACE):
                with self.subTest(surface=surface.name, quote=q):
                    skill = f"name: {NAME}\ndescription: {q}{q}"
                    with self.assertRaisesRegex(ValueError, "SKILL.md needs a `description:`"):
                        tree.validate(surface, harness(surface, skill))
            with self.subTest(sub_agent=True, quote=q):
                agent = f"mode: subagent\ndescription: {q}{q}"
                files = harness(OPENCODE_SURFACE, f"name: {NAME}\ndescription: x", agent=agent)
                with self.assertRaisesRegex(ValueError, "AGENT.md needs a `description:`"):
                    tree.validate(OPENCODE_SURFACE, files)


class GeneratedTextTests(unittest.TestCase):
    def test_trigger_lines_have_no_quotes(self):
        for surface in (OPENCODE_SURFACE, CODEX_SURFACE):
            for desc in (DESC, f"{DESC}.", "a long description " * 40 + "ends"):
                expected = harness(surface, f"name: {NAME}\ndescription: {desc}", body="x")
                tree.autotrigger(surface, expected)
                for q in QUOTES:
                    with self.subTest(surface=surface.name, desc=desc[:30], quote=q):
                        skill = f"name: {NAME}\ndescription: {q}{desc}{q}"
                        files = harness(surface, skill, body="x")
                        self.assertEqual(tree.autotrigger(surface, files), [NAME])
                        path = surface.autotrigger_file
                        self.assertEqual(files[path], expected[path])

    def test_the_prompt_lists_skills_and_sub_agents_without_quotes(self):
        for q in QUOTES:
            with self.subTest(quote=q), tempfile.TemporaryDirectory() as tmp:
                files = harness(
                    OPENCODE_SURFACE,
                    f"name: {NAME}\ndescription: {q}{DESC}{q}",
                    agent=f"mode: subagent\ndescription: {q}finds files{q}",
                )
                tree.write_tree(OPENCODE_SURFACE, files, tmp)
                prompt = compose_prompt(Path(tmp))
                self.assertIn(f"- `{NAME}`: {DESC}\n", prompt)
                self.assertIn("- `scout`: finds files\n", prompt)


class SubAgentModeTests(unittest.TestCase):
    def test_a_quoted_mode_is_accepted_and_not_added_again(self):
        """A second `mode:` line would make the frontmatter invalid YAML."""
        for q in QUOTES:
            agent = f"mode: {q}subagent{q}\ndescription: finds files"
            files = harness(OPENCODE_SURFACE, f"name: {NAME}\ndescription: x", agent=agent)
            text = files["sub_agents/scout/AGENT.md"]
            with self.subTest(quote=q):
                self.assertEqual(tree.validate(OPENCODE_SURFACE, files)["sub_agents"], 1)
                self.assertEqual(jobbench._ensure_mode_subagent(text), text)
                self.assertEqual(lab_render()._ensure_mode_subagent(text), text)

    def test_another_mode_is_rejected_and_a_missing_one_is_added(self):
        files = harness(
            OPENCODE_SURFACE,
            f"name: {NAME}\ndescription: x",
            agent='mode: "primary"\ndescription: finds files',
        )
        with self.assertRaisesRegex(ValueError, "`mode: subagent`"):
            tree.validate(OPENCODE_SURFACE, files)
        for add_mode in (jobbench._ensure_mode_subagent, lab_render()._ensure_mode_subagent):
            self.assertEqual(
                add_mode("---\ndescription: finds files\n---\nFind files.\n"),
                "---\nmode: subagent\ndescription: finds files\n---\nFind files.\n",
            )


if __name__ == "__main__":
    unittest.main()
