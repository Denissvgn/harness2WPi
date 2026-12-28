# Connect your own agent or project

The loop in `harness2.core` knows neither a benchmark nor an agent. It works on an
adapter: an object with the methods of `BenchmarkAdapter` in
[spec.py](../harness2/core/spec.py), which hands out tasks, runs them, and shows what
came out. [demo.py](../harness2/demo.py) holds a small complete one.

This page is about what you need in addition if your agent, or your work, is not one of
those in this repository. It all fits into a package of your own.

## What an improver may change

`adapter.substrate.surface()` returns a `SurfaceSpec`: which files make up the harness of
your agent, and how long the text may be that every run reads. An improver also has to be
told about them in words, so give the surface a `SurfaceText`:

```python
from harness2.core.tree import SurfaceSpec, SurfaceText

surface = SurfaceSpec(
    name="my-agent",
    always_on=("AGENTS.md",),
    always_on_max=8_000,
    ...,
    text=SurfaceText(
        surface_md="# WHAT YOU CAN CHANGE\n\nThe harness is one file, `AGENTS.md`. ...",
        inv="# YOUR DIMENSION: INV -- how the agent works\n\n... {levers}",
        dom="# YOUR DIMENSION: DOM -- what the project demands\n\n... {levers}",
    ),
)
```

`inv` and `dom` are for the two kinds of candidates: one looks after the way of working,
the other after knowledge. `{deliverable}`, `{domain}` and `{levers}` are filled in from
your `BenchPrompts`.

`BenchPrompts` describes the work. The usual advice on what is worth writing down is meant
for one task at a time: facts about its files come first. If the harness is for later
tasks, such as a page of rules for a project, put your own advice into `grounding`.

## How an improver's session starts

By default, improvers run in OpenCode or Claude Code. For anything else, use the channel
`custom` and override `session`:

```python
from harness2.core.proposer import Proposer
from harness2.core.spec import ChannelSpec

class MyProposer(Proposer):
    def session(self, cwd, mission, system, wall, label):
        """Work in the folder `cwd` for at most `wall` seconds."""
        ...
        return reply, cost_in_dollars, reason_if_there_is_no_reply

channel = ChannelSpec("custom", "my-model")
```

The evidence is in `cwd / "context"`. The session edits the harness in
`context/harness/` there, so your agent needs to be able to read and write files in
`cwd`. Retries, the cache and the audit trail stay with `Proposer`.

## How a harness gets into a run

Set `install_mode="custom"` in your `BenchSpec` if `adapter.execute` puts the harness in
place by itself. It gets the folder with the harness, or `None` for the original one.

## Work without a grader

A benchmark's grader must not leak into the evidence, so the loop stops if it finds the
words of one. In a project of your own nobody grades, and its files can hold such words
for other reasons. Set `graded=False` in the `BenchSpec` to leave this check out.

Without a grader, nothing corrects a wrong rule either. Switch on
[rule proofs](EXPERIMENTS.md#rule-proofs): every new rule then has to quote its source in
the project.

## Run it

```python
from harness2.core import schedule

result = schedule.run_domain(
    "my-project",
    adapter.tasks(),
    1,
    adapter=adapter,
    prop=MyProposer(channel, audit_dir=folder / "audit"),
    runs_root=folder / "runs",
    library_root=folder / "library",
    modes=("agg",),
)
```

The adopted harness is in `runs/<name>-<agent>-agg1/<task>/harnesses/agg1/`, where `name`
is that of the `BenchSpec` and `agent` that of the substrate. With rule proofs on,
`plain/agg1/` holds it without the proofs. The same call again goes on with what is
unfinished, as long as `adapter.execute` recognises finished runs; `core.runmark` helps
with that.
