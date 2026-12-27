# Experiment guide

Complete [setup](SETUP.md) and choose a [benchmark](BENCHMARKS.md) first. This
guide covers recursion budgets, task selection, reproducibility, and evaluation.

## Recursion modes

Both modes start with `k` reference executions of the same base harness, or with
two when `k` is 1 and [rule proofs](#rule-proofs) are on.

- **Parallel recursion** proposes and probes `k` general (invariant) candidates
  and `k` domain-specific candidates. Each of `k` independent compositions uses
  the full candidate pool and execution evidence to produce a refined harness.
- **Sequential recursion** runs `k` Propose–Probe–Compose steps, carrying the
  refined harness and accumulated execution evidence into the next step.

After adoption, reflection stores the adopted harness and evidence-supported
lessons in a per-domain library. Tasks within a domain run in order and read
only earlier entries; different domains can run concurrently. Libraries are
separated by benchmark, executor, mode, budget, and seed.

| Option | Behavior |
|---|---|
| `--k 1` | One Propose–Probe–Compose step, followed by reflection after adoption |
| `--k K --mode parallel` | Explore `K` candidates per scope and produce `K` compositions |
| `--k K --mode sequential` | Refine the harness through `K` successive steps |
| `--workers N` | Run `N` domains concurrently; tasks within each domain stay ordered |
| `--substrate cx` | Use Codex instead of the default OpenCode executor |
| `--seed N` | Shuffle the task stream reproducibly; does not control model sampling |

Use the same benchmark, executor, subset, `k`, mode, and seed for refinement,
judging, and reporting. For example:

```bash
export HARNESS2_RUNS_DIR=runs/lab-sequential-k3
harness2 --bench lab --k 3 --mode sequential \
  --only-domains antitrust-competition --max-tasks 1
harness2-judge --bench lab --k 3 --mode sequential
harness2-report --bench lab --k 3 --mode sequential
```

Use a separate output root when changing the budget or mode to keep experiments
easy to distinguish.

## Task selection and cost

Model-backed runs incur API costs for executor rollouts and improvement stages.
The full LAB task stream contains 1,143 tasks. Start with a small selection and
review model pricing before launching a full run.

- `--only-domains` restricts the run to the named domains.
- `--max-tasks` caps tasks **per domain**, not across the whole run.
- `--dry-run` previews selected tasks and available domains without model calls.

Each benchmark also has a script that runs checks, refinement, judging, and
reporting in sequence. Set `SUBSTRATE`, `K`, `MODE`, and, for WorkBuddy,
`SUBSET`; additional arguments are passed to the refinement command:

```bash
bash scripts/run_lab.sh --only-domains antitrust-competition --max-tasks 1
SUBSTRATE=cx K=3 MODE=sequential bash scripts/run_jobbench.sh --max-tasks 1
SUBSET=web bash scripts/run_workbuddy.sh --max-tasks 1
```

## Reproducibility

When comparing budgets or modes, keep task selection, executor, improver, judge,
and web access fixed. Use a distinct `HARNESS2_RUNS_DIR` when changing models or
task selection; the saved configuration prevents incompatible resumes.

JobBench's dataset is resolved at download time rather than pinned to a commit.
Setup records the downloaded Hugging Face revision in
`dependencies/job-bench-eval/dataset/main/.harness2-download.json`. Report that
revision alongside JobBench results.

### Task partitions

To create a reproducible, domain-stratified partition of the installed tasks:

```bash
python scripts/split_tasks.py --bench lab --seed 42 --output splits/lab.json
harness2 --bench lab --split-file splits/lab.json --split test --mode parallel
```

The default train fraction is 0.5. Generated partitions are local files, not
release assets, and the script refuses to overwrite an existing file.

## Baseline evaluation

`harness2-judge --bases` scores a run namespace's reference executions, writing
`base_judged.json` beside `judged.json` for the base-harness comparison.
`harness2-report` covers the refined harness only.

## Web access

All three benchmarks are public, and JobBench publishes each task's
`RUBRICS.json` on Hugging Face. An executor with network access can therefore
retrieve grading criteria. In a validation run of this release, a Codex rollout
on JobBench downloaded its task's rubric without being instructed to.

The release does not restrict network access. After setup, block the following
hosts for the executor to reduce access to benchmark data and grading criteria:

- `huggingface.co`, `hf.co`, and `*.hf.co`
- `github.com` and `raw.githubusercontent.com`, for benchmark repositories

Setup itself needs these hosts to download dependencies and data. Codex runs
with its sandbox disabled, so apply restrictions at the network level, such as
an egress firewall or DNS policy on the executor host, rather than relying on a
tool setting. Report the restrictions used alongside results.

## Library evidence

After each task, a reflection describes what every harness edit did and may add
a lesson to the library, which every later task in the domain reads. Set
`HARNESS2_LIBRARY_EVIDENCE` to check what it cites against the files of the runs.
The check compares files and makes no model call.

| Level | Effect |
|---|---|
| `off` | No check (default) |
| `record` | Writes `evidence_check.json` into each reflection folder; models read the same as with `off` |
| `flag` | Also puts a warning on a library entry when the run files contradict its evidence |
| `guide` | Also gives the reflection a table of which run had which edit, and asks it to quote the runs |

A claim that an edit helped or hurt is contradicted only when no run it lists
had that edit, or when nobody wrote the component it names. The library entry
then says which runs did have the edit. The lesson itself gets a warning, also in
the library's index, only when every claim it may rest on is contradicted.
Anything less clear is recorded but not shown to a model.

The check confirms that a citation is right, not that the lesson is: a real quote
with a wrong conclusion passes. The quotes that `guide` asks for stay in the
reflection folder. The library leaves them out, with any text between a quote and
the next field.

### Check existing runs

`harness2-evidence` applies the same check to any output folder, including runs
made with `off`. It changes nothing, so it shows which warnings `flag` would have
given before you use it:

```bash
harness2-evidence runs/lab
harness2-evidence runs/lab --json > evidence.json
```

| Line | Meaning |
|---|---|
| `reflections` | How many left a lesson, only rows about the edits, or nothing |
| `lessons` | `supported` if a checked quote backs every claim it rests on, `contradicted` if none of them can be right, otherwise an `inference` |
| `edits` | The verdicts the reflections gave |
| `evidence` | Whether the run files back each verdict; only `guide` asks for the quotes that can verify one |

In the JSON, `rows` holds what a reflection wrote about each edit, with short
codes under `why`, and `edits` holds what comparing the harnesses found.

### Choose a level

Read the warnings for your existing runs first, and use `flag` if they are
right. `guide` changes what the reflection reads, so compare it with `off` on
the same tasks, models, and seed, with several tasks per domain: a lesson can
only help later tasks. `off` and `record` can alternate in one output root;
`flag` and `guide` each need their own `HARNESS2_RUNS_DIR`.

## Rule proofs

Runs follow the rules in a harness without checking them. If the reference
executions all assume the same wrong thing, it can end up as a rule. With
`HARNESS2_RULE_PROOFS=on`, every rule that an improver adds or changes needs a
proof, which is a comment behind the rule:

```markdown
- `make check` also builds the docs. <!-- proof: Makefile | check: lint test docs -->
```

1. The improver quotes a file of the project, which is the task's source
   material. For a rule about how to work, it quotes what tools returned in two
   reference executions instead.
2. Code looks the quotes up. What a run thought or reported does not count, and a
   rule that names a part of the project needs a quote from the project.
3. A second reader judges whether the project supports the rule. It is a session
   of the improver model that sees the quoted places, but neither the runs nor
   the improver's reasons. A rule that leaves a part of the project out passes
   only with the words in which the project forbids changes there.
4. A rule that fails is sent back once. After that it is removed, or gets its old
   text back if it was a changed rule of the base harness.

The stored harness keeps the proofs, so you can look up where a rule comes from.
Runs get it without them. `summary.json` lists each refused rule with the reason,
and `_audit/` holds the second reader's questions and answers.

Not checked are scripts, hooks, plugins, the frontmatter of a skill, and lines
that only say when to use a skill, sub-agent or script. Quotes must come from
text files. The lesson for the library is not checked either. The session that
writes it gets the list of refused rules and is told not to advise them.

### When to use it

Rule proofs are made for tasks whose source material is a software project. The
three benchmarks supply other material, and neither that nor tool output proves
professional knowledge. Expect many domain-specific rules to be removed there;
this has not been tried.

Rule proofs have been tried on one task, twice. Both times they kept a wrong rule
out of the harness that had been adopted without them. The code written with
these harnesses was not better, and the improvement stages took several times as
long. Compare `on` with `off` on your own tasks before you rely on it. Each
setting needs its own `HARNESS2_RUNS_DIR`.

## Results and resume

The default output roots are `runs/lab/`, `runs/jb/`, and
`runs/wb/<subset>/`. They contain task summaries, execution artifacts, adopted
harnesses, reflection notes, and graded results.

Repeat the same command to resume. Failed evaluations remain unscored rather
than being counted as zero. Use a new `HARNESS2_RUNS_DIR` when changing models or
task selection.

Refinement, judging, and reporting use `harness2`, `harness2-judge`, and
`harness2-report`; each supports `--help`.
