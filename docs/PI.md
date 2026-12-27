# Tasks in your own project

`harness2-task` gives one task to the coding agent
[Pi](https://github.com/earendil-works/pi) and has the change reviewed by a second
session, which repairs what it finds. It is separate from the benchmarks: no
harness is refined, and nothing is graded.

```bash
harness2-task --project ~/src/app --task "Add a --json option to the list command"
```

1. The command copies the project. Pi does the task on the copy.
2. A second session gets your request and the change, but not what the first
   session says about it. It lists every demand, tries each one out, and repairs
   what does not fit, each time with a test.
3. You get a patch and the command that applies it. Your project itself is only
   read.

Each session has 50 minutes and 100 turns at most. If the first one hits a limit,
the second goes on from there. Expect the review to take about as long as the
change itself: in the trial below it took 7 to 32 minutes.

## What you need

Pi runs in a container that reaches nothing but the model. This is the job of
[pi-agent-test-env](https://github.com/Denissvgn/pi-agent-test-env) ("the lab"), a
separate project that needs Docker and an OpenAI-compatible model server. Set it
up as its `SKILL.md` describes, until its `smoke` command passes. Then put these
settings into `.env` or your shell; only the first one is required:

| Setting | Meaning |
|---|---|
| `HARNESS2_PI_LAB` | Folder of the lab: the one with `scripts/pi_lab.py`, or the checkout around it |
| `HARNESS2_PI_SESSION` | A lab session with a confirmed environment (`pi_lab.py env new-session`, then `env confirm`); defaults to the lab's own `PI_LAB_SESSION` |
| `HARNESS2_PI_IMAGE` | The image with Pi; defaults to the lab's own default |

The model's key stays in the lab's key store. Unlike the benchmarks, this command
also runs on macOS.

## Options

| Option | Behavior |
|---|---|
| `--task TEXT` or `--task-file FILE` | What Pi is to do |
| `--project FOLDER` | Your project; the current folder by default |
| `--rules FILE` | A page with the rules of the project, shown to both sessions. By default this is the `AGENTS.md` or `CLAUDE.md` of the project |
| `--check COMMAND` | A shell command that has to pass after each session. It runs in the project, without network, and Pi is told about it. Repeatable |
| `--minutes N` | Limit for each session, up to 60 |
| `--no-review` | Leave out the second session |
| `--output FOLDER` | A new folder for all files; `runs/tasks/<time>-<project>` by default |
| `--resume FOLDER` | Go on with an interrupted task. What is finished is not repeated |

If the lab or the model server breaks a session off, it is repeated up to twice.
The exit status is 0 if the last session finished and all checks passed. On a Mac,
put `caffeinate -i` in front of the command to keep the computer awake.

The review takes the words of your request literally, so it pays to write down
every case you care about: defaults, messages, exit codes, and what must stay as
it is. A page of project rules is worth its time too: how to run the tests, which
files to update together, and where new things belong.

## Results

The last lines of the output name everything that matters. The task folder holds
more, and you can delete it when you no longer need it:

| File | Content |
|---|---|
| `change.patch` | The whole change, for `git apply` |
| `first/report.md`, `review/report.md` | What each session says it did |
| `first/change.patch`, `review/change.patch` | What each session changed |
| `first/project/`, `review/project/` | The project after each session |
| `first/steps.jsonl`, `review/steps.jsonl` | Every message and tool call of each session |
| `summary.json` | Limits reached, checks, changed files, and what was left out |

Pi does not see everything. In a Git checkout, the copy holds what Git does not
ignore, including changes you have not committed. It never holds files that often
contain secrets (such as `.env*`, `*.pem` and `*.key`), links, or repositories
inside the project. The output lists what was left out. Tests that need such files,
or packages that are not in the image, cannot run there. New files that Git ignores
are not in the patch.

## What the review is worth

It was tried with one model, Qwen-4 (35B), on ten changes: five past changes of
one project with 150 to 430 lines of code each, two tries per change. Both
sessions got a page of project rules. Hidden checks and the project's own tests
decided whether a change was right.

| | Before the review | After it |
|---|---|---|
| Changes that pass everything | 5 of 10 | 8 of 10 |
| Failed checks | 5 of 214 | 2 of 214 |
| Time | 171 minutes | 155 minutes more |

No check that passed before the review failed after it. In two cases the review
found nothing and changed nothing.

Its verdict is still no proof. Close reading and further tests found 27 rarer
mistakes in these changes, and 22 of them were left after the review, for example
lost data on a full disk. The reviewer is the same model, so it can misread your
request in the same way twice. Ten changes are also few: a result like this one
comes up by chance in one of eight comparisons.

The instruction for the review is in
[`harness2/pi_task.py`](../harness2/pi_task.py). Apart from the practical notes at
its end, it is the one from this trial. It asks the second session to try things
out instead of reading code: "For every demand, also try the input that a
colleague in a hurry would not have thought of."
