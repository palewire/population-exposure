# Agent guide

## Scope

This repository provides a small pandas-first library for assigning population
values to footprint rows, vector features, and raster cells. Keep runtime
dependencies limited to the current assignment stack plus narrowly justified
catalog support.

Do not add command-line tools, coordinate conversion beyond assignment,
parallel processing, plugins, or compatibility layers without a clear project
decision.

## Downloading LandScan

`populations.download()` fills in ORNL's LandScan form with an email address,
a primary use and a sector. When you write or run code that downloads
LandScan for someone, ask them for those three answers and pass them as
`landscan_email`, `landscan_primary_use` and `landscan_sector`. Do not rely
on the maintainer's default address, and do not make one up. Tests must never
send the form: replace `_landscan._open_url` as the existing tests do.

## Development

Use the `src/population_exposure/` package layout. Keep the public API limited
to the symbols exported from `population_exposure.__init__`.

```sh
make bootstrap
make check
make test
make verify
```

Add tests for behavior changes, including property tests when they express a
general rule more clearly than examples. Keep documentation and
`CHANGELOG.md` aligned with public behavior.

Use Ruff for linting and formatting, ty for static type checks, and uv for
dependency management. Do not commit build output, virtual environments,
environment files, credentials, or agent scratch files.

Never publish a package, create a tag, or create a GitHub Release without
explicit human approval.

Immediately after opening every pull request, request a GitHub Copilot code
review. Address every review comment in its thread, resolve each answered
thread, and fix all CI failures before reporting completion.

### Bootstrap is safe to re-run

`make bootstrap` is safe to run again at any time: it keeps existing
`.env.worktree` settings and installs only what the lock file lists. Every step
it runs today is required, so a failure stops it. If you add an optional step
(browsers, language servers), run it last, print a clear note when it fails, and
carry on.

### Missing `.env` file

If your shell sets `UV_ENV_FILE=.env` but a fresh worktree has no `.env`, plain
`uv run` stops with "No environment file found". The `make` targets handle this:
they add `--no-env-file` only when the file uv would read is missing, so a file
you chose, such as `UV_ENV_FILE=.env.local`, is still used when it exists. For
other commands, use `make run ARGS="..."`. Never create or copy a `.env` just to
silence the error.

### Lint and type suppressions

`make check` includes `make suppression-check`. It lists every `# noqa`,
`# ty: ignore[...]` and `# type: ignore` comment in the Python files and
compares the list with `scripts/suppression_baseline.json`. It fails when a
suppression is new, or when the baseline lists one that is gone. It never
writes the baseline.

Never add a suppression just to make a check pass. Fix the code first. If a
suppression is truly needed, name the rule and write the reason after it, for
example `# noqa: S603 - fixed argument list`.

To remove entries after cleaning up, run
`uv run python scripts/check_suppression_inventory.py --write-baseline`.
To approve a new suppression, first get a reviewer to agree. Then run
`uv run python scripts/check_suppression_inventory.py --write-baseline --allow-growth`
and commit the baseline in the same pull request, so the diff shows the new
entry.

### Agent skills

Skills are short instruction files that an assistant loads for a particular
job. They live in `.github/skills/<name>/SKILL.md`, and this project has
two: `code-review` and `work-safely`. Run `make link-skills` (also part
of `make bootstrap`) to link `.claude/skills` to that folder so Claude Code
finds them. It is safe to re-run, and it refuses to replace a real
`.claude/skills` folder.

To add a skill, create `.github/skills/<name>/SKILL.md` that starts with a
front matter block holding `name` (the same as the folder name) and
`description` (what it does and when to use it), then plain-language steps.
`tests/test_skills.py` checks this layout, and the Validate agent skills
workflow runs `gh skill publish .github/skills --dry-run`, which publishes
nothing.

## Worktrees and Parallel Agents

Start new work from the remote copy of `main`. Fetch first, then branch from
`origin/main`, then set up the new worktree:

```sh
git fetch origin main
git worktree add -b my-branch ../my-repo-my-branch origin/main
cd ../my-repo-my-branch
make bootstrap
```

Never branch from local `main`. It goes stale quickly in any repository where
bots or several people merge all day, and a branch cut from it carries old code.

- Edit only the current checkout. Never modify the primary checkout or sibling
  worktrees.
- Avoid broad clean, reset, or delete operations. Do not stop services that may
  be shared with another checkout or agent.
- Do not run `git stash`, `git reset`, `git clean`, or `git checkout -- .` in a
  checkout that another session may be using. The stash list is shared by every
  worktree of a repository, so one agent stashing and popping can briefly
  remove everyone else's uncommitted edits. To set work aside, make a temporary
  WIP commit on your own branch.
- Edit files with the editor tools, not `sed -i`. On macOS, `sed -i` leaves
  backup files such as `file.py-E`. They show up as stray untracked files and
  can break packaging tests. For find-and-replace in a shell, use a tool such
  as `sd`, or a short Python script.
- Give each agent its own worktree.
- When you split work between agents, give each one a list of files it may
  change. Tell it to leave everything else alone, and to stop and report, not
  fix, anything outside its list.
- Agents that share one checkout must not commit. The coordinating session
  runs the checks and makes the commits. Agents that each have their own
  worktree commit on their own branch but do not push. The coordinating session
  brings the branches together (rebase them one on another, or cherry-pick),
  runs `make check` and the full tests on the combined result, and only then
  pushes.
- Coordinate ownership of conflict-prone files such as lockfiles, schemas,
  migrations, snapshots, and generated artifacts.
- Serialize or stack changes that update state which cannot be merged safely.
- Never hand-edit files declared as generated; use their generator.
- Give each worktree its own cache folder and similar resources when tests use
  them, so two checkouts never write to the same place.

### Finish and clean up

After a pull request merges, remove its worktree and local branch.
`make prune-worktrees` lists what is safe to remove; add `ARGS=--apply` to
remove those, one question at a time. Keep only a handful of worktrees open at
once (about five), because each is a full copy with its own installed packages.
Never delete a worktree that has uncommitted or unpushed work.

## Changelog

For user-facing behavior, compatibility, or security changes, add a concise
entry under the appropriate `Unreleased` category in `CHANGELOG.md`. Do not
add entries for internal-only changes. Maintainers move entries into versioned
release sections.

## Releases

Follow `RELEASING.md` for the full checklist. The routine order is: merge the
approved release PR, confirm the exact version tag resolves to its merge
commit, obtain explicit approval for the package upload (which starts when a GitHub
Release is published), then create a public GitHub Release from that existing
tag with concise changelog-based notes. Verify that the release is neither a draft nor a
prerelease and that its tag still resolves to the expected commit. Agents may
prepare release notes and validate a release, but must not create tags,
releases, documentation deployments, or package publications without explicit
human approval.

## Change Guidelines

- Write Google-style docstrings for every function, including private ones.
  Ruff checks the style and requires `Returns` and `Raises` sections when the
  code returns or raises. Also list every argument under `Args` and add an
  `Examples` section. Ruff cannot require `Examples`, but pytest runs them as
  doctests (it searches `src/`), so write them to pass. Mark ones that need
  data files or a network connection with `# doctest: +SKIP`.

## Notebooks

The example notebooks live in `notebooks/`. Each one is paired with a `.py` twin
by Jupytext (`notebooks/jupytext.toml`), so reviewers read the twin. They show
the package on a real event and end in a chart that can go in the docs or on
social media.

- **Run locally, not in CI.** The notebooks read footprint files and population
  rasters from the local cache, which are too big to commit. CI never runs
  them. Run one top to bottom (restart the kernel first) before you commit.
- **Do not commit footprint data or population rasters.** Commit the notebook,
  its `.py` twin and the finished charts in `notebooks/charts/`.
- **One shared chart style.** Call `style.apply()` first and save charts with
  `style.save(chart, name)`, which writes an interactive `.html` page and a
  `.png`. Keep it plain: grey text, light grid lines, one orange accent.
- **Install through the lock file.** Packages come from the `notebooks`
  dependency group and `uv.lock`. Never `%pip install` in a cell.
- **Never print credentials.** Read paths and keys from the environment.

Start JupyterLab with `make notebooks`. It prints a token; never commit it.
Open a notebook in JupyterLab before an assistant edits it, and edit it through
the Jupyter tools, not by writing the `.ipynb` file directly. After editing a
twin, run `uv run --group notebooks jupytext --sync <notebook>.ipynb`.
