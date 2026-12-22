.DEFAULT_GOAL := help

UV ?= uv
UV_PYTHON ?=
PYTHON ?= python3
PACKAGE ?= population_exposure
PACKAGE_DIST ?=
COVERAGE_FAIL_UNDER ?= 80
TEST_ARGS ?=
# uv stops with "No environment file found" when UV_ENV_FILE names a file that
# does not exist (common in a fresh worktree). Skip dotenv loading only when the
# file uv would read is missing; a file that exists is always used.
ENV_FILE := $(or $(UV_ENV_FILE),.env)
# Escape spaces so wildcard treats a path with spaces as one filename.
EMPTY :=
SPACE := $(EMPTY) $(EMPTY)
ENV_FILE_ESCAPED := $(subst $(SPACE),\$(SPACE),$(ENV_FILE))
RUN = $(if $(UV_PYTHON),UV_PYTHON=$(UV_PYTHON)) $(UV) run $(if $(wildcard $(ENV_FILE_ESCAPED)),,--no-env-file)
RUN_DOCS = $(RUN) --group docs

.PHONY: all help bootstrap link-skills prune-worktrees run install install-all install-dev install-test install-docs notebooks check verify diff-check lint format-check format fix type-check dependency-check workflow-check suppression-check manifest-check test test-serial release-check release-check-all minimum-dependency-check coverage build package-check package-verify docs docs-check linkcheck build-docs serve-docs hooks clean

help: ## Show available commands
	@awk 'BEGIN {FS = ":.*## "}; /^[a-zA-Z0-9_-]+:.*## / {printf "%-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

bootstrap: ## Prepare this checkout and install locked dependencies
	$(PYTHON) scripts/worktree_bootstrap.py --uv "$(UV)"
	$(MAKE) link-skills

link-skills: ## Link .claude/skills to .github/skills so Claude Code finds the project skills
	@if [ -e .claude/skills ] && [ ! -L .claude/skills ]; then \
		echo ".claude/skills is a real folder, not a link. Move it aside first (keep any skills you wrote there), then run make link-skills again." >&2; \
		exit 1; \
	fi
	mkdir -p .claude
	ln -sfn ../.github/skills .claude/skills

prune-worktrees: ## List finished worktrees that are safe to remove (ARGS=--apply removes them)
	$(PYTHON) scripts/worktree_prune.py $(ARGS)

run: ## Run any command in the project environment, for example: make run ARGS="pytest -x"
	$(RUN) $(ARGS)

install: install-all ## Install all development dependencies

install-all: ## Install every optional dependency group
	$(UV) sync --all-groups --locked

install-dev: ## Install dependencies for static checks
	$(UV) sync --group dev --locked

install-test: ## Install dependencies for tests
	$(UV) sync --group test --locked $(if $(UV_PYTHON),--python $(UV_PYTHON))

install-docs: ## Install dependencies for documentation
	$(UV) sync --group docs --locked $(if $(UV_PYTHON),--python $(UV_PYTHON))

notebooks: ## Launch JupyterLab with a generated token for assistant collaboration
	@token="$${JUPYTER_TOKEN:-$$(openssl rand -hex 24)}"; \
	if [ -z "$$token" ]; then echo "Could not generate a Jupyter token; set JUPYTER_TOKEN or install openssl." >&2; exit 1; fi; \
	echo "JUPYTER_TOKEN=$$token"; \
	JUPYTER_TOKEN="$$token" $(RUN) --group notebooks jupyter lab --port 8888 --IdentityProvider.token "$$token"

all: verify ## Run the complete verification suite

check: diff-check lint format-check type-check dependency-check workflow-check suppression-check ## Run fast, non-mutating code checks

verify: check coverage manifest-check build package-check docs-check ## Run all local CI checks

diff-check: ## Check the diff for whitespace errors
	git diff --check

lint: ## Check code with Ruff
	$(RUN) ruff check

format-check: ## Check formatting with Ruff
	$(RUN) ruff format --check

format: ## Format code with Ruff
	$(RUN) ruff format

fix: ## Apply Ruff lint fixes and formatting
	$(RUN) ruff check --fix
	$(RUN) ruff format

type-check: ## Check static types with ty
	$(RUN) ty check

dependency-check: ## Check dependency declarations with Deptry
	$(RUN) deptry .

workflow-check: ## Audit GitHub Actions workflows with Zizmor
	$(RUN) zizmor .github/workflows

suppression-check: ## Fail if lint or type-check suppressions grew past the baseline
	$(RUN) python scripts/check_suppression_inventory.py

manifest-check: ## Check source distribution contents
	$(RUN) check-manifest

test: ## Run tests serially
	$(RUN) pytest $(TEST_ARGS)

test-serial: test ## Run tests without parallel workers

release-check: ## Check world and US population totals in the seven release files (CACHE=folder of downloads)
	@test -n "$(CACHE)" || { echo "Set CACHE to a cache folder of downloaded files, for example make release-check CACHE=~/population-cache" >&2; exit 1; }
	POPULATION_EXPOSURE_RELEASE_CACHE="$(CACHE)" $(RUN) pytest -m "not live" tests/test_release_population.py --timeout=1800

release-check-all: ## Check every recorded file, for example after recording new years (CACHE=folder of downloads)
	@test -n "$(CACHE)" || { echo "Set CACHE to a cache folder of downloaded files, for example make release-check-all CACHE=~/population-cache" >&2; exit 1; }
	POPULATION_EXPOSURE_RELEASE_ALL=1 POPULATION_EXPOSURE_RELEASE_CACHE="$(CACHE)" $(RUN) pytest -m "not live" tests/test_release_population.py --timeout=1800

minimum-dependency-check: ## Run tests with the lowest compatible direct dependencies
	@set -eu; \
	temp_dir=$$(mktemp -d); trap 'rm -rf "$$temp_dir"' EXIT; \
	python_version="$(if $(UV_PYTHON),$(UV_PYTHON),3.12)"; \
	$(UV) venv --python "$$python_version" "$$temp_dir/venv"; \
	$(UV) pip install --python "$$temp_dir/venv/bin/python" --resolution lowest-direct --editable .; \
	$(UV) pip install --python "$$temp_dir/venv/bin/python" --group test --resolution highest; \
	$(UV) pip check --python "$$temp_dir/venv/bin/python"; \
	"$$temp_dir/venv/bin/python" -m pytest $(TEST_ARGS)

coverage: ## Enforce coverage for PACKAGE
	$(RUN) pytest $(TEST_ARGS) --cov="$(PACKAGE)" --cov-branch --cov-report=term-missing:skip-covered --cov-fail-under="$(COVERAGE_FAIL_UNDER)"

build: ## Build source and wheel distributions
	rm -rf dist
	$(UV) build --sdist --wheel
	$(RUN) twine check dist/*

package-check: ## Build, install, and import PACKAGE in an isolated environment
	@set -eu; \
	temp_dir=$$(mktemp -d); trap 'rm -rf "$$temp_dir"' EXIT; \
	if [ -n "$(PACKAGE_DIST)" ]; then \
		set -- "$(PACKAGE_DIST)"/*.whl; \
	else \
		$(UV) build --wheel --out-dir "$$temp_dir/dist"; \
		set -- "$$temp_dir"/dist/*.whl; \
	fi; \
	$(RUN) check-wheel-contents "$$@"; \
	$(UV) venv --no-project "$$temp_dir/venv"; \
	$(UV) pip install --python "$$temp_dir/venv/bin/python" "$$@"; \
	cd "$$temp_dir"; \
	"$$temp_dir/venv/bin/python" -I -c 'import importlib; importlib.import_module("$(PACKAGE)")'; \
	"$$temp_dir/venv/bin/python" -I "$(CURDIR)/examples/vector.py" >/dev/null; \
	"$$temp_dir/venv/bin/python" -I "$(CURDIR)/examples/raster.py" >/dev/null

package-verify: package-check coverage ## Run package import and coverage checks

docs: ## Build HTML documentation
	$(RUN_DOCS) sphinx-build -M html docs docs/_build

docs-check: ## Build documentation and fail on warnings
	$(RUN_DOCS) sphinx-build -M html docs docs/_build -W --keep-going -E

linkcheck: ## Check documentation links and fail on warnings
	$(RUN_DOCS) sphinx-build -M linkcheck docs docs/_build -W --keep-going

build-docs: docs ## Build HTML documentation

serve-docs: ## Serve documentation with live reload
	$(RUN_DOCS) sphinx-autobuild -b html docs docs/_build/html

hooks: ## Run all pre-commit hooks (may modify files)
	$(RUN) pre-commit run --all-files

clean: ## Remove generated files and caches
	rm -rf build dist docs/_build .coverage htmlcov .pytest_cache .ruff_cache .ty
	find . -maxdepth 1 -type d -name "*.egg-info" -prune -exec rm -rf {} +
	find . -path ./.venv -prune -o -type d -name __pycache__ -prune -exec rm -rf {} +
