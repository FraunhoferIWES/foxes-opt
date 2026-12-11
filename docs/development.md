# FOXES Optimization Development Guide

## Purpose

This guide collects repeatable repository workflows for human contributors and
coding agents. [AGENTS.md](../AGENTS.md) remains the policy source;
[architecture](architecture.md) explains runtime ownership and contracts; and
[naming conventions](naming-conventions.md) defines FOXES Optimization, FOXES,
and iwopy vocabulary, types, arrays, and identifiers.
[Docstring conventions](docstrings.md) define the public Python documentation
contract.

Prefer a focused check that can disprove the current change before running a
broad suite. When code files change, finish with the full test suite. Every
development change finishes with repository-wide pre-commit, current docstrings
and FOXES Optimization documentation, and an entry in the final current-version
changelog section.

## Forward-Only Development

FOXES Optimization development is strictly forward-looking by default under
[ADR-0001](adr/0001-forward-only-development.md). Implement the target contract
directly, update all maintained callers, and remove superseded code, tests,
examples, aliases, formats, fallback behavior, and documentation in the same
change.

Do not add a compatibility shim, deprecation branch, dual input format, or other
legacy path for convenience. A legacy exception requires explicit user
authorization, a bounded scope, and an ADR with an objective removal condition.
Identifying downstream impact remains mandatory; preserving the old contract
does not.

This policy governs changes from ADR-0001 onward. It does not require unrelated
historical compatibility code to be removed during an otherwise focused task.

## Environment And Dependencies

FOXES Optimization supports Python 3.10 through 3.14. Keep production syntax
compatible with 3.10 even when developing on a newer interpreter.

### Developer-Owned Environment Setup

The developer creates and maintains the default uv environment. During routine
development, always execute project commands with `uv run --no-sync`. Never use
bare `uv run`, run `uv sync`, or install or uninstall packages. If dependencies
are missing or stale, ask the developer to re-sync the environment.

The developer-owned default setup is based on these commands:

```console
uv sync --extra dev --extra test --upgrade
uv pip uninstall foxes iwopy
uv pip install -e <path to foxes>[test,dev,mpi,shp] --upgrade
uv pip install -e <path to iwopy>[opt] --upgrade
```

These setup commands are for the developer, not coding agents or routine
development. The editable FOXES and iwopy installs are intentional; mandatory
`--no-sync` prevents an ordinary command from replacing them through implicit
dependency resolution. CI owns its isolated environment separately and may
synchronize it in workflow jobs.

The runtime requires FOXES >=1.10.3 and iwopy >=1.0.0. FOXES 1.10.3 fixes
the Downwind rotor refresh crash in `PopulationStates` during vectorized wake
steering. Use the repeated population and YAML tests to verify newer FOXES
releases. FOXES retains the corrected tqdm security floor and supplies
constructor-defined output models under `foxes.models.outputs`, executed
through `algo.calc_outputs`. Optimization problems request `farm_results_all`
by default so optimized quantities such as `FV.YAWM` remain available.
Pipeline calculations explicitly collect capacity, efficiency and annual-yield
metrics before aggregating their tables.
Wake-growth model-book names use `k1_<value>` or `ambk1_<value>` for TI
multipliers, not the removed `ka` names. See
[ADR-0009](adr/0009-foxes-1-10-output-contract.md).
The iwopy matrix derivative APIs are
`get_jacobian()` and `calc_jacobian()`, returning SciPy CSR matrices; optimizer
factories use backend `family` and algorithm `optimizer` selectors with flat
parameters. Updating this dependency floor does not authorize environment setup.
Maintained examples and notebooks import `iwopy.create_optimizer` rather than
backend optimizer classes. Configuration tests enforce factory-only construction
and explicit backend, algorithm, and problem selection in those workflows.
Use canonical `max_iterations` and `max_evaluations` where supported; keep
native convergence controls and population/batch units distinct. Source guards
reject superseded limit keywords in maintained factory calls, and YAML tests
cover unsupported limits. See
[ADR-0006](adr/0006-shared-optimizer-controls.md).

The dependency sets in `pyproject.toml` are optional extras, not uv dependency
groups. Install them with `--extra`; `--dev` does not select the `dev` extra.

| Dependency set | Use |
|---|---|
| Main dependencies | FOXES, iwopy, pymoo, pygmo, xarray, and NetCDF runtime support |
| `test` | pytest, notebook execution, pre-commit, and mypy |
| `dev` | contributor hooks, mypy, object-size inspection, and Jupyter |
| `doc` | Sphinx, AutoAPI, Napoleon, Immaterial, MyST-NB, and documentation notebooks |

Put a new dependency in the narrowest justified set. An import required by base
`foxes_opt` belongs in main dependencies. A development, test, or documentation
tool belongs in its corresponding extra. `uv.lock` is currently ignored and is
not a repository source of dependency versions.

The v0.9.4 review raised the setuptools floor to 84.1.0 for builds and the
`doc` extra ([GHSA-xmj3-9gf7-h52w](https://github.com/advisories/GHSA-xmj3-9gf7-h52w)).
The `doc` extra requires `lxml_html_clean` 0.4.7 or newer
([GHSA-5gvf-7wqf-r4cv](https://github.com/advisories/GHSA-5gvf-7wqf-r4cv),
[GHSA-vfhw-gfwp-vxfj](https://github.com/advisories/GHSA-vfhw-gfwp-vxfj)).

## Finding The Owning Code

Start from the smallest behavior owner, then inspect one abstraction boundary
and the nearest tests.

| Change | Start in | Then inspect |
|---|---|---|
| Problem lifecycle or FOXES evaluation | `foxes_opt/core/` | iwopy base contract, concrete problems, and integrated layout tests |
| Farm-variable mapping | `foxes_opt/core/farm_vars_problem.py` | `OptFarmVars`, `tvar()` users, and objective/constraint consumers |
| Concrete problem formulation | `foxes_opt/problems/` | Core problem base, public exports, and corresponding examples/tests |
| Objective behavior or contraction | `foxes_opt/objectives/` | iwopy function contract, FOXES result dimensions, and focused objective tests |
| Boundary, spacing, or grouping rule | `foxes_opt/constraints/` | Geometry APIs, variable dependencies, derivatives, and focused constraint tests |
| Pipeline workflow | `foxes_opt/pipelines/` | Stage base contract, propagated results, examples, and `tests/pipelines/` |
| Optimizer callback | `foxes_opt/callbacks/` | iwopy callback lifecycle and callback output tests |
| YAML or CLI behavior | `foxes_opt/input/yaml/` | Constructor contracts, parameter-file docs, and YAML examples |
| Result conversion or writing | `foxes_opt/output/` | iwopy result shape, xarray schema, and output consumers |
| Public import | Owning package `__init__.py` | Root exports, AutoAPI output, examples, and import callers |

Useful searches include the class or function name, iwopy method name, `FC`
dimension, `FV` variable, objective/constraint component name, YAML key, and
pipeline data key. Search examples before changing constructors or class names;
they are often the clearest public call sites.

Do not treat `build/lib/foxes_opt/` as source. The maintained package is
`foxes_opt/`.

## Focused Validation

Run the narrowest applicable command first:

```console
# One behavior
uv run --no-sync pytest tests/path/test_module.py::test_behavior -q

# One test module or package area
uv run --no-sync pytest tests/path/test_module.py -q

# Production type checking, as configured in pyproject.toml
uv run --no-sync mypy foxes_opt

# Repository hooks on touched files
uv run --no-sync pre-commit run --files foxes_opt/path.py tests/test_module.py
```

Before closure, broaden to the repository gates:

```console
# Full Python test suite, required when code files changed
uv run --no-sync pytest tests

# Notebook execution used by CI
uv run --no-sync pytest --nbmake notebooks

# All formatting, linting, type, and file-hygiene hooks
uv run --no-sync pre-commit run --all-files
```

Pre-commit owns the configured Ruff and mypy invocations. A hook can modify a
file and still exit non-zero; inspect the diff and rerun it.

## Development Closure

A change is not complete until all closure evidence describes the final working
tree:

1. When code files changed, add or update tests for changed logic. Run the most
	discriminating focused tests first, then run
	`uv run --no-sync pytest tests`
	successfully. Documentation-only changes run their applicable link, render,
	version, or structure checks instead.
2. Run `uv run --no-sync pre-commit run --all-files` after the last edit. If a
	hook changes a file, inspect it and rerun the entire command.
3. Review every affected public Python API against
	[docstring conventions](docstrings.md). Update variables, component names,
	shapes, units, bounds, lifecycle, side effects, returns, errors, derivatives,
	and examples to match the final implementation.
4. Update `docs/architecture.md`, `docs/naming-conventions.md`, this guide,
	`docs/source/`, examples, ADRs, and any other FOXES Optimization information
	affected by the change. Do not knowingly leave stale prose, diagrams,
	commands, or contracts.
5. Read `project.version` from `pyproject.toml`. Confirm the final version
	section in `CHANGELOG.md` is exactly `## v<version>` and add a
	style-consistent entry for the change to that section.

Run notebook tests when notebooks change. A Sphinx build is not part of default
closure; use it as an explicit targeted check when requested or when rendered
Sphinx/AutoAPI output itself is under investigation. A documentation-only
change does not run the full runtime test suite, but it still runs applicable
documentation checks and all other closure gates.

## Test Structure

Repository-file inputs to pytest tests must come only from `foxes_opt/`,
`examples/`, `notebooks/`, or `tests/`. Tests may create and read temporary
outputs. Documentation, release metadata, CI configuration, and other repository
files are validated separately, not by runtime tests. The existing suite follows
this boundary. See [ADR-0008](adr/0008-test-file-dependency-boundary.md).

The test paths encode ownership:

| Area | Purpose |
|---|---|
| `tests/test_*.py` | Focused objectives, constraints, derivatives, callbacks, and shared behavior |
| `tests/00_layout_single_state/` | Integrated single-state layout optimization and problem reset behavior |
| `tests/pipelines/` | Layout pipelines, stage contracts, and deterministic subset behavior |
| `notebooks/` | Executable public workflows checked separately with nbmake |

Logic tests cover a successful path, a meaningful error path, and a relevant
edge case. For numerical code, assert values, shapes, component order,
population order, bounds, finite or NaN behavior, and tolerances as applicable.
Use deterministic synthetic arrays or explicitly public example data. Do not
use private site, customer, measurement, or research data as a fixture.

### Problems And Population Evaluation

Test one individual before testing a vectorized population. Population tests
compare `calc_population()` with stacked `calc_individual()` results and use at
least two candidates whose values expose ordering mistakes. For FOXES-backed
problems, include more than one state when the behavior reshapes population
states.

When problem application changes, test initialization requirements, repeated
evaluation, restoration of original states after population use, explicit and
default FOXES engine paths where affected, and both farm-only and point-result
behavior when supported.

### Objectives, Constraints, And Derivatives

Assert the number, names, order, bounds, and values of function components.
Selection tests must prove that a requested component subset remains in the
requested order.

Bound-certified spacing tests cover distant and approaching pairs, fixed
turbines, unequal rotor diameters, unbounded coordinates, state-dependent
positions, unsupported parameterizations, and refreshed local regions. Preserve
full pair metadata and values;
selection alone must not change component counts or feasibility semantics.
Current iwopy SLSQP evaluates all registered components. A caller using the
selection hook must enforce its coordinate boxes for the entire solve, not use
a current-distance cutoff or change in-solve constraint dimensions.

For analytical derivatives:

- compare with centered finite differences at differentiable points;
- cover fixed or unrelated variables through the dependency mask;
- verify selected components and variable order;
- assert CSR type and nonzero counts, including empty structural-zero storage;
- cover a non-differentiable or zero-distance error when the mathematics has
	one; and
- verify the documented numerical fallback signal, including `NaN`, where the
	iwopy contract uses it.

A derivative unit test does not replace an optimizer integration test when the
change affects iwopy's Jacobian assembly or backend behavior. Cover native dense
SLSQP rows and sparse `trust-constr` rows. Only small numerical expectations in
tests should call `toarray()`.

### Pipelines, Callbacks, And Files

Pipeline tests assert accepted `prev_results` forms, returned
`(success, results)`, stage order, determinism, and failure behavior. A failed
layout stage must preserve the documented incoming layout where required.

Callback and writer tests use temporary directories. Assert file naming,
step/evaluation semantics, schema, values, and overwrite behavior; avoid brittle
whole-image comparisons unless exact rendering is the behavior under test. For
plots, assert meaningful artists, coordinates, labels, limits, colors, or
returned objects.

`tests/test_optimization_history_callback.py` covers opt-in initial rows,
integer and float initial variables, selected objectives, undefined-value
errors, and unchanged defaults and restart append behavior.

## Examples And Notebooks

Examples and notebooks are public workflows, not scratch space. Keep their
commands and package imports current when an API changes. Run a changed example
directly with `uv run --no-sync python ...` and run a changed notebook through
nbmake:

```console
uv run --no-sync pytest --nbmake notebooks/path.ipynb
```

Use non-interactive plotting in automated checks and write generated files to a
temporary or documented result path. Examples must not depend on confidential
data, network access, or an undeclared local package checkout.

## Documentation

Public Python APIs follow [docstring conventions](docstrings.md). Types remain
in annotations; NumPy-style docstrings describe the optimization, scientific,
array, and runtime contract. Sphinx uses Napoleon and AutoAPI for package
references and MyST-NB for Markdown/notebook content.

The documentation shares FOXES's Fraunhofer IWES appearance. Maintained assets
live in `docs/source/_static/` and `docs/source/_templates/`; the token adapter
is `iwes-tokens.css`, loaded before `iwes.css`. When changing it, resolve token
references in `docs/fraunhofer-design/design-tokens.json` and compare every CSS
custom property with its source value outside pytest. Values marked
`needs-review` remain subject to design approval, including the monospaced
font stack, layout dimensions, hover/active colours, and feedback mappings.
Do not treat reuse from FOXES as approval or reduce the existing font sizes.
See [ADR-0010](adr/0010-foxes-documentation-alignment.md).
The stylesheet additionally wraps long API type names to keep optimization
references usable at narrow viewport widths.

When an explicit Sphinx rendering check is useful, use the prepared environment:

```console
uv run --no-sync sphinx-build -E -b html -D nb_execution_mode=auto docs/source docs/build/html
```

Notebook execution uses `auto`: notebooks with missing outputs execute, with a
300-second per-cell timeout, and execution errors fail the build. Sphinx
warnings remain visible but non-fatal by explicit project decision; do not use
`-W` as the documentation deployment gate.

For appearance-only checks, replace `-D nb_execution_mode=auto` with
`-D nb_execution_mode=off` to render saved
notebook output without running optimization workflows. Inspect the landing,
installation, API, and notebook pages at 320, 768, and 1280px, including search,
keyboard focus, navigation, and reduced motion.

Check external documentation links separately, without rerunning notebooks:

```console
uv run --no-sync sphinx-build -E -b linkcheck -D nb_execution_mode=off docs/source docs/build/linkcheck
```

Keep local links and anchors valid in the generated HTML as well. GitHub-rendered
Markdown anchors can produce false positives in external link checkers; link to
the guide itself when a section-specific URL is unnecessary rather than
ignoring HTTP errors.

If the documentation tools are unavailable, ask the developer to re-sync the
environment with the required documentation dependencies. Do not synchronize or
install them as part of the development task.

Open `docs/build/html/index.html` for local inspection. `docs/build/` and
`docs/source/_autoapi/` are generated output; do not edit or commit them as
source. The static assets and templates above are maintained source.

Update the relevant `docs/source/` page when public behavior, setup, a YAML
contract, output schema, or example changes. Keep parameter-file examples
runnable. The root `CHANGELOG.md` is the changelog source;
`docs/source/CHANGELOG.md` is a symlink to it.

Every development change adds a concise bullet to the final version section,
whose heading must match `project.version` from `pyproject.toml`. Preserve the
section's current category style and keep the full-changelog link current when
release metadata changes.
For an unreleased current version, use a clearly labelled comparison from the
previous release to `dev` rather than a nonexistent tag. After publishing the
version tag, replace the development comparison with the version-specific link.

## CI Parity

GitHub Actions runs tests and notebooks on every supported Python version,
currently 3.10 through 3.14. A local change that passes only on the newest
interpreter is not sufficient when syntax, typing, dependencies, or numerical
behavior can differ by version.

CI owns and synchronizes its isolated environment. Its workflow commands are:

```console
uv sync --extra test
uv run pre-commit run --all-files
uv run pytest tests
uv run pytest --nbmake notebooks
```

These are CI commands, not local development instructions. CI's environment
ownership and distribution-build jobs are exceptions to the local
`uv run --no-sync` rule and are not a model for ordinary development commands.

The GitHub workflows follow FOXES with FOXES Optimization's own PyPI and
TestPyPI project URLs. Keep their triggers, Python matrices, test/notebook
commands, release tag/version check, trusted-publishing permissions, artifact
handoff, and Sigstore release flow aligned when updating action versions.
Distribution and publication jobs retain FOXES's existing dependency gates.
GitLab CI matches FOXES's Python 3.14 uv image, runner tag, pre-commit/test/
notebook stages, and caches; do not introduce a separate GitLab release flow.

Documentation deploys from `main` after pre-commit, using the `doc` extra,
explicit `nb_execution_mode=auto`, and the matching Pages upload/deploy actions.
Warnings do not block publication, but dependency, rendering, and notebook
execution failures do. Local verification cannot prove hosted runner or trusted
publisher settings; these remain repository/environment configuration owned by
the maintainers. See [ADR-0011](adr/0011-production-documentation-and-ci.md).

## Before-Release Review

Review the version in `pyproject.toml` against the last released tag on
`main`. Verify release notes against the source, tests, and dependency
contracts, not just earlier changelog entries. A pre-release review prepares
and verifies the release; it does not create tags, push, or publish.

1. Check direct build, runtime, and optional requirements against public
	[OSV advisories](https://osv.dev/). Check every admitted stable, non-yanked
	version on PyPI, not just the resolved versions. Report affected ranges and
	block the release if fixes cannot be applied without changing supported Python
	versions or if the audit cannot be completed.
2. With the dependency floors finalized and a current developer-prepared
	`uv.lock`, regenerate the dependency snapshot from the repository root:
	`uv export --locked --no-hashes --all-extras --format requirements-txt -o pkg_info.txt`.
	If the lockfile is stale or missing, ask the developer to refresh it using
	the [environment setup guidance](#developer-owned-environment-setup). Do not
	re-resolve dependencies or export a stale lockfile.
3. Update the final `CHANGELOG.md` section under the exact `## v<version>`
	heading. Group changes under top-level list items ending in a colon. Put
	fixes in a dedicated `- Bug fixes:` category and describe what failed and
	what now works, without presenting fixes as features. Keep the comparison
	link consistent with the [documentation rules](#documentation).
4. Review the maintained source, public docstrings, every `docs/source/` page,
	and the architecture, naming, and decision records for accuracy. Replace
	outdated landing-page highlights with at most three current `versionadded`
	or `versionchanged` entries for major features, important user-facing changes,
	or public API changes. Omit them when there is nothing at that level to
	highlight. Build the documentation with notebook execution enabled and check
	references and links separately.
5. Smoke-test public imports and `foxes_opt_yaml --help`. Run focused checks
	for the changed workflows, the full `tests` suite, notebook execution, and
	repository-wide pre-commit. Confirm tracked notebooks have no saved outputs,
	execution counts, or widget state. Do not edit verification tests just to
	pass release checks. Verify that the source distribution and wheel build and
	their metadata matches the project version and dependency floors. Use the
	prepared local environment (`uv run --no-sync`) and the existing CI matrix
	for supported Python versions. Report missing tools, untested versions, and
	any other blockers rather than marking those checks as passed.

### Release-Sensitive Changes

`pyproject.toml` is the package-version source and Sphinx reads it directly.
Release tags use `v<version>`; publish CI requires the tag and project version to
agree.

Before a release-sensitive change is complete, check:

1. Public imports and the `foxes_opt_yaml` console entry point.
2. Problem, objective, constraint, callback, pipeline, and YAML class names.
3. Optimization variable names, component names/order, population ordering,
	and output schemas.
4. FOXES and iwopy dependency floors and integration behavior.
5. The matching changelog section, API documentation, examples, and notebooks.
6. Tests across the supported Python floor and ceiling where the change is
	version-sensitive.

## Generated And Transient Paths

Do not edit these as implementation sources:

- `build/`, `dist/`, and `foxes_opt.egg-info/`
- `docs/build/` and generated AutoAPI output
- Python, pytest, mypy, Ruff, notebook, uv, and pre-commit caches
- local `results/`, `scratch/`, logs, and optimizer/backend output

Some result-like files are intentional public example or reference assets.
Confirm that a tracked test, example, or documentation page owns the file before
changing it, and regenerate it only when the task explicitly changes that
expected contract.

## Change Checklists

### Problem, Objective, Or Constraint

- Identify the iwopy base contract and FOXES integration boundary.
- Preserve variable, component, population, state, and turbine ordering.
- Declare bounds, dependencies, derivatives, and failure conditions.
- Add focused value/error/edge coverage and realistic integration coverage.
- Update exports, YAML construction, API docs, examples, and the current
	changelog section where affected.

### Pipeline, Callback, Or Output

- Identify stage input/output result forms and lifecycle/event ownership.
- Keep file side effects explicit and deterministic.
- Test temporary-path output, schema, naming, and relevant failure behavior.
- Preserve caller-supplied plotting objects and follow the applicable visual
	policy under `docs/fraunhofer-design/`.
- Update pipeline/YAML docs, examples, and the current changelog section where
	affected.

### External Integration

- Validate external values and class names at the boundary.
- Preserve the original exception as the cause when adding context.
- Test the minimum supported dependency contract and an error path.
- Update the dependency floor only with evidence and record consequential
	compatibility decisions in an ADR.
- Keep CLI parsing thin and reusable behavior importable for in-process tests.
