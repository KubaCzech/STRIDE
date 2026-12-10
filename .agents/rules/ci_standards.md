# CI Standards & Local Verification Rules

> [!IMPORTANT]
> **Trigger Paths**: `.github/workflows/**`, `pyproject.toml`, `tests/**`
> **When to Read**: MUST be read before running local verification, committing code, or creating pull requests.

To maintain high code quality and prevent CI build failures, all changes must be verified locally against the CI pipeline equivalents before pushing.

## Mandatory Local Verification Checklist

Execute these commands from the repository root:

1. **Ruff Linting**:
   ```bash
   ruff check .
   ```
   *Requirement: Must exit with 0 errors.*

2. **Ruff Format Check**:
   ```bash
   ruff format --check .
   ```
   *Requirement: All files must already be formatted.*

3. **Type Check**:
   ```bash
   uv run --isolated --frozen --python 3.12 --extra dashboard --extra dev --with mypy==2.4.1 mypy
   ```
   *Requirement: Must exit with 0 errors. Every function of `stride` carries complete annotations (`disallow_untyped_defs`). The check runs against the versions in `uv.lock`, as the CI job does.*

4. **Automated Test Suite**:
   ```bash
   pytest --cov
   ```
   *Requirement: All test cases must pass and the coverage must not fall below `fail_under` in `pyproject.toml`.*

5. **Strict Documentation Build**:
   ```bash
   mkdocs build --strict
   ```
   *Requirement: Must exit with 0 errors, 0 warnings, and 0 broken links.*

---

The first three checks are also the hooks of `.pre-commit-config.yaml` (`pre-commit install` once, then they run before every commit). The versions of ruff and mypy are pinned to the same numbers in the workflow and in the hooks; change them in both places.

Ruff selects `E`, `W`, `F`, `I`, `B`, `UP`, `SIM`, `D` (Google convention) and `T20` (see `[tool.ruff.lint]` in `pyproject.toml`). A rule is switched off for a file only in `per-file-ignores`, with the reason next to it; the vendored directories `src/stride/recurrence/protree/` and `src/stride/datasets/protree_data/` are exempt from the style rules and from the type check.

---

## Pre-Push Verification Protocol

Under no circumstances execute `git push` without running the above checks. If a test or check fails:
1. Investigate the failure log and identify the root cause.
2. Fix the regression in application/test code or run `ruff format .` / `ruff check --fix .`.
3. Re-run Ruff and Unittest to ensure complete green status.
