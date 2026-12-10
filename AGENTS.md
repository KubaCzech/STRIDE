# AGENTS.md - Master Instructions & Context for AI Assistants

Welcome to the **STRIDE** (Explainable AI & Drift Detection Framework) repository! This file serves as the primary entry point, high-level context map, and deterministic rule routing matrix for AI coding assistants.

---

## 🏛️ Project Architecture & Overview

STRIDE is a research framework and interactive **Streamlit dashboard** for detecting, characterizing, and explaining concept drift in machine learning pipelines using Explainable AI (xAI). It combines synthetic stream generation, statistical drift detection, decision boundary shifts, feature importance shifts (SHAP/permutation), clustering dynamics, and prototype-based recurring concept analysis.

The codebase is one package under `src/stride/`: the core algorithmic modules, and an interactive multi-tab application in the subpackage `stride.dashboard` (`src/stride/dashboard/`), the only part that knows Streamlit.

---

## 🚦 Mandatory Rule Routing Matrix

Before writing or modifying any code, identify your target area and **read the corresponding rule file FIRST**:

| When working on / modifying... | Target Paths / Globs | Mandatory File to Read FIRST | Key Invariants & Pitfalls to Check |
| :--- | :--- | :--- | :--- |
| **Python Package & Core API** | `src/stride/**`, `src/**`, `pyproject.toml` | [`.agents/rules/python_package_standards.md`](.agents/rules/python_package_standards.md)<br>[`.agents/rules/documentation_standards.md`](.agents/rules/documentation_standards.md)<br>[`.agents/rules/ml_and_drift_standards.md`](.agents/rules/ml_and_drift_standards.md) | • Standard PyPA `src/stride/` layout<br>• Zero Streamlit UI logic in core<br>• No `plt.show()` in library; return `Figure`/`Axes` |
| **Documentation & API Reference** | `docs/**`, `mkdocs.yml`, `src/stride/**` | [`.agents/rules/documentation_standards.md`](.agents/rules/documentation_standards.md) | • Google-style docstrings only<br>• No type duplication in docstrings<br>• Zero broken links with `mkdocs build --strict`<br>• Sync `docs/api/*.md` with new modules |
| **Streamlit Dashboard & UI** | `src/stride/dashboard/**` | [`.agents/rules/dashboard_standards.md`](.agents/rules/dashboard_standards.md)<br>[`.agents/skills/developing-with-streamlit/SKILL.md`](.agents/skills/developing-with-streamlit/SKILL.md) | • Isolate model/dataset state per key<br>• Use `width="stretch"` (no `use_container_width`)<br>• Gating expensive computation with `st.fragment`/`st.form` |
| **ML Models, Drift & xAI** | `src/stride/**`, `src/**` | [`.agents/rules/ml_and_drift_standards.md`](.agents/rules/ml_and_drift_standards.md)<br>[`.agents/context/architecture.md`](.agents/context/architecture.md) | • Fixed random seeds for stream reproducibility<br>• Consistent interface for data generators (`X, y`)<br>• Handle high-dimensional projections cleanly |
| **CI, Linting & Testing** | `.github/workflows/**`, `tests/**` | [`.agents/rules/ci_standards.md`](.agents/rules/ci_standards.md) | • Pass ruff check and ruff format with zero errors<br>• Pass mypy on `src/stride` with zero errors<br>• All tests pass via `unittest discover tests`<br>• `mkdocs build --strict` passes with 0 warnings |
| **Agent Context & Config** | `.agents/**`, `AGENTS.md` | [`.agents/rules/agent_maintenance_standards.md`](.agents/rules/agent_maintenance_standards.md)<br>[`.agents/skills/agent-maintenance/SKILL.md`](.agents/skills/agent-maintenance/SKILL.md) | • Update `acs.yaml` triggers on new paths<br>• Maintain roadmap status in `project_context.md` |
| **Git & Version Control** | Repository root / Git, `.git/**`, `.github/**` | [`.agents/rules/git_and_pr_standards.md`](.agents/rules/git_and_pr_standards.md)<br>[`.agents/skills/git-pr-workflow/SKILL.md`](.agents/skills/git-pr-workflow/SKILL.md) | • Strict pre-implementation branch invariant (`origin/main`)<br>• Atomic Conventional Commits (`feat`, `fix`, `refactor`)<br>• Mandatory pre-push local CI validation<br>• Pre-push commit ancestry audit<br>• PR creation via `.tmp_pr_body.md` |
| **Releases & PyPI Publishing** | `CHANGELOG.md`, `.github/workflows/release.yml`, releases | [`.agents/rules/release_standards.md`](.agents/rules/release_standards.md)<br>[`.agents/skills/release-management/SKILL.md`](.agents/skills/release-management/SKILL.md) | • Strict SemVer compliance (`MAJOR.MINOR.PATCH`)<br>• Version match in `src/stride/__init__.py`<br>• Update `CHANGELOG.md`<br>• Use `.tmp_release_notes.md` |

---

## 🔄 Operational Phase Gates

Every task must progress sequentially through these 5 lifecycle gates:

```
[ Gate 1: Rule & Contract Intake ] ➔ [ Gate 2: Implementation ] ➔ [ Gate 3: Local CI Verification ] ➔ [ Gate 4: Context Maintenance ] ➔ [ Gate 5: Git & PR Protocol ]
```

1. **Gate 1: Rule & Contract Intake (MANDATORY)**: Identify target files. Read required rule and reference files from the *Rule Routing Matrix* using `view_file`. Inspect underlying interfaces before invocation.
2. **Gate 2: Implementation**: Write clean, modular Python adhering strictly to golden patterns in `.agents/rules/`. Commit changes atomically using Conventional Commits on a dedicated feature branch.
3. **Gate 3: Local CI Verification**: Execute all local verification commands (ruff check/format, and unittest) to verify 0 errors and 0 failures.
4. **Gate 4: Context Self-Maintenance**: Update `.agents/context/`, `.agents/rules/`, or `.agents/project_context.md` if components, models, or dependencies evolved.
5. **Gate 5: Git & PR Protocol**: Audit commit ancestry against `origin/main`, push branch, monitor GitHub Actions CI via `gh run watch`, and submit PR using a temporary markdown body file (`.tmp_pr_body.md`). Keep PR verification strictly focused on test/lint/app behavior (never include Git ancestry checks or agent meta-process).

---

## ⚙️ Core CLI Tools & Build Commands

Always run these commands with the project virtual environment activated (`.venv`):

| Purpose | Working Directory | Command |
| :--- | :--- | :--- |
| **Run Dashboard** | Root | `stride-dashboard` (or `python -m stride.dashboard`) |
| **Lint (Ruff)** | Root | `ruff check .` |
| **Format Check (Ruff)** | Root | `ruff format --check .` |
| **Type Check (mypy)** | Root | `uv run --isolated --frozen --python 3.12 --extra dashboard --extra dev --with mypy==2.4.1 mypy` |
| **All three before a commit** | Root | `pre-commit run --all-files` (after `pre-commit install`) |
| **Run Tests** | Root | `pytest` (with coverage: `pytest --cov`) |
| **Build Documentation** | Root | `mkdocs build --strict` |
| **Audit Ancestry** | Root | `git log origin/main..HEAD --oneline` |
| **Monitor Remote CI** | Root | `gh run list --limit 1` & `gh run watch <run-id> --exit-status` |

---

## 🚨 Operational Boundaries & Escalation

- **Always**:
  - Consult the *Mandatory Rule Routing Matrix* before editing code.
  - Branch directly off `origin/main` (`git checkout -b <branch> origin/main`).
  - Run full local verification commands (ruff check/format, tests) prior to committing or pushing.
  - Keep commits atomic with standard Conventional Commits.
  - Audit commit ancestry (`git log origin/main..HEAD --oneline`) before pushing.
  - Use temporary markdown files (`.tmp_pr_body.md` / `.tmp_issue_body.md`) for `gh pr create` and `gh issue create`.
  - Monitor GitHub Actions workflows after pushing via `gh run watch`.
- **Ask First (Human Escalation Gateways)**:
  - Adding heavy machine learning dependencies (e.g. PyTorch, TensorFlow) or changing the dependencies in `pyproject.toml`.
  - Refactoring core data generator signatures or shared session state keys in the dashboard.
  - Destructive filesystem actions or modifying Git branches without explicit instructions.
- **Never (Safety & Workflow Anti-Patterns)**:
  - Never commit or stage code directly on `main`.
  - Never branch off stale local branches without specifying `origin/main` (prevents rogue pre-squash commits).
  - Never pass multi-line or formatted markdown via inline `--body "..."` CLI arguments.
  - Never include internal Git commands (e.g. `git log` ancestry audits, branch checks) or agent meta-process in the PR `## Verification` section.
  - Never commit `.env` credentials, raw data caches, or transient runtime files.
  - Never silence errors using unconditional `# noqa` or bare `except:` to bypass CI.
  - Never push failing code to remote branches.

---

## 📁 Repository Layout & Navigation Map

- `AGENTS.md`: Master entry point & rule routing matrix (this file)
- `README.md`: Public project documentation & research overview
- `.github/`: GitHub configuration, Actions workflows (`ci.yml`), PR template, and issue templates
- `src/stride/dashboard/`: Streamlit dashboard (`app.py`, `cli.py`, `components/`, `assets/`, `config/`)
- `src/`: Core framework algorithms (`datasets`, `DDM`, `decision_boundary`, `feature_importance`, `clustering`, `recurrence`, `models`)
- `tests/`: Automated test suite (`test_dashboard_regression.py`, etc.)
- `.agents/`: Agent configuration, rules, context, and workspace skills
  - `acs.yaml`: Machine-readable agent configuration and path triggers
  - `project_context.md`: Living project state and active roadmap
  - `rules/`: Modular declarative rules (`dashboard_standards.md`, `ml_and_drift_standards.md`, `ci_standards.md`, `agent_maintenance_standards.md`, `git_and_pr_standards.md`, `python_package_standards.md`)
  - `context/`: Deep architectural specifications (`architecture.md`)
  - `skills/`: Project-specific skills (`developing-with-streamlit`, `agent-maintenance`, `git-pr-workflow`)
