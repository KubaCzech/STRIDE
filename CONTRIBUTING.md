# Contributing to STRIDE

This guide outlines standards, engineering practices, and verification protocols for contributing to the STRIDE framework.
Everyone who takes part is expected to follow the
[code of conduct](https://github.com/KubaCzech/STRIDE/blob/main/CODE_OF_CONDUCT.md).

---

## Questions, Bugs and Ideas

* **A bug**: open an [issue](https://github.com/KubaCzech/STRIDE/issues) with the version of STRIDE (`pip show stride-xai`),
  the version of Python, the smallest piece of code that shows the problem, and the full traceback.
* **A question or an idea**: open an issue as well. For a new method, say which layer it belongs to (data, model or
  explanation) and name the paper it comes from.
* **A change**: for anything larger than a fix, open an issue first, so that the design is agreed before the work is done.

---

## Development Setup

### 1. Repository Setup

Fork the repository on GitHub and clone your fork locally:

```bash
git clone https://github.com/<your-username>/STRIDE.git
cd STRIDE
```

Configure the upstream remote:

```bash
git remote add upstream https://github.com/KubaCzech/STRIDE.git
git fetch upstream
```

### 2. Virtual Environment Configuration

Create and activate an isolated Python 3.11+ virtual environment:

**Linux / macOS**:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies in Editable Mode

Install the framework along with all development and documentation dependencies:

```bash
pip install --upgrade pip
pip install -e ".[all,dev]"
```

---

## Architectural Boundaries & Invariants

All contributions must adhere to the following architectural invariants:

1. **Strict Core / UI Decoupling**:
    - The core framework under `src/stride/` must contain zero Streamlit code. Never import `streamlit` or rely on UI session state in algorithmic modules.
    - Streamlit components, state management, and dashboard widgets belong exclusively under `src/stride/dashboard/`.
2. **Headless Visualizations**:
    - Functions in `stride.plotting` must generate and return `matplotlib.figure.Figure` or `matplotlib.axes.Axes` objects.
    - Never call `plt.show()` within library modules, as this blocks execution in non-interactive environments and CI runners.
3. **Reproducibility & Random Seeds**:
    - Stochastic operations (data generation, train/test splits, neural autoencoder initialization) must accept a `random_state` or `random_seed` integer parameter to ensure deterministic execution across benchmark runs.
4. **Exception Handling**:
    - Library code must raise specific exceptions derived from `StrideError` (e.g. `DimensionalityError`, `OptionalDependencyError`, `DriftDetectionError`) rather than generic uncaught runtime exceptions.

---

## Git Workflow & Commit Protocol

### Branch Invariant

Always branch directly from the latest `origin/main`:

```bash
git fetch origin main
git checkout -b <type>/<short-description> origin/main
```

Allowed branch prefixes:
* `feat/` for new features or algorithmic components
* `fix/` for bug patches
* `refactor/` for structural refactorings without behavioral changes
* `docs/` for documentation updates
* `test/` for test suite additions

### Conventional Commits

Commit messages must strictly follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:

```text
<type>[optional scope]: <imperative description>
```

* **Types**: `feat`, `fix`, `refactor`, `style`, `test`, `docs`, `chore`.
* **Scope**: Noun identifying the affected subsystem (e.g. `api`, `drift`, `xai`, `dashboard`, `models`, `datasets`, `clustering`, `recurrence`).
* **Format**: Imperative, present tense (e.g., `feat(xai): add conformal abstention to discriminator`).
* **Atomicity**: Each commit should solve a single logical problem and maintain passing tests.

---

## Local CI Verification Gates

Before submitting code or pushing branches, all local quality gates must pass cleanly:

```bash
# 1. Lint code with Ruff (imports, bugbear, pyupgrade, simplify, Google docstrings, no print)
ruff check .

# 2. Check code formatting with Ruff
ruff format --check .

# 3. Check the types of the package with mypy, against the locked dependencies
uv run --isolated --frozen --python 3.12 --extra dashboard --extra dev --with mypy==2.4.1 mypy

# 4. Execute automated test suite (add --cov to measure coverage)
pytest

# 5. Validate documentation builds in strict mode (zero warnings)
mkdocs build --strict
```

Ensure there are **0 errors, 0 warnings, and 0 test failures** before creating a pull request.

The first three checks also run before every commit once the hooks are installed:

```bash
pip install pre-commit
pre-commit install
```

### What the Checks Enforce

| Check | Fails on |
| :--- | :--- |
| `ruff check` | A public module, class, function or method without a docstring; a docstring that does not follow the Google convention; unsorted imports; a `print` call in the library; the rules listed under `[tool.ruff.lint]` in `pyproject.toml`. |
| `ruff format --check` | A file that is not formatted. |
| `mypy` | A function of `stride` without complete type annotations, and every type error. |

The two directories of vendored code (`src/stride/recurrence/protree/`, `src/stride/datasets/protree_data/`) are kept as their authors wrote them and are exempt. Tests need neither docstrings nor annotations.

The library does not print. A message for the user goes through `logging`, to a logger named after the module (`logging.getLogger(__name__)`).

---

## Figures of the Documentation

The images of the documentation are made from the code, and none of them is edited by hand:

| Images | Made by | When to run it |
| :--- | :--- | :--- |
| The gallery (`docs/gallery.md`, `docs/assets/gallery/`) | `python scripts/generate_gallery.py` | A figure of the library changed, or a new one was added (add it to `SECTIONS` in the script). |
| The architecture diagram (`docs/assets/architecture.png`) | `python scripts/draw_architecture.py` | A subpackage was added, renamed or removed. |
| The screenshots of the dashboard (`docs/assets/dashboard/`) | `python scripts/take_screenshots.py`, see its docstring | The dashboard looks different. |

The first two also run in CI before the documentation is built, and the tests compare the committed gallery page with the
one the script writes.

---

## Submitting Pull Requests

1. Push your feature branch to your GitHub fork:
   ```bash
   git push -u origin <branch-name>
   ```
2. Open a Pull Request against `KubaCzech/STRIDE:main`.
3. Fill out the Pull Request template completely, providing:
   * Summary of changes.
   * Motivation and context (including issue references like `Closes #12`).
   * Explicit confirmation that local verification gates (`ruff`, `mypy`, `pytest`, `mkdocs`) passed.
4. Monitor the remote GitHub Actions CI workflows to verify clean execution across all matrix configurations.
