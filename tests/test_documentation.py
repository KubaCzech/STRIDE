"""The documentation matches the code: the API reference is complete and the examples run."""

import ast
import contextlib
import importlib
import importlib.util
import inspect
import io
import os
import re
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

import stride

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PACKAGE = Path(stride.__file__).parent
# The packages and top-level modules whose `__all__` is the public API.
PUBLIC = (
    "stride.base",
    "stride.results",
    "stride.validation",
    "stride.exceptions",
    "stride.boundary",
    "stride.clustering",
    "stride.common",
    "stride.datasets",
    "stride.drift",
    "stride.importance",
    "stride.models",
    "stride.plotting",
    "stride.recurrence",
    "stride.stats",
)
# Pages whose Python blocks are examples for a user. The developer pages hold templates, not examples.
EXAMPLE_PAGES = ("README.md", "docs/index.md", "docs/getting-started", "docs/user-guide", "docs/api")
# The examples use every method, so they need the optional packages.
OPTIONAL = ("pyclustering", "hdbscan", "shap", "plotly", "streamlit")


def _api_text() -> str:
    return "\n".join(page.read_text(encoding="utf-8") for page in sorted((DOCS / "api").glob("*.md")))


def _documented_constants() -> set[str]:
    """Names of the module-level assignments of `stride` that are followed by a docstring."""
    found = set()
    for path in PACKAGE.rglob("*.py"):
        if "protree" in path.parts or "protree_data" in path.parts or "dashboard" in path.parts:
            continue
        body = ast.parse(path.read_text(encoding="utf-8")).body
        for node, following in zip(body, body[1:]):
            is_docstring = (
                isinstance(following, ast.Expr)
                and isinstance(following.value, ast.Constant)
                and isinstance(following.value.value, str)
            )
            if is_docstring and isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                found |= {target.id for target in targets if isinstance(target, ast.Name)}
    return found


class TestApiReference(unittest.TestCase):
    def test_every_public_package_is_rendered_in_the_reference(self):
        text = _api_text()
        missing = [name for name in PUBLIC if not re.search(rf"^::: {re.escape(name)}$", text, flags=re.M)]
        self.assertEqual(missing, [], "docs/api needs a `::: <package>` block for each of these")

    def test_every_public_name_is_documented(self):
        constants = _documented_constants()
        text = _api_text()
        undocumented = []
        for name in PUBLIC:
            module = importlib.import_module(name)
            for public in module.__all__:
                value = getattr(module, public)
                if inspect.ismodule(value):
                    continue
                if inspect.isclass(value) or inspect.isroutine(value):
                    if not value.__module__.startswith("stride"):
                        # A name of another package cannot be rendered; the page has to say where it comes from.
                        documented = f"`{public}`" in text
                    else:
                        documented = bool((value.__doc__ or "").strip())
                else:
                    documented = public in constants
                if not documented:
                    undocumented.append(f"{name}.{public}")
        self.assertEqual(undocumented, [])

    def test_the_navigation_lists_every_page_and_only_existing_pages(self):
        navigation = (ROOT / "mkdocs.yml").read_text(encoding="utf-8").split("\nnav:\n", 1)[1]
        listed = set(re.findall(r":\s*([\w/.-]+\.md)\s*$", navigation, flags=re.M))
        existing = {str(page.relative_to(DOCS)) for page in DOCS.rglob("*.md")}
        self.assertEqual(sorted(listed - existing), [], "pages of the navigation that do not exist")
        self.assertEqual(sorted(existing - listed), [], "pages that the navigation does not list")


class TestChangelogPage(unittest.TestCase):
    def test_the_page_is_the_changelog_of_the_repository(self):
        self.assertEqual((DOCS / "changelog.md").read_text(encoding="utf-8").strip(), '--8<-- "CHANGELOG.md"')

    def test_the_changelog_has_no_link_that_breaks_on_the_site(self):
        text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        relative = [target for target in re.findall(r"\]\(([^)]+)\)", text) if not target.startswith(("http", "#"))]
        self.assertEqual(relative, [], "relative links resolve in the repository but not on the documentation site")


def _example_pages() -> list[Path]:
    pages = []
    for entry in EXAMPLE_PAGES:
        path = ROOT / entry
        pages += sorted(path.glob("*.md")) if path.is_dir() else [path]
    return [page for page in pages if "```python" in page.read_text(encoding="utf-8")]


def _reference_namespace() -> dict:
    """The names the short examples of the API reference start from: a stream, its two windows and results.

    A page of the reference shows the calls of one subpackage and leaves out how the data are made;
    the user guide shows complete workflows.
    """
    from stride.clustering import ClusterDriftDetector
    from stride.datasets import HyperplaneDriftDataset
    from stride.stats import DescriptiveStatisticsDetector, StatisticalTestsDetector

    X, y = HyperplaneDriftDataset().generate(
        n_samples_before=1000, n_samples_after=1000, n_features=2, n_drift_features=2, drift_width=1, random_seed=0
    )
    X_before, y_before, X_after, y_after = X.iloc[:1000], y.iloc[:1000], X.iloc[1000:], y.iloc[1000:]
    windows = (X_before, y_before, X_after, y_after)
    control = (X_before.iloc[:500], y_before.iloc[:500], X_before.iloc[500:], y_before.iloc[500:])
    detector = ClusterDriftDetector(n_permutations=20, random_state=0)
    desc_detector, test_detector = DescriptiveStatisticsDetector(), StatisticalTestsDetector()
    desc_detector.detect(*windows)
    test_detector.detect(*windows)
    rng = np.random.default_rng(0)
    return {
        "X": X,
        "y": y,
        "X_before": X_before,
        "y_before": y_before,
        "X_after": X_after,
        "y_after": y_after,
        "error_stream": np.concatenate([rng.random(600) < 0.1, rng.random(600) < 0.5]).astype(int),
        "result_t1": detector.detect(*windows),
        "result_control": detector.detect(*control),
        "desc_detector": desc_detector,
        "test_detector": test_detector,
    }


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in OPTIONAL), "the examples need the optional packages")
class TestExamples(unittest.TestCase):
    """Every Python block of the user-facing pages runs; the blocks of a page share their names."""

    @classmethod
    def setUpClass(cls):
        import matplotlib

        matplotlib.use("Agg")
        cls.reference_namespace = _reference_namespace()

    def test_there_are_examples_to_run(self):
        pages = {str(page.relative_to(ROOT)) for page in _example_pages()}
        self.assertGreaterEqual(len(pages), 15)
        self.assertIn("README.md", pages)
        self.assertIn("docs/getting-started/quickstart.md", pages)

    def test_every_example_runs(self):
        import matplotlib.pyplot as plt

        start = Path.cwd()
        for page in _example_pages():
            blocks = re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), flags=re.S)
            name = str(page.relative_to(ROOT))
            namespace = dict(self.reference_namespace) if page.parent == DOCS / "api" else {}
            with self.subTest(page=name), tempfile.TemporaryDirectory() as directory:
                # An example may save a figure; it lands in the temporary directory.
                os.chdir(directory)
                try:
                    for number, block in enumerate(blocks):
                        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                            warnings.simplefilter("ignore")
                            exec(compile(block, f"{name}[{number}]", "exec"), namespace)  # noqa: S102
                finally:
                    os.chdir(start)
                    plt.close("all")


if __name__ == "__main__":
    unittest.main()
