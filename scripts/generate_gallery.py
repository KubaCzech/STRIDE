"""Draw the gallery of the documentation: the images and the page that shows them.

Every figure of the gallery is made by the code printed next to it, so the page cannot show a
figure that the library no longer draws. Run from the repository root::

    python scripts/generate_gallery.py

The script writes `docs/gallery.md` and the files in `docs/assets/gallery/`. It needs the extras
`clustering`, `xai` and `vis` (or `all`).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "gallery.md"
IMAGES = ROOT / "docs" / "assets" / "gallery"
DPI = 90

__all__ = ["SECTIONS", "Figure", "Section", "build", "page_text"]


@dataclass(frozen=True)
class Figure:
    """One figure of the gallery.

    Args:
        name: File name of the image, without extension.
        title: Heading above the figure.
        code: Statements that leave the figure in the variable `fig`. They run after the setup of
            the section and after the figures before this one.
        note: Optional sentence shown under the heading.
    """

    name: str
    title: str
    code: str
    note: str = ""


@dataclass(frozen=True)
class Section:
    """Figures that share their data.

    Args:
        title: Heading of the section.
        intro: Paragraph below the heading.
        setup: Statements that make the data and the results the figures draw.
        figures: The figures, in the order of the page.
    """

    title: str
    intro: str
    setup: str
    figures: list[Figure] = field(default_factory=list)


WINDOWS = """\
X_before, y_before = X.iloc[:1000], y.iloc[:1000]
X_after, y_after = X.iloc[1000:], y.iloc[1000:]"""

SECTIONS: list[Section] = [
    Section(
        title="The stream",
        intro=(
            "`stride.plotting` draws a stream and its two windows before any method runs. The stream is SEA with a "
            "change of the concept at sample 1000."
        ),
        setup=f"""\
from stride.datasets import SeaDriftDataset
from stride.plotting import (
    plot_class_distribution,
    plot_class_share_over_time,
    plot_feature_over_time,
    plot_feature_space,
    plot_feature_target_relationship,
)

X, y = SeaDriftDataset().generate(n_samples_before=1000, n_samples_after=1000, drift_width=50, random_seed=42)
{WINDOWS}""",
        figures=[
            Figure("stream_feature_space", "Feature space", "fig = plot_feature_space(X_before, y_before, X_after, y_after)"),
            Figure("stream_class_distribution", "Class distribution", "fig = plot_class_distribution(y_before, y_after)"),
            Figure(
                "stream_feature_target",
                "Features by class",
                "fig = plot_feature_target_relationship(X_before, y_before, X_after, y_after)",
            ),
            Figure(
                "stream_class_share",
                "Class shares along the stream",
                "fig = plot_class_share_over_time(y, change_points=[1000])",
            ),
            Figure(
                "stream_feature_over_time",
                "A feature along the stream",
                "fig = plot_feature_over_time(X.iloc[:, 0], y, change_points=[1000])",
                note="A level shift of the class-wise mean at a change point is drift of $P(X \\mid Y)$.",
            ),
        ],
    ),
    Section(
        title="Data layer: distributions and tests",
        intro=(
            "`stride.stats` compares the distribution of every feature within every class between the two windows. "
            "The stream is a rotating hyperplane with five features, two of which drift."
        ),
        setup=f"""\
from stride.datasets import HyperplaneDriftDataset
from stride.stats import (
    DescriptiveStatisticsDetector,
    StatisticalTestsDetector,
    plot_boxplot,
    plot_ecdf,
    plot_kde,
    plot_statistic_shift_heatmap,
    plot_test_heatmap,
)

X, y = HyperplaneDriftDataset().generate(
    n_samples_before=1000, n_samples_after=1000, n_features=5, n_drift_features=2, drift_width=50, random_seed=42
)
{WINDOWS}
tests = StatisticalTestsDetector().detect(X_before, y_before, X_after, y_after)
statistics = DescriptiveStatisticsDetector().detect(X_before, y_before, X_after, y_after)""",
        figures=[
            Figure(
                "stats_test_heatmap",
                "Result of a test per class and feature",
                'fig = plot_test_heatmap(tests, "kolmogorov_smirnov")',
            ),
            Figure(
                "stats_statistic_shift",
                "Change of a statistic per class and feature",
                'fig = plot_statistic_shift_heatmap(statistics, statistic="mean")',
            ),
            Figure("stats_kde", "Densities", "fig = plot_kde(X_before.iloc[:, :3], y_before, X_after.iloc[:, :3], y_after)"),
            Figure(
                "stats_ecdf",
                "Empirical distribution functions",
                "fig = plot_ecdf(X_before.iloc[:, :3], y_before, X_after.iloc[:, :3], y_after)",
            ),
            Figure(
                "stats_boxplot",
                "Box plots",
                "fig = plot_boxplot(X_before.iloc[:, :3], y_before, X_after.iloc[:, :3], y_after)",
            ),
        ],
    ),
    Section(
        title="Data layer: clusters",
        intro=(
            "`stride.clustering` finds the clusters of every class in both windows and reports which appeared, "
            "disappeared or moved. The stream is made of radial basis functions whose centroids move."
        ),
        setup=f"""\
from stride.clustering import ClusterDriftDetector, plot_clustering_heatmap, plot_permutation_histogram
from stride.datasets import RBFDriftDataset

X, y = RBFDriftDataset().generate(n_samples_before=1000, n_samples_after=1000, random_seed=42)
{WINDOWS}
detector = ClusterDriftDetector(k_init=2, k_max=8, n_permutations=50, random_state=42)
result = detector.detect(X_before, y_before, X_after, y_after)
explanation = detector.explain(X_before, y_before, X_after, y_after)""",
        figures=[
            Figure("clustering_changes", "Fate of the clusters of every class", 'fig = explanation.plot("changes")'),
            Figure("clustering_clusters", "Clusters before and after", 'fig = explanation.plot("clusters")'),
            Figure("clustering_heatmap", "Which measure flags which class", "fig = plot_clustering_heatmap(result)"),
            Figure(
                "clustering_permutation",
                "Observed strength against random re-splits",
                "fig = plot_permutation_histogram(result)",
            ),
        ],
    ),
    Section(
        title="Model layer: error rate",
        intro=(
            "`stride.drift` feeds the errors of a model to a detector and describes every drift by its onset, its "
            "detection and its end. The figure is interactive (Plotly)."
        ),
        setup="""\
import numpy as np
from river import drift

from stride.drift import ErrorRateDriftDescriptor, plot_drift_detection, rolling_error_rate

rng = np.random.default_rng(42)
errors = np.array([int(rng.random() < (0.05 if step < 500 else 0.35)) for step in range(1000)])
descriptor = ErrorRateDriftDescriptor(detector=drift.binary.DDM(), rate_calculation_sample_size=100)
descriptor.process(errors)""",
        figures=[
            Figure(
                "drift_detection",
                "Error rate with the detected drift",
                "fig = plot_drift_detection(descriptor.describe_all(), rolling_error_rate(errors, 100), 100)",
            ),
        ],
    ),
    Section(
        title="Explanation layer: decision boundary",
        intro=(
            "`stride.boundary` trains one classifier per window and compares their decision boundaries. The stream is "
            "a hyperplane in two dimensions, so the map needs no projection."
        ),
        setup=f"""\
from stride.boundary import DecisionBoundaryExplainer
from stride.datasets import HyperplaneDriftDataset
from stride.models import MLPModel

X, y = HyperplaneDriftDataset().generate(
    n_samples_before=1000, n_samples_after=1000, n_features=2, n_drift_features=2, drift_width=50, random_seed=42
)
{WINDOWS}
explainer = DecisionBoundaryExplainer(model=MLPModel(), grid_size=200, random_state=42)
explanation = explainer.explain(X_before, y_before, X_after, y_after)""",
        figures=[
            Figure("boundary_boundaries", "Boundaries before and after", 'fig = explanation.plot("boundaries")'),
            Figure("boundary_drift_map", "Where the prediction changed", 'fig = explanation.plot("drift_map")'),
        ],
    ),
    Section(
        title="Explanation layer: feature importance",
        intro=(
            "`stride.importance` ranks the features by how much they tell the two windows apart, and compares the "
            "importance of every feature for the classifiers of the two windows."
        ),
        setup=f"""\
from stride.datasets import SeaDriftDataset
from stride.importance import FeatureImportanceExplainer
from stride.models import RandomForestModel

X, y = SeaDriftDataset().generate(n_samples_before=1000, n_samples_after=1000, drift_width=50, random_seed=42)
{WINDOWS}
explainer = FeatureImportanceExplainer(
    method="permutation", model=RandomForestModel(random_state=42), include_target=True, random_state=42
)
explanation = explainer.explain(X_before, y_before, X_after, y_after)""",
        figures=[
            Figure(
                "importance_drift",
                "Features that tell the windows apart",
                'fig = explanation.plot("drift_importance", plot_type="bar")',
            ),
            Figure(
                "importance_predictive",
                "Importance for the classifier, before and after",
                'fig = explanation.plot("predictive_importance", plot_type="box")',
            ),
        ],
    ),
    Section(
        title="Explanation layer: recurring concepts",
        intro=(
            "`stride.recurrence` describes every window of a stream by prototypes and groups the windows into "
            "concepts. The stream holds concept A, then B, then A again."
        ),
        setup="""\
import numpy as np
import pandas as pd

from stride.recurrence import RecurringConceptAnalyzer, plot_prototype_counts

WINDOW = 200
rng = np.random.default_rng(0)
centres = {"A": np.array([[0.0, 0.0], [3.0, 3.0]]), "B": np.array([[6.0, -3.0], [9.0, 0.0]])}
features, labels = [], []
for concept in "AAAABBBBAAAA":
    window_labels = rng.integers(0, 2, WINDOW)
    features.append(centres[concept][window_labels] + rng.normal(0, 0.5, (WINDOW, 2)))
    labels.append(window_labels)
X = pd.DataFrame(np.vstack(features), columns=["f0", "f1"])
y = pd.Series(np.concatenate(labels))

explanation = RecurringConceptAnalyzer(window_size=WINDOW, measure="centroid_displacement").explain(X, y)
storage = explanation.details["storage"]""",
        figures=[
            Figure("recurrence_distance_matrix", "Distances between the windows", 'fig = explanation.plot("distance_matrix")'),
            Figure("recurrence_timeline", "Concept of every window", 'fig = explanation.plot("timeline")'),
            Figure(
                "recurrence_prototypes",
                "Prototypes of three windows",
                'fig = explanation.plot("prototypes", windows=[2, 6, 10])',
            ),
            Figure("recurrence_prototype_counts", "Number of prototypes per window", "fig = plot_prototype_counts(storage)"),
        ],
    ),
]

HEADER = """\
# Gallery

Figures of every layer, each with the code that draws it. The setup of a section runs once; the line above a figure
then makes that figure. Figures are returned and never shown: call `fig.savefig(...)`, or `fig.show()` for the
interactive ones.

!!! note "This page is generated"
    `scripts/generate_gallery.py` writes this page and its images by running the code shown here. Change the script,
    not the page.
"""


def _is_plotly(figure: Any) -> bool:
    return type(figure).__module__.startswith("plotly")


def page_text(kinds: dict[str, str]) -> str:
    """Return the Markdown of the gallery page.

    Args:
        kinds: File extension of every figure by its name (`"png"` or `"html"`).

    Returns:
        The text of `docs/gallery.md`.
    """
    parts = [HEADER]
    for section in SECTIONS:
        parts.append(f"## {section.title}\n\n{section.intro}\n\n```python\n{section.setup}\n```\n")
        for figure in section.figures:
            note = f"{figure.note}\n\n" if figure.note else ""
            address = f"assets/gallery/{figure.name}.{kinds[figure.name]}"
            if kinds[figure.name] == "html":
                shown = (
                    f'<iframe src="../{address}" title="{figure.title}" width="100%" height="520" frameborder="0"></iframe>'
                )
            else:
                shown = f"![{figure.title}]({address})"
            parts.append(f"### {figure.title}\n\n{note}```python\n{figure.code}\n```\n\n{shown}\n")
    return "\n".join(parts)


def build(images: Path = IMAGES, page: Path | None = PAGE) -> dict[str, str]:
    """Run the code of every section, save the figures and write the page.

    Args:
        images: Directory that receives the images.
        page: File that receives the page; None to write no page.

    Returns:
        File extension of every figure by its name.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    images.mkdir(parents=True, exist_ok=True)
    kinds: dict[str, str] = {}
    for section in SECTIONS:
        namespace: dict[str, Any] = {}
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            exec(compile(section.setup, f"<{section.title}>", "exec"), namespace)  # noqa: S102
            for figure in section.figures:
                exec(compile(figure.code, f"<{figure.name}>", "exec"), namespace)  # noqa: S102
                drawn = namespace["fig"]
                if _is_plotly(drawn):
                    kinds[figure.name] = "html"
                    # A fixed identifier: the file does not change between two runs on the same data.
                    drawn.write_html(
                        images / f"{figure.name}.html", include_plotlyjs="cdn", full_html=True, div_id=figure.name
                    )
                else:
                    kinds[figure.name] = "png"
                    drawn.savefig(images / f"{figure.name}.png", dpi=DPI, bbox_inches="tight", facecolor="white")
                plt.close("all")
    if page is not None:
        page.write_text(page_text(kinds), encoding="utf-8")
    return kinds


def main() -> None:
    """Write the gallery page and its images."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.parse_args()
    kinds = build()
    print(f"{len(kinds)} figures in {IMAGES.relative_to(ROOT)}, page {PAGE.relative_to(ROOT)}")  # noqa: T201


if __name__ == "__main__":
    main()
