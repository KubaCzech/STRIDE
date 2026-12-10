# Visualizations & Plotting

The `stride.plotting` subpackage provides headless visualization functions for data streams, class distributions, and feature manifolds.

---

## Overview

Every plotting function of STRIDE, here and in the `visualization` modules of the analyzers, returns its figure and never shows it. Nothing blocks on a server without a display, in a script, or in the dashboard (`st.pyplot(fig)`); in a notebook the returned figure is displayed by the cell.

```python
from stride.plotting import (
    plot_data_stream,
    plot_class_distribution,
    plot_feature_space,
    plot_feature_target_relationship,
    plot_class_share_over_time,
    plot_feature_over_time,
)

# Two windows of a stream: three figures
figures = plot_data_stream(X, y, window_before_start=0, window_after_start=1000, window_length=1000)

# One figure from the two windows themselves
fig = plot_feature_space(X_before, y_before, X_after, y_after)
```

### Key Components

| Function | Returns | Description |
| :--- | :--- | :--- |
| `plot_data_stream` | `list[Figure]` | Two windows cut from a stream, as the three figures below. |
| `plot_feature_target_relationship` | `Figure` | Distribution of every feature per class, before and after the change (violin, box or scatter). |
| `plot_class_distribution` | `Figure` | Share of every class before and after the change. |
| `plot_feature_space` | `Figure` | Samples of both windows in the feature space, coloured by class: a histogram for one feature, a scatter plot for two, a PCA projection for more. |
| `plot_class_share_over_time` | `Figure` | Stacked area chart of the class shares along the whole stream, with known change points marked. |
| `plot_feature_over_time` | `Figure` | Class-wise mean of one feature along the whole stream (one panel per class) with the mean of every segment between change points. |

---

## Conventions

The same rules hold for every plotting function of the library:

| Rule | Detail |
| :--- | :--- |
| Name | `plot_<what>`. |
| Data first | The first arguments are the data: a result object (`DetectionResult`, `Explanation`) where one exists, otherwise the windows in the order of the analyzers, `X_before, y_before, X_after, y_after`. A function that does not use the labels does not take them. |
| Options after | Then the options of the figure, with `title` among them, then `ax`, and `save` last. |
| `ax` | A figure with a single panel accepts `ax` to draw into an existing figure; without it a new figure is created. Figures with several panels create their own. |
| `save` | Matplotlib functions that accept `save` write the figure to that path as well as returning it. |
| No `show` | No function shows its figure or takes a `show` argument. Call `fig.show()` or `plt.show()` yourself. |
| Return value | The Matplotlib `Figure`, or the Plotly `Figure` for the interactive plots (`plot_drift_detection`, `plot_cluster_timeline`). |
| Reproducible | The same data give the same figure: no function draws from the global random generator. |
| Missing library | Matplotlib, seaborn and Plotly belong to the extra `vis`; without them a plotting function raises `OptionalDependencyError`, which names the extra. |

Analyzers of the explanation layer attach their figures to the result: `explanation.plot("name", **options)` calls the plotting function with the explanation, and `explanation.plots` lists the names.

---

## API Specification

::: stride.plotting
