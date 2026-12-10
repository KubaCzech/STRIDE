# STRIDE: STReam Insight and Drift Explanation

A Python toolkit that detects concept drift in a data stream, describes it and explains it: **when** the model
degrades, **how** the data changed, and **where** in the feature space the decision changed.

[![ECML PKDD 2026](https://img.shields.io/badge/ECML--PKDD_2026-Demo_Track-1E88E5.svg)](https://michalredm.github.io/stride-website/assets/pdf/paper.pdf)
[![DOI: 10.1007/978-3-032-37685-5_32](https://img.shields.io/badge/DOI-10.1007%2F978--3--032--37685--5__32-blue.svg)](https://link.springer.com/chapter/10.1007/978-3-032-37685-5_32)
[![PyPI version](https://img.shields.io/pypi/v/stride-xai.svg)](https://pypi.org/project/stride-xai/)
[![Python Versions](https://img.shields.io/pypi/pyversions/stride-xai.svg)](https://pypi.org/project/stride-xai/)
[![Website](https://img.shields.io/badge/Website-STRIDE-0A66C2?logo=googlechrome&logoColor=white)](https://michalredm.github.io/stride-website/)
[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://stream-insight-and-drift-explanation.streamlit.app/)
[![CI](https://github.com/KubaCzech/STRIDE/actions/workflows/ci.yml/badge.svg)](https://github.com/KubaCzech/STRIDE/actions/workflows/ci.yml)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/KubaCzech/STRIDE/blob/main/LICENSE)

[Website](https://michalredm.github.io/stride-website/) &bull; [Live Dashboard](https://stream-insight-and-drift-explanation.streamlit.app/) &bull; [Springer Chapter](https://link.springer.com/chapter/10.1007/978-3-032-37685-5_32) &bull; [Paper (PDF)](https://michalredm.github.io/stride-website/assets/pdf/paper.pdf) &bull; [Architecture](#why-stride) &bull; [Installation](#installation) &bull; [Citation](#citation)

![The decision boundary tab of the STRIDE dashboard: the boundary of the classifier before and after a drift](https://raw.githubusercontent.com/KubaCzech/STRIDE/main/docs/assets/dashboard/decision-boundary.png)

STRIDE is a library and a dashboard over the same code. Every method takes its parameters in the constructor and the
data in the call, and returns a result object with tables and Matplotlib figures:

```python
from stride.datasets import SeaDriftDataset
from stride.importance import FeatureImportanceExplainer
from stride.stats import StatisticalTestsDetector

# A stream whose concept changes at sample 1000, cut into the window before and the window after
X, y = SeaDriftDataset().generate(n_samples_before=1000, n_samples_after=1000, random_seed=42)
X_before, y_before, X_after, y_after = X.iloc[:1000], y.iloc[:1000], X.iloc[1000:], y.iloc[1000:]

# Data layer: did the distribution of a feature change within a class?
result = StatisticalTestsDetector(alpha=0.05).detect(X_before, y_before, X_after, y_after)
print(result.drift, result.flagged(), sep="\n")

# Explanation layer: which features tell the two windows apart?
explanation = FeatureImportanceExplainer(analyses="drift").explain(X_before, y_before, X_after, y_after)
print(explanation.to_frame("drift_importance"))
fig = explanation.plot("drift_importance")  # a Matplotlib figure: save it or show it yourself
```

```bash
pip install stride-xai                 # the library
pip install "stride-xai[dashboard]"    # the library, every method and the dashboard
stride-dashboard                       # opens http://localhost:8501
```

**[Documentation](https://kubaczech.github.io/STRIDE/)** &bull; [Quickstart](https://kubaczech.github.io/STRIDE/getting-started/quickstart/) &bull;
[Gallery of figures](https://kubaczech.github.io/STRIDE/gallery/) &bull; [API reference](https://kubaczech.github.io/STRIDE/api/base/) &bull;
[Changelog](https://github.com/KubaCzech/STRIDE/blob/main/CHANGELOG.md)

---

## Why STRIDE

A drift detector such as DDM or ADWIN signals that the accuracy of a classifier dropped. It does not say what changed
in the data, which features are responsible, or whether the stream returned to a concept it has seen before. STRIDE
answers these questions with three layers that work on the same windows of the stream:

![The architecture of STRIDE: datasets feed three layers, every method returns a result object, used from code or from the dashboard](https://raw.githubusercontent.com/KubaCzech/STRIDE/main/docs/assets/architecture.png)

| Layer | Question | Methods | Package |
| :--- | :--- | :--- | :--- |
| **Data** | How did the data change? | Kolmogorov-Smirnov and Anderson-Darling tests, Wasserstein distance, Jensen-Shannon divergence, class-conditional descriptive statistics | `stride.stats` |
| | | X-means clusters of every class tracked between windows (appeared, disappeared, moved), with a permutation test | `stride.clustering` |
| **Model** | When does the model degrade? | DDM, EDDM, FHDDM, HDDM-A, HDDM-W and ADWIN from [River](https://riverml.xyz/) on the error stream; the onset, the detection and the end of every drift | `stride.drift` |
| **Explanation** | Where and why? | Decision boundary maps with SSNP, and rules for the region where the two classifiers disagree | `stride.boundary` |
| | | Features that drive the drift: permutation importance, SHAP and LIME | `stride.importance` |
| | | Recurring concepts: prototypes of every window and the distances between the windows | `stride.recurrence` |

Every figure of every layer is in the [gallery](https://kubaczech.github.io/STRIDE/gallery/), next to the code that draws it.

---

## The Dashboard

The dashboard (`stride-dashboard`) is a client of the public API: a tab reads the settings, calls the library and
shows the result, so everything on the screen can be reproduced in a script. A hosted copy runs at
[stream-insight-and-drift-explanation.streamlit.app](https://stream-insight-and-drift-explanation.streamlit.app/).

| Feature importance | Clusters before and after |
| :---: | :---: |
| ![The feature importance tab](https://raw.githubusercontent.com/KubaCzech/STRIDE/main/docs/assets/dashboard/feature-importance.png) | ![The clustering tab](https://raw.githubusercontent.com/KubaCzech/STRIDE/main/docs/assets/dashboard/clustering.png) |

It also imports CSV files and stitches streams with a known drift out of them. Imported datasets are saved in the data
directory of the user; `STRIDE_DATA_DIR` moves it.

---

## Installation

STRIDE needs Python 3.11 to 3.14. The base package holds the datasets, the statistical detectors, the error-rate
detectors, the model wrappers and permutation importance; the other methods come with extras:

| Extra | Adds |
| :--- | :--- |
| `stride-xai[xai]` | SHAP and LIME explainers |
| `stride-xai[clustering]` | X-means, HDBSCAN and UMAP: cluster dynamics and recurring concepts |
| `stride-xai[deeplearning]` | TensorFlow: decision boundary maps with SSNP |
| `stride-xai[vis]` | Plotly: the interactive figures |
| `stride-xai[xai-full]` | all of the above |
| `stride-xai[dashboard]` | all of the above and Streamlit |
| `stride-xai[all]` | the dashboard and the documentation tools |

A method whose extra is missing raises `OptionalDependencyError` with the command that installs it.

To work on STRIDE itself:

```bash
git clone https://github.com/KubaCzech/STRIDE.git
cd STRIDE
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dashboard,dev]"
pytest
```

[CONTRIBUTING.md](https://github.com/KubaCzech/STRIDE/blob/main/CONTRIBUTING.md) describes the checks a change has to
pass, and the [code of conduct](https://github.com/KubaCzech/STRIDE/blob/main/CODE_OF_CONDUCT.md) applies to everyone
who takes part.

---

## Streams and Models

* **Streams with one known drift**: SEA, rotating hyperplane, RBF and linear weight inversion.
* **Streams with several concepts**: SEA, Sine, STAGGER, Mixed, Plane, RBF and Random Tree.
* **Real streams**: Electricity, and the datasets of River (`RiverDataset`).
* **Your own data**: a CSV file, also stitched into a stream with a known drift (`FeatureMatcher`, `DriftBlender`).
* **Models**: a multi-layer perceptron and a random forest behind one `fit`/`predict` interface. The explainers
  also take any classifier with the scikit-learn interface (`fit`, `predict`, `predict_proba`), and the error stream
  any classifier with `partial_fit`.

---

## Citation

If you use STRIDE in your research, please cite our paper from the **ECML PKDD 2026 Demo Track**:

```bibtex
@inproceedings{nagorka2026stride,
  title     = {{STReam Insight and Drift Explanation (STRIDE): A Python Toolkit for Concept Drift Detection and Explanation}},
  author    = {Nag{\'o}rka, Wojciech and Redmer, Micha{\l} and Czech, Kuba and Aksoy, Deniz and Stefanowski, Jerzy},
  booktitle = {Machine Learning and Knowledge Discovery in Databases. Applied Data Science Track, Demo Track and Industrial Track (ECML PKDD)},
  series    = {Lecture Notes in Computer Science},
  pages     = {348--352},
  year      = {2026},
  publisher = {Springer, Cham},
  doi       = {10.1007/978-3-032-37685-5_32},
  url       = {https://link.springer.com/chapter/10.1007/978-3-032-37685-5_32}
}
```

---

## Authors & Acknowledgments

* **Wojciech Nagórka** &bull; Poznań University of Technology
* **Michał Redmer** &bull; Poznań University of Technology
* **Kuba Czech** &bull; Poznań University of Technology
* **Deniz Aksoy** &bull; Poznań University of Technology
* **Jerzy Stefanowski** &bull; Poznań University of Technology

**Funding**: The research by Jerzy Stefanowski was funded by the National Science Centre, Poland, under OPUS grant no. `2023/51/B/ST6/00545`.

Project Website: [https://michalredm.github.io/stride-website/](https://michalredm.github.io/stride-website/)

---

## License

This project is licensed under the MIT License. See the [LICENSE](https://github.com/KubaCzech/STRIDE/blob/main/LICENSE) file for details.
