# Third-party code

STRIDE is released under the MIT licence (see `LICENSE`). The files listed here were written by other authors and are included in adapted form.

## SSNP

- **Files:** `src/stride/xai/boundary/ssnp.py`
- **Origin:** <https://github.com/mespadoto/ssnp>, file `code/ssnp.py`
- **Reference:** M. Espadoto, N. S. T. Hirata, A. C. Telea, *Self-supervised Dimensionality Reduction with Neural Networks and Pseudo-labeling*, 2021.
- **Licence:** MIT, reproduced below.
- **Changes made for STRIDE:**
    - the TensorFlow import is optional, and `stride.exceptions.OptionalDependencyError` is raised when it is missing;
    - `fit` uses a sigmoid output with binary cross-entropy for two classes;
    - `save_model` and `load_model` were added;
    - the default of `verbose` is 0;
    - unused imports were removed and the code was reformatted.

```text
MIT License

Copyright (c) 2021 mespadoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## protree

- **Files:** `src/stride/xai/recurrence/protree/` and `src/stride/datasets/protree_data/` (the `protree.data` subpackage)
- **Origin:** package `protree`, version 0.1.2, <https://github.com/jkarolczak/protree>
- **Licence:** the package metadata declares the MIT licence; the upstream repository contains no licence file.
- **Changes made for STRIDE:**
    - imports point at `stride.xai.recurrence.protree` and `stride.datasets.protree_data`;
    - `np.in1d` was replaced by `np.isin` (two calls in `explainers/tree_distance.py`);
    - a leftover `icecream` debugging call was removed from `metrics/compare.py`;
    - two bare `except` clauses in `utils.py` catch `ValueError`;
    - `click` is optional in `protree_data/__init__.py`;
    - a missing import of `TPrototypes` was added in `explainers/naive.py`;
    - `_l2_distance_matrix` in `metrics/compare.py` no longer replaces the prototypes of the caller with data frames.
