"""Configuration shared by all tests."""

import os
import tempfile

# Figures are created in the worker threads of Streamlit's AppTest, which the window backend of
# macOS refuses. Without this the result would depend on which test imports Matplotlib first.
os.environ.setdefault("MPLBACKEND", "Agg")

# The registry of saved datasets is read when `stride.datasets` is imported. The tests must not
# depend on, or write to, the datasets a developer saved on this machine.
os.environ["STRIDE_DATA_DIR"] = tempfile.mkdtemp(prefix="stride-tests-")
