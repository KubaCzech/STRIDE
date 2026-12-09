"""Configuration shared by all tests."""

import os

# Figures are created in the worker threads of Streamlit's AppTest, which the window backend of
# macOS refuses. Without this the result would depend on which test imports Matplotlib first.
os.environ.setdefault("MPLBACKEND", "Agg")
