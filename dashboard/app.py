"""Entry script for deployments that run a file of the repository (Streamlit Community Cloud).

The application itself is the subpackage `stride.dashboard`; locally it starts with the command
`stride-dashboard`. This file only runs the packaged script, so that a deployment whose main file is
`dashboard/app.py` keeps working.
"""

import runpy

from stride.dashboard.cli import app_path

runpy.run_path(str(app_path()), run_name="__main__")
