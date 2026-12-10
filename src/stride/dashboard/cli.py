"""Command that starts the dashboard."""

import sys
from collections.abc import Sequence
from pathlib import Path

from stride.exceptions import OptionalDependencyError

__all__ = ["app_path", "main"]


def app_path() -> Path:
    """Return the path of the Streamlit script of the dashboard."""
    return Path(__file__).with_name("app.py")


def main(argv: Sequence[str] | None = None) -> int:
    """Start the dashboard with Streamlit.

    Args:
        argv: Options passed on to `streamlit run`, for example `["--server.port", "8502"]`; by
            default the arguments of the command line.

    Returns:
        The exit code of Streamlit.

    Raises:
        OptionalDependencyError: If Streamlit is not installed.
    """
    try:
        from streamlit.web import cli as streamlit_cli
    except ImportError as error:
        raise OptionalDependencyError("streamlit", "the dashboard", "dashboard") from error

    options = list(sys.argv[1:] if argv is None else argv)
    sys.argv = ["streamlit", "run", str(app_path()), *options]
    return streamlit_cli.main()


if __name__ == "__main__":
    sys.exit(main())
