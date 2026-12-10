"""Take the screenshots of the dashboard: `docs/assets/dashboard/*.png`.

The script drives a running dashboard with a headless browser. It needs Playwright, which is not a
dependency of the project, so both are started by hand, from the repository root::

    stride-dashboard --server.port 8765 --server.headless true
    uv run --no-project --with playwright python -m playwright install chromium-headless-shell
    uv run --no-project --with playwright python scripts/take_screenshots.py http://localhost:8765

The screenshots show the default stream (SEA, the concept changes at sample 10 000) with the two
analysis windows on both sides of the change. Start the dashboard with an empty data directory
(`STRIDE_DATA_DIR`) to keep imported datasets out of the pictures.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "assets" / "dashboard"
WINDOW_BEFORE, WINDOW_AFTER = 9, 10
# The tab, how far the page is scrolled down (pixels) and the name of the file.
SHOTS = [
    ("Decision Boundary", 330, "decision-boundary"),
    ("Feature Importance", 0, "feature-importance"),
    ("Clustering", 800, "clustering"),
    ("Statistical Tests", 500, "statistical-tests"),
]

__all__ = ["main", "take"]


def _settle(page: Any, extra: int = 1500) -> None:
    """Wait until Streamlit has finished running the script."""
    page.wait_for_timeout(1500)
    app = page.locator('[data-testid="stApp"]')
    for _ in range(900):
        running = app.get_attribute("data-test-script-state") == "running"
        if not running and page.locator('[data-testid="stSpinner"]').count() == 0:
            break
        page.wait_for_timeout(1000)
    page.wait_for_timeout(extra)


def _set_number(page: Any, label: str, value: int) -> None:
    field = page.get_by_label(label, exact=True)
    field.fill(str(value))
    field.press("Enter")
    _settle(page)


def take(url: str, output: Path = OUTPUT) -> list[Path]:
    """Take one screenshot per entry of `SHOTS`.

    Args:
        url: Address of the running dashboard.
        output: Directory the images are written to.

    Returns:
        The paths of the images.

    Raises:
        RuntimeError: If a tab shows an exception.
    """
    from playwright.sync_api import sync_playwright

    output.mkdir(parents=True, exist_ok=True)
    written = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5)
        page.goto(url, wait_until="networkidle")
        _settle(page, 3000)
        _set_number(page, "After", WINDOW_AFTER)
        _set_number(page, "Before", WINDOW_BEFORE)
        for tab, scroll, name in SHOTS:
            page.get_by_text(tab, exact=True).first.click()
            _settle(page)
            if page.locator('[data-testid="stException"]').count():
                raise RuntimeError(f"The tab {tab!r} shows an exception.")
            page.mouse.move(900, 500)
            page.mouse.wheel(0, scroll)
            page.wait_for_timeout(1500)
            written.append(output / f"{name}.png")
            page.screenshot(path=str(written[-1]))
            page.mouse.wheel(0, -100_000)
            page.wait_for_timeout(500)
        browser.close()
    return written


def main() -> None:
    """Take the screenshots of the dashboard at the address given on the command line."""
    for path in take(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"):
        print(path.relative_to(ROOT))  # noqa: T201


if __name__ == "__main__":
    main()
