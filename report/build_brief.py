"""Build report/OpenMIIR_Beat_Manifolds_Brief.pdf (2 pages, US Letter) from brief.html.

Presentation layer only: the brief's numbers are transcribed from the experiment_5b reports
and outputs (see README.md); nothing here recomputes a statistic.
Renders with headless Microsoft Edge (or Chrome) so no extra Python packages are needed.

Run from the project root (after make_hero_figure.py):
    .venv\\Scripts\\python.exe report\\build_brief.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HTML = HERE / "brief.html"
PDF = HERE / "OpenMIIR_Beat_Manifolds_Brief.pdf"

CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge", "google-chrome", "chromium",
]


def browser() -> str:
    for c in CANDIDATES:
        if Path(c).exists() or shutil.which(c):
            return c
    sys.exit("No Edge/Chrome found for headless PDF printing.")


def main():
    if not (HERE / "hero_summary.png").exists():
        sys.exit("Run make_hero_figure.py first.")
    if PDF.exists():
        PDF.unlink()
    profile = tempfile.mkdtemp(prefix="brief_browser_")  # isolated profile: never attach to a running browser
    cmd = [browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
           f"--user-data-dir={profile}", "--disable-extensions",
           "--run-all-compositor-stages-before-draw", "--virtual-time-budget=4000",
           f"--print-to-pdf={PDF}", HTML.as_uri()]
    subprocess.run(cmd, capture_output=True, timeout=120)
    for _ in range(60):
        if PDF.exists() and PDF.stat().st_size > 0:
            break
        time.sleep(0.5)
    shutil.rmtree(profile, ignore_errors=True)
    if not PDF.exists():
        sys.exit("Browser did not produce the PDF.")
    pages = PDF.read_bytes().count(b"/Type /Page") - PDF.read_bytes().count(b"/Type /Pages")
    print(f"wrote {PDF} ({pages} pages)")


if __name__ == "__main__":
    main()
