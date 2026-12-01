"""
build_report_html.py -- Convert reports/REPORT.md into a self-contained
reports/REPORT.html.

Every image (4 figures + 7 terminal screenshots) is base64-embedded, so the
resulting single HTML file can be opened, printed to PDF or submitted without
shipping the image folders around.

Usage:
    python src/build_report_html.py            # self-contained (default)
    python src/build_report_html.py --external # keep relative image paths
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

from config import REPORT_DIR, ensure_dirs
from utils import banner, kv, note, require_python_310, section

REPORT_MD = REPORT_DIR / "REPORT.md"
REPORT_HTML = REPORT_DIR / "REPORT.html"
REPORT_PDF = REPORT_DIR / "REPORT.pdf"

CHROME_CANDIDATES = ["google-chrome-stable", "google-chrome",
                     "chromium", "chromium-browser", "chrome"]

CSS = """
:root { --ink:#1a1a1a; --muted:#5c6670; --accent:#b3541e; --line:#e3e6ea; }
* { box-sizing: border-box; }
body {
  font-family: -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  color: var(--ink); line-height: 1.62; margin: 0; background: #f4f5f7;
}
.sheet {
  max-width: 940px; margin: 0 auto; background: #fff; padding: 56px 64px 80px;
  box-shadow: 0 1px 4px rgba(0,0,0,.08);
}
h1 { font-size: 30px; line-height:1.25; border-bottom: 3px solid var(--accent);
     padding-bottom: 12px; margin-bottom: 6px; }
h2 { font-size: 22px; margin-top: 44px; color: var(--accent);
     border-bottom: 1px solid var(--line); padding-bottom: 6px; }
h3 { font-size: 17px; margin-top: 30px; }
h4 { font-size: 15px; margin-top: 22px; }
p, li { font-size: 15px; }
table { border-collapse: collapse; width: 100%; margin: 16px 0; font-size: 13.5px; }
th, td { border: 1px solid var(--line); padding: 7px 10px; text-align: left;
         vertical-align: top; }
th { background: #f0f2f5; font-weight: 600; }
tr:nth-child(even) td { background: #fafbfc; }
code { font-family: "SF Mono", Menlo, Consolas, "DejaVu Sans Mono", monospace;
       font-size: 13px; background: #f0f2f5; padding: 1px 5px; border-radius: 4px; }
pre { background: #1e1e1e; color: #d4d4d4; padding: 16px 18px; border-radius: 8px;
      overflow-x: auto; line-height: 1.5; }
pre code { background: none; color: inherit; font-size: 13.5px; padding: 0; }
blockquote { margin: 18px 0; padding: 10px 18px; background: #fff8f2;
             border-left: 4px solid var(--accent); color: #4a4a4a; }
blockquote p { margin: 4px 0; }
img { max-width: 100%; height: auto; display: block; margin: 10px auto;
      border: 1px solid var(--line); border-radius: 6px; }
figure { margin: 26px 0; }
figcaption, em { color: var(--muted); font-size: 13px; }
hr { border: 0; border-top: 1px solid var(--line); margin: 40px 0; }
strong { color: #000; }
@media print {
  body { background: #fff; }
  .sheet { box-shadow: none; max-width: none; padding: 0; }
  h2 { page-break-after: avoid; } img, table, pre { page-break-inside: avoid; }
  a { color: inherit; text-decoration: none; }
}
"""

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Machine Learning Malware Classifier — Ransomware Detection</title>
<style>{css}</style>
</head>
<body><div class="sheet">
{body}
<hr>
<p style="color:#8a9199;font-size:12px">Generated from reports/REPORT.md by
src/build_report_html.py — figures and console screenshots embedded as base64,
so this file is fully self-contained.</p>
</div></body>
</html>
"""


def embed_images(html: str, base_dir: Path) -> str:
    """Replace every <img ... src="relative/path.png"> with a base64 data URI."""

    def repl(match: re.Match) -> str:
        tag = match.group(0)                       # the whole <img ...> element
        src_match = re.search(r'src="([^"]+)"', tag)
        if not src_match:
            return tag
        src = src_match.group(1)
        if src.startswith(("http://", "https://", "data:")):
            return tag
        path = (base_dir / src).resolve()
        if not path.exists():
            return tag
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return tag.replace(f'src="{src}"', f'src="data:{mime};base64,{b64}"')

    return re.sub(r"<img\b[^>]*>", repl, html)


def export_pdf() -> Path | None:
    """Print the HTML report to PDF with headless Chrome, if one is installed."""
    chrome = next((c for c in CHROME_CANDIDATES if shutil.which(c)), None)
    if chrome is None:
        return None
    cmd = [
        chrome, "--headless", "--disable-gpu", "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={REPORT_PDF}",
        REPORT_HTML.as_uri(),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return REPORT_PDF if REPORT_PDF.exists() else None


def main() -> None:
    require_python_310()
    ensure_dirs()

    banner("BUILDING SELF-CONTAINED HTML REPORT")
    if not REPORT_MD.exists():
        raise SystemExit(f"[ERROR] {REPORT_MD} not found.")

    md_text = REPORT_MD.read_text(encoding="utf-8")
    body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists"],
    )

    external = "--external" in sys.argv
    if external:
        html = TEMPLATE.format(css=CSS, body=body)
        kv("Image handling", "relative paths (reports/ folder must travel with it)")
    else:
        body = embed_images(body, REPORT_MD.parent)
        html = TEMPLATE.format(css=CSS, body=body)
        kv("Image handling", "base64-embedded (single portable file)")

    REPORT_HTML.write_text(html, encoding="utf-8")

    size_kb = REPORT_HTML.stat().st_size / 1024
    section("Output")
    kv("Report (Markdown)", REPORT_MD)
    kv("Report (HTML)", REPORT_HTML)
    kv("Size", f"{size_kb:,.0f} KiB")
    kv("Images embedded", len(re.findall(r'data:image/png;base64', html)))

    pdf = export_pdf()
    if pdf:
        kv("Report (PDF)", f"{pdf}  ({pdf.stat().st_size / 1024 / 1024:.1f} MiB)")
    else:
        kv("Report (PDF)", "skipped -- no Chrome/Chromium found")

    note("""
        REPORT.html is self-contained: open it in any browser and use
        Print -> Save as PDF, or just use the REPORT.pdf generated above.
    """)


if __name__ == "__main__":
    main()
