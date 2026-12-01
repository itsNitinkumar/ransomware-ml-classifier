"""
make_screenshots.py -- Render the captured console output of every step as a
terminal-window screenshot.

The project's steps write plain-text logs to reports/console/step_0X.txt
(see the `| tee ...` commands in README.md). This script wraps each log in a
realistic terminal window (title bar, traffic lights, monospace font,
colour-coded PASS/FAIL/section lines) and saves it as a PNG that can be
dropped straight into the report.

Usage:
    python src/make_screenshots.py
"""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from config import CONSOLE_DIR, REPORT_DIR, ensure_dirs
from utils import banner, kv, require_python_310, section

SCREENSHOT_DIR = REPORT_DIR / "screenshots"

FONT_REGULAR = "/usr/share/fonts/TTF/DejaVuSansMono.ttf"
FONT_BOLD = "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf"
FONT_SIZE = 15
LINE_H = 22
PAD_X = 18
PAD_Y = 14
TITLEBAR_H = 34
MIN_WIDTH = 860

# Theme
BG = (30, 30, 30)
TITLEBAR = (54, 54, 54)
FG = (212, 212, 212)
DIM = (128, 128, 128)
CYAN = (86, 200, 226)
YELLOW = (226, 200, 95)
GREEN = (120, 220, 140)
RED = (240, 110, 110)
MAGENTA = (206, 145, 240)

SECTION_RE = re.compile(r"^-{2,} [^-\s].*-{2,}\s*$")
BANNER_TITLE_RE = re.compile(r"^[A-Z0-9][A-Z0-9 /:._+-]+$")


def colour_for(lines: list[str], i: int) -> tuple[tuple[int, int, int], bool]:
    """Return (colour, bold) for line i, using its neighbours for context."""
    line = lines[i]
    stripped = line.strip()

    if not stripped:
        return FG, False
    if set(stripped) == {"="}:
        return DIM, False
    # a line of '=' above AND below => centred banner title
    if (i > 0 and set(lines[i - 1].strip()) == {"="}
            and i + 1 < len(lines) and set(lines[i + 1].strip()) == {"="}
            and stripped):
        return YELLOW, True
    if SECTION_RE.match(stripped):
        return CYAN, True
    if ">>>" in line:
        return YELLOW, False
    if "[FAIL]" in line or "[ERROR]" in line or "Traceback" in line:
        return RED, True
    if "[PASS]" in line or "[OK]" in line:
        return GREEN, False
    if "[figure]" in line or "[saved]" in line:
        return MAGENTA, False
    if BANNER_TITLE_RE.match(stripped) and stripped.isupper():
        return CYAN, False
    return FG, False


def render(log_path: Path, out_path: Path) -> Path:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = [ln.rstrip() for ln in text.splitlines()]

    font = ImageFont.truetype(FONT_REGULAR, FONT_SIZE)
    font_bold = ImageFont.truetype(FONT_BOLD, FONT_SIZE)

    widths = [font.getlength(ln) for ln in lines] or [0]
    content_w = int(max(max(widths), font.getlength(log_path.stem) + 120))
    width = max(MIN_WIDTH, content_w + 2 * PAD_X)
    height = TITLEBAR_H + PAD_Y * 2 + max(1, len(lines)) * LINE_H

    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)

    # ---- title bar -------------------------------------------------------
    draw.rectangle([0, 0, width, TITLEBAR_H], fill=TITLEBAR)
    for j, colour in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        cx = 16 + j * 20
        draw.ellipse([cx - 6, TITLEBAR_H // 2 - 6, cx + 6, TITLEBAR_H // 2 + 6],
                     fill=colour)
    # resolve the real script name, e.g. step_01 -> step_01_dataset.py
    script = "step_01_dataset.py"
    matches = sorted((REPORT_DIR.parent / "src").glob(f"{log_path.stem}_*.py"))
    if matches:
        script = matches[0].name
    title = f"nitin@kali: ~/aditya  $  python src/{script}"
    tw = font.getlength(title)
    draw.text(((width - tw) / 2, TITLEBAR_H // 2), title,
              font=font, fill=(200, 200, 200), anchor="lm")

    # ---- body ------------------------------------------------------------
    y = TITLEBAR_H + PAD_Y
    for i, line in enumerate(lines):
        colour, bold = colour_for(lines, i)
        draw.text((PAD_X, y), line, font=font_bold if bold else font,
                  fill=colour, anchor="lt")
        y += LINE_H

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def main() -> None:
    require_python_310()
    ensure_dirs()
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

    banner("RENDERING CONSOLE SCREENSHOTS")
    logs = sorted(CONSOLE_DIR.glob("step_*.txt"))
    if not logs:
        raise SystemExit(f"[ERROR] no logs in {CONSOLE_DIR} -- run the 7 steps first.")

    section(f"Found {len(logs)} console logs")
    for log in logs:
        out = SCREENSHOT_DIR / f"{log.stem}.png"
        path = render(log, out)
        kv(log.name, f"{path}  ({path.stat().st_size // 1024} KiB)")

    note_lines = [
        "",
        "Screenshots are faithful renderings of the captured console output",
        "(reports/console/*.txt). For pixel-authentic captures, re-run each",
        "command in a real terminal and screenshot it the same way.",
        "",
        "Next: python src/build_report_html.py  ->  reports/REPORT.html",
    ]
    section("Done")
    for line in note_lines:
        print(f"    {line}" if line else "")


if __name__ == "__main__":
    main()
