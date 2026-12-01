"""
utils.py -- Small formatting helpers shared by every step.

The console output is intentionally formatted with clear banners and
fixed-width tables so that it is readable in a screenshot and can be pasted
straight into the report appendix.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless rendering: no display needed, saves PNGs

import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

from config import FIGURE_DIR, ensure_dirs

WIDTH = 78


def banner(title: str, char: str = "=") -> None:
    """Print a full-width banner so each step is easy to crop in a screenshot."""
    line = char * WIDTH
    print()
    print(line)
    print(title.center(WIDTH))
    print(line)


def section(title: str) -> None:
    """Print a smaller sub-heading."""
    print()
    print(f"--- {title} " + "-" * max(0, WIDTH - len(title) - 5))


def note(text: str) -> None:
    """Print an indented explanatory note."""
    for line in text.strip().splitlines():
        print(f"    {line}")


def kv(key: str, value: Any, width: int = 30) -> None:
    """Print an aligned key -> value pair."""
    print(f"    {key:<{width}} : {value}")


def save_json(path: Path | str, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)
    print(f"\n    [saved] {path}")


def load_json(path: Path | str) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def save_fig(fig: plt.Figure, name: str, dpi: int = 150) -> Path:
    """Save a figure into reports/figures and echo the path."""
    ensure_dirs()
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"    [figure] {path}")
    return path


def dataset_summary(y_true, y_pred, title: str = "") -> dict:
    """One-line metric summary used to build comparison tables."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def print_metric_table(rows: list[dict], headers: list[str]) -> None:
    """Print a clean fixed-width table."""
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = "    " + "  ".join("-" * w for w in widths)
    print("    " + "  ".join(str(h).ljust(w) for h, w in zip(headers, widths)))
    print(line)
    for row in rows:
        print("    " + "  ".join(str(c).ljust(w) for c, w in zip(row, widths)))


def require_python_310() -> None:
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10+ is required.")


__all__ = [
    "banner", "section", "note", "kv", "save_json", "load_json",
    "save_fig", "dataset_summary", "print_metric_table", "require_python_310",
]
