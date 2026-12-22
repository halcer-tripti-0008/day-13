"""Minimal SVG chart writer.

The environment for this task blocks the compiled matplotlib extension, so the
learning-curve figure is emitted as plain SVG: no plotting dependency, and the
file opens in any browser.  Layout is fixed-size and deterministic, which also
keeps the committed artifact diff-friendly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

Palette = Dict[str, str]

DEFAULT_COLORS = {
    "train_loss": "#1f4e79",
    "validation_loss": "#c00000",
    "validation_f1": "#2e7d32",
    "validation_roc_auc": "#6a1b9a",
    "train_accuracy": "#1f4e79",
    "validation_accuracy": "#c00000",
}


def _escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _format_tick(value: float) -> str:
    if value == 0:
        return "0"
    magnitude = max(abs(value), 1e-12)
    if magnitude >= 1000:
        return f"{value:,.0f}"
    if magnitude >= 10:
        return f"{value:.1f}"
    if magnitude >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def line_chart(
    path: Path,
    series: Sequence[Dict[str, object]],
    title: str,
    x_label: str,
    y_label: str,
    width: int = 780,
    height: int = 440,
    y_bounds: Optional[Tuple[float, float]] = None,
    annotations: Optional[Sequence[Tuple[float, float, str]]] = None,
) -> Path:
    """Write a multi-series line chart to ``path``.

    ``series`` items are ``{"name", "points": [(x, y), ...], "color"?, "dashed"?}``.
    """
    if not series:
        raise ValueError("line_chart needs at least one series")

    all_points: List[Tuple[float, float]] = []
    for item in series:
        points = list(item["points"])  # type: ignore[arg-type]
        if not points:
            raise ValueError(f"series {item.get('name')!r} has no points")
        all_points.extend((float(x), float(y)) for x, y in points)

    xs = [point[0] for point in all_points]
    ys = [point[1] for point in all_points]
    x_min, x_max = min(xs), max(xs)
    if x_max == x_min:
        x_max = x_min + 1.0
    if y_bounds is None:
        y_min, y_max = min(ys), max(ys)
        padding = (y_max - y_min) * 0.08 or 0.05
        y_min, y_max = y_min - padding, y_max + padding
    else:
        y_min, y_max = y_bounds
    if y_max == y_min:
        y_max = y_min + 1.0

    left, right, top, bottom = 78, width - 210, 54, height - 58
    plot_w = right - left
    plot_h = bottom - top

    def sx(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_w

    def sy(value: float) -> float:
        return bottom - (value - y_min) / (y_max - y_min) * plot_h

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="28" font-size="17" font-weight="600" fill="#111111">{_escape(title)}</text>',
    ]

    # -- grid + ticks -------------------------------------------------------
    for step in range(6):
        x_value = x_min + (x_max - x_min) * step / 5.0
        x_pixel = sx(x_value)
        parts.append(
            f'<line x1="{x_pixel:.1f}" y1="{top}" x2="{x_pixel:.1f}" y2="{bottom}" '
            'stroke="#e6e6e6" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x_pixel:.1f}" y="{bottom + 20}" font-size="11" fill="#444444" '
            f'text-anchor="middle">{_format_tick(x_value)}</text>'
        )

    for step in range(6):
        y_value = y_min + (y_max - y_min) * step / 5.0
        y_pixel = sy(y_value)
        parts.append(
            f'<line x1="{left}" y1="{y_pixel:.1f}" x2="{right}" y2="{y_pixel:.1f}" '
            'stroke="#eeeeee" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y_pixel + 4:.1f}" font-size="11" fill="#444444" '
            f'text-anchor="end">{_format_tick(y_value)}</text>'
        )

    # -- axes ---------------------------------------------------------------
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#333333" stroke-width="1.4"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#333333" stroke-width="1.4"/>')
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 16}" font-size="12" fill="#222222" '
        f'text-anchor="middle">{_escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="18" y="{top + plot_h / 2:.1f}" font-size="12" fill="#222222" '
        f'text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.1f})">{_escape(y_label)}</text>'
    )

    # -- series -------------------------------------------------------------
    legend_y = top + 6
    for item in series:
        name = str(item.get("name", "series"))
        color = str(item.get("color") or DEFAULT_COLORS.get(name, "#333333"))
        dashed = bool(item.get("dashed", False))
        dash_attr = ' stroke-dasharray="7 5"' if dashed else ""
        points = [(float(x), float(y)) for x, y in item["points"]]
        coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in points)
        parts.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.2" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash_attr}/>'
        )
        parts.append(f'<line x1="{right + 18}" y1="{legend_y}" x2="{right + 46}" y2="{legend_y}" stroke="{color}" stroke-width="2.6"{dash_attr}/>')
        parts.append(
            f'<text x="{right + 52}" y="{legend_y + 4}" font-size="11.5" fill="#222222">{_escape(name)}</text>'
        )
        legend_y += 22

    # -- annotations --------------------------------------------------------
    for x_value, y_value, label in annotations or []:
        parts.append(f'<circle cx="{sx(x_value):.1f}" cy="{sy(y_value):.1f}" r="4" fill="#ff8f00" stroke="#ffffff" stroke-width="1.2"/>')
        parts.append(
            f'<text x="{sx(x_value) + 8:.1f}" y="{sy(y_value) - 8:.1f}" font-size="11" fill="#8a4b00">{_escape(label)}</text>'
        )

    parts.append("</svg>")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path


def bar_chart(
    path: Path,
    categories: Sequence[str],
    series: Sequence[Dict[str, object]],
    title: str,
    y_label: str,
    width: int = 720,
    height: int = 420,
    y_max: Optional[float] = None,
) -> Path:
    """Grouped bar chart (used for the clean-vs-leaky ablation)."""
    if not categories or not series:
        raise ValueError("bar_chart needs categories and at least one series")

    values = [float(v) for item in series for v in item["values"]]  # type: ignore[index]
    top_value = y_max if y_max is not None else max(values) * 1.15
    left, right, top, bottom = 78, width - 190, 54, height - 74
    plot_w, plot_h = right - left, bottom - top
    n_groups = len(categories)
    n_series = len(series)
    group_w = plot_w / n_groups
    bar_w = group_w * 0.72 / n_series

    def sy(value: float) -> float:
        return bottom - (value / top_value) * plot_h

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="28" font-size="17" font-weight="600" fill="#111111">{_escape(title)}</text>',
    ]

    for step in range(6):
        value = top_value * step / 5.0
        y_pixel = sy(value)
        parts.append(f'<line x1="{left}" y1="{y_pixel:.1f}" x2="{right}" y2="{y_pixel:.1f}" stroke="#eeeeee"/>')
        parts.append(
            f'<text x="{left - 10}" y="{y_pixel + 4:.1f}" font-size="11" fill="#444444" text-anchor="end">'
            f'{_format_tick(value)}</text>'
        )

    for group_index, category in enumerate(categories):
        group_left = left + group_index * group_w + group_w * 0.14
        for series_index, item in enumerate(series):
            value = float(item["values"][group_index])  # type: ignore[index]
            x = group_left + series_index * bar_w
            y = sy(value)
            color = str(item.get("color", "#1f4e79"))
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w * 0.9:.1f}" height="{bottom - y:.1f}" '
                f'fill="{color}" rx="2"/>'
            )
            parts.append(
                f'<text x="{x + bar_w * 0.45:.1f}" y="{y - 6:.1f}" font-size="10.5" fill="#333333" '
                f'text-anchor="middle">{value:.3f}</text>'
            )
        parts.append(
            f'<text x="{left + group_index * group_w + group_w / 2:.1f}" y="{bottom + 20}" font-size="12" '
            f'fill="#222222" text-anchor="middle">{_escape(category)}</text>'
        )

    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#333333" stroke-width="1.4"/>')
    parts.append(
        f'<text x="18" y="{top + plot_h / 2:.1f}" font-size="12" fill="#222222" text-anchor="middle" '
        f'transform="rotate(-90 18 {top + plot_h / 2:.1f})">{_escape(y_label)}</text>'
    )
    legend_y = top + 8
    for item in series:
        parts.append(f'<rect x="{right + 18}" y="{legend_y - 9}" width="14" height="12" fill="{item.get("color", "#1f4e79")}" rx="2"/>')
        parts.append(f'<text x="{right + 38}" y="{legend_y + 2}" font-size="11.5" fill="#222222">{_escape(str(item.get("name", "")))}</text>')
        legend_y += 22

    parts.append("</svg>")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path
