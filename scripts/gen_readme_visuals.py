#!/usr/bin/env python3
"""Generate high-contrast WCAG-AAA SVG speedup pills and hero overview chart for README.md."""
import html
import math
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
BADGE_DIR = ROOT / "assets" / "badges"
HERO_SVG = ROOT / "assets" / "speedup_overview.svg"


def parse_peak_x(label: str) -> float:
    """Extract peak speedup multiplier from a badge label (returns 0.0 for slowdowns/fallback)."""
    low = label.lower()
    if "slower" in low or "fallback" in low:
        return 0.0
    nums = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", label)]
    return max(nums) if nums else 1.0


def slugify(kind: str, label: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
    return f"{kind}-{s}"


def display_label(label: str) -> str:
    # Make multiplication sign crisp and consistent
    out = re.sub(r"(\d)x\b", r"\1×", label)
    out = out.replace("--", "–").replace("-", "–")
    # Restore hyphen in compound words like CPU-fallback if any
    out = out.replace("CPU–fallback", "CPU fallback")
    return out


def make_badge_svg(label: str, kind: str) -> str:
    """Create a 32px-tall high-contrast SVG pill (jet-black text on bright amber/mint)."""
    text = display_label(label)
    peak = parse_peak_x(label)
    # Estimate width cleanly (heavy 16px bold proportional sans)
    char_w = 10.2
    pad_x = 24
    width = max(116, int(round(len(text) * char_w + pad_x)))
    height = 32

    if kind == "gpu":
        bg = "#FDBA74"  # vivid warm amber-orange (WCAG AAA 11.4:1 with #090D16)
        border = "#F97316"
        fg = "#090D16"
        bar_bg = "#C2410C"
        bar_fg = "#9A3412"
    elif kind == "cpu":
        bg = "#86EFAC"  # crisp bright green (WCAG AAA 13.1:1 with #090D16)
        border = "#22C55E"
        fg = "#090D16"
        bar_bg = "#15803D"
        bar_fg = "#14532D"
    else:  # neutral / slower-vs-GPU fallback
        bg = "#1E293B"
        border = "#475569"
        fg = "#CBD5E1"
        bar_bg = "#334155"
        bar_fg = "#64748B"

    # Log10 speed meter along bottom edge (1x -> 5000x)
    if peak >= 1.0:
        frac = min(1.0, max(0.08, math.log10(max(peak, 1.05)) / math.log10(5200.0)))
    else:
        frac = 0.0
    bar_w = int(round((width - 12) * frac))
    esc = html.escape(text)

    bar_svg = ""
    if bar_w > 0:
        bar_svg = (
            f'  <rect x="6" y="{height - 6}" width="{width - 12}" height="3" rx="1.5" fill="{bar_bg}" opacity="0.22"/>\n'
            f'  <rect x="6" y="{height - 6}" width="{bar_w}" height="3" rx="1.5" fill="{bar_fg}" opacity="0.85"/>\n'
        )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{esc}">
  <rect x="0.75" y="0.75" width="{width - 1.5}" height="{height - 1.5}" rx="7" fill="{bg}" stroke="{border}" stroke-width="1.5"/>
{bar_svg}  <text x="{width / 2:.1f}" y="{(height - 3) / 2 + 5.5:.1f}" text-anchor="middle" font-family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif" font-size="16" font-weight="800" fill="{fg}" letter-spacing="-0.2">{esc}</text>
</svg>
'''


def make_hero_svg(tools_data: list[dict]) -> str:
    """Render a crisp dark-card horizontal log-scale speedup bar chart for all native tools."""
    # Sort descending by peak speedup across GPU & CPU
    items = sorted(
        tools_data,
        key=lambda d: max(d.get("gpu_peak", 0.0), d.get("cpu_peak", 0.0)),
        reverse=True,
    )

    width = 980
    left_pad = 175
    right_pad = 165
    top_pad = 68
    bottom_pad = 42
    row_h = 26
    chart_w = width - left_pad - right_pad
    height = top_pad + len(items) * row_h + bottom_pad

    max_val = 6000.0
    log_max = math.log10(max_val)

    def x_for(v: float) -> float:
        if v <= 1.0:
            return left_pad
        return left_pad + (math.log10(min(v, max_val)) / log_max) * chart_w

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="FastBio Peak Speedups Overview">',
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" fill="#0D1117" stroke="#30363D" stroke-width="1.2"/>',
        '  <text x="24" y="31" font-family="Inter, -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="18" font-weight="800" fill="#F8FAFC">FastBio Peak Speedups vs Upstream Tools (Log Scale)</text>',
        '  <text x="24" y="50" font-family="Inter, -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="12" font-weight="500" fill="#94A3B8">Head-to-head parity benchmarks across all 28 native Rust / C SIMD / CUDA drop-in tools</text>',
        # Legend top-right
        f'  <rect x="{width - 235}" y="18" width="12" height="12" rx="3" fill="#FB923C"/>',
        f'  <text x="{width - 218}" y="28.5" font-family="Inter, -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="12.5" font-weight="700" fill="#FDBA74">GPU (CUDA)</text>',
        f'  <rect x="{width - 125}" y="18" width="12" height="12" rx="3" fill="#4ADE80"/>',
        f'  <text x="{width - 108}" y="28.5" font-family="Inter, -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="12.5" font-weight="700" fill="#86EFAC">CPU (SIMD)</text>',
    ]

    # Gridlines at 1x, 10x, 100x, 1000x, 5000x
    ticks = [(1, "1×"), (10, "10×"), (100, "100×"), (1000, "1,000×"), (5000, "5,000×")]
    y0 = top_pad - 6
    y1 = top_pad + len(items) * row_h + 4
    for val, lbl in ticks:
        gx = x_for(val)
        lines.append(
            f'  <line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y1}" stroke="#21262D" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'  <text x="{gx:.1f}" y="{y1 + 18}" text-anchor="middle" font-family="Inter, -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="11.5" font-weight="600" fill="#8B949E">{lbl}</text>'
        )

    for idx, d in enumerate(items):
        ry = top_pad + idx * row_h
        if idx % 2 == 0:
            lines.append(
                f'  <rect x="14" y="{ry - 2}" width="{width - 28}" height="{row_h}" rx="4" fill="#161B22" opacity="0.65"/>'
            )

        name = html.escape(d["name"])
        lines.append(
            f'  <text x="{left_pad - 12}" y="{ry + 14.5}" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="12.5" font-weight="700" fill="#E6EDF3">{name}</text>'
        )

        g_val = d.get("gpu_peak", 0.0)
        c_val = d.get("cpu_peak", 0.0)
        has_both = g_val > 1.0 and c_val > 1.0

        def fmt_x(v: float) -> str:
            if v >= 100:
                return f"{v:,.0f}×"
            if v >= 10:
                return f"{v:.0f}×" if abs(v - round(v)) < 0.05 else f"{v:.1f}×"
            return f"{v:.1f}×"

        if has_both:
            gw = max(4.0, x_for(g_val) - left_pad)
            cw = max(4.0, x_for(c_val) - left_pad)
            lines.append(
                f'  <rect x="{left_pad}" y="{ry + 2}" width="{gw:.1f}" height="8.5" rx="2.5" fill="#FB923C"/>'
            )
            lines.append(
                f'  <rect x="{left_pad}" y="{ry + 12}" width="{cw:.1f}" height="8.5" rx="2.5" fill="#4ADE80"/>'
            )
            # Put concise label at the tip of the longer bar
            tip_x = max(x_for(g_val), x_for(c_val)) + 8
            lbl = f"{fmt_x(g_val)} GPU · {fmt_x(c_val)} CPU"
            lines.append(
                f'  <text x="{tip_x:.1f}" y="{ry + 15}" font-family="Inter, -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="11.5" font-weight="800" fill="#F8FAFC">{html.escape(lbl)}</text>'
            )
        elif g_val > 1.0:
            gw = max(4.0, x_for(g_val) - left_pad)
            lines.append(
                f'  <rect x="{left_pad}" y="{ry + 4.5}" width="{gw:.1f}" height="12" rx="3" fill="#FB923C"/>'
            )
            lines.append(
                f'  <text x="{left_pad + gw + 8:.1f}" y="{ry + 14.5}" font-family="Inter, -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="12" font-weight="800" fill="#FDBA74">{fmt_x(g_val)} GPU</text>'
            )
        elif c_val > 1.0:
            cw = max(4.0, x_for(c_val) - left_pad)
            lines.append(
                f'  <rect x="{left_pad}" y="{ry + 4.5}" width="{cw:.1f}" height="12" rx="3" fill="#4ADE80"/>'
            )
            lines.append(
                f'  <text x="{left_pad + cw + 8:.1f}" y="{ry + 14.5}" font-family="Inter, -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="12" font-weight="800" fill="#86EFAC">{fmt_x(c_val)} CPU</text>'
            )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> None:
    BADGE_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any old badges to keep directory clean
    for old in BADGE_DIR.glob("*.svg"):
        old.unlink()

    txt = README.read_text(encoding="utf-8")

    # 1. Extract native tools data for hero chart
    native_section = txt.split("## Install a Single Tool")[0]
    tools_map: dict[str, dict] = {}
    cur_tool = None
    for tr in re.findall(r"<tr>(.*?)</tr>", native_section, re.S):
        m_tool = re.search(r'<a href="tools/([^/]+)/README\.md">([^<]+)</a>', tr)
        if m_tool:
            cur_tool = m_tool.group(2)
            tools_map.setdefault(cur_tool, {"name": cur_tool, "gpu_peak": 0.0, "cpu_peak": 0.0})
        m_mode = re.search(r"<b>(GPU|CPU)</b>", tr)
        m_badge = re.search(r'<img [^>]*alt="([^"]+)"', tr)
        if cur_tool and m_mode and m_badge:
            peak = parse_peak_x(m_badge.group(1))
            if m_mode.group(1) == "GPU":
                tools_map[cur_tool]["gpu_peak"] = max(tools_map[cur_tool]["gpu_peak"], peak)
            else:
                tools_map[cur_tool]["cpu_peak"] = max(tools_map[cur_tool]["cpu_peak"], peak)

    HERO_SVG.write_text(make_hero_svg(list(tools_map.values())), encoding="utf-8")
    print(f"Wrote {HERO_SVG} ({len(tools_map)} tools)")

    # 2. Replace every speedup badge <img> in README.md with high-contrast local SVG pill
    badge_re = re.compile(
        r'<img height="\d+" src="(?:https://img\.shields\.io/badge/[^"]+|assets/badges/[^"]+)" alt="([^"]+)">'
    )

    out_lines = []
    cur_mode = "cpu"
    generated = 0
    for line in txt.splitlines(keepends=True):
        if "<b>GPU</b>" in line:
            cur_mode = "gpu"
        elif "<b>CPU</b>" in line:
            cur_mode = "cpu"

        def repl(m: re.Match) -> str:
            nonlocal generated
            alt = m.group(1)
            low = alt.lower()
            if "slower" in low or "fallback" in low:
                kind = "neutral"
            elif "F97316" in m.group(0) or "gpu-" in m.group(0) or cur_mode == "gpu":
                kind = "gpu"
            else:
                kind = "cpu"
            slug = slugify(kind, alt)
            svg_path = BADGE_DIR / f"{slug}.svg"
            svg_path.write_text(make_badge_svg(alt, kind), encoding="utf-8")
            generated += 1
            return f'<img height="30" src="assets/badges/{slug}.svg" alt="{html.escape(alt)}">'

        out_lines.append(badge_re.sub(repl, line))

    new_txt = "".join(out_lines)

    # 3. Embed hero SVG chart right under "## Overview of All 28 Native Tools" if not already present
    hero_block = (
        '<p align="center">\n'
        '  <img src="assets/speedup_overview.svg" alt="FastBio Peak Speedups Overview" width="100%">\n'
        '</p>\n\n'
    )
    if "assets/speedup_overview.svg" not in new_txt:
        new_txt = new_txt.replace(
            "## Overview of All 28 Native Tools\n\n",
            f"## Overview of All 28 Native Tools\n\n{hero_block}",
            1,
        )

    README.write_text(new_txt, encoding="utf-8")
    print(f"Generated {generated} badge references ({len(list(BADGE_DIR.glob('*.svg')))} unique SVGs)")


if __name__ == "__main__":
    main()
