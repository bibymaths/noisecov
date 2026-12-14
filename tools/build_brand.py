"""Build the noisecov brand assets in ``docs/assets/brand``.

Run with:
    python3 tools/build_brand.py

Needs Inkscape (text to outlines and PNG export), ImageMagick (``favicon.ico``) and the
Noto Sans font. The outputs are committed, so this is only needed to change the artwork.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs/assets/brand"
NAVY, GRID, COPPER, COPPER_DARK = "#1f2a44", "#34415f", "#c4692f", "#8f4a22"
BLUE, TEAL, ORANGE, RED, STEEL = "#3a8fd6", "#2ec4b6", "#ff9f1c", "#e71d36", "#8fa3c7"
XMLNS = 'xmlns="http://www.w3.org/2000/svg"'

# Noisy measurements (x, y, horizontal sd, vertical sd) on the 512 canvas.
POINTS = (
    (150, 318, 26, 14),
    (196, 296, 14, 24),
    (232, 262, 20, 12),
    (274, 270, 12, 28),
    (300, 222, 30, 16),
    (356, 200, 14, 20),
)


def gear(centre: float, outer: float, root: float, hole: float, teeth: int = 12) -> str:
    """A gear outline with a round hole, as one even-odd path."""
    step = 2 * math.pi / teeth
    points = []
    for tooth in range(teeth):
        start = tooth * step
        for offset, radius in ((0.0, root), (0.14, outer), (0.50, outer), (0.64, root)):
            angle = start + offset * step
            x, y = centre + radius * math.cos(angle), centre + radius * math.sin(angle)
            points.append(f"{x:.1f} {y:.1f}")
    ring = (
        f"M{centre - hole} {centre}a{hole} {hole} 0 1 0 {2 * hole} 0"
        f"a{hole} {hole} 0 1 0 {-2 * hole} 0Z"
    )
    return "M" + " L".join(points) + " Z" + ring


def mark(prefix: str) -> str:
    """The 512x512 mark: observed (dashed) and latent (solid) covariance ellipses."""
    bars = "".join(
        f'<path d="M{x - sx} {y}H{x + sx}M{x} {y - sy}V{y + sy}"/>' for x, y, sx, sy in POINTS
    )
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="11"/>' for x, y, _, _ in POINTS)
    return f"""<defs>
<linearGradient id="{prefix}-latent" x1="0" y1="1" x2="1" y2="0">
<stop offset="0" stop-color="{ORANGE}"/><stop offset="1" stop-color="{RED}"/></linearGradient>
<clipPath id="{prefix}-in"><circle cx="256" cy="256" r="164"/></clipPath>
<clipPath id="{prefix}-tile"><rect width="512" height="512" rx="104"/></clipPath>
</defs>
<g clip-path="url(#{prefix}-tile)"><rect width="512" height="512" fill="{NAVY}"/>
<path d="M64 0V512M0 64H512M256 0V512M0 256H512M448 0V512M0 448H512M0 0L512 512M512 0L0 512"
stroke="{GRID}" stroke-width="3" fill="none"/></g>
<path d="{gear(256, 232, 199, 172)}" fill="{COPPER}" fill-rule="evenodd"
stroke="{COPPER_DARK}" stroke-width="6" stroke-linejoin="round"/>
<circle cx="256" cy="256" r="172" fill="{NAVY}"/>
<g clip-path="url(#{prefix}-in)">
<ellipse cx="256" cy="256" rx="152" ry="96" transform="rotate(-32 256 256)"
fill="{BLUE}" fill-opacity="0.16" stroke="{STEEL}" stroke-width="7" stroke-dasharray="20 16"/>
<ellipse cx="256" cy="256" rx="118" ry="48" transform="rotate(-32 256 256)"
fill="{TEAL}" fill-opacity="0.18" stroke="url(#{prefix}-latent)" stroke-width="18"/>
<g stroke="{STEEL}" stroke-width="7" stroke-linecap="round" fill="none">{bars}</g>
<g fill="#ffffff" stroke="{NAVY}" stroke-width="4">{dots}</g>
</g>"""


def logo() -> str:
    attributes = 'viewBox="0 0 512 512" role="img" aria-label="noisecov"'
    return f"<svg {XMLNS} {attributes}>{mark('m')}</svg>\n"


def favicon() -> str:
    """A simplified mark that stays legible at 16 pixels."""
    return (
        f'<svg {XMLNS} viewBox="0 0 64 64" role="img" aria-label="noisecov">'
        f'<rect width="64" height="64" rx="14" fill="{NAVY}"/>'
        f'<path d="{gear(32, 30, 25.5, 21.5)}" fill="{COPPER}" fill-rule="evenodd"/>'
        f'<ellipse cx="32" cy="32" rx="18" ry="11" transform="rotate(-32 32 32)" fill="none" '
        f'stroke="{STEEL}" stroke-width="3" stroke-dasharray="4 3"/>'
        f'<ellipse cx="32" cy="32" rx="13" ry="5" transform="rotate(-32 32 32)" fill="{ORANGE}" '
        f'stroke="{RED}" stroke-width="2.5"/></svg>\n'
    )


def wordmark(colour: str, muted: str) -> str:
    font = "font-family:'Noto Sans';font-weight:bold"
    return (
        f'<svg {XMLNS} width="900" height="168" viewBox="0 0 900 168">'
        f'<g transform="scale(0.328125)">{mark("w")}</g>'
        f'<text x="196" y="100" style="{font};font-size:88px" fill="{colour}">noisecov</text>'
        f'<text x="199" y="142" style="{font};font-size:29px" fill="{muted}">'
        "Covariance with known measurement error</text></svg>\n"
    )


def run(*command: str) -> None:
    subprocess.run(command, check=True, capture_output=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logo.svg").write_text(logo(), encoding="utf-8")
    (OUT / "favicon.svg").write_text(favicon(), encoding="utf-8")
    with tempfile.TemporaryDirectory() as directory:
        for name, colours in (("light", (NAVY, "#56648a")), ("dark", ("#ffffff", STEEL))):
            source = Path(directory) / f"{name}.svg"
            source.write_text(wordmark(*colours), encoding="utf-8")
            run(
                "inkscape",
                str(source),
                "--export-text-to-path",
                "--export-plain-svg",
                f"--export-filename={OUT / f'wordmark-{name}.svg'}",
            )
    for name, size in (("logo-512.png", 512), ("apple-touch-icon.png", 180)):
        run("inkscape", str(OUT / "logo.svg"), "-w", str(size), f"--export-filename={OUT / name}")
    run(
        "magick",
        "-background",
        "none",
        "-density",
        "384",
        str(OUT / "favicon.svg"),
        "-define",
        "icon:auto-resize=64,48,32,16",
        str(OUT / "favicon.ico"),
    )


if __name__ == "__main__":
    main()
