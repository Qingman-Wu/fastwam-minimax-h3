#!/usr/bin/env python3
"""Generate the FastWAM-H3 Scheme-B paper architecture figure.

The output is deliberately plain SVG so that every label and primitive remains
editable in Inkscape, Illustrator, Figma, or a text editor.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape


OUT_DIR = Path(__file__).resolve().parent
SVG_PATH = OUT_DIR / "fastwam_h3_scheme_b_architecture.svg"
HTML_PATH = OUT_DIR / "fastwam_h3_scheme_b_architecture.html"

W, H = 2400, 1350

# Color-blind-friendly palette with light tints for paper printing.
INK = "#172033"
MUTED = "#5B6578"
LINE = "#CBD2DD"
PANEL = "#F8FAFC"
WHITE = "#FFFFFF"
H3 = "#2F6FB0"
H3_LIGHT = "#E8F1FA"
STATE = "#008F72"
STATE_LIGHT = "#E4F5F0"
ACTION = "#D55E00"
ACTION_LIGHT = "#FCEDE3"
LORA = "#7B4FA3"
LORA_LIGHT = "#F0E9F6"
FROZEN = "#70798A"
FROZEN_LIGHT = "#EDF0F4"
LOSS = "#B63A56"
GREEN = "#2E7D58"
GREEN_LIGHT = "#E7F4EC"
RED_LIGHT = "#F8E8EA"


class SVG:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, value: str) -> None:
        self.parts.append(value)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = WHITE,
        stroke: str = LINE,
        sw: float = 2,
        rx: float = 14,
        dash: str | None = None,
    ) -> None:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash_attr}/>'
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = INK,
        sw: float = 2.5,
        arrow: bool = False,
        dash: str | None = None,
    ) -> None:
        arrow_attr = ' marker-end="url(#arrow)"' if arrow else ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"'
            f'{arrow_attr}{dash_attr}/>'
        )

    def path(
        self,
        d: str,
        *,
        stroke: str = INK,
        sw: float = 2.5,
        fill: str = "none",
        arrow: bool = False,
        dash: str | None = None,
    ) -> None:
        arrow_attr = ' marker-end="url(#arrow)"' if arrow else ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linecap="round" '
            f'stroke-linejoin="round"{arrow_attr}{dash_attr}/>'
        )

    def text(
        self,
        x: float,
        y: float,
        lines: str | list[str],
        *,
        size: float = 24,
        weight: int = 400,
        fill: str = INK,
        anchor: str = "start",
        line_height: float = 1.22,
        italic: bool = False,
        family: str = "Arial, Helvetica, sans-serif",
    ) -> None:
        if isinstance(lines, str):
            lines = [lines]
        style = "italic" if italic else "normal"
        self.add(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
            f'font-family="{family}" font-size="{size}" font-weight="{weight}" '
            f'font-style="{style}" fill="{fill}">'
        )
        for index, line in enumerate(lines):
            dy = 0 if index == 0 else size * line_height
            self.add(
                f'<tspan x="{x}" dy="{dy}" text-anchor="{anchor}">'
                f'{escape(line)}</tspan>'
            )
        self.add("</text>")

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: str,
        stroke: str = "none",
        sw: float = 0,
    ) -> None:
        self.add(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>'
        )


def panel(svg: SVG, x: int, y: int, w: int, h: int, label: str, title: str) -> None:
    svg.rect(x, y, w, h, fill=PANEL, stroke=LINE, sw=2.2, rx=22)
    svg.rect(x + 22, y + 19, 43, 43, fill=INK, stroke=INK, rx=10)
    svg.text(x + 43.5, y + 50, label, size=25, weight=700, fill=WHITE, anchor="middle")
    svg.text(x + 82, y + 51, title, size=29, weight=700)


def small_box(
    svg: SVG,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    subtitle: str,
    *,
    color: str,
    tint: str,
    title_size: int = 22,
) -> None:
    svg.rect(x, y, w, h, fill=tint, stroke=color, sw=2.2, rx=14)
    svg.text(x + w / 2, y + 34, title, size=title_size, weight=700, fill=color, anchor="middle")
    svg.text(x + w / 2, y + 60, subtitle, size=17, fill=MUTED, anchor="middle")


def pill(
    svg: SVG,
    x: int,
    y: int,
    w: int,
    label: str,
    *,
    color: str,
    fill: str,
    size: int = 17,
) -> None:
    svg.rect(x, y, w, 32, fill=fill, stroke=color, sw=1.8, rx=16)
    svg.text(x + w / 2, y + 22, label, size=size, weight=700, fill=color, anchor="middle")


def architecture_svg() -> str:
    s = SVG()
    s.add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" '
        f'aria-labelledby="title description">'
    )
    s.add(
        """<defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5"
          markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="context-stroke"/>
  </marker>
  <pattern id="frozenPattern" width="10" height="10" patternUnits="userSpaceOnUse"
           patternTransform="rotate(45)">
    <rect width="10" height="10" fill="#EDF0F4"/>
    <line x1="0" y1="0" x2="0" y2="10" stroke="#D5DAE2" stroke-width="3"/>
  </pattern>
</defs>"""
    )
    s.add('<title id="title">FastWAM-H3 Scheme B architecture</title>')
    s.add(
        '<desc id="description">A paper-ready architecture diagram of the '
        'single-stream H3-native Video, State, and Action world model.</desc>'
    )
    s.rect(0, 0, W, H, fill=WHITE, stroke=WHITE, sw=0, rx=0)

    # Header.
    s.text(60, 60, "FastWAM-H3 Scheme B", size=41, weight=700)
    s.text(
        60,
        98,
        "H3-native single-stream Video–State–Action flow model",
        size=23,
        fill=MUTED,
    )
    pill(s, 1770, 40, 165, "50 H3 blocks", color=H3, fill=H3_LIGHT)
    pill(s, 1950, 40, 145, "D = 5376", color=H3, fill=H3_LIGHT)
    pill(s, 2110, 40, 240, "Train: 8×80/96GB", color=LORA, fill=LORA_LIGHT)

    # Panels.
    panel(s, 45, 125, 525, 1035, "A", "Inputs & aligned noise")
    panel(s, 595, 125, 1130, 1035, "B", "Single H3 stream × 50")
    panel(s, 1750, 125, 605, 610, "C", "Asymmetric visibility")
    panel(s, 1750, 760, 605, 400, "D", "Outputs & optimization")

    # Panel A: input and scheduling.
    s.text(72, 213, "CONDITIONS", size=18, weight=700, fill=MUTED)
    small_box(s, 72, 232, 218, 74, "Qwen / Text", "cached condition rows", color=H3, tint=H3_LIGHT)
    small_box(s, 320, 232, 218, 74, "Keyframe f₀", "near-clean, strength .999", color=H3, tint=H3_LIGHT)
    small_box(s, 72, 326, 218, 74, "Video target", "22 RGB → 7 latent frames", color=H3, tint=H3_LIGHT)
    small_box(s, 320, 326, 218, 74, "Current state", "clean condition  [B, 8]", color=STATE, tint=STATE_LIGHT)

    s.text(72, 444, "ONE SHARED BASE NOISE PROGRESS", size=18, weight=700, fill=MUTED)
    s.rect(72, 463, 466, 126, fill=WHITE, stroke=LINE, sw=2, rx=15)
    pill(s, 92, 480, 100, "base_u", color=INK, fill=FROZEN_LIGHT)
    s.text(210, 501, "0 = clean     1 = noise", size=18, fill=MUTED)
    s.path("M 188 545 L 272 545 L 272 521", stroke=H3, sw=2.4, arrow=True)
    s.path("M 188 545 L 410 545 L 410 521", stroke=ACTION, sw=2.4, arrow=True)
    s.text(272, 566, "φ(u, 12) → tᵥ", size=18, weight=700, fill=H3, anchor="middle")
    s.text(410, 566, "φ(u, 5) → tₐ", size=18, weight=700, fill=ACTION, anchor="middle")

    s.text(72, 632, "NOISY GENERATIVE TARGETS", size=18, weight=700, fill=MUTED)
    small_box(s, 72, 651, 218, 82, "Noisy video  xᵥᵗ", "flow matching target", color=H3, tint=H3_LIGHT)
    small_box(s, 320, 651, 218, 82, "Noisy action  xₐᵗ", "add_noise; padding → 0", color=ACTION, tint=ACTION_LIGHT)
    s.line(181, 400, 181, 644, stroke=H3, sw=2.4, arrow=True)
    s.line(410, 589, 410, 644, stroke=ACTION, sw=2.4, arrow=True)

    s.text(72, 779, "MODALITY PROJECTIONS", size=18, weight=700, fill=MUTED)
    s.rect(72, 798, 466, 185, fill=WHITE, stroke=LINE, sw=2, rx=15)
    s.text(92, 830, "H3 inputs", size=19, weight=700, fill=H3)
    s.text(92, 858, ["Condition Refiner / patch projection", "(pretrained and frozen)"], size=17, fill=MUTED)
    s.text(92, 916, "State", size=19, weight=700, fill=STATE)
    s.text(161, 916, "Linear 8→5376 → SiLU → Linear", size=17, fill=INK)
    s.text(92, 953, "Action", size=19, weight=700, fill=ACTION)
    s.text(175, 953, "Linear 7→5376, independently ×32", size=17, fill=INK)

    s.text(72, 1026, "PACKED ROW ORDER", size=18, weight=700, fill=MUTED)
    x0, y0 = 72, 1046
    widths = [95, 92, 120, 72, 87]
    labels = ["Qwen", "Keyframe", "Video", "State", "Action ×32"]
    colors = [H3, H3, H3, STATE, ACTION]
    fills = [H3_LIGHT, H3_LIGHT, H3_LIGHT, STATE_LIGHT, ACTION_LIGHT]
    cursor = x0
    for width, label, color, tint in zip(widths, labels, colors, fills):
        s.rect(cursor, y0, width, 54, fill=tint, stroke=color, sw=2, rx=8)
        s.text(cursor + width / 2, y0 + 34, label, size=15, weight=700, fill=color, anchor="middle")
        cursor += width + 3
    s.text(305, 1131, "one contiguous hidden sequence", size=17, fill=MUTED, anchor="middle", italic=True)

    # A -> B interface.
    s.line(570, 1074, 594, 1074, stroke=INK, sw=3.2, arrow=True)

    # Panel B: row tracks.
    s.text(622, 211, "ROW-SPECIFIC TIMING, POSITION & MODULATION", size=18, weight=700, fill=MUTED)
    track_y = 231
    track_specs = [
        ("Qwen / Keyframe / Noisy Video", 545, H3, H3_LIGHT, "stock H3 AdaLN • native MM-RoPE"),
        ("State", 165, STATE, STATE_LIGHT, "neutral AdaLN"),
        ("Noisy Action ×32", 346, ACTION, ACTION_LIGHT, "zero-init AdaLN • bidirectional RoPE"),
    ]
    cursor = 622
    for title, width, color, tint, subtitle in track_specs:
        s.rect(cursor, track_y, width, 77, fill=tint, stroke=color, sw=2.3, rx=12)
        s.text(cursor + width / 2, track_y + 31, title, size=19, weight=700, fill=color, anchor="middle")
        s.text(cursor + width / 2, track_y + 57, subtitle, size=15, fill=MUTED, anchor="middle")
        cursor += width + 10

    # Progress routing callouts.
    s.rect(622, 328, 1076, 72, fill=WHITE, stroke=LINE, sw=2, rx=12)
    s.text(644, 357, "Frozen H3 time embedder", size=18, weight=700, fill=FROZEN)
    s.text(644, 383, "clean-direction progress:  pᵥ = 1 − tᵥ/Nᵥ  •  pₖ = max(pᵥ,.999)  •  pₐ = 1 − tₐ/Nₐ", size=17, fill=INK)
    s.line(1160, 400, 1160, 427, stroke=INK, sw=2.4, arrow=True)

    # H3 block outer shell.
    s.rect(622, 429, 1076, 563, fill=WHITE, stroke=H3, sw=3, rx=21)
    s.rect(642, 447, 1036, 46, fill=H3, stroke=H3, sw=0, rx=12)
    s.text(1160, 478, "H3 BLOCK  ℓ   —   shared parameters, row-specific routing", size=23, weight=700, fill=WHITE, anchor="middle")

    # AdaLN routing.
    s.text(655, 527, "1  AdaLN routing", size=19, weight=700, fill=INK)
    small_box(s, 655, 546, 275, 72, "Stock H3 AdaLN", "Video / Text • frozen", color=FROZEN, tint=FROZEN_LIGHT, title_size=19)
    small_box(s, 953, 546, 225, 72, "Neutral", "State • gates = 1", color=STATE, tint=STATE_LIGHT, title_size=19)
    small_box(s, 1201, 546, 452, 72, "Action AdaLN  Linear(2688, 6×5376)", "per block • trainable • strict zero-init", color=ACTION, tint=ACTION_LIGHT, title_size=18)
    for x in (792, 1065, 1427):
        s.line(x, 618, x, 645, stroke=INK, sw=2.2, arrow=True)

    # Shared QKV.
    s.rect(655, 648, 998, 61, fill=LORA_LIGHT, stroke=LORA, sw=2.8, rx=12)
    s.text(1154, 675, "2  Norm + modulation  →  SHARED QKV PROJECTION", size=21, weight=700, fill=INK, anchor="middle")
    pill(s, 1484, 663, 145, "LoRA TRAIN", color=LORA, fill=WHITE, size=15)

    # Segmented attention lanes.
    s.text(655, 746, "3  Three segmented attention calls — no dense S×S mask", size=19, weight=700, fill=INK)
    lane_y = 764
    lane_specs = [
        ("H3 queries", "K/V: H3", H3, H3_LIGHT),
        ("State query", "K/V: H3 + State", STATE, STATE_LIGHT),
        ("Action queries", "K/V: H3 + State + all Action", ACTION, ACTION_LIGHT),
    ]
    cursor = 655
    lane_widths = [278, 278, 396]
    for (title, subtitle, color, tint), width in zip(lane_specs, lane_widths):
        s.rect(cursor, lane_y, width, 68, fill=tint, stroke=color, sw=2.3, rx=11)
        s.text(cursor + width / 2, lane_y + 28, title, size=18, weight=700, fill=color, anchor="middle")
        s.text(cursor + width / 2, lane_y + 52, subtitle, size=15, fill=MUTED, anchor="middle")
        cursor += width + 18

    s.line(1154, 709, 1154, 740, stroke=INK, sw=2.4, arrow=True)
    s.line(1154, 832, 1154, 853, stroke=INK, sw=2.4, arrow=True)

    # Out projection and MLP.
    s.rect(655, 856, 485, 58, fill=LORA_LIGHT, stroke=LORA, sw=2.6, rx=11)
    s.text(897, 892, "4  Concat → shared OUT projection + LoRA", size=18, weight=700, anchor="middle")
    s.line(1142, 885, 1167, 885, stroke=INK, sw=2.4, arrow=True)
    s.rect(1171, 856, 482, 58, fill=FROZEN_LIGHT, stroke=FROZEN, sw=2.6, rx=11)
    s.text(1412, 892, "5  gated residual → shared H3 MLP", size=18, weight=700, anchor="middle")
    pill(s, 1517, 925, 136, "FROZEN", color=FROZEN, fill=WHITE, size=15)
    s.path("M 1412 914 L 1412 949 L 655 949 L 655 914", stroke=INK, sw=2.2, arrow=True)
    s.text(1033, 974, "next single-stream hidden state", size=16, fill=MUTED, anchor="middle", italic=True)

    # Repeat marker.
    s.path("M 1677 890 L 1688 890 L 1688 465 L 1677 465", stroke=H3, sw=3, arrow=True, dash="8 7")
    s.text(1692, 700, "×50", size=20, weight=700, fill=H3, anchor="middle")

    # Split outputs inside panel B.
    s.text(622, 1026, "STREAM SPLIT", size=18, weight=700, fill=MUTED)
    s.rect(622, 1043, 520, 83, fill=H3_LIGHT, stroke=H3, sw=2.3, rx=13)
    s.text(882, 1075, "H3 rows → frozen H3 final layer", size=18, weight=700, fill=H3, anchor="middle")
    s.text(882, 1103, "Video flow  v̂ᵥ  [B,24,7,H,W]", size=17, fill=MUTED, anchor="middle")
    s.rect(1160, 1043, 538, 83, fill=ACTION_LIGHT, stroke=ACTION, sw=2.3, rx=13)
    s.text(1429, 1075, "Action rows → RMSNorm → Linear 5376→7", size=18, weight=700, fill=ACTION, anchor="middle")
    s.text(1429, 1103, "Action flow  v̂ₐ  [B,32,7]", size=17, fill=MUTED, anchor="middle")

    # Panel C: visibility matrix.
    s.text(1780, 211, "QUERY ROWS", size=17, weight=700, fill=MUTED)
    grid_x, grid_y = 1922, 245
    cell_w, cell_h = 118, 82
    headers = [("H3", H3), ("State", STATE), ("Action", ACTION)]
    for index, (label, color) in enumerate(headers):
        s.text(grid_x + index * cell_w + cell_w / 2, grid_y - 17, label, size=18, weight=700, fill=color, anchor="middle")
    for row, (label, color) in enumerate(headers):
        s.text(grid_x - 22, grid_y + row * cell_h + 49, label, size=18, weight=700, fill=color, anchor="end")
    visible = [[True, False, False], [True, True, False], [True, True, True]]
    for row in range(3):
        for col in range(3):
            yes = visible[row][col]
            s.rect(
                grid_x + col * cell_w,
                grid_y + row * cell_h,
                cell_w - 7,
                cell_h - 7,
                fill=GREEN_LIGHT if yes else RED_LIGHT,
                stroke=GREEN if yes else "#C98B95",
                sw=1.8,
                rx=10,
            )
            s.text(
                grid_x + col * cell_w + (cell_w - 7) / 2,
                grid_y + row * cell_h + 48,
                "✓" if yes else "—",
                size=28,
                weight=700,
                fill=GREEN if yes else "#A05B67",
                anchor="middle",
            )
    s.text(2103, 517, "KEY / VALUE ROWS", size=17, weight=700, fill=MUTED, anchor="middle")

    # Explicit invariants.
    s.rect(1780, 548, 545, 151, fill=WHITE, stroke=LINE, sw=2, rx=14)
    s.text(1802, 579, "Information-flow invariants", size=19, weight=700)
    s.text(1802, 610, "• Video never reads State or Action", size=17, fill=H3)
    s.text(1802, 638, "• State never reads Action", size=17, fill=STATE)
    s.text(1802, 666, "• Action-to-Action is fully bidirectional", size=17, fill=ACTION)
    s.text(1802, 691, "  (later action j can influence earlier i)", size=15, fill=MUTED)

    # Panel D: losses and trainability.
    s.rect(1780, 844, 255, 87, fill=H3_LIGHT, stroke=H3, sw=2.3, rx=14)
    s.text(1907, 878, "Video flow loss  Lᵥ", size=19, weight=700, fill=H3, anchor="middle")
    s.text(1907, 906, "λᵥ = 1", size=17, fill=MUTED, anchor="middle")
    s.rect(2051, 844, 274, 87, fill=ACTION_LIGHT, stroke=ACTION, sw=2.3, rx=14)
    s.text(2188, 878, "Action flow loss  Lₐ", size=19, weight=700, fill=ACTION, anchor="middle")
    s.text(2188, 906, "λₐ = 1", size=17, fill=MUTED, anchor="middle")
    s.line(1907, 932, 2044, 972, stroke=LOSS, sw=2.4, arrow=True)
    s.line(2188, 932, 2062, 972, stroke=LOSS, sw=2.4, arrow=True)
    s.rect(1887, 978, 335, 54, fill=LORA_LIGHT, stroke=LORA, sw=2.4, rx=12)
    s.text(2054, 1011, "shared Attention LoRA", size=19, weight=700, fill=LORA, anchor="middle")

    s.text(1780, 1064, "TRAIN", size=17, weight=700, fill=MUTED)
    pill(s, 1850, 1042, 205, "QKV / out LoRA", color=LORA, fill=LORA_LIGHT, size=15)
    pill(s, 2068, 1042, 257, "State + Action modules", color=ACTION, fill=ACTION_LIGHT, size=15)
    s.text(1780, 1113, "FREEZE", size=17, weight=700, fill=MUTED)
    pill(s, 1850, 1091, 475, "official H3 base • MLP • stock AdaLN • I/O paths", color=FROZEN, fill=FROZEN_LIGHT, size=14)

    # Footer legend and scientific callouts.
    s.line(45, 1192, 2355, 1192, stroke=LINE, sw=2)
    s.text(50, 1230, "LEGEND", size=17, weight=700, fill=MUTED)
    legend = [
        (H3, H3_LIGHT, "pretrained H3 stream"),
        (STATE, STATE_LIGHT, "State condition"),
        (ACTION, ACTION_LIGHT, "Action target / new modules"),
        (LORA, LORA_LIGHT, "trainable LoRA"),
        (FROZEN, FROZEN_LIGHT, "frozen official parameters"),
    ]
    cursor = 145
    for color, tint, label in legend:
        s.rect(cursor, 1208, 34, 24, fill=tint, stroke=color, sw=2, rx=5)
        s.text(cursor + 45, 1228, label, size=16, fill=INK)
        cursor += 45 + len(label) * 8.8 + 27
    s.text(
        50,
        1286,
        "Key property: Video, State, and Action share every H3 Attention/MLP block; modality differences are restricted to AdaLN routing, RoPE positions, visibility, and output heads.",
        size=19,
        weight=600,
    )
    s.text(
        50,
        1320,
        "Action AdaLN: 4.3368B trainable parameters (50 full-width zero-init sidecars). Formal training: 8×80/96GB accelerators. Existing cache schemas remain unchanged.",
        size=17,
        fill=MUTED,
    )

    s.add("</svg>")
    return "".join(s.parts)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SVG_PATH.write_text(architecture_svg(), encoding="utf-8")
    HTML_PATH.write_text(
        """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>FastWAM-H3 Scheme B Architecture</title>
<style>
  @page { size: 16in 9in; margin: 0; }
  html, body { width: 100%; height: 100%; margin: 0; background: white; overflow: hidden; }
  img { display: block; width: 100vw; height: 100vh; object-fit: contain; }
</style>
</head>
<body><img src="fastwam_h3_scheme_b_architecture.svg" alt="FastWAM-H3 Scheme B architecture"></body>
</html>
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
