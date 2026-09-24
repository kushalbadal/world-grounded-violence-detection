"""
Publication-grade SVG diagrams for Figures 1 and 2, converted to PDF and PNG.

Hand-crafted vector layout with ML notation: tensor shapes on edges, weight
sharing, concatenation and sigmoid nodes, grouped stages.

    python3 make_diagrams.py
"""

from pathlib import Path

import cairosvg

HERE = Path(__file__).resolve().parent

INK = "#1c1c1c"
MUT = "#6b6b6b"
EDGE = "#5a5a5a"
BLUE, BLUE_F = "#2a78d6", "#eef4fc"
GREEN, GREEN_F = "#0b7a0b", "#eef7ee"
PINK, PINK_F = "#c9557f", "#fdf0f5"
GREY, GREY_F = "#8a8a8a", "#f2f2f2"
FONT = "DejaVu Sans"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class SVG:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.parts = []

    def rect(self, x, y, w, h, ec, fc, rx=10, lw=1.6, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fc}" stroke="{ec}" stroke-width="{lw}"{d}/>')

    def text(self, x, y, s, size=15, color=INK, w="normal", anchor="middle",
             style="normal", spacing=1.25):
        lines = s.split("\n")
        for i, ln in enumerate(lines):
            self.parts.append(
                f'<text x="{x}" y="{y + i * size * spacing}" font-family="{FONT}" '
                f'font-size="{size}" fill="{color}" font-weight="{w}" '
                f'font-style="{style}" text-anchor="{anchor}">{ln}</text>')

    def math(self, x, y, s, size=14, anchor="middle", color=INK):
        """One-line math-style label rendered as a single italic run."""
        self.parts.append(
            f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" '
            f'fill="{color}" font-style="italic" '
            f'text-anchor="{anchor}">{esc(s)}</text>')

    def arrow(self, x1, y1, x2, y2, color=EDGE, lw=2.0, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{lw}" marker-end="url(#arr)"{d}/>')

    def path_arrow(self, d_path, color=EDGE, lw=2.0, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<path d="{d_path}" fill="none" stroke="{color}" '
            f'stroke-width="{lw}" marker-end="url(#arr)"{d}/>')

    def circle(self, x, y, r, ec, fc, lw=1.6):
        self.parts.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fc}" stroke="{ec}" '
            f'stroke-width="{lw}"/>')

    def render(self, name, w_in):
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {self.w} {self.h}" '
            f'width="{w_in * 72}pt" height="{w_in * 72 * self.h / self.w}pt">'
            f'<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 1 L 9 5 L 0 9 z" fill="{EDGE}"/></marker></defs>'
            f'<rect width="{self.w}" height="{self.h}" fill="white"/>'
            + "".join(self.parts) + "</svg>")
        (HERE / f"{name}.svg").write_text(svg)
        cairosvg.svg2pdf(bytestring=svg.encode(), write_to=str(HERE / f"{name}.pdf"))
        cairosvg.svg2png(bytestring=svg.encode(), write_to=str(HERE / f"{name}.png"),
                        output_width=self.w * 2)
        print(f"wrote {name}.svg/.pdf/.png")


# ══════════════════════════════════════════════════════════════════════════
# Figure 1: system pipeline
# ══════════════════════════════════════════════════════════════════════════

import base64


def embed_image(S, path, x, y, w, h, border=True):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    mime = "image/png" if str(path).endswith("png") else "image/jpeg"
    S.parts.append(
        f'<image href="data:{mime};base64,{data}" x="{x}" y="{y}" '
        f'width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice"/>')
    if border:
        S.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" '
            f'stroke="#9a9a9a" stroke-width="1.6" rx="3"/>')


def fig_pipeline():
    S = SVG(1400, 600)
    LBLUE, LBLUE_F = "#5598e7", "#e7f0fc"

    # ══ section headers ══
    S.text(95, 30, "Input", 21, w="bold")
    S.text(300, 30, "Perception", 21, w="bold", color=BLUE)
    S.text(705, 30, "World-Grounded Recovery", 21, w="bold", color=GREEN)
    S.text(1250, 30, "Output", 21, w="bold")

    # ══ input: real video frames ══
    S.text(95, 62, "video frames", 15.5, color=MUT)
    embed_image(S, HERE / "assets/f1.jpg", 40, 74, 110, 150)
    embed_image(S, HERE / "assets/f2.jpg", 62, 190, 110, 150)
    S.math(105, 372, "x  (T × H × W × 3)", 15.5)

    # ══ perception container ══
    S.rect(212, 48, 180, 330, BLUE, "none", rx=12, lw=1.6, dash="8,6")
    S.rect(230, 120, 144, 90, BLUE, BLUE_F, lw=1.8)
    S.text(302, 152, "YOLOv8", 18, w="bold")
    S.text(302, 174, "detection", 15)
    S.text(302, 192, "and tracking", 15)
    S.arrow(178, 200, 230, 175)
    S.rect(230, 248, 144, 70, LBLUE, LBLUE_F, lw=1.6)
    S.text(302, 276, "track ranking", 15.5, w="bold")
    S.text(302, 296, "top-2, smoothing", 14)
    S.arrow(302, 210, 302, 248)

    # ══ world-grounded container ══
    S.rect(432, 48, 560, 330, GREEN, "none", rx=12, lw=1.6, dash="8,6")
    S.rect(452, 120, 148, 90, GREEN, GREEN_F, lw=1.8)
    S.text(526, 152, "GVHMR", 18, w="bold")
    S.text(526, 174, "per-person", 15)
    S.text(526, 192, "SMPL-X recovery", 15)
    S.arrow(374, 283, 452, 180)

    embed_image(S, HERE / "assets/world3d.png", 628, 92, 176, 141)
    S.text(716, 258, "shared gravity-aligned", 14.5, color=GREEN)
    S.text(716, 276, "world frame", 14.5, color=GREEN)
    S.math(716, 300, "J\u2096  (T × 24 × 3, meters)", 15)
    S.arrow(600, 162, 628, 162)

    S.rect(836, 82, 136, 66, GREEN, "#dff0df", lw=1.8)
    S.text(904, 108, "hand-crafted", 15.5, w="bold")
    S.math(904, 130, "φ(J)  (13-d)", 14.5)
    S.rect(836, 190, 136, 66, GREEN, "#dff0df", lw=1.8)
    S.text(904, 214, "learned", 15.5, w="bold")
    S.text(904, 236, "GRU (Fig. 2)", 14.5)
    S.arrow(804, 140, 836, 118)
    S.arrow(804, 190, 836, 220)

    # ══ image-plane branch ══
    S.rect(432, 420, 300, 74, LBLUE, LBLUE_F, lw=1.8)
    S.text(582, 449, "image-plane classifier", 16, w="bold")
    S.math(582, 473, "MARVEL features  f  (22-d)", 14.5)
    S.path_arrow("M 105 384 L 105 457 L 432 457")

    # ══ fusion ══
    S.circle(1058, 260, 24, PINK, PINK_F, lw=2.2)
    S.text(1058, 269, "⊕", 25, color=PINK, w="bold")
    S.path_arrow("M 972 223 L 1050 232")
    S.math(1036, 184, "p (world)", 15.5, color=MUT)
    S.path_arrow("M 732 457 L 1058 457 L 1058 284")
    S.math(890, 443, "p (image)", 15.5, color=MUT)

    # ══ outputs ══
    S.rect(1130, 120, 180, 76, PINK, PINK_F, lw=2.2)
    S.text(1220, 150, "P(violence)", 18, w="bold")
    S.math(1220, 176, "∈ [0, 1]", 15.5)
    S.path_arrow("M 1058 236 L 1058 158 L 1130 158")

    S.rect(1130, 240, 180, 76, GREEN, "white", lw=1.8)
    S.text(1220, 268, "metric evidence", 16, w="bold")
    S.text(1220, 292, "m, m/s, s", 14.5)
    S.path_arrow("M 972 104 L 1352 104 L 1352 278 L 1314 278")

    # fallback (dashed)
    S.path_arrow("M 1058 306 C 1112 280 1112 230 1062 206", dash="6,5")

    # ══ legend ══
    S.rect(1040, 468, 330, 122, "#9a9a9a", "white", rx=10, lw=1.3)
    S.text(1205, 490, "Legend", 16, w="bold")
    def sw(x, y, ec, fc, label):
        S.rect(x, y, 26, 18, ec, fc, rx=4, lw=1.5)
        S.text(x + 36, y + 14, label, 13.5, anchor="start")
    sw(1060, 502, BLUE, BLUE_F, "perception")
    sw(1060, 528, GREEN, GREEN_F, "world-grounded")
    sw(1215, 502, LBLUE, LBLUE_F, "image-plane")
    sw(1215, 528, PINK, PINK_F, "decision")
    S.arrow(1060, 566, 1092, 566)
    S.text(1100, 571, "flow", 13.5, anchor="start")
    S.arrow(1150, 566, 1182, 566, dash="6,5")
    S.text(1190, 571, "fallback", 13.5, anchor="start")
    S.circle(1268, 566, 11, PINK, PINK_F, lw=1.5)
    S.text(1268, 571, "⊕", 13, color=PINK, w="bold")
    S.text(1286, 571, "average", 13.5, anchor="start")

    S.render("fig_pipeline", 7.1)


# ══════════════════════════════════════════════════════════════════════════
# Figure 2: learned dynamics model
# ══════════════════════════════════════════════════════════════════════════

def fig_arch():
    S = SVG(660, 620)

    # ── per-person stream ──
    S.text(180, 30, "person stream", 19, w="bold", color=GREEN)
    for off in (16, 8, 0):
        S.rect(40 + off, 48 + off, 200, 74, GREY, "white", rx=8, lw=1.3)
    S.text(140, 70, "person trajectories", 16.5, w="bold")
    S.math(140, 92, "X\u2096  (64 × 76)", 16)
    S.text(140, 111, "pose to pelvis, velocity, height", 11.5, color=MUT)

    S.rect(90, 168, 130, 58, GREEN, GREEN_F)
    S.text(155, 192, "GRU", 17, w="bold")
    S.text(155, 212, "2 layers, 128", 13.5)
    S.arrow(150, 130, 152, 168)
    S.text(272, 148, "shared\nweights", 12.5, anchor="start", color=MUT, style="italic")
    S.path_arrow("M 250 145 L 228 168", lw=1.2, dash="3,3")

    S.math(155, 252, "h\u2096  (128-d)", 15)
    S.rect(80, 268, 150, 46, GREEN, GREEN_F)
    S.text(155, 297, "mean ⊕ max pool", 15, w="bold")
    S.arrow(155, 255, 155, 268)
    S.math(155, 342, "z\u209a  (256-d)", 15)

    # ── interaction stream ──
    S.text(490, 30, "interaction stream", 19, w="bold", color=GREEN)
    S.rect(388, 48, 224, 74, GREY, GREY_F, rx=8, lw=1.3)
    S.text(500, 70, "pairwise metric series", 15.5, w="bold")
    S.math(500, 92, "I  (64 × 3)", 16)
    S.text(500, 111, "distance min and mean, closing speed", 11, color=MUT)

    S.rect(435, 168, 130, 58, GREEN, GREEN_F)
    S.text(500, 192, "GRU", 17, w="bold")
    S.text(500, 212, "1 layer, 48", 13.5)
    S.arrow(500, 122, 500, 168)
    S.math(500, 342, "z\u1d62  (48-d)", 15)
    S.arrow(500, 226, 500, 322)

    # ── fuse: concat, MLP, sigmoid ──
    S.circle(330, 390, 20, GREEN, GREEN_F, lw=1.8)
    S.text(330, 398, "⊕", 23, color=GREEN, w="bold")
    S.path_arrow("M 155 350 L 155 390 L 308 390")
    S.path_arrow("M 500 350 L 500 390 L 352 390")

    S.rect(255, 438, 150, 50, GREEN, GREEN_F)
    S.text(330, 463, "MLP", 17, w="bold")
    S.text(330, 483, "128, dropout 0.3", 13.5)
    S.arrow(330, 410, 330, 438)

    S.circle(330, 526, 17, PINK, PINK_F, lw=1.8)
    S.text(330, 534, "σ", 19, color=PINK, w="bold")
    S.arrow(330, 488, 330, 509)
    S.math(330, 576, "P(violence) ∈ [0, 1]", 16.5)
    S.arrow(330, 543, 330, 558)

    # ── augmentation panel ──
    S.rect(14, 400, 208, 150, GREY, "white", rx=10, lw=1.2, dash="5,4")
    S.text(118, 424, "training augmentation", 14, w="bold", color=MUT)
    S.text(118, 448, "rotation about gravity axis", 13, color=MUT)
    S.text(118, 471, "mirror with joint swap", 13, color=MUT)
    S.text(118, 493, "temporal crop", 13, color=MUT)
    S.text(118, 515, "person dropout", 13, color=MUT)
    S.text(118, 540, "254K parameters total", 13, color=MUT, style="italic")

    S.render("fig_architecture", 3.35)


if __name__ == "__main__":
    fig_pipeline()
    fig_arch()
