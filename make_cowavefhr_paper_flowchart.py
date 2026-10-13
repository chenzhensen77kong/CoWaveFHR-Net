import math
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


OUT_DIR = os.path.join(os.getcwd(), "figures")
BASE_NAME = "CoWaveFHRNet_paper_flowchart_with_CBAM"


PALETTE = {
    "blue_bg": "#EEF5FF",
    "blue": "#2F66D5",
    "green_bg": "#EEF8E9",
    "green": "#3D8553",
    "orange_bg": "#FFF3DF",
    "orange": "#D98218",
    "purple_bg": "#F4ECFF",
    "purple": "#6C45B8",
    "red_bg": "#FFF0F2",
    "red": "#CF2F46",
    "yellow_bg": "#FFF8D8",
    "yellow": "#B08A00",
    "pink_bg": "#FFEAF2",
    "pink": "#E64B7A",
    "gray": "#666666",
    "light_gray": "#F8F8F8",
    "dark": "#1F1F1F",
}


def panel(ax, x, y, w, h, title, color, bg):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor=bg,
        edgecolor=color,
        linewidth=1.4,
        linestyle="--",
        zorder=0,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h - 0.34,
        title,
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color=color,
        zorder=4,
    )


def box(ax, cx, cy, w, h, text, fc="white", ec="#666666", fs=8.0, weight="normal", lw=1.1, style="-"):
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=style,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight=weight,
        color=PALETTE["dark"],
        zorder=4,
    )
    return patch


def text(ax, x, y, s, fs=8, color="#333333", weight="normal", ha="center"):
    ax.text(x, y, s, fontsize=fs, color=color, fontweight=weight, ha=ha, va="center", zorder=5)


def arrow(ax, start, end, color="#555555", lw=1.25, style="-", rad=0.0, ms=10):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=ms,
        color=color,
        linewidth=lw,
        linestyle=style,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=4,
        shrinkB=4,
        zorder=2,
    )
    ax.add_patch(patch)


def line(ax, start, end, color="#555555", lw=1.1, style="-"):
    ax.plot([start[0], end[0]], [start[1], end[1]], color=color, lw=lw, ls=style, zorder=1)


def draw_signal(ax, cx, cy, w, h, label):
    box(ax, cx, cy, w, h, "", "white", "#A0A0A0", fs=1)
    xs = []
    ys = []
    for i in range(72):
        t = i / 71
        xs.append(cx - w / 2 + 0.08 + t * (w - 0.16))
        ys.append(cy + 0.11 * math.sin(t * 36) + 0.05 * math.sin(t * 91) + 0.06 * math.sin(t * 11))
    ax.plot(xs, ys, color="#1F66D1", lw=1.25, zorder=4)
    text(ax, cx, cy - h / 2 - 0.22, label, fs=8, weight="bold")


def stacked_decoder(ax, cx, cy, color, label):
    # A compact, paper-style decoder icon.
    offsets = [-0.38, -0.22, -0.06, 0.12, 0.31]
    heights = [0.72, 0.92, 1.08, 1.0, 1.25]
    widths = [0.18, 0.22, 0.26, 0.30, 0.34]
    for off, hh, ww in zip(offsets, heights, widths):
        rect = Rectangle(
            (cx + off - ww / 2, cy - hh / 2),
            ww,
            hh,
            facecolor=color,
            edgecolor="#666666",
            linewidth=0.6,
            alpha=0.78,
            zorder=3,
        )
        ax.add_patch(rect)
    if label:
        box(ax, cx, cy - 0.92, 1.45, 0.38, label, color, "#999999", fs=7.4, weight="bold")


def mini_bars(ax, cx, cy, color, label):
    for i, h in enumerate([0.55, 0.85, 0.62]):
        rect = Rectangle(
            (cx - 0.42 + i * 0.34, cy - h / 2),
            0.16,
            h,
            facecolor=color,
            edgecolor=color,
            alpha=0.75,
            zorder=4,
        )
        ax.add_patch(rect)
    text(ax, cx, cy + 0.62, label, fs=8.2, weight="bold")


def mini_seg(ax, cx, cy, label):
    box(ax, cx, cy, 1.0, 0.54, "", "white", "#A0A0A0", fs=1)
    colors = ["#49B04A", "#FFD33D", "#F5222D", "#FFD33D", "#49B04A"]
    for i, c in enumerate(colors):
        ax.add_patch(Rectangle((cx - 0.38 + i * 0.18, cy - 0.08), 0.14, 0.16, facecolor=c, edgecolor="#777777", lw=0.3, zorder=4))
    text(ax, cx, cy + 0.43, label, fs=9, weight="bold")


def draw_level(ax, x, y, idx):
    box(ax, x, y, 1.18, 0.64, "", "#F7FBFF", PALETTE["blue"], fs=1)
    box(ax, x - 0.25, y, 0.32, 0.32, f"A{idx}", PALETTE["green_bg"], PALETTE["green"], fs=8.4, weight="bold")
    box(ax, x + 0.25, y, 0.32, 0.32, f"D{idx}", PALETTE["yellow_bg"], PALETTE["orange"], fs=8.4, weight="bold")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(19, 10.4), dpi=260)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 13)
    ax.axis("off")

    text(ax, 12, 12.62, "CoWaveFHRNet: Mutual Prompt-Guided Baseline-Event Collaborative Network", fs=16, weight="bold")
    text(ax, 12, 12.25, "Detailed flowchart generated from code: DWT/CBAM-enhanced skips, dual coarse decoders, task prompts, MPI, and residual cue-guided event refinement", fs=8.8, color="#555555")

    # Panels follow the reference architecture.
    panel(ax, 2.15, 2.45, 4.2, 9.25, "1. Shared Wavelet Encoder", PALETTE["blue"], PALETTE["blue_bg"])
    panel(ax, 6.55, 2.45, 5.7, 9.25, "2. Dual-Branch Coarse Prediction", PALETTE["orange"], "#FFF7EA")
    panel(ax, 12.55, 2.45, 5.7, 9.25, "3. Mutual Prompt-Guided\nCollaborative Refinement", PALETTE["purple"], PALETTE["purple_bg"])
    panel(ax, 18.55, 2.45, 3.75, 9.25, "4. Residual Cue-Guided\nEvent Refinement", PALETTE["red"], PALETTE["red_bg"])

    # Input and encoder.
    draw_signal(ax, 0.95, 7.12, 1.35, 1.35, "Input FHR\nx in R^{1 x L}")
    arrow(ax, (1.63, 7.12), (2.22, 7.12), color=PALETTE["dark"], lw=1.45)

    level_ys = [9.55, 8.35, 7.15, 5.95]
    for i, y in enumerate(level_ys, start=1):
        text(ax, 3.0, y + 0.47, f"Level {i}", fs=7.4, weight="bold")
        draw_level(ax, 3.0, y, i)
        box(ax, 4.17, y, 0.78, 0.42, f"CBAM_a{i}", PALETTE["green_bg"], PALETTE["green"], fs=6.4, weight="bold")
        box(ax, 4.95, y, 0.78, 0.42, f"CBAM_d{i}", PALETTE["yellow_bg"], PALETTE["orange"], fs=6.4, weight="bold")
        arrow(ax, (3.55, y + 0.07), (3.82, y + 0.07), color=PALETTE["green"], lw=1.05)
        arrow(ax, (3.55, y - 0.07), (4.52, y - 0.07), color=PALETTE["orange"], lw=1.05)
    text(ax, 3.9, 5.02, "DWT + Interaction_Block\nthen CBAM on both skip groups", fs=7.2, color=PALETTE["blue"], weight="bold")

    box(ax, 5.88, 7.75, 0.82, 3.95, "ViTLayer1D\nTransformer\nBottleneck", "#E9EEFF", PALETTE["blue"], fs=7.3, weight="bold")
    for y in level_ys:
        arrow(ax, (5.87, y), (5.87, 7.9 if y > 7.75 else 7.6), color=PALETTE["dark"], lw=0.95)
    text(ax, 6.22, 7.75, "F_N", fs=9.2, weight="bold")
    arrow(ax, (6.28, 7.75), (6.55, 7.75), color=PALETTE["dark"], lw=1.45)

    # Skip summaries entering stage 2.
    box(ax, 6.92, 9.83, 1.55, 0.58, "CBAM-enhanced\nApprox. skips\n{A4..A1}", PALETTE["green_bg"], PALETTE["green"], fs=7.0, weight="bold")
    box(ax, 6.92, 6.05, 1.55, 0.58, "CBAM-enhanced\nDetail skips\n{D4..D1}", PALETTE["yellow_bg"], PALETTE["orange"], fs=7.0, weight="bold")
    for y in level_ys:
        arrow(ax, (4.70, y + 0.12), (6.16, 9.72), color=PALETTE["green"], lw=0.75, style="--", rad=0.12)
        arrow(ax, (5.62, y - 0.12), (6.16, 6.15), color=PALETTE["orange"], lw=0.75, style="--", rad=-0.12)

    # Stage 2.
    stacked_decoder(ax, 8.72, 9.10, "#8FD18B", "Baseline Decoder\nBaselineUp x4")
    stacked_decoder(ax, 8.72, 5.35, "#FFB13B", "Event Decoder\nEventUp x4")
    arrow(ax, (7.65, 9.83), (8.06, 9.15), color=PALETTE["green"], lw=1.1, style="--")
    arrow(ax, (7.65, 6.05), (8.06, 5.35), color=PALETTE["orange"], lw=1.1, style="--")
    arrow(ax, (6.55, 7.75), (8.03, 9.00), color=PALETTE["green"], lw=1.15)
    arrow(ax, (6.55, 7.75), (8.03, 5.45), color=PALETTE["orange"], lw=1.15)

    box(ax, 10.35, 9.10, 0.82, 0.62, "b\n[B,64,L]", PALETTE["green_bg"], PALETTE["green"], fs=7.2, weight="bold")
    box(ax, 11.28, 9.10, 0.72, 0.62, "b0\n[B,1,L]", "white", PALETTE["green"], fs=8.2, weight="bold")
    arrow(ax, (9.42, 9.10), (9.88, 9.10), color=PALETTE["green"], lw=1.35)
    arrow(ax, (10.76, 9.10), (10.90, 9.10), color=PALETTE["green"], lw=1.1)
    text(ax, 11.25, 9.68, "coarse baseline", fs=7.3, color=PALETTE["green"])

    box(ax, 10.35, 5.35, 0.82, 0.62, "e\n[B,64,L]", PALETTE["yellow_bg"], PALETTE["orange"], fs=7.2, weight="bold")
    mini_seg(ax, 11.28, 5.35, "e0")
    arrow(ax, (9.42, 5.35), (9.88, 5.35), color=PALETTE["orange"], lw=1.35)
    arrow(ax, (10.76, 5.35), (10.87, 5.35), color=PALETTE["orange"], lw=1.1)
    text(ax, 11.25, 4.75, "coarse event map", fs=7.3, color=PALETTE["orange"])

    # Stage 3 prompt construction and MPI.
    mini_bars(ax, 13.35, 9.10, "#5C8BFF", "Baseline Prompt\nP_b")
    mini_bars(ax, 13.35, 5.35, "#FF5C93", "Event Prompt\nP_e")
    arrow(ax, (11.65, 9.10), (12.58, 9.10), color=PALETTE["green"], lw=1.0, style="--")
    arrow(ax, (10.68, 9.10), (12.58, 9.10), color=PALETTE["green"], lw=0.85, style="--", rad=-0.10)
    arrow(ax, (11.65, 5.35), (12.58, 5.35), color=PALETTE["orange"], lw=1.0, style="--")
    arrow(ax, (10.68, 5.35), (12.58, 5.35), color=PALETTE["orange"], lw=0.85, style="--", rad=0.10)
    text(ax, 13.35, 8.28, "P_b = phi_b([b0, b])", fs=7.2, color=PALETTE["purple"])
    text(ax, 13.35, 4.53, "P_e = phi_e([Softmax(e0), e])", fs=7.1, color=PALETTE["purple"])

    box(ax, 15.30, 7.25, 1.85, 1.45, "Mutual Prompt\nInteraction\n(MPI)", "#EEE7FF", PALETTE["purple"], fs=8.4, weight="bold")
    arrow(ax, (13.95, 5.35), (14.35, 7.55), color=PALETTE["purple"], lw=1.3, style="--", rad=-0.15)
    text(ax, 14.16, 7.95, "P_e gates\nbaseline", fs=7.0, color=PALETTE["purple"])
    arrow(ax, (13.95, 9.10), (14.35, 6.95), color=PALETTE["purple"], lw=1.3, style="--", rad=0.15)
    text(ax, 14.16, 6.52, "P_b gates\nevent", fs=7.0, color=PALETTE["purple"])
    arrow(ax, (10.76, 9.10), (14.35, 7.75), color=PALETTE["green"], lw=1.0)
    arrow(ax, (10.76, 5.35), (14.35, 6.75), color=PALETTE["orange"], lw=1.0)

    box(ax, 16.86, 8.70, 0.72, 0.78, "F_b~", PALETTE["green_bg"], PALETTE["green"], fs=8.4, weight="bold")
    box(ax, 16.86, 5.80, 0.72, 0.78, "F_e~", PALETTE["yellow_bg"], PALETTE["orange"], fs=8.4, weight="bold")
    arrow(ax, (16.25, 7.62), (16.53, 8.45), color=PALETTE["green"], lw=1.2)
    arrow(ax, (16.25, 6.88), (16.53, 6.02), color=PALETTE["orange"], lw=1.2)

    box(ax, 17.66, 8.70, 1.02, 0.62, "Fuse\n[F_b~, P_e]", PALETTE["green_bg"], PALETTE["green"], fs=7.0, weight="bold")
    box(ax, 17.66, 9.70, 0.92, 0.60, "b1", "white", PALETTE["green"], fs=9.2, weight="bold")
    arrow(ax, (17.21, 8.70), (17.14, 8.70), color=PALETTE["green"], lw=0.9)
    arrow(ax, (17.66, 9.02), (17.66, 9.36), color=PALETTE["green"], lw=1.1)
    arrow(ax, (13.95, 5.35), (17.15, 8.53), color=PALETTE["purple"], lw=1.0, style="--", rad=0.08)
    text(ax, 17.66, 10.28, "refined baseline", fs=7.3, color=PALETTE["green"])

    # Stage 4 residual and event refinement.
    box(ax, 20.15, 9.45, 1.65, 0.78, "Residual Cue\nr = x - b1", "white", PALETTE["red"], fs=8.0, weight="bold")
    box(ax, 20.15, 8.30, 1.45, 0.46, "ResidualEncoder", "#F1E4FF", PALETTE["purple"], fs=7.4, weight="bold")
    box(ax, 20.15, 7.22, 1.85, 0.70, "Concat\n[F_e~, P_b, R_1]", "white", "#888888", fs=7.4, weight="bold", style="--")
    box(ax, 20.15, 6.05, 1.45, 0.50, "Event Head", PALETTE["pink_bg"], PALETTE["pink"], fs=8.0, weight="bold")
    mini_seg(ax, 20.15, 4.72, "e1")
    arrow(ax, (17.66, 9.38), (19.25, 9.45), color=PALETTE["green"], lw=1.0, style="--")
    arrow(ax, (0.95, 6.45), (19.25, 9.32), color=PALETTE["gray"], lw=0.9, style="--", rad=-0.12)
    arrow(ax, (20.15, 9.06), (20.15, 8.56), color=PALETTE["dark"], lw=1.15)
    arrow(ax, (20.15, 8.07), (20.15, 7.58), color=PALETTE["dark"], lw=1.15)
    arrow(ax, (17.22, 5.80), (19.20, 7.15), color=PALETTE["orange"], lw=1.15, style="--")
    arrow(ax, (13.95, 9.10), (19.20, 7.30), color=PALETTE["purple"], lw=1.05, style="--", rad=0.07)
    arrow(ax, (20.15, 6.88), (20.15, 6.32), color=PALETTE["dark"], lw=1.15)
    arrow(ax, (20.15, 5.78), (20.15, 5.05), color=PALETTE["dark"], lw=1.15)

    # Final outputs.
    box(ax, 23.02, 9.35, 1.72, 0.92, "Final Baseline\nb_hat = b1", "white", PALETTE["blue"], fs=8.2, weight="bold")
    draw_signal(ax, 23.02, 8.42, 1.18, 0.42, "")
    box(ax, 23.02, 5.75, 1.72, 0.92, "Final Event\nSegmentation\nY_hat = argmax(e1)", "white", PALETTE["blue"], fs=7.7, weight="bold")
    mini_seg(ax, 23.02, 4.75, "")
    arrow(ax, (17.92, 9.70), (22.15, 9.35), color=PALETTE["green"], lw=1.0, style="--")
    arrow(ax, (20.87, 6.05), (22.15, 5.75), color=PALETTE["dark"], lw=1.0, style="--")

    # Bottom legend.
    box(ax, 12, 0.83, 19.7, 1.18, "", "white", "#B5B5B5", fs=1, style="--")
    stacked_decoder(ax, 3.0, 0.98, "#8FD18B", "")
    text(ax, 4.0, 1.14, "Baseline Decoder\n(uses CBAM-enhanced approximation skips)", fs=7.3, ha="left")
    stacked_decoder(ax, 6.25, 0.98, "#FFB13B", "")
    text(ax, 7.2, 1.14, "Event Decoder\n(uses CBAM-enhanced refined detail skips)", fs=7.3, ha="left")
    mini_bars(ax, 10.0, 1.03, "#5C8BFF", "")
    text(ax, 10.86, 1.13, "Prompt Encoder", fs=7.6, ha="left")
    box(ax, 12.65, 1.02, 0.72, 0.62, "MPI", "#EEE7FF", PALETTE["purple"], fs=7.8, weight="bold")
    text(ax, 13.42, 1.13, "Mutual prompt\ngating", fs=7.3, ha="left")
    arrow(ax, (15.35, 1.22), (16.20, 1.22), color=PALETTE["dark"], lw=1.2)
    text(ax, 16.75, 1.22, "Data Flow", fs=7.4, ha="left")
    arrow(ax, (15.35, 0.73), (16.20, 0.73), color=PALETTE["dark"], lw=1.2, style="--")
    text(ax, 16.75, 0.73, "Information / prompt flow", fs=7.4, ha="left")
    box(ax, 19.55, 0.98, 1.2, 0.38, "CBAM", PALETTE["blue_bg"], PALETTE["blue"], fs=7.6, weight="bold")
    text(ax, 20.45, 0.98, "Channel + spatial attention on A_i and D_i skips", fs=7.3, ha="left")

    fig.tight_layout(pad=0.15)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"{BASE_NAME}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(os.path.join(OUT_DIR, f"{BASE_NAME}.png"))
    print(os.path.join(OUT_DIR, f"{BASE_NAME}.svg"))
    print(os.path.join(OUT_DIR, f"{BASE_NAME}.pdf"))


if __name__ == "__main__":
    main()
