import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT_DIR = os.path.join(os.getcwd(), "figures")
BASE_NAME = "CoWaveFHRNet_code_detailed_model"


COLORS = {
    "input": "#F7F7F7",
    "encoder": "#DDEBF7",
    "baseline": "#E2F0D9",
    "event": "#FCE4D6",
    "prompt": "#E8DEF2",
    "fusion": "#DAF2F2",
    "residual": "#FFF2CC",
    "neutral": "#FFFFFF",
    "line": "#5F5F5F",
    "baseline_line": "#3D8553",
    "event_line": "#CE6923",
    "prompt_line": "#8457A2",
    "residual_line": "#B08A00",
    "output_line": "#2A7AB5",
}


def add_box(ax, xy, w, h, text, fc, ec="#5F5F5F", fontsize=8.4, weight="normal", lw=1.2):
    x, y = xy
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        family="DejaVu Sans",
        zorder=4,
    )
    return patch


def add_label(ax, xy, text, fontsize=8, weight="normal", color="#333333", ha="center"):
    ax.text(
        xy[0],
        xy[1],
        text,
        ha=ha,
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        family="DejaVu Sans",
        color=color,
        zorder=5,
    )


def arrow(ax, start, end, color=None, lw=1.25, style="-", rad=0.0, mutation_scale=10):
    color = color or COLORS["line"]
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=style,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=4,
        shrinkB=4,
        zorder=2,
    )
    ax.add_patch(patch)


def poly_arrow(ax, points, color=None, lw=1.25, style="-", mutation_scale=10):
    color = color or COLORS["line"]
    for i in range(len(points) - 1):
        end_arrow = i == len(points) - 2
        patch = FancyArrowPatch(
            points[i],
            points[i + 1],
            arrowstyle="-|>" if end_arrow else "-",
            mutation_scale=mutation_scale,
            linewidth=lw,
            linestyle=style,
            color=color,
            shrinkA=2,
            shrinkB=3 if end_arrow else 0,
            zorder=2,
        )
        ax.add_patch(patch)


def draw_container(ax, center, w, h, title):
    x, y = center
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.0,
        edgecolor="#BDBDBD",
        facecolor=COLORS["neutral"],
        zorder=0,
    )
    ax.add_patch(patch)
    add_label(ax, (center[0] - w / 2 + 0.25, center[1] + h / 2 - 0.28), title, 10, "bold", ha="left")


def draw_signal(ax, x, y, w, h, label):
    add_box(ax, (x, y), w, h, "", COLORS["neutral"], "#A0A0A0", fontsize=1, lw=1.0)
    xs = [x - w / 2 + 0.08 + i * (w - 0.16) / 48 for i in range(49)]
    ys = []
    for i, xx in enumerate(xs):
        t = i / 48
        ys.append(y + 0.11 * __import__("math").sin(t * 32) + 0.045 * __import__("math").sin(t * 87))
    ax.plot(xs, ys, color="#777777", lw=1.2, zorder=4)
    add_label(ax, (x, y - h / 2 - 0.18), label, 7.5, "bold")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(18, 10.5), dpi=240)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 14)
    ax.axis("off")

    add_label(ax, (12, 13.55), "CoWaveFHRNet: Code-Level Detailed Architecture", 18, "bold")
    add_label(
        ax,
        (12, 13.16),
        "Shared wavelet encoder -> dual coarse prediction -> task-specific prompts -> mutual prompt refinement -> final outputs",
        9.5,
        "normal",
        "#555555",
    )

    draw_container(ax, (12, 7.35), 22.9, 10.4, "Main forward path in CoWaveFHRNet.forward")

    # Input and shared encoder.
    draw_signal(ax, 1.05, 10.95, 1.35, 0.52, "Input FHR x")
    add_box(ax, (2.65, 10.95), 1.45, 0.58, "Input stem\nDoubleConv\n[B,64,L]", COLORS["encoder"], "#6E95B8", 7.2, "bold")
    arrow(ax, (1.75, 10.95), (1.92, 10.95), COLORS["line"], lw=1.2)

    enc_x = 4.55
    enc_ys = [11.35, 10.45, 9.55, 8.65]
    enc_labels = [
        "SharedWaveletDown 1\nDWT + Interaction\nx1, a1, d1",
        "SharedWaveletDown 2\nDWT + Interaction\nx2, a2, d2",
        "SharedWaveletDown 3\nDWT + Interaction\nx3, a3, d3",
        "SharedWaveletDown 4\nDWT + Interaction\nx4, a4, d4",
    ]
    add_label(ax, (4.55, 12.17), "Shared Wavelet Encoder", 10, "bold", "#365F91")
    for y, label in zip(enc_ys, enc_labels):
        add_box(ax, (enc_x, y), 2.35, 0.58, label, COLORS["encoder"], "#6E95B8", 6.7, "normal")
    poly_arrow(ax, [(3.38, 10.95), (3.75, 11.35)], COLORS["line"])
    for y0, y1 in zip(enc_ys[:-1], enc_ys[1:]):
        arrow(ax, (enc_x, y0 - 0.31), (enc_x, y1 + 0.31), COLORS["baseline_line"], lw=1.45)

    add_box(ax, (4.55, 7.55), 1.75, 0.64, "ViTLayer1D\nbottleneck\n[B,1024,L/16]", COLORS["prompt"], "#8264A0", 7.0, "bold")
    arrow(ax, (enc_x, 8.33), (enc_x, 7.89), COLORS["baseline_line"], lw=1.45)

    # Skip buses after CBAM.
    add_box(ax, (7.05, 10.85), 1.7, 0.55, "CBAM on\n{a1..a4}", COLORS["baseline"], "#6A9664", 7.4, "bold")
    add_box(ax, (7.05, 8.98), 1.7, 0.55, "CBAM on\n{d1..d4}", COLORS["event"], "#B46941", 7.4, "bold")
    add_label(ax, (6.0, 11.72), "low-frequency skip bus", 7.1, color=COLORS["baseline_line"])
    add_label(ax, (6.0, 8.08), "high-frequency skip bus", 7.1, color=COLORS["event_line"])
    for y in enc_ys:
        poly_arrow(ax, [(5.75, y + 0.08), (6.15, 10.85), (6.15, 10.85)], COLORS["baseline_line"], lw=0.95)
        poly_arrow(ax, [(5.75, y - 0.08), (6.15, 8.98), (6.15, 8.98)], COLORS["event_line"], lw=0.95, style="--")

    # Coarse decoders.
    add_box(ax, (9.35, 10.95), 2.05, 0.70, "BaselineUp x4\nIDWT with a4..a1\nfeature b [B,64,L]", COLORS["baseline"], "#6A9664", 7.3, "bold")
    add_box(ax, (9.35, 8.95), 2.05, 0.70, "EventUp x4\nIDWT with d4..d1\nfeature e [B,64,L]", COLORS["event"], "#B46941", 7.3, "bold")
    poly_arrow(ax, [(5.45, 7.55), (7.95, 10.95), (8.30, 10.95)], COLORS["baseline_line"], lw=1.2)
    poly_arrow(ax, [(5.45, 7.55), (7.95, 8.95), (8.30, 8.95)], COLORS["event_line"], lw=1.2)
    arrow(ax, (7.90, 10.85), (8.30, 10.95), COLORS["baseline_line"], lw=1.1)
    arrow(ax, (7.90, 8.98), (8.30, 8.95), COLORS["event_line"], lw=1.1)

    add_box(ax, (11.45, 11.30), 1.05, 0.42, "Head_b", COLORS["baseline"], "#6A9664", 7.8, "bold")
    add_box(ax, (12.70, 11.30), 0.84, 0.42, "b_0\n[B,1,L]", COLORS["baseline"], "#6A9664", 7.0, "bold")
    add_box(ax, (11.45, 8.60), 1.05, 0.42, "Head_e", COLORS["event"], "#B46941", 7.8, "bold")
    add_box(ax, (12.70, 8.60), 0.84, 0.42, "e_0\n[B,3,L]", COLORS["event"], "#B46941", 7.0, "bold")
    arrow(ax, (10.38, 11.10), (10.91, 11.30), COLORS["baseline_line"])
    arrow(ax, (11.98, 11.30), (12.25, 11.30), COLORS["baseline_line"])
    arrow(ax, (10.38, 8.80), (10.91, 8.60), COLORS["event_line"])
    arrow(ax, (11.98, 8.60), (12.25, 8.60), COLORS["event_line"])
    add_label(ax, (10.84, 11.70), "coarse baseline prediction", 6.9, color=COLORS["baseline_line"])
    add_label(ax, (10.85, 8.20), "coarse event prediction", 6.9, color=COLORS["event_line"])

    # Prompt construction.
    add_box(ax, (14.50, 11.05), 1.95, 0.62, "Concat [b_0, b]\nPromptEncoder_b", COLORS["prompt"], "#8264A0", 7.2, "bold")
    add_box(ax, (14.50, 8.85), 2.15, 0.62, "Concat [Softmax(e_0), e]\nPromptEncoder_e", COLORS["prompt"], "#8264A0", 6.7, "bold")
    add_box(ax, (16.30, 11.05), 0.78, 0.40, "P_b", COLORS["prompt"], "#8264A0", 8.2, "bold")
    add_box(ax, (16.30, 8.85), 0.78, 0.40, "P_e", COLORS["prompt"], "#8264A0", 8.2, "bold")
    arrow(ax, (13.15, 11.30), (13.48, 11.12), COLORS["baseline_line"])
    poly_arrow(ax, [(10.05, 10.62), (13.45, 10.82)], COLORS["baseline_line"], lw=1.0)
    arrow(ax, (13.15, 8.60), (13.37, 8.80), COLORS["event_line"])
    poly_arrow(ax, [(10.05, 9.28), (13.36, 9.05)], COLORS["event_line"], lw=1.0)
    arrow(ax, (15.47, 11.05), (15.88, 11.05), COLORS["prompt_line"], lw=1.3, style="--")
    arrow(ax, (15.58, 8.85), (15.88, 8.85), COLORS["prompt_line"], lw=1.3, style="--")

    # Residual cue from coarse baseline is computed in code but not used later.
    add_box(ax, (14.30, 6.70), 1.95, 0.50, "r_0 = x - b_0\nResidualEncoder", COLORS["residual"], "#B08A00", 7.0, "normal")
    add_box(ax, (16.15, 6.70), 1.35, 0.38, "R_0\ncomputed", COLORS["residual"], "#B08A00", 7.0, "bold")
    poly_arrow(ax, [(1.05, 10.60), (1.05, 6.70), (13.20, 6.70)], COLORS["line"], lw=0.85, style="--")
    poly_arrow(ax, [(12.70, 11.05), (12.70, 6.94), (13.22, 6.82)], COLORS["baseline_line"], lw=0.85, style="--")
    arrow(ax, (15.26, 6.70), (15.50, 6.70), COLORS["residual_line"], lw=1.0, style="--")
    add_label(ax, (16.85, 6.70), "note: R_0 is computed but not fused in this forward path", 6.5, color="#7F6000", ha="left")

    # Mutual prompt interaction.
    add_box(ax, (18.00, 9.95), 2.25, 1.72, "MutualPrompt\nInteraction1D\n\nbaseline uses P_e\nevent uses P_b", COLORS["fusion"], "#669999", 7.4, "bold")
    poly_arrow(ax, [(16.70, 11.05), (16.90, 10.38)], COLORS["prompt_line"], lw=1.25, style="--")
    poly_arrow(ax, [(16.70, 8.85), (16.90, 9.63)], COLORS["prompt_line"], lw=1.25, style="--")
    poly_arrow(ax, [(10.10, 10.95), (16.70, 10.38)], COLORS["baseline_line"], lw=1.05)
    poly_arrow(ax, [(10.10, 8.95), (16.70, 9.63)], COLORS["event_line"], lw=1.05)
    add_box(ax, (19.82, 10.63), 0.95, 0.38, "F_b~", COLORS["baseline"], "#6A9664", 7.5, "bold")
    add_box(ax, (19.82, 9.25), 0.95, 0.38, "F_e~", COLORS["event"], "#B46941", 7.5, "bold")
    arrow(ax, (19.12, 10.45), (19.36, 10.58), COLORS["baseline_line"])
    arrow(ax, (19.12, 9.45), (19.36, 9.30), COLORS["event_line"])

    # Refined baseline.
    add_box(ax, (21.15, 11.20), 1.55, 0.58, "Concat [F_b~, P_e]\nDoubleConv", COLORS["baseline"], "#6A9664", 6.9, "bold")
    add_box(ax, (22.75, 11.20), 1.20, 0.46, "Head_b\nb_1", COLORS["baseline"], "#6A9664", 7.5, "bold")
    arrow(ax, (20.25, 10.75), (20.45, 11.05), COLORS["baseline_line"])
    poly_arrow(ax, [(16.70, 8.85), (20.35, 10.98)], COLORS["prompt_line"], lw=1.05, style="--")
    arrow(ax, (21.93, 11.20), (22.12, 11.20), COLORS["baseline_line"])

    # Refined residual and event.
    add_box(ax, (21.15, 7.15), 1.55, 0.54, "r_1 = x - b_1\nResidualEncoder", COLORS["residual"], "#B08A00", 6.9, "bold")
    add_box(ax, (21.15, 8.30), 1.85, 0.62, "Concat [F_e~, P_b, R_1]\nDoubleConv", COLORS["event"], "#B46941", 6.7, "bold")
    add_box(ax, (22.85, 8.30), 1.20, 0.46, "Head_e\ne_1", COLORS["event"], "#B46941", 7.5, "bold")
    poly_arrow(ax, [(22.75, 10.95), (22.75, 7.16), (22.00, 7.16)], COLORS["baseline_line"], lw=0.95)
    poly_arrow(ax, [(1.05, 10.45), (1.05, 7.15), (20.30, 7.15)], COLORS["line"], lw=0.85, style="--")
    arrow(ax, (21.15, 7.42), (21.15, 7.92), COLORS["residual_line"], lw=1.1)
    arrow(ax, (20.25, 9.25), (20.35, 8.48), COLORS["event_line"])
    poly_arrow(ax, [(16.70, 11.05), (20.25, 8.48)], COLORS["prompt_line"], lw=1.05, style="--")
    arrow(ax, (22.08, 8.30), (22.25, 8.30), COLORS["event_line"])

    # Output dictionary.
    add_box(ax, (22.60, 5.45), 2.18, 1.18, "Return dict\nbaseline_coarse: b_0\nbaseline_refined: b_1\nevent_coarse: e_0\nevent_refined: e_1", "#EEF3F8", "#6E95B8", 6.8, "bold")
    poly_arrow(ax, [(12.70, 11.10), (21.42, 5.78)], COLORS["baseline_line"], lw=0.8, style="--", mutation_scale=8)
    poly_arrow(ax, [(22.75, 10.95), (21.42, 5.52)], COLORS["baseline_line"], lw=0.9, style="--", mutation_scale=8)
    poly_arrow(ax, [(12.70, 8.40), (21.42, 5.34)], COLORS["event_line"], lw=0.8, style="--", mutation_scale=8)
    poly_arrow(ax, [(22.85, 8.05), (21.42, 5.15)], COLORS["event_line"], lw=0.9, style="--", mutation_scale=8)

    # SharedWaveletDown inset.
    draw_container(ax, (7.25, 2.55), 12.4, 3.7, "Inset: internal flow of SharedWaveletDown")
    add_box(ax, (1.45, 2.68), 1.25, 0.46, "x_l\n[B,C,L]", COLORS["input"], "#A0A0A0", 7.1, "bold")
    add_box(ax, (3.10, 2.68), 1.05, 0.52, "DWT_1D", COLORS["encoder"], "#6E95B8", 7.8, "bold")
    add_box(ax, (4.70, 3.28), 1.25, 0.44, "approx\nA_l", COLORS["baseline"], "#6A9664", 7.2, "bold")
    add_box(ax, (4.70, 2.08), 1.25, 0.44, "detail\nD_l", COLORS["event"], "#B46941", 7.2, "bold")
    add_box(ax, (6.70, 3.28), 1.35, 0.48, "DoubleConv", COLORS["baseline"], "#6A9664", 7.5, "bold")
    add_box(ax, (8.45, 3.28), 1.18, 0.42, "next_x", COLORS["baseline"], "#6A9664", 7.5, "bold")
    add_box(ax, (6.70, 2.08), 1.55, 0.52, "Interaction_Block\ncat(A_l,D_l)", COLORS["event"], "#B46941", 6.8, "bold")
    add_box(ax, (8.65, 2.08), 1.50, 0.42, "detail_refined", COLORS["event"], "#B46941", 6.7, "bold")
    add_box(ax, (10.45, 3.28), 1.05, 0.42, "approx\nskip", COLORS["baseline"], "#6A9664", 6.8, "bold")
    add_box(ax, (10.45, 2.08), 1.05, 0.42, "detail\nskip", COLORS["event"], "#B46941", 6.8, "bold")
    arrow(ax, (2.08, 2.68), (2.58, 2.68), COLORS["line"])
    arrow(ax, (3.62, 2.78), (4.08, 3.17), COLORS["baseline_line"])
    arrow(ax, (3.62, 2.58), (4.08, 2.18), COLORS["event_line"])
    arrow(ax, (5.32, 3.28), (6.02, 3.28), COLORS["baseline_line"])
    arrow(ax, (7.38, 3.28), (7.84, 3.28), COLORS["baseline_line"])
    poly_arrow(ax, [(5.32, 3.18), (5.72, 2.50), (5.95, 2.20)], COLORS["baseline_line"], lw=1.0)
    arrow(ax, (5.32, 2.08), (5.86, 2.08), COLORS["event_line"])
    arrow(ax, (7.48, 2.08), (7.92, 2.08), COLORS["event_line"])
    arrow(ax, (5.30, 3.45), (9.80, 3.36), COLORS["baseline_line"], lw=0.9, style="--")
    arrow(ax, (9.40, 2.08), (9.88, 2.08), COLORS["event_line"], lw=0.9, style="--")

    # Legend.
    draw_container(ax, (18.50, 2.55), 8.7, 3.7, "Legend and code notation")
    legend_y = [3.55, 3.08, 2.61, 2.14]
    legend_items = [
        ("baseline / low-frequency path", COLORS["baseline_line"], "-"),
        ("event / high-frequency path", COLORS["event_line"], "-"),
        ("task-specific prompt guidance", COLORS["prompt_line"], "--"),
        ("residual cue path", COLORS["residual_line"], "-"),
    ]
    for y, (text, color, style) in zip(legend_y, legend_items):
        arrow(ax, (15.10, y), (15.90, y), color, lw=1.5, style=style)
        add_label(ax, (16.06, y), text, 7.5, ha="left")
    add_label(ax, (15.10, 1.45), "Shapes match code modules in new_code.py", 7.6, "bold", ha="left")
    add_label(ax, (15.10, 1.12), "b_0/e_0: coarse outputs; b_1/e_1: refined outputs", 7.2, ha="left")
    add_label(ax, (15.10, 0.82), "P_b = phi_b([b_0,b]); P_e = phi_e([Softmax(e_0),e])", 7.2, ha="left")

    fig.tight_layout(pad=0.2)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"{BASE_NAME}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(os.path.join(OUT_DIR, f"{BASE_NAME}.png"))
    print(os.path.join(OUT_DIR, f"{BASE_NAME}.svg"))
    print(os.path.join(OUT_DIR, f"{BASE_NAME}.pdf"))


if __name__ == "__main__":
    main()
