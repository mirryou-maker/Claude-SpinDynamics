# Fig. 1 (new) - Claude-SD code-skeleton concept diagram, contrasted with the
# mumax3-family architecture. Canonical location: paper/figure/ (global rule).
# Box sizes are computed from *actual rendered text extents* (via the
# renderer), not hand-tuned character-width guesses, so text never overflows
# its box regardless of font/DPI changes.
# Run: py -3 paper/figure/make_f0.py
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import npj_style as sty
sty.apply()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = pathlib.Path(__file__).parent
fig, (axL, axR) = plt.subplots(1, 2, figsize=(sty.DOUBLE_COL, sty.DOUBLE_COL * 0.66),
                               gridspec_kw={"width_ratios": [1.55, 1.0]})
for ax in (axL, axR):
    ax.set_xlim(0, 10); ax.set_ylim(-1.4, 12.2); ax.axis("off")
# Fix the subplot geometry ONCE, before any text is measured below -- calling
# tight_layout() *after* measuring (as this script used to) rescales the axes
# and invalidates every box size computed from measure(), which is exactly
# what was causing text to spill outside box borders.
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005, wspace=0.04)
fig.canvas.draw()

C_CORE = "#dbeafe"; C_GPU = "#dcfce7"; C_IFACE = "#fef3c7"; C_TOP = "#fce7f3"
C_RED = "#fee2e2"
C_EDGE = "#334155"
C_ARROW = "#1d4ed8"


def measure(ax, s, fs, weight="normal"):
    """Actual rendered (width, height) of string s at fontsize fs, in data units."""
    fig = ax.figure
    t = ax.text(0, 0, s if s else " ", fontsize=fs, weight=weight, ha="center", va="center")
    fig.canvas.draw()
    bbox = t.get_window_extent(renderer=fig.canvas.get_renderer())
    inv = ax.transData.inverted()
    x0, y0 = inv.transform((bbox.x0, bbox.y0))
    x1, y1 = inv.transform((bbox.x1, bbox.y1))
    t.remove()
    return abs(x1 - x0), abs(y1 - y0)


def box_size(ax, lines, fs, weight="normal", title_bold_first=False,
             spacing=1.55, pad_x=0.7, pad_y=0.42):
    sizes = []
    for i, ln in enumerate(lines):
        wt = "bold" if (title_bold_first and i == 0) else weight
        sizes.append((*measure(ax, ln, fs, wt), wt))
    w = max(s[0] for s in sizes) + pad_x
    h = sum(s[1] * spacing for s in sizes) + pad_y
    return w, h, sizes


def box(ax, x, y_top, lines, fc, fs=7.0, weight="normal", title_bold_first=False,
        ec=C_EDGE, lw=1.15, spacing=1.55, pad_x=0.7, pad_y=0.42):
    """Draw a box whose top-left corner is (x, y_top); size auto-fit to text."""
    w, h, sizes = box_size(ax, lines, fs, weight, title_bold_first, spacing, pad_x, pad_y)
    y0 = y_top - h
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.045",
                                fc=fc, ec=ec, lw=lw))
    cy = y_top - pad_y / 2
    for ln, (_, lh, wt) in zip(lines, sizes):
        lh *= spacing
        cy -= lh / 2
        ax.text(x + w / 2, cy, ln, ha="center", va="center", fontsize=fs, weight=wt)
        cy -= lh / 2
    return x, y0, w, h  # left, bottom, width, height


def arrow(ax, x0, y0, x1, y1, lw=1.7, color=C_ARROW, style="-|>", mscale=13):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                                 arrowstyle=style, mutation_scale=mscale,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=5))


# ================= Left: Claude-SD layered skeleton =================
sty.panel_label(axL, "a", x=0.0, y=1.015)

TOP = 11.6
TOTAL_W = 9.8
X0 = 0.1
GAP_ROW = 0.65   # vertical gap reserved for inter-row arrows

# Row 1: core spine (single box, full width)
l1, b1, w1, h1 = box(axL, X0, TOP, ["core spine:  types -> grid -> field -> material  (SI units)"],
                      C_CORE, fs=7.6)

# Row 2: three interface boxes, each auto-sized, then laid out with a fixed gap
r2_specs = [
    (["IEffectiveField", "25 field terms:", "demag, exchange, DMI,", "anisotropies, RKKY, ..."], C_IFACE, 6.8),
    (["ISpinTorque", "Slonczewski STT,", "SOT, Zhang-Li"], C_IFACE, 6.8),
    (["Integrators / minimizers", "RK4  ·  RK45 (DOPRI5)", "Heun (SLLG)", "Relax  ·  conj.-gradient"], C_IFACE, 6.8),
]
gap = 0.28
sizes2 = [box_size(axL, t, fs, title_bold_first=True) for t, _, fs in r2_specs]
row2_w = sum(s[0] for s in sizes2) + gap * (len(sizes2) - 1)
row2_h = max(s[1] for s in sizes2)
x = X0 + (TOTAL_W - row2_w) / 2
row2_top = b1 - GAP_ROW
r2_boxes = []
for (lines, fc, fs), (w, h, _) in zip(r2_specs, sizes2):
    bb = box(axL, x, row2_top, lines, fc, fs=fs, title_bold_first=True)
    r2_boxes.append(bb)
    x += w + gap
arrow(axL, l1 + w1 / 2, b1, l1 + w1 / 2, row2_top, lw=1.9)
row2_bottom = row2_top - row2_h

# Row 3: compositor box, spanning boxes 1+2 of row 2
comp_left = r2_boxes[0][0]
comp_right = r2_boxes[1][0] + r2_boxes[1][2]
row3_top = row2_bottom - GAP_ROW
comp_lines = ["EffectiveFieldSum  /  FieldSumGPU", "(each term adds to H)"]
l3, b3, w3, h3 = box(axL, comp_left, row3_top, comp_lines, C_CORE, fs=7.0)
if l3 + w3 < comp_right:
    # widen to span under both source boxes for visual alignment
    axL.patches[-1].set_width(comp_right - comp_left)
    w3 = comp_right - comp_left
for bb in r2_boxes[:2]:
    cx = bb[0] + bb[2] / 2
    arrow(axL, cx, row2_bottom, cx, row3_top)

# Row 4: CPU / GPU pair (left) + build-matrix box (right column, spans rows 3-4)
row4_top = b3 - GAP_ROW
cpu_lines = ["CPU reference", "float64, OpenMP", "(every field term)"]
gpu_lines = ["GPU drop-ins", "same interface,", "zero-PCIe stepping"]
w_cpu, h_cpu, _ = box_size(axL, cpu_lines, 6.8, title_bold_first=True)
w_gpu, h_gpu, _ = box_size(axL, gpu_lines, 6.8, title_bold_first=True)
pair_gap = 0.5
pair_w = w_cpu + pair_gap + w_gpu
pair_left = comp_left + (w3 - pair_w) / 2
l_cpu, bt_cpu, w_cpu, h_cpu = box(axL, pair_left, row4_top, cpu_lines, C_CORE, fs=6.8, title_bold_first=True)
l_gpu, bt_gpu, w_gpu, h_gpu = box(axL, pair_left + w_cpu + pair_gap, row4_top, gpu_lines, C_GPU, fs=6.8, title_bold_first=True)
row4_h = max(h_cpu, h_gpu)
row4_bottom = row4_top - row4_h
mid_x = (l_cpu + w_cpu + l_gpu) / 2
axL.text(mid_x, row4_top - row4_h - 0.28, r"$\leftrightarrow$ cell-level cross-check",
         ha="center", fontsize=6.8, style="italic", color=C_EDGE)
arrow(axL, l3 + 0.5, b3, l_cpu + w_cpu / 2, row4_top)
arrow(axL, l3 + w3 - 0.5, b3, l_gpu + w_gpu / 2, row4_top)

# build-matrix box: right column, spans the same vertical extent as rows 3+4.
# Sized from its own (wider) text, then RIGHT-aligned to the shared right
# margin so it never runs past xlim -- it does not need to share the exact
# left edge of the (narrower) Integrators box above it.
bm_lines = ["compile-time", "build matrix", "{ float32, float64 }", "x  { cuFFT, VkFFT }",
            "= 4 GPU variants"]
h_span = row3_top - row4_bottom
w_bm0, h_bm0, sizes_bm = box_size(axL, bm_lines, 7.2, weight="bold")
w_bm = w_bm0
bm_left = X0 + TOTAL_W - w_bm
assert bm_left >= l_gpu + w_gpu + 0.2, (bm_left, l_gpu + w_gpu)
y0 = row4_bottom
axL.add_patch(FancyBboxPatch((bm_left, y0), w_bm, h_span, boxstyle="round,pad=0.045",
                              fc=C_GPU, ec=C_EDGE, lw=1.15))
# vertically center the (few, short) lines inside the tall spanning box
total_txt_h = sum(s[1] * 1.7 for s in sizes_bm)
cy = row3_top - (h_span - total_txt_h) / 2
for ln, (_, lh, wt) in zip(bm_lines, sizes_bm):
    lh *= 1.7
    cy -= lh / 2
    axL.text(bm_left + w_bm / 2, cy, ln, ha="center", va="center", fontsize=7.2,
              weight="bold" if ln == bm_lines[0] else "normal")
    cy -= lh / 2
arrow(axL, r2_boxes[2][0] + r2_boxes[2][2] / 2, row2_bottom, bm_left + w_bm / 2, row3_top)

# Row 5: Python / .mx3 layer, full width
row5_top = row4_bottom - GAP_ROW
l5, b5, w5, h5 = box(axL, X0, row5_top,
                      ["Python (pybind11): per-cell materials  ·  masks  ·  sweeps  ·  analysis",
                       ".mx3 runner: mumax3 scripts run unmodified"],
                      C_TOP, fs=7.0)
arrow(axL, X0 + TOTAL_W / 2, row4_bottom, X0 + TOTAL_W / 2, row5_top)

# Row 6: cross-validation callout, full width
row6_top = b5 - GAP_ROW
l6, b6, w6, h6 = box(axL, X0, row6_top,
                      [r"cross-validation: 4 builds x CPU ref x {mumax3, mumax$^+$, MuMax-CO, OOMMF}",
                       r"$\rightarrow$ exposes defects invisible to any single build"],
                      C_RED, fs=7.2, weight="bold")
arrow(axL, X0 + TOTAL_W / 2, b5, X0 + TOTAL_W / 2, row6_top, color="#b91c1c")

# ================= Right: incumbent GPU codes =================
sty.panel_label(axR, "b", x=0.0, y=1.015)
RX0 = 0.1
RTOP = 11.6
GAP_ROW_R = 1.30   # wider than GAP_ROW so panel (b)'s total height matches (a)
l, b, w, h = box(axR, RX0, RTOP,
                  ["Go control layer + generated CUDA kernels",
                   "(mumax3 / MuMax-CO)",
                   r"C++/CUDA library (mumax$^+$)"],
                  C_CORE, fs=7.4)
row_top = b - GAP_ROW_R
w1r, h1r, _ = box_size(axR, ["float32 only", "(no f64 kernels)"], 7.0)
w2r, h2r, _ = box_size(axR, ["cuFFT only", "(single FFT backend)"], 7.0)
pair_gap_r = 0.5
pair_w = w1r + pair_gap_r + w2r
pair_left = RX0 + (TOTAL_W - pair_w) / 2
l1r, b1r, w1r, h1r = box(axR, pair_left, row_top, ["float32 only", "(no f64 kernels)"], C_RED, fs=7.0)
l2r, b2r, w2r, h2r = box(axR, pair_left + w1r + pair_gap_r, row_top, ["cuFFT only", "(single FFT backend)"], C_RED, fs=7.0)
row_h = max(h1r, h2r)
arrow(axR, RX0 + w * 0.30, b, l1r + w1r / 2, row_top)
arrow(axR, RX0 + w * 0.70, b, l2r + w2r / 2, row_top)
row_bottom = row_top - row_h

row_top2 = row_bottom - GAP_ROW_R
l3r, b3r, w3r, h3r = box(axR, RX0, row_top2,
                          ["single build -> no internal",
                           "cross-implementation redundancy;",
                           "correctness rests on standard",
                           "problems + community use"],
                          C_RED, fs=7.2, pad_y=0.75)
arrow(axR, l1r + w1r / 2, row_bottom, RX0 + w3r * 0.3, row_top2)
arrow(axR, l2r + w2r / 2, row_bottom, RX0 + w3r * 0.7, row_top2)

row_top3 = b3r - GAP_ROW_R
l4r, b4r, w4r, h4r = box(axR, RX0, row_top3,
                          [".mx3 scripting (mumax3 / MuMax-CO)", r"Python (mumax$^+$, magnum.np)"],
                          C_TOP, fs=7.2)
arrow(axR, RX0 + w3r / 2, b3r, RX0 + w4r / 2, row_top3)

axR.text(RX0 + w4r / 2, b4r - 1.05,
         "Claude-SD keeps the same .mx3 workflow and\n"
         "conventions, but adds the redundancy axes in (a)\n"
         "that make cross-validation possible.",
         ha="center", va="center", fontsize=7.4, style="italic")

sty.savefig(fig, "Fig1_architecture")
