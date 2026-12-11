# Main Fig. 5 (file Fig5_replica_batching) - replica-batching concept diagram: per-trial loop vs one
# batched kernel launch (a), and the GPU state memory layout (b).
# Canonical location: paper/figure/ (global rule).
# Uses the same measure-then-draw box sizing as make_f0.py (Fig1) so text
# never overflows its box regardless of font/DPI.
# Run: py -3 paper/figure/make_f6.py
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import npj_style as sty
sty.apply()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

C_LOOP = "#fee2e2"; C_BATCH = "#dcfce7"; C_MEM = "#dbeafe"; C_ACC = "#fef3c7"
C_EDGE = "#334155"; C_ARROW = "#1d4ed8"

fig, (axA, axB) = plt.subplots(2, 1, figsize=(sty.DOUBLE_COL, sty.DOUBLE_COL * 0.80),
                                gridspec_kw={"height_ratios": [1.15, 1.0]})
for ax in (axA, axB):
    ax.set_xlim(0, 10); ax.set_ylim(-3, 10); ax.axis("off")
# Fix subplot geometry AND data limits ONCE, before any measure()/box() call --
# changing ylim afterward (as an earlier draft did) rescales transData and
# invalidates every previously measured box size, which is exactly what
# caused the text-overflow bugs in Fig1's first drafts (see npj_style
# workflow memory). Excess blank space is cropped by savefig's
# bbox_inches='tight', so a generous fixed range here is safe.
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, hspace=0.18)
fig.canvas.draw()


def measure(ax, s, fs, weight="normal"):
    f = ax.figure
    t = ax.text(0, 0, s if s else " ", fontsize=fs, weight=weight, ha="center", va="center")
    f.canvas.draw()
    bbox = t.get_window_extent(renderer=f.canvas.get_renderer())
    inv = ax.transData.inverted()
    x0, y0 = inv.transform((bbox.x0, bbox.y0))
    x1, y1 = inv.transform((bbox.x1, bbox.y1))
    t.remove()
    return abs(x1 - x0), abs(y1 - y0)


def box_size(ax, lines, fs, weight="normal", title_bold_first=False,
             spacing=1.55, pad_x=0.5, pad_y=0.34):
    sizes = []
    for i, ln in enumerate(lines):
        wt = "bold" if (title_bold_first and i == 0) else weight
        sizes.append((*measure(ax, ln, fs, wt), wt))
    w = max(s[0] for s in sizes) + pad_x
    h = sum(s[1] * spacing for s in sizes) + pad_y
    return w, h, sizes


def box(ax, x, y_top, lines, fc, fs=7.0, weight="normal", title_bold_first=False,
        ec=C_EDGE, lw=1.15, spacing=1.55, pad_x=0.5, pad_y=0.34):
    w, h, sizes = box_size(ax, lines, fs, weight, title_bold_first, spacing, pad_x, pad_y)
    y0 = y_top - h
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.045", fc=fc, ec=ec, lw=lw))
    cy = y_top - pad_y / 2
    for ln, (_, lh, wt) in zip(lines, sizes):
        lh *= spacing
        cy -= lh / 2
        ax.text(x + w / 2, cy, ln, ha="center", va="center", fontsize=fs, weight=wt)
        cy -= lh / 2
    return x, y0, w, h


def arrow(ax, x0, y0, x1, y1, lw=1.7, color=C_ARROW, style="-|>", mscale=13):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                 mutation_scale=mscale, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=5))


# ============= (a) execution model: per-trial loop vs replica-batched =======
sty.panel_label(axA, "a", x=0.0, y=1.03)
X0 = 0.15; W = 9.7
TOP_A = 8.6

l1, b1, w1, h1 = box(axA, X0, TOP_A,
                      ["per-trial loop:  $R$ separate sets of launches per step"],
                      C_LOOP, fs=7.6, title_bold_first=True)

# sequential launch strip: a few small rectangles with visible gaps (launch
# overhead) – first 3 trials shown explicitly, then an ellipsis, then trial R.
labels = ["trial 1", "trial 2", "trial 3", "...", "trial $R$"]
n_launch = len(labels)
strip_top = b1 - 0.55
strip_h = 1.05
gap_frac = 0.5
block_w = W / (n_launch + (n_launch - 1) * gap_frac)
gap_w = block_w * gap_frac
xx = X0
for i, lab in enumerate(labels):
    axA.add_patch(Rectangle((xx, strip_top - strip_h), block_w, strip_h,
                             fc="#f87171", ec=C_EDGE, lw=0.9))
    axA.text(xx + block_w / 2, strip_top - strip_h / 2, lab,
              ha="center", va="center", fontsize=6.6)
    xx += block_w
    if i < n_launch - 1:
        xx += gap_w
arrow(axA, X0 + w1 / 2, b1, X0 + w1 / 2, strip_top, lw=1.7, color="#b91c1c")
loop_bottom = strip_top - strip_h
axA.text(X0 + W / 2, loop_bottom - 0.28, "separate kernel launch + host round-trip per trial",
          ha="center", va="top", fontsize=6.0, color="0.4", style="italic")
axA.text(X0 + W / 2, loop_bottom - 0.68,
         r"small grids: launch-overhead-bound, not compute-bound",
         ha="center", va="top", fontsize=6.8, color="#b91c1c", weight="bold")

# batched strip: one wide block spanning the same total physical work
row2_top = loop_bottom - 1.5
l2, b2, w2, h2 = box(axA, X0, row2_top,
                      ["replica-batched:  each launch covers all $R$ trials"],
                      C_BATCH, fs=7.6, title_bold_first=True)
batch_top = b2 - 0.55
batch_h = 1.05
axA.add_patch(Rectangle((X0, batch_top - batch_h), W, batch_h,
                         fc="#4ade80", ec=C_EDGE, lw=1.1))
axA.text(X0 + W / 2, batch_top - batch_h / 2,
          "rotation update + fields (exchange, Zeeman, demag) + thermal noise\n"
          r"– all $R$ trials together in shared launches",
          ha="center", va="center", fontsize=6.8)
arrow(axA, X0 + w2 / 2, b2, X0 + w2 / 2, batch_top, lw=1.7, color="#15803d")
batch_bottom = batch_top - batch_h
axA.text(X0 + W / 2, batch_bottom - 0.28,
         r"$R{=}1$ reproduces the single-trajectory reference to round-off",
         ha="center", va="top", fontsize=6.0, color="0.4", style="italic")
axA.text(X0 + W / 2, batch_bottom - 0.68,
         r"launches per step independent of $R$ – decoupled replicas, each with its own $J$, $T$ and noise stream",
         ha="center", va="top", fontsize=6.8, color="#15803d", weight="bold")

# Crop the view to content now that ALL axA drawing/measuring is finished --
# safe because no further measure() call happens on this axis afterward
# (unlike changing ylim mid-layout, which would invalidate sizes still to
# be measured).
axA.set_ylim(batch_bottom - 1.05, TOP_A + 0.45)


# ============= (b) memory layout: replica-outermost, component-major ========
sty.panel_label(axB, "b", x=0.0, y=1.05)
X0b = 0.15; Wb = 9.7
TOP_B = 7.7
lt, bt, wt, ht = box(axB, X0b, TOP_B,
                      [r"GPU state array $m[\,r \cdot 3N + c \cdot N + \mathrm{idx}\,]$"
                       r"  –  replica-outermost, component-major within a replica"],
                      C_MEM, fs=7.4, title_bold_first=True)

n_rep = 4
rep_top = bt - 0.55
header_h = 0.42
comp_block_h = 0.42
rep_h = header_h + 3 * comp_block_h + 0.18
rep_w = Wb / n_rep
for r in range(n_rep):
    x = X0b + r * rep_w
    axB.add_patch(Rectangle((x, rep_top - rep_h), rep_w, rep_h, fc=C_ACC, ec=C_EDGE, lw=1.1))
    label = f"replica $r={r}$" if r < 3 else "..."
    axB.text(x + rep_w / 2, rep_top - header_h / 2, label, ha="center", va="center",
              fontsize=6.6, weight="bold")
    comps = ["$x$-component: $N$ cells", "$y$-component: $N$ cells", "$z$-component: $N$ cells"]
    for c, comp in enumerate(comps):
        cy_top = rep_top - header_h - c * comp_block_h
        axB.add_patch(Rectangle((x + 0.08, cy_top - comp_block_h + 0.05),
                                 rep_w - 0.16, comp_block_h - 0.08, fc="white", ec=C_EDGE, lw=0.6))
        axB.text(x + rep_w / 2, cy_top - comp_block_h / 2 + 0.01, comp if r < 3 else "...",
                  ha="center", va="center", fontsize=5.8)

arrow(axB, X0b + wt / 2, bt, X0b + wt / 2, rep_top, lw=1.7)
mem_bottom = rep_top - rep_h
axB.text(X0b + Wb / 2, mem_bottom - 0.35,
         "each kernel launch indexes all $R \\times 3N$ entries – no per-replica\n"
         "launches and no PCIe transfer after the initial upload",
         ha="center", va="top", fontsize=7.0, style="italic", color="0.25")

axB.set_ylim(mem_bottom - 1.05, TOP_B + 0.45)

sty.savefig(fig, "Fig5_replica_batching")
