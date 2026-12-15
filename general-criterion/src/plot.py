"""Black and white comparison; f=1 is a limit, not a finite sample."""

from pathlib import Path
from fractions import Fraction
import csv
from math import log
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

root = Path(__file__).resolve().parents[1]
(root / "figures").mkdir(exist_ok=True)


def load(name, keys):
    with (root / "data" / f"{name}.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    return [np.array([float(Fraction(row[k])) for row in rows]) for k in keys]


f, info, loss = load("mi_work", ["f", "MI", "loss"])
ns, frac, delta = load("bath_sizes", ["n", "f", "loss"])
plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 8.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
    }
)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.25, 3.13))
fig.subplots_adjust(left=0.096, right=0.983, top=0.87, bottom=0.193, wspace=0.30)
for a in (ax, bx):
    a.set_ylim(-0.006, 0.221)
    a.yaxis.set_major_locator(MultipleLocator(0.05))
    a.grid(axis="y", color=".87", lw=0.48)
ax.set_title("(a) Same information, different work loss", loc="left", size=9.35, pad=8)
ax.plot(info[f <= 0.5], loss[f <= 0.5], "-k", lw=1.4, label=r"$0\leq f\leq 1/2$")
ax.plot(info[f >= 0.5], loss[f >= 0.5], "--k", lw=1.4, label=r"$1/2<f<1$")
ax.plot(
    [0, 0.18],
    [0, 0.18 * 10 / (26 - log(27))],
    ":",
    color=".28",
    lw=1.25,
    label=r"$c\,I$",
)
ax.plot(0, loss[-1], marker="o", ms=4.8, mfc="white", mec="k")
sel = (f == 7 / 16) | (f == 9 / 16)
ax.plot(info[sel], loss[sel], "-o", lw=0.8, color="k", ms=3.6)
ax.set_xlim(-0.006, 0.193)
ax.xaxis.set_major_locator(MultipleLocator(0.05))
ax.set_xlabel(r"$I(R:B)$  (nat)")
ax.set_ylabel("Loss in work  (gap units)")
ax.legend(
    loc="upper left",
    frameon=False,
    handlelength=2.3,
    fontsize=8.1,
    borderpad=0.1,
    labelspacing=0.25,
)
bx.set_title("(b) Bath grows; the region stays fixed", loc="left", size=9.35, pad=8)
bx.set_xscale("log", base=2)
bx.set_xticks([4, 16, 64, 256, 1024], ["4", "16", "64", "256", "1024"])
bx.set_xlim(2.45, 2750)
bx.set_xlabel(r"Bath size $n$  (qubits)")
bx.plot(
    ns,
    delta,
    "-ok",
    ms=3.5,
    lw=1,
    markeredgewidth=0.65,
    label=r"$\Delta W$, maximal matching",
)
bx.plot(
    ns,
    loss[-1] * frac,
    "--s",
    color=".35",
    mfc="white",
    ms=3.1,
    lw=1,
    markeredgewidth=0.7,
    label=r"$f_n\,\Delta W(1)$, lower bound",
)
bx.axhline(loss[-1], ls=":", lw=1.2, color="k", label=r"Limit $2187/20480$")
bx.legend(
    loc="lower left",
    frameon=False,
    fontsize=7.95,
    borderpad=0.12,
    labelspacing=0.25,
    handlelength=2.3,
)
fig.savefig(
    root / "figures" / "separation.pdf",
    metadata={"CreationDate": None, "ModDate": None},
)
