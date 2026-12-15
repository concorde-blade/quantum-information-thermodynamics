"""All styles are monochrome. Region boundaries come from the proof, not from a fitted scan."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from model import DATA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "DejaVu Serif",
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 42,
        "lines.linewidth": 1.15,
    }
)


def store(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def read(name, keys):
    with (DATA / f"{name}.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    return [np.array([float(v[k]) for v in rows]) for k in keys]


fig, ax = plt.subplots(figsize=(6.35, 3.15))
fig.subplots_adjust(left=0.112, right=0.958, bottom=0.184, top=0.92)
q = np.linspace(0, 0.5, 901)
pc = q * q / ((1 - q) ** 2 + q * q)
ax.fill_between(q, 0.5, 1 - pc, color=".82")
ax.fill_between(q, 1 - pc, 1, color=".65")
ax.fill_between(q, 0, pc, color=".93")
ax.plot(q, pc, "k")
ax.plot(q, 1 - pc, "k")
ax.plot(q, q, ":k", lw=0.95)
ax.axhline(0.5, color="k", lw=1)
ax.axhline(1, color="k", ls="--", lw=0.8)
ax.scatter([0.25], [0.9], s=28, c="k", zorder=4)
ax.text(0.242, 0.848, "Z", ha="right", va="center", fontsize=9.5)
ax.text(0.048, 0.692, "Two-sided: flip is optimal", ha="left", va="center")
ax.text(0.432, 0.886, "Two-sided:\nactivated", ha="center", va="center")
ax.text(0.124, 0.355, "Passive: no work loss", ha="center", va="center")
ax.text(0.407, 0.1, "Cold: no uniform\npositive lower bound", ha="center", va="center")
ax.text(0.125, 0.075, r"$p=q$", rotation=12, ha="center", va="center", fontsize=8)
ax.set(
    xlim=(0, 0.5),
    ylim=(0, 1.01),
    xlabel=r"Bath excitation $q$",
    ylabel=r"Source excitation $p$",
)
ax.yaxis.set_major_locator(MultipleLocator(0.25))
ax.xaxis.set_major_locator(MultipleLocator(0.1))
store(fig, "regions")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.05, 2.8))
fig.subplots_adjust(left=0.104, right=0.974, top=0.845, bottom=0.205, wspace=0.35)
for a in [ax, bx]:
    a.grid(axis="y", lw=0.5, color=".87")
contrast, ratio = read("phase_limit", ["L", "ratio"])
z = contrast >= 1e-5
ax.semilogx(contrast[z], ratio[z], "-ok", markevery=0.16, ms=3.4)
ax.axhline(2 / np.log(27), ls="--", color="k", lw=1)
ax.set_ylim(0.58, 0.81)
ax.set_xlabel(r"Phase contrast $\mathcal{L}$")
ax.set_ylabel(r"$\Delta W/I$")
ax.set_title(r"(a) $p=0.9$, $q=0.25$, $u=1$", size=9.7, loc="left")
ax.text(2e-5, 0.618, r"$2/\ln 27$", fontsize=8.4)
u, r, target = read("cold_limit", ["u", "ratio", "target"])
z = (u >= 1e-6) & (u <= 0.5)
bx.loglog(u[z], target[z] * u[z], "--k", lw=1.1, label=r"$u/[8s\ln(D/A)]$")
bx.loglog(u[z], r[z], "o", mfc="white", mec="k", ms=3.7, label="Full sorting")
bx.set_xlabel(r"Propagation probability $u$")
bx.set_ylabel(r"$\Delta W/I$")
bx.set_title(r"(b) $p=0.05$, $q=0.25$, $\mathcal{L}=1$", size=9.7, loc="left")
bx.legend(frameon=False, fontsize=8, loc="upper left")
bx.set_ylim(1e-7, 1.0)
store(fig, "limits")
