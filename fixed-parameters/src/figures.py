"""Vector figures; numerical confidence bands use the bounds, not fitted trajectories."""

import csv
import numpy as np
from fractions import Fraction as Fr
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from base import ROOT, DATA

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.35,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "pdf.fonttype": 42,
        "xtick.direction": "out",
        "ytick.direction": "out",
    }
)


def read(k):
    with open(DATA / (k + ".csv")) as f:
        return list(csv.DictReader(f))


def col(rs, key):
    return np.asarray([float(Fr(r[key])) for r in rs])


def save(fig, name):
    fig.savefig(
        OUT / (name + ".pdf"),
        metadata={"CreationDate": None, "ModDate": None},
        bbox_inches="tight",
        pad_inches=0.035,
    )
    plt.close(fig)


def panels():
    fig, ax = plt.subplots(1, 2, figsize=(6.25, 2.24), layout="constrained")
    for a in ax:
        a.grid(axis="y", color=".88", lw=0.45, zorder=0)
    return fig, ax


def device():
    fig, ax = panels()
    t = np.arange(77, 82)
    for a in ax:
        a.set(xlabel="Layer", xticks=t, xlim=(76.75, 81.25))
    a = ax[0]
    a.set_title(r"(a)  Mean energy in $R=0,\ldots,79$", loc="left", fontsize=9.5)
    a.plot(t, np.full_like(t, 20.65, dtype=float), "ko-", ms=4)
    a.set(ylim=(20.47, 20.83), yticks=[20.5, 20.65, 20.8])
    a.text(79, 20.706, "C and Y", ha="center")
    a = ax[1]
    a.set_title(r"(b)  Maximum average work in $R$", loc="left", fontsize=9.5)
    a.set(ylim=(0.54, 0.88), yticks=[0.5875, 0.7, 0.8])
    a.set_yticklabels(["0.5875", "0.7", "0.8"])
    a.plot(t, [0.8] * 5, "ko-", ms=4, label="C")
    a.plot(t, [0.8] * 3 + [0.5875] * 2, "s--", ms=4, c=".3", mfc="white", label="Y")
    a.text(80.5, 0.82, "C", ha="center")
    a.text(80.5, 0.61, "Y", ha="center")
    a.text(78.15, 0.67, r"$\Delta W=0.2125$", ha="center")
    save(fig, "device")


def witness():
    fig, ax = panels()
    rr = [x for x in read("measurement") if int(x["even"])]
    t = col(rr, "t")
    for a in ax:
        a.set(
            xlim=(6, 80), xticks=[6, 24, 40, 60, 80], xlabel="Last layer of each device"
        )
    a = ax[0]
    a.set_title("(a)  Information (nat)", loc="left", fontsize=10)
    a.set(ylim=(0, 0.34), yticks=[0, 0.07246, 0.17, 0.29])
    a.set_yticklabels(["0", "0.07246", "0.17", "0.29"])
    a.plot(t, col(rr, "MI_lo"), c="k")
    a.plot(t, col(rr, "local_MI_lo"), c="k", ls="--")
    a.plot(t, col(rr, "omit_one_hi"), c=".3", ls="-.")
    a.axhline(0.072460328, color=".45", ls=":")
    for y, txt in [
        (0.246, "Joint basis: lower"),
        (0.124, "Product basis: lower"),
        (0.032, "Omit either arm: upper"),
    ]:
        a.text(10, y, txt, fontsize=8)
    a = ax[1]
    a.set_title("(b)  Work loss", loc="left", fontsize=10)
    a.set(ylim=(0.055, 0.237), yticks=[0.09, 0.15, 0.2])
    a.plot(t, [0.2125] * len(t), c="k", lw=2)
    a.plot(t, col(rr, "loss_lower"), c=".35")
    a.plot(t, 0.8 - col(rr, "local_W_upper"), c="k", ls="--")
    a.text(10, 0.219, "Exact", fontsize=8)
    a.text(10, 0.177, "Joint basis: lower", fontsize=8)
    a.text(10, 0.105, "Product basis: lower", fontsize=8)
    save(fig, "witness")


def scaling():
    fig, ax = panels()
    raw = read("bounds")
    for a, k, u in zip(ax, "ab", [".8", ".93"]):
        rr = [x for x in raw if x["u"] == u]
        t = col(rr, "t")
        lo = col(rr, "loss_lo")
        hi = col(rr, "loss_hi")
        a.set(
            xlim=(3, 120),
            xticks=[3, 24, 50, 80, 120],
            xlabel="Last layer of each device",
            yscale="log",
        )
        a.set_title(f"({k})  $u=0{u}$", loc="left", fontsize=10)
        a.fill_between(t, lo, hi, color=".82")
        a.plot(t, lo, c="k")
        a.plot(t, hi, c="k", ls="--")
        a.set(ylim=(min(lo) * 0.85, 0.28))
    ax[0].set_ylabel("Work loss")
    save(fig, "rates")


def thermal():
    fig, ax = panels()
    r = read("thermal")
    t = col(r, "t")
    a = ax[0]
    a.set(
        xlim=(5, 80),
        xticks=[5, 24, 40, 60, 80],
        xlabel="Layer",
        ylim=(0, 1.13),
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    a.plot(t, 650 * col(r, "uniform_upper"), c="k", label="Uniform bound")
    a.plot(t, 650 * col(r, "center_upper"), c="k", ls="--", label=r"Bound at $u=.9999$")
    a.axhline(1, c=".35", ls=":")
    a.set_title(r"(a)  $10^3|n_0-q|$: upper bounds", loc="left", fontsize=10)
    a.legend(loc="lower left", bbox_to_anchor=(0.01, 0.09))
    a = ax[1]
    x = np.arange(6, 121, 2)
    a.set(
        xlim=(6, 120),
        xticks=[6, 40, 80, 116],
        xlabel="Last layer of each device",
        yscale="log",
    )
    a.fill_between(x, 1e-5, 1e-4 * 0 + 1 / (3 * ((x - 1) ** 2 // 4)), color=".85")
    a.plot(x, 1 / (3 * ((x - 1) ** 2 // 4)), c="k")
    a.axhline(0.0001, c="k", ls="--")
    a.text(10, 1.33e-4, r"$1-u=10^{-4}$", fontsize=8)
    a.set_ylim(2e-5, 0.09)
    a.set_title(r"(b)  Exact plateau: sufficient $1-u$", loc="left", fontsize=10)
    save(fig, "thermal")


if __name__ == "__main__":
    device()
    witness()
    scaling()
    thermal()
