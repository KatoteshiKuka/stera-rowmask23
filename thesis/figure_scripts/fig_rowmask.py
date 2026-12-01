"""Learned RowMask23 coordinates of STERA 30M (thesis Section 7.5.1), by coordinate family and group of projections.
Reads systems/models/H122000_fp32_weights.npz; prints the statistics quoted in the text. Labels are in Italian."""
import math, pathlib
import numpy as np
from matplotlib.ticker import FuncFormatter
from stile import plt, C, it
R = pathlib.Path(__file__).resolve().parent.parent
z = np.load(R.parent / "systems/models/H122000_fp32_weights.npz")
names = [k[:-7] for k in z.files if k.endswith(".coords")]
GROUPS = [("embedding", C["ts8"], lambda n: n == "embedding"), ("attention", C["stera"], lambda n: n != "embedding" and n.split(".")[-1] in "qkvo"),
          ("feed-forward", C["ts33"], lambda n: n.endswith((".fc", ".proj")))]
PARTS = [("diagonale $d_i$", 0, 128), ("base XOR $b_s$", 128, 255), ("correzioni $e_{i,k}$", 255, 3176)]
sd0 = 0.02 / math.sqrt(1 + 2921 / 16384); lim = 0.6; bins = np.linspace(-lim, lim, 121)
fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.5), sharey=True, gridspec_kw={"wspace": .12})
x = np.linspace(-lim, lim, 2001); g = np.exp(-.5 * (x / sd0) ** 2) / (sd0 * math.sqrt(2 * math.pi))
for ax, (lab, a, b) in zip(axs, PARTS):
    ax.plot(x, g, color="#333", ls=":", lw=1.1, label="inizializzazione")
    for name, col, sel in GROUPS:
        v = np.concatenate([z[n + ".coords"].reshape(-1, 3176)[:, a:b].ravel() for n in names if sel(n)])
        h, e = np.histogram(v, bins=bins); ax.step((e[:-1] + e[1:]) / 2, h / (v.size * np.diff(e)), where="mid", color=col, lw=1.1, label=name)
        print(f"{lab:22s} {name:13s} n {v.size:8d} mean {v.mean():+.3f} sd {v.std():.3f} ratio {v.std()/sd0:.1f} outside plot {(abs(v) > lim).mean():.4f}")
    ax.set_yscale("log"); ax.set_ylim(2e-3, 40); ax.set_xlim(-lim, lim); ax.set_xlabel(lab); ax.set_xticks([-.4, 0, .4])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: it(v, 1) if abs(v) > 1e-9 else "0")); ax.tick_params(axis="y", which="minor", length=0)
axs[0].set_ylabel("densità (scala log.)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.04), fontsize=8.5)
fig.savefig(R / "figure/formalismo/coordinate_apprese.pdf"); print("sd0", sd0)
