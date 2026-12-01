"""Draw docs/assets/overview.png (README figure): structure of a STERA projection and weight bytes."""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
R = pathlib.Path(__file__).resolve().parents[2]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 11})
BLUE, ORANGE, GREEN, GREY = "#1F6F8B", "#C2672B", "#7A8B3A", "#9AA3AD"
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1, 1.35]})
N = 128; img = np.ones((N, N, 3)) * np.array([232, 235, 238]) / 255
hexrgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
for i in range(1, N):
    for k in range(23):
        img[i, i ^ (1 + (13 * k + 7 * i) % 127)] = hexrgb(ORANGE)
img[np.arange(N), np.arange(N)] = hexrgb(BLUE)
a.imshow(img, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
a.set_title("A 128×128 RowMask23 block: 3,176 coordinates\ninstead of 16,384 values", fontsize=12, loc="left", pad=8)
a.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, "#E8EBEE", ORANGE)], ["diagonal (128)", "shared XOR base (127)", "corrections (2,921)"],
         loc="upper center", bbox_to_anchor=(.5, -.02), ncol=3, frameon=False, fontsize=9.5, handlelength=1, columnspacing=1)
rows = [("STERA 30M, dense form", 330.885120, GREY), ("TinyStories-33M", 274.056192, ORANGE), ("STERA 30M", 121.384728, BLUE), ("STERA 30M, 8-bit low-rank term", 86.096664, BLUE)]
for y, (n, v, c) in enumerate(rows[::-1]):
    b.barh(y, v, color=c, height=.6); b.text(v + 5, y, f"{v:.1f} MB", va="center", fontweight="bold" if c == BLUE else "normal")
b.set_yticks(range(4)); b.set_yticklabels([r[0] for r in rows[::-1]]); b.set_xlim(0, 395); b.set_xticks([])
for s in ("top", "right", "bottom"): b.spines[s].set_visible(False)
b.tick_params(left=False); b.set_title("Weight size (FP32 unless stated)", fontsize=12, loc="left", pad=8)
m = json.loads((R / "evaluation/risultati_3modelli.json").read_text())
t = "   ".join(f"{lab} {m['nll'][k]['nll']:.3f}" for lab, k in (("STERA 30M", "STERA30M"), ("TinyStories-33M", "TinyStories-33M"), ("TinyStories-8M", "TinyStories-8M")))
b.text(0, -.95, "Test NLL (lower is better):   " + t, fontsize=10, color="#333", transform=b.transData, clip_on=False)
fig.tight_layout(); fig.savefig(R / "docs/assets/overview.png", dpi=170, facecolor="white", bbox_inches="tight", metadata={"Software": ""})
