"""Equal-count comparison of the RowMask23 coordinate families: 127 (or 128) values set to zero in every block.

Writes same_count.json: NLL on the 300 TEST stories and energy per stored value, relative to the corrections.
Usage: python same_count.py
"""
import json
import numpy as np
import study as Q

out = {}


def test(key, f):
    out[key] = Q.nll(Q.edit(f)); print(f"{key:40s} {out[key]:.4f}", flush=True)


def largest(c):
    i = np.argpartition(-abs(c[:, 255:]), 127, 1)[:, :127]; np.put_along_axis(c[:, 255:], i, 0, 1); return c


test("xor_base_127", Q.zero(128, 255)); test("diagonal_128", Q.zero(0, 128)); test("largest_127_corrections", largest)
for seed in range(3):
    rng = np.random.default_rng(seed)
    def random(c):
        i = rng.random((len(c), 2921)).argpartition(127, 1)[:, :127]; np.put_along_axis(c[:, 255:], i, 0, 1); return c
    test(f"random_127_corrections_seed{seed}", random)
energy = {}
for p, (a, b) in Q.PARTS.items():
    def only(c): q = np.zeros_like(c); q[:, a:b] = c[:, a:b]; return q
    energy[p] = sum(float((Q.struct(n, only) ** 2).sum()) for n in Q.names) / ((b - a) * 4950)
(Q.HERE / "same_count.json").write_text(json.dumps({"nll_test": out, "energy_per_value_relative_to_corrections": {p: e / energy["corrections"] for p, e in energy.items()}}, indent=1) + "\n")
