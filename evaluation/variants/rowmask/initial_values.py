"""How far the RowMask23 coordinates moved from their initial values, and the NLL with one family put back to them.

The initial state is regenerated from the training seed (training/ts68_v3.py, scratch_state). Writes initial_values.json.
Usage: python initial_values.py
"""
import json
import numpy as np
import study as Q
import ts68_v3 as V

V.LAYERS = 6
st = V.scratch_state((Q.R / "training/data/CONTRACT").read_text().split()[2])["weights"]
I = {n: st[n + ".coords"].numpy().reshape(-1, 3176) for n in Q.names}; F = {n: Q.z[n + ".coords"].reshape(-1, 3176) for n in Q.names}
out = {"distance_from_initial": {}, "nll_test_back_to_initial": {}}
for g, sel in Q.GROUPS.items():
    for p, (a, b) in Q.PARTS.items():
        i = np.concatenate([I[n][:, a:b].ravel() for n in Q.names if sel(n)]); f = np.concatenate([F[n][:, a:b].ravel() for n in Q.names if sel(n)])
        out["distance_from_initial"][f"{g}/{p}"] = {"correlation": float(np.corrcoef(i, f)[0, 1]), "rms_change_over_initial_sd": float(np.sqrt(((f - i) ** 2).mean()) / i.std()),
                                                  "final_sd_over_initial_sd": float(f.std() / i.std())}
for p, (a, b) in Q.PARTS.items():
    W = {}
    for n in Q.names:
        def f(c, n=n): c[:, a:b] = I[n][:, a:b]; return c
        W[n] = Q.struct(n, f) + Q.L[n]
    out["nll_test_back_to_initial"][p] = Q.nll(W); print(p, out["nll_test_back_to_initial"][p], flush=True)
(Q.HERE / "initial_values.json").write_text(json.dumps(out, indent=1) + "\n")
