"""Statistics of the final checkpoint quoted in the thesis (Sections 4.7, 6.2, 7.5, 10.4), recomputed from the FP32 weights.

Usage (repository root): .venv-systems/bin/python evaluation/traceability/weight_statistics.py
Needs systems/models/H122000_fp32_weights.npz. Writes weight_statistics.json next to the script.
"""
import hashlib, json, pathlib
import numpy as np
import mlx.core as mx

R = pathlib.Path(__file__).resolve().parents[2]
SRC = R / "systems/models/H122000_fp32_weights.npz"
z = np.load(SRC)
names = [k[:-7] for k in z.files if k.endswith(".coords")]
group = lambda n: "embedding" if n == "embedding" else ("feed_forward" if n.endswith((".fc", ".proj")) else "attention")
idx = np.arange(128); ii = idx[:, None] ^ idx[None, :]
base = np.where(ii == 0, idx[:, None], 127 + ii); corr = -np.ones((128, 128), int)
for i in range(1, 128):
    for k in range(23):
        corr[i, i ^ (1 + (13 * k + 7 * i) % 127)] = 255 + 23 * (i - 1) + k
sd0 = 0.02 / np.sqrt(1 + 2921 / 16384)
mlx8 = lambda a: np.array(mx.dequantize(*mx.quantize(mx.array(a), group_size=32, bits=8), group_size=32, bits=8))


def col8(t):
    s = np.maximum(np.abs(t).max(0, keepdims=True), 1e-30) / 127
    return np.clip(np.round(t / s), -127, 127) * s


o = {"weights_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest()}
size = lambda f: int(sum(z[k].size for k in z.files if f(k)))
o["parameters"] = {"total": size(lambda k: True), "bytes": int(sum(z[k].nbytes for k in z.files)), "matrices": len(names),
                   "coordinates": size(lambda k: k.endswith(".coords")), "scales": size(lambda k: k.endswith(".scales")),
                   "gout": size(lambda k: k.endswith(".gout")), "gin": size(lambda k: k.endswith(".gin")),
                   "low_rank": size(lambda k: k.endswith((".U", ".V"))), "positions": size(lambda k: k == "position.weight"),
                   "layernorm": size(lambda k: "ln1." in k or "ln2." in k or "norm." in k),
                   "biases": size(lambda k: k.endswith((".o.bias", ".fc.bias", ".proj.bias")))}
o["blocks"] = {g: int(sum(z[n + ".coords"].shape[0] for n in names if group(n) == g)) for g in ("embedding", "attention", "feed_forward")}
for k in ("scales", "gout", "gin"):
    a = np.concatenate([z[n + "." + k].ravel() for n in names]).astype(float)
    o[k] = {"n": int(a.size), "mean": a.mean(), "sd": a.std(), "min": a.min(), "max": a.max(), "above_3": int((a > 3).sum()),
            "between_0.5_and_2": float(((a > .5) & (a < 2)).mean())}
o["sigma_initial"] = float(sd0); o["coordinate_sd_over_initial"] = {}
norm = {g: [0.0, 0.0, 0.0] for g in ("embedding", "attention", "feed_forward", "all")}
err = {"mlx_group32": 0.0, "per_column": 0.0}; spectrum = {}
for g in ("embedding", "attention", "feed_forward"):
    C = np.concatenate([z[n + ".coords"] for n in names if group(n) == g]).astype(float)
    o["coordinate_sd_over_initial"][g] = {p: float(C[:, a:b].std() / sd0) for p, (a, b) in {"diagonal": (0, 128), "xor_base": (128, 255), "corrections": (255, 3176)}.items()}
    if g == "embedding":
        o["embedding_outside_0.6"] = {"diagonal": float((abs(C[:, :128]) > .6).mean()), "corrections": float((abs(C[:, 255:]) > .6).mean())}
for n in names:
    U, V, c = z[n + ".U"], z[n + ".V"], z[n + ".coords"]; m, q = U.shape[0], V.shape[0]
    B = (c[:, base] + np.where(corr >= 0, c[:, np.maximum(corr, 0)], 0)) * z[n + ".scales"].reshape(-1, 1, 1)
    S = B.reshape(m // 128, q // 128, 128, 128).transpose(0, 2, 1, 3).reshape(m, q) * z[n + ".gout"][:, None] * z[n + ".gin"][None]
    L = U.astype(float) @ V.T; w2 = float(((S + L) ** 2).sum())
    for g in (group(n), "all"):
        norm[g][0] += float((L ** 2).sum()); norm[g][1] += w2; norm[g][2] += float((S ** 2).sum())
    err["mlx_group32"] += float(((mlx8(U).astype(float) @ mlx8(V.T) - L) ** 2).sum())
    err["per_column"] += float(((col8(U).astype(float) @ col8(V).T - L) ** 2).sum())
    s = np.linalg.svd(np.linalg.qr(U.astype(float))[1] @ np.linalg.qr(V.astype(float))[1].T, compute_uv=False)
    spectrum.setdefault(group(n), []).append(s / s[0])
o["low_rank_norm_over_projection"] = {g: float(np.sqrt(v[0] / v[1])) for g, v in norm.items() if g != "all"}
o["quantized_low_rank_relative_error_of_dense_matrix"] = {k: float(np.sqrt(v / norm["all"][1])) for k, v in err.items()}
o["spectrum_median"] = {g: {"s2_over_s1": float(np.median([s[1] for s in v])), "s96_over_s1": float(np.median([s[95] for s in v]))} for g, v in spectrum.items()}
o["embedding_spectrum"] = {"at_10": float(spectrum["embedding"][0][9]), "at_30": float(spectrum["embedding"][0][29]), "at_90": float(spectrum["embedding"][0][89])}
(pathlib.Path(__file__).with_suffix(".json")).write_text(json.dumps(o, indent=1) + "\n")
print(json.dumps(o, indent=1))
