"""Independent recheck, on MLX, of the NLL of the post-hoc variants measured elsewhere with PyTorch (Tables 9.5 and 9.6).

Usage (repository root): .venv-systems/bin/python evaluation/traceability/recheck_variants_mlx.py
Needs systems/models/H122000_fp32_weights.npz and H122000_DENSE_FP32.safetensors. Writes recheck_variants_mlx.json.
"""
import json, pathlib, sys
R = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "evaluation/variants/rowmask"))
import numpy as np, mlx.core as mx
import study as Q
z = Q.z
mlx8 = lambda a: np.array(mx.dequantize(*mx.quantize(mx.array(a), group_size=32, bits=8), group_size=32, bits=8))


def col8(t):
    s = np.maximum(np.abs(t).max(0, keepdims=True), 1e-30) / 127; return np.clip(np.round(t / s), -127, 127) * s


def mat8(t):
    s = np.abs(t).max() / 127; return np.clip(np.round(t / s), -127, 127) * s


def struct(n, scales=None, gains=None):
    s, go, gi = z[n + ".scales"], z[n + ".gout"], z[n + ".gin"]
    if scales: s = scales(s)
    if gains: go, gi = gains(go), gains(gi)
    W = Q.rm.reconstruct(Q.torch.tensor(z[n + ".coords"].reshape(-1, 3176)), Q.torch.tensor(s).reshape(-1, 1, 1), go.size, gi.size).numpy()
    return W * go.reshape(-1, 1) * gi.reshape(1, -1)


def reduced(n, k):
    qu, ru = np.linalg.qr(z[n + ".U"].astype(float)); qv, rv = np.linalg.qr(z[n + ".V"].astype(float)); a, s, b = np.linalg.svd(ru @ rv.T)
    return ((qu @ a[:, :k]) * s[:k]) @ (b[:k] @ qv.T)


L = lambda n: z[n + ".U"] @ z[n + ".V"].T
T = {"trained_model": lambda n: struct(n) + L(n), "low_rank_8bit_mlx_group32": lambda n: struct(n) + mlx8(z[n + ".U"]) @ mlx8(z[n + ".V"].T),
     "low_rank_8bit_per_column": lambda n: struct(n) + col8(z[n + ".U"]) @ col8(z[n + ".V"]).T,
     "scales_to_1": lambda n: struct(n, np.ones_like) + L(n), "gains_to_1": lambda n: struct(n, None, np.ones_like) + L(n),
     "scales_8bit": lambda n: struct(n, mat8) + L(n), "gains_8bit": lambda n: struct(n, None, mat8) + L(n),
     "scales_gains_low_rank_8bit": lambda n: struct(n, mat8, mat8) + col8(z[n + ".U"]) @ col8(z[n + ".V"]).T}
for k in (64, 48, 32, 16, 8, 0):
    T[f"rank_{k}"] = lambda n, k=k: struct(n) + reduced(n, k)
out = {}
for k, f in T.items():
    out[k] = Q.nll({n: f(n) for n in Q.names}); print(k, out[k], flush=True)
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
