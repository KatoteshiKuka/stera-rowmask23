"""Post-hoc importance of the RowMask23 blocks in the trained STERA 30M model.

Every test changes the trained weights (no retraining), rebuilds the dense-equivalent matrices and measures the
teacher-forcing NLL on the 300 TEST stories with the dense MLX computation (the unmodified model gives 1.1740).
Random tests are repeated with three seeds. Writes results.json next to the script.
Usage: python study.py   (needs systems/models/H122000_fp32_weights.npz and H122000_DENSE_FP32.safetensors)
"""
import json, pathlib, sys
import numpy as np
import torch
import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent; R = HERE.parents[2]
sys.path.insert(0, str(R / "training")); sys.path.insert(0, str(R / "systems/engines"))
import ts68_core as T
import gptneo_dense_mlx as G

z = np.load(R / "systems/models/H122000_fp32_weights.npz"); rm = T.RowMask23("cpu")
base = G.load_stera_dense(R / "systems/models/H122000_DENSE_FP32.safetensors")
rows = json.loads((R / "evaluation/protocol/incipit_test300.json").read_text())
names = [k[:-7] for k in z.files if k.endswith(".coords")]
PARTS = {"diagonal": (0, 128), "xor_base": (128, 255), "corrections": (255, 3176)}
GROUPS = {"embedding": lambda n: n == "embedding", "attention": lambda n: n != "embedding" and n.split(".")[-1] in "qkvo",
          "feed_forward": lambda n: n.endswith((".fc", ".proj"))}


def struct(n, edit=None):
    c = z[n + ".coords"].reshape(-1, 3176).copy(); go, gi = z[n + ".gout"], z[n + ".gin"]
    c = edit(c) if edit else c
    W = rm.reconstruct(torch.tensor(c), torch.tensor(z[n + ".scales"]).reshape(-1, 1, 1), go.size, gi.size).numpy()
    return W * go.reshape(-1, 1) * gi.reshape(1, -1)


S = {n: struct(n) for n in names}; L = {n: z[n + ".U"] @ z[n + ".V"].T for n in names}


def nll(W):
    g = lambda n: mx.array(W[n].astype(np.float32)); P = dict(base); E = g("embedding")[:50257]; h = P["heads"]; d = E.shape[1]
    layers = [dict(s, qkv=mx.concatenate([g(f"layers.{l}.{x}") for x in "qkv"]), o=g(f"layers.{l}.o"), fc=g(f"layers.{l}.fc"),
                   proj=g(f"layers.{l}.proj")) for l, s in enumerate(P["layers"])]

    def ln(x, w):
        c = x - x.mean(-1, keepdims=True); return c * mx.rsqrt((c * c).mean(-1, keepdims=True) + 1e-5) * w[0] + w[1]
    tot = cnt = 0.0
    for r in rows:
        ref = r["reference_ids"]; t = len(ref) - 1; p = mx.arange(t); x = E[mx.array(ref[:-1])] + P["pos"][p]
        for l, s in enumerate(layers):
            y = (ln(x, s["ln1"]) @ s["qkv"].T).reshape(t, 3, h, d // h); ok = p[None] <= p[:, None]
            if l % 2: ok = ok & (p[None] > p[:, None] - 256)
            f = lambda i: y[:, i].transpose(1, 0, 2)[None]
            a = mx.fast.scaled_dot_product_attention(f(0), f(1), f(2), scale=1.0, mask=mx.where(ok, 0.0, -1e9)[None, None])[0]
            x = x + a.transpose(1, 0, 2).reshape(t, d) @ s["o"].T + s["o_b"]
            u = ln(x, s["ln2"]) @ s["fc"].T + s["fc_b"]; u = 0.5 * u * (1 + mx.tanh(G.GELU * (u + 0.044715 * u * u * u)))
            x = x + u @ s["proj"].T + s["proj_b"]
        lg = ln(x, P["lnf"]) @ E.T; lg = lg - mx.logsumexp(lg, -1, keepdims=True)
        tot -= float(mx.take_along_axis(lg, mx.array(ref[1:])[:, None], 1).sum()); cnt += t
    return tot / cnt


out = {}


def test(key, W):
    out[key] = nll(W); print(f"{key:45s} {out[key]:.4f}", flush=True)


def edit(f): return {n: struct(n, f) + L[n] for n in names}


def zero(a, b):
    def f(c): c[:, a:b] = 0; return c
    return f


def main():
    test("trained_model", {n: S[n] + L[n] for n in names})
    test("no_rowmask", L); test("no_low_rank", S)
    for k, (a, b) in PARTS.items(): test("no_" + k, edit(zero(a, b)))
    for k, sel in GROUPS.items():
        test("no_rowmask_in_" + k, {n: L[n] if sel(n) else S[n] + L[n] for n in names})
        test("no_low_rank_in_" + k, {n: S[n] if sel(n) else S[n] + L[n] for n in names})
    for frac in (.10, .25):
        def small(c):
            k = c[:, 255:]; k[abs(k) < np.quantile(abs(k), frac, axis=1, keepdims=True)] = 0; return c
        test(f"drop_smallest_{int(frac*100)}pct_corrections", edit(small))
        for seed in range(3):
            rng = np.random.default_rng(seed)
            def rand(c): k = c[:, 255:]; k[rng.random(k.shape) < frac] = 0; return c
            test(f"drop_random_{int(frac*100)}pct_corrections_seed{seed}", edit(rand))
    W, used, kept = {}, 0, 0.0
    for n in names:      # structured part replaced by its best low-rank approximation with at most as many values
        r, c = S[n].shape; k = z[n + ".coords"].size // (r + c); used += k * (r + c); w = torch.tensor(S[n]).double()
        _, v = torch.linalg.eigh(w.T @ w if c <= r else w @ w.T); v = v[:, -k:]
        A = ((w @ v) @ v.T if c <= r else v @ (v.T @ w)).float().numpy(); kept += float((A ** 2).sum()); W[n] = A + L[n]
    test("rowmask_replaced_by_low_rank_same_values", W)
    e = {"low_rank_values": used, "rowmask_values": int(sum(z[n + ".coords"].size for n in names)), "energy_kept": kept / float(sum((S[n] ** 2).sum() for n in names))}
    for k, sel in GROUPS.items():
        M = [n for n in names if sel(n)]; s = float(sum((S[n] ** 2).sum() for n in M)); w = float(sum(((S[n] + L[n]) ** 2).sum() for n in M))
        def only(a, b):
            def f(c): q = np.zeros_like(c); q[:, a:b] = c[:, a:b]; return q
            return f
        e[k] = {"structured_over_total": s / w, "low_rank_over_total": float(sum((L[n] ** 2).sum() for n in M)) / w,
                **{p: float(sum((struct(n, only(*ab)) ** 2).sum() for n in M)) / s for p, ab in PARTS.items()}}
    (HERE / "results.json").write_text(json.dumps({"nll_test": out, "energy": e}, indent=1) + "\n")


if __name__ == "__main__":
    main()
