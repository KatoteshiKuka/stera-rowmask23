#!/usr/bin/env python3
"""TinyStories-33M quantizzato: NLL su TEST300 al variare dei bit, per il confronto con STERA 30M a parità di memoria.

Quantizzazione: round-to-nearest affine per gruppi lungo l'ultima dimensione (lo stesso schema del formato
a gruppi di MLX: una scala e un offset FP16 per gruppo). Si quantizzano tutte le matrici 2D
(embedding dei token, condiviso con la testa di uscita, embedding delle posizioni, proiezioni di attention e MLP);
bias e LayerNorm restano in FP32.
Memoria dei pesi: N * bit / 8 + (N / gruppo) * 4 byte per le matrici quantizzate, 4 byte per ogni altro parametro.
NLL: stessa procedura di evaluation/protocol/evaluate_model.py (teacher forcing sui 300 racconti di riferimento).
"""
import json, math, os, pathlib, sys, time
os.environ.setdefault("USE_TF", "0")
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

REPO = pathlib.Path(__file__).resolve().parents[3]
MODELLO = REPO / "systems/models/TinyStories/33M"
RIGHE = json.loads((REPO / "evaluation/protocol/incipit_test300.json").read_text())
CONFIG = [(None, None), (8, 64), (6, 64), (5, 64), (4, 64), (4, 32), (3, 64), (3, 32), (2, 32)]


def quantizza(W, bit, g):
    X = W.reshape(-1, g)
    lo = X.min(1, keepdim=True).values
    hi = X.max(1, keepdim=True).values
    qmax = 2 ** bit - 1
    s = ((hi - lo).clamp_min(1e-12) / qmax).half().float()
    lo = lo.half().float()
    q = torch.round((X - lo) / s).clamp(0, qmax)
    return (q * s + lo).reshape(W.shape)


@torch.no_grad()
def nll(m):
    tot = tok = 0.0
    for r in RIGHE:
        ref = r["reference_ids"]
        lg = m(input_ids=torch.tensor([ref[:-1]]), use_cache=False).logits
        tot += float(F.cross_entropy(lg.reshape(-1, 50257).float(), torch.tensor(ref[1:]), reduction="sum"))
        tok += len(ref) - 1
    return tot / tok, int(tok)


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    m = AutoModelForCausalLM.from_pretrained(MODELLO, local_files_only=True, dtype=torch.float32).eval()
    par = dict(m.named_parameters())                 # i parametri condivisi compaiono una volta sola
    orig = {n: p.detach().clone() for n, p in par.items()}
    matrici = [n for n, p in par.items() if p.dim() == 2]
    n_mat = sum(par[n].numel() for n in matrici)
    n_tot = sum(p.numel() for p in par.values())
    assert n_tot == 68514048, n_tot
    ris = []
    for bit, g in CONFIG:
        t0 = time.time()
        for n in matrici:
            par[n].copy_(orig[n] if bit is None else quantizza(orig[n], bit, g))
        if bit is None:
            mb = n_tot * 4 / 1e6
        else:
            mb = (n_mat * bit / 8 + n_mat / g * 4 + (n_tot - n_mat) * 4) / 1e6
        v, t = nll(m)
        r = {"bit": bit or 32, "gruppo": g, "memoria_pesi_MB": round(mb, 3), "nll_test": round(v, 6), "token": t}
        ris.append(r)
        print(json.dumps(r), f"[{time.time()-t0:.0f} s]", flush=True)
    out = pathlib.Path(__file__).with_name("risultati.json")
    out.write_text(json.dumps({"modello": "TinyStories-33M", "parametri": n_tot, "parametri_quantizzati": n_mat,
                               "schema": "affine per gruppi, scala e offset FP16", "risultati": ris}, indent=1))
    print("salvato", out)


if __name__ == "__main__":
    main()
