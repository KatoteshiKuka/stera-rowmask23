"""Recompute the numbers of the thesis from the archived data and check that the LaTeX text contains exactly those values.

Every check holds a sentence (or table row) of the thesis in which the numbers are placeholders: the script fills them
with values recomputed from raw logs, JSON results or code, and looks for the resulting text in the thesis sources.
Then it lists every number of the thesis that no check covers (they must all be in uncovered_reviewed.json).
Writes docs/NUMBERS.md (traceability table). Exit code 0 only if all checks pass and no number is left unexplained.

Usage (repository root): python3 evaluation/traceability/verify_thesis_numbers.py        standard library only
"""
import glob, hashlib, json, math, pathlib, random, re, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from texnum import FILES, NUMBER, R, TEXT, it
from structural import PATTERNS

J = lambda p: json.loads((R / p).read_text())
CHECKS, COVER = [], {f: [] for f in FILES}
SHORT = {"S": "sommario", "I": "capitoli/introduzione", "0": "capitoli/00-contesto", "1": "capitoli/01-elementi-teorici", "2": "capitoli/02-revisione-della-letteratura",
         "3": "capitoli/03-formalismo", "4c": "capitoli/04c-forward-backward", "4d": "capitoli/04d-motore", "4": "capitoli/04-architettura", "5": "capitoli/05-metodologia",
         "6": "capitoli/06-risultati", "6b": "capitoli/06b-curva-pretraining", "7": "capitoli/07-sistemi", "8": "capitoli/08-conclusioni", "A": "capitoli/appendice"}
CHAPTER = {"S": "Sommario", "I": "Introduzione", "0": "1", "1": "2", "2": "3", "3": "4", "4c": "5", "4d": "6", "4": "7", "5": "8", "6": "9", "6b": "9.1", "7": "10", "8": "11", "A": "Appendice"}


def C(where, text, *values, src="", cond=True):
    """where: one or more file keys; text: sentence with one {} per value; src: origin of the values."""
    s = re.sub(r"\s+", " ", text.format(*values))
    for k in where.split():
        pos = [m.start() for m in re.finditer(re.escape(s), TEXT[SHORT[k]])]
        ok = bool(pos) and bool(cond)
        CHECKS.append((ok, k, s, src, "" if pos else "text not found", "" if cond else "condition false"))
        COVER[SHORT[k]] += [(p, p + len(s)) for p in pos]


# ------------------------------------------------------------------ structure of the model (pure arithmetic)
d, L, f, V, T_, r = 768, 6, 3072, 50304, 2048, 96
NC = 128 + 127 + 127 * 23
blocks = {"E": V * d // 16384, "att": 24 * d * d // 16384, "W1": 6 * f * d // 16384, "W2": 6 * d * f // 16384}; nb = sum(blocks.values())
M = V * d + L * (4 * d * d + 2 * f * d); Rsum = (V + d) + L * (8 * d + 2 * (f + d)); pos, ln, bias = T_ * d, 2 * d * (2 * L + 1), L * (2 * d + f); A = pos + ln + bias
coords, lowrank = nb * NC, r * Rsum; P = coords + nb + Rsum + lowrank + A; D = M + A; save = 1 - P / D
W = J("evaluation/traceability/weight_statistics.json"); p = W["parameters"]
assert (p["total"], p["coordinates"], p["scales"], p["gout"] + p["gin"], p["low_rank"], p["positions"], p["layernorm"], p["biases"], p["matrices"]) == (P, coords, nb, Rsum, lowrank, pos, ln, bias, 37)
MB = 4 * P / 1e6; MBd = 4 * D / 1e6; b8 = 4 * (P - lowrank) + lowrank + lowrank // 32 * 8 + d * r + d * r // 32 * 8; MB8 = b8 / 1e6
ts8, ts33 = J("evaluation/protocol/protocollo_test300.json")["modelli"]["TinyStories-8M"]["parametri"], J("evaluation/protocol/protocollo_test300.json")["modelli"]["TinyStories-33M"]["parametri"]
m8, m33 = 4 * ts8 / 1e6, 4 * ts33 / 1e6
F = "formula of Proposition 4.6 + count on the weights (evaluation/traceability/weight_statistics.json)"
C("I 3 4 5 7 8", "{}", it(D), src=F); C("I 4 5 6 7", "{}", it(P), src=F)
C("S", "da 3.176 coordinate anziché da {}", it(16384), src=F, cond=NC == 3176); C("S", "by 3,176 coordinates instead of 16,384", src=F, cond=NC == 3176)
C("S", "con {} milioni di parametri allenabili", it(P / 1e6, 1), src=F); C("S", "with 30.3 million trainable parameters", src=F, cond=round(P / 1e6, 1) == 30.3)
C("S", "garantiscono per costruzione l'{}% di valori in meno", it(100 * (1 - NC / 16384), 1), src=F); C("S", "guarantee by construction 80.6% fewer", src=F, cond=round(100 * (1 - NC / 16384), 1) == 80.6)
C("S", "occupano {} MB in FP32, il {}% in meno", it(MB), it(100 * save), src=F); C("S", "take 121 MB in FP32, 63% less", src=F, cond=round(MB) == 121 and round(100 * save) == 63)
C("3", "coordinate, scala e guadagni costano {} valori contro i {} della forma densa, mentre il low-rank ne aggiunge {}", it(NC + 1 + 256), it(16384), 256, src="NC+1+256")
C("3", "solo se r≤{}", (16384 - NC - 257) // 256, src="floor((16384-3433)/256)")
C("3", "C = 128 + 127 + 127·23 = {}", it(NC), src="definition"); C("3", "Il rapporto è {}/{}≈ {}, cioè l'{}%", it(NC), it(16384), it(NC / 16384, 4), it(100 * (1 - NC / 16384), 1), src="3176/16384")
C("3", "un fattore {}", it(16384 / NC, 2), src="16384/3176"); C("3", "il {}% delle coordinate", it(100 * 2921 / NC), src="2921/3176"); C("3", "occupa meno del {}% del blocco", 4, src="127/3176", cond=127 / NC < .04)
C("3", "tutti i {} elementi fuori diagonale", it(128 * 127), src="128*127"); C("3", "128+127+{}={}", it(127 * 23), it(NC), src="definition")
C("3", "2·128·16={}", it(2 * 128 * 16), src="arithmetic"); C("3", "ignora {} direzioni", 128 - 16, src="arithmetic"); C("3 7", "{} scale in STERA 30M" if False else "{}", it(nb) if False else it(P), src=F) if False else None
C("3", "per {} scale in STERA 30M", it(nb), src=F)
C("3", "al più l'{}% per una matrice", it(200 / 128, 2), src="2/128"); C("3", "{}/16384={}%", NC + 1, it(100 * (NC + 1) / 16384, 2), src="3177/16384")
C("3", "{}%-\\tfrac{{2}}{{128}}={}%", it(100 * (1 - (NC + 1) / 16384), 2), it(100 * (1 - (NC + 1) / 16384) - 200 / 128, 2), src="1-3177/16384-2/128")
C("3", "vale lo {}% per d=768", it(150 / d, 1), src="1.5/768"); C("3", "(96/768), vale {}%", it(100 * (1 - (NC + 1) / 16384 - 1.5 / 8), 1), src="1-3177/16384-1.5/8")
C("3", "M={}, R={}, A={}", it(M), it(Rsum), it(A), src=F)
C("3", "P = {} + {} + {} + {} = {}", it(coords + nb), it(Rsum), it(lowrank), it(A), it(P), src=F); C("3", "S = {}%", it(100 * save, 2), src=F)
C("3", "oltre il {}% dei valori", 94, src=F, cond=.94 < (coords + lowrank) / P < .95)
for lab, v, q in (("Coordinate RowMask23 ({} blocchi)".format(it(nb)), coords, 1), ("Scale dei blocchi", nb, 2), ("Guadagni per riga e colonna", Rsum, 1), ("Posizioni, LayerNorm, bias", A, 1)):
    C("3", "{} & {} & {}%", lab, it(v), it(100 * v / P, q), src=F)
C("3", "(r=96) & {} & {}%", it(lowrank), it(100 * lowrank / P, 1), src=F); C("3", "Forma densa equivalente & {}", it(D), src=F); C("3", "Risparmio & {}%", it(100 * save, 2), src=F)


def saving(dd, rr):
    m, R_, a = V * dd + 6 * 12 * dd * dd, V + dd + 6 * 18 * dd, T_ * dd + 26 * dd + 36 * dd
    return 100 * (1 - ((NC + 1) / 16384 * m + (1 + rr) * R_ + a) / (m + a))


for dd in (512, 768, 1024, 2048, 4096):
    C("3", "{} & {}% & {}% & {}% & {}%", dd, it(saving(dd, 0), 1), it(saving(dd, 96), 1), it(saving(dd, dd // 8), 1), it(100 * (1 - (NC + 1) / 16384 - 1.5 / 8 - 1.5 / dd), 1), src="Proposition 4.6")
C("3", "è del {}% per d=768 e supera il {}% per d=4096", it(saving(768, 96), 1), 76, src="Proposition 4.6", cond=saving(4096, 96) > 76)
C("3", "supera il {}% per ogni dimensione", 78, src="Proposition 4.6", cond=min(saving(x, 0) for x in (512, 768, 1024, 2048, 4096)) > 78)
C("4", "\\times768 & {} & {} & {} \\\\" if False else "768 & {} & {} & {}", it(blocks["E"]), it(blocks["E"] * NC), it(V * d), src=F)
C("4", "768×768 & {} & {} & {}", blocks["att"], it(blocks["att"] * NC), it(24 * d * d), src=F); C("4", "{}×768 & {} & {} & {}", it(f), blocks["W1"], it(blocks["W1"] * NC), it(6 * f * d), src=F)
C("4", "768×{} & {} & {} & {}", it(f), blocks["W2"], it(blocks["W2"] * NC), it(6 * f * d), src=F); C("4", "Totale & 37 & & {} & {} & {}", it(nb), it(coords), it(M), src=F)
C("4", "una scala per ognuno dei {} blocchi, {} guadagni e {} valori", it(nb), it(Rsum), it(lowrank), src=F)
C("4", "{} posizioni, {} parametri delle LayerNorm e {} bias", it(pos), it(ln), it(bias), src=F); C("4", "risparmio del {}%", it(100 * save, 2), src=F)
C("4", "e le {} righe in più", V - 50257, src="50304-50257"); C("4", "La distribuzione" if False else "{}", it(nb), src=F)
C("4c", "{} stadi e {} addizioni", 7, 7 * 128, src="7*128"); C("4c", "N\\log_2N=24", src="8*3")
mult, add = 128 + 128 + 2921, 2 * 896 + 128 + 2921
C("4c", "circa {} moltiplicazioni e {} addizioni, contro {} moltiplicazioni", it(3200), it(5000), it(16384), src=f"{mult} multiplications, {add} additions", cond=abs(mult - 3200) < 50 and abs(add - 5000) < 200)
C("4c", "le operazioni scendono di circa quattro volte", src=f"32768/{mult + add}", cond=round(2 * 16384 / (mult + add)) == 4); C("4c", "scendono invece di {} volte", it(16384 / NC, 2), src="16384/3176")
B = J("evaluation/checks/backward_results.json"); bw = B["backward_relative_error_vs_autograd"]; BS = "evaluation/checks/backward_results.json (check_backward_stera.py)"
e10 = lambda x: f"{it(x / 10 ** math.floor(math.log10(x)), 1)}·10^{{{math.floor(math.log10(x))}}}"
for lab, v in (("Uscita y del forward", B["forward_relative_error"]), ("Gradiente delle coordinate", bw["coords"]), ("Gradiente delle scale", bw["scales"]), ("e g_{\\mathrm{in}}" if False else None, None),
               ("Gradiente di U e V", max(bw["U"], bw["V"])), ("Differenze finite, 20 parametri a caso", B["finite_differences_max_relative_error"])):
    if lab: C("4c", "{} & {}", lab, e10(v), src=BS)
C("4c", "& {} \\\\ Gradiente di U", e10(max(bw["gout"], bw["gin"])), src=BS); C("4c", "& {} \\\\ \\midrule Differenze", e10(bw["x"]), src=BS)
C("4c", "256×384 con 6 blocchi, low-rank di rango 8 e un batch di 5 token", src=BS, cond=B["sizes"] == {"m": 256, "n": 384, "r": 8, "tokens": 5})
ex = B["thesis_example"]
C("4c", "0,3168-0,24 & {}", it(ex["y1"], 4), src=BS); C("4c", "1,2·0,4·2,2 & {}", it(ex["e"], 3), src=BS); C("4c", "0,4·0,15·2,2 & {}", it(ex["alpha"], 3), src=BS)
C("4c", "0,5·0,396 & {}", it(ex["gout"], 3), src=BS); C("4c", "x_9·0,072 & {}", it(ex["gin"], 3), src=BS); C("4c", "0,0792-0,06 & {}", it(ex["x"], 4), src=BS); C("4c", "0,5·(-0,8) & {}", it(ex["U"], 1), src=BS); C("4c", "2·0,3·0,5 & {}", it(ex["V"], 1), src=BS)
C("4c", "1,1·2 & {}", it(1.1 * 2, 1), src="arithmetic"); C("4c", "1,2·0,15·2,2 & {}", it(1.2 * .15 * 2.2, 3), src="arithmetic"); C("4c", "0,8·0,396 & {}", it(.8 * .396, 4), src="arithmetic"); C("4c", "1,2·0,15·0,4 & {}", it(1.2 * .15 * .4, 3), src="arithmetic"); C("4c", "0,8·0,5 & {}", it(.4, 1), src="arithmetic")
C("4c", "={}-0,12={}", it(.8 * 1.2 * .15 * 1.1, 4), it(.1584 - .12, 4), src="arithmetic")
C("4d", "128 valori per blocco, cioè {} valori e {} MB per STERA 30M, il {}% dei pesi", it(nb * 128), it(nb * 128 * 4 / 1e6, 2), it(100 * nb * 128 / P, 1), src="4950*128"); C("4d", "(128+{}={} moltiplicazioni", it(2921), it(3049), src="arithmetic")
C("4d", "cioè circa {} T mn", it((3049 + 128 + 896) / 16384, 2), src="4073/16384"); C("4d", "≈{} mn", it((NC + 128) / 16384, 1), src="3304/16384"); C("4d", "≈{} mn", it(NC / 16384, 2), src="3176/16384")
# ------------------------------------------------------------------ data and training
DM = J("evaluation/protocol/protocollo_test300.json")["corpus"]; n, t = DM["split_stories"], DM["split_target_tokens"]; DS = "evaluation/protocol/protocollo_test300.json (manifest of prepare_data.py)"
for lab, i in (("TRAIN", 0), ("DEV", 1), ("TEST", 2)): C("4", "{} & {} & {} &", lab, it(n[i]), it(t[i]), src=DS)
log = (R / "training/training_log_0_122k.txt").read_text(); LS = "training/training_log_0_122k.txt"
val = {int(a): float(b) for a, b in re.findall(r"VAL step=(\d+) .*?nll=([\d.]+)", log)}; lab = {int(a): int(b) for a, b in re.findall(r"V2 step=(\d+) t=\d+ labels=(\d+)", log)}
C("I 4 6b 7", "{}", it(lab[122000]), src=LS); C("S", "per {} miliardi di token", it(lab[122000] / 1e9, 2), src=LS); C("S", "for 1.53 billion tokens", src=LS, cond=round(lab[122000] / 1e9, 2) == 1.53)
C("I", "{} aggiornamenti", it(max(val)), src=LS); C("4 6b", "{} aggiornamenti", it(max(val)), src=LS); C("4", "circa {} passaggi", it(lab[122000] / t[0], 1), src="targets / TRAIN targets")
C("6b", "la NLL su DEV è {}", it(val[0], 3), src=LS); C("6b", "\\ln 50257≈{}", it(math.log(50257), 2), src="ln 50257"); C("6b", "circa {} al passo {}", it(val[64000], 2), it(64000), src=LS)
C("6b", "fino a {} al passo {}", it(val[80000], 3), it(80000), src=LS); C("6b", "raggiunge {} (perplexity {}) al passo {}", it(val[122000], 3), it(math.exp(val[122000]), 2), it(122000), src=LS)
C("6b", "registrata ogni {} aggiornamenti", 20, src=LS, cond=sorted(lab)[:3] == [20, 40, 60]); C("4", "NLL su DEV del checkpoint finale, {}", it(val[122000], 6), src=LS); C("8", "una NLL di {} sul campione DEV", it(val[122000], 3), src=LS)
sh = (R / "training/train_stera30m.sh").read_text(); v3 = (R / "training/ts68_v3.py").read_text(); core = (R / "training/ts68_core.py").read_text(); TS = "training/train_stera30m.sh, ts68_v3.py"
C("4", "nei primi {} passi, resta costante fino al passo {}, scende linearmente fino a 6·10^{{-5}} al passo {}", 300, it(64000), it(80000), src=TS, cond="--warmup 300 --budget-steps 80000 --decay-frac 0.2" in sh and "--lr 6e-4" in sh)
C("4", "un batch di {} sequenze", 64, src=TS, cond="--batch 64 --micro 8 --ctx 512" in sh); C("4", "ogni {} aggiornamenti, sempre sui primi {} racconti DEV", it(2000), 512, src=TS, cond="--save-steps 2000 --nval 512" in sh)
C("4", "\\beta_1=0,9, \\beta_2=0,95", src=TS, cond="--beta2 0.95" in sh and "mm.mul_(.9)" in v3); C("4", "Il weight decay è {}", "0,1", src=TS, cond="--wd 0.1" in sh)
C("4", "il primo indice è {} e il passo è {}", it(194723), it(104729), src="training/ts68_v3.py, ts68_core.py", cond="194723" in v3 and "104729" in core)
C("4", "Seme globale PyTorch & 20261117", src="training/ts68_core.py", cond="SEED = 20261117" in core); C("4", "posizione & 20261121", src=TS, cond="seed=20261121" in v3); C("4", "low-rank V & 7", src=TS, cond="rank, seed=7" in v3)
sel = (R / "evaluation/protocol/select_prompts.py").read_text(); C("4", "& 202611240901", src="evaluation/protocol/select_prompts.py", cond="Random(202611240901)" in sel); C("4", "& 202611240902+1009 i", src="evaluation/protocol/select_prompts.py", cond="202611240902+1009*" in sel)
dv = J("evaluation/traceability/dev_sample.json") if (R / "evaluation/traceability/dev_sample.json").exists() else None
assert dv is None or (dv["index_sha256"] == DM["index_sha256"] and dv["stories"] == n and dv["target_tokens_per_split"] == t)
if dv: C("4", "({} token target, al massimo 512 per racconto)", it(dv["target_tokens"]), src="evaluation/traceability/dev_sample.json")
C("4 4d" if False else "4", "\\sqrt{{1+2921/16384}}≈ {}", it(W["sigma_initial"], 3), src="0.02/sqrt(1+2921/16384)")
# ------------------------------------------------------------------ evaluation: NLL and judgments, recomputed from the raw files
G = {m: [json.loads(x) for x in (R / f"evaluation/generations/{f_}.jsonl").read_text().splitlines()] for m, f_ in (("STERA 30M", "stera30m"), ("TinyStories-33M", "tinystories33m"), ("TinyStories-8M", "tinystories8m"))}
nll = {m: sum(x["ref_nll_sum"] for x in g) / sum(x["ref_target_tokens"] for x in g) for m, g in G.items()}; ntok = sum(x["ref_target_tokens"] for x in G["STERA 30M"]); GS = "evaluation/generations/*.jsonl"
C("5 6", "{} token target", it(ntok), src=GS)
for m, pr in (("TinyStories-8M", ts8), ("STERA 30M", P), ("TinyStories-33M", ts33)): C("6", "{} & {} & {} & {}", m, it(pr), it(nll[m], 3), it(math.exp(nll[m]), 2), src=GS)
rat = []
for f_ in sorted(glob.glob(str(R / "evaluation/blind_judgment/giudizi_blocchi/*.json"))): rat += json.loads(pathlib.Path(f_).read_text())["ratings"]
amap = {x["id"]: x for x in J("evaluation/blind_judgment/abbinamento_modelli.json")["map"]}; name = {"STERA30M": "STERA 30M"}; by = {}
for x in rat: by.setdefault(name.get(amap[x["id"]]["model"], amap[x["id"]]["model"]), {})[amap[x["id"]]["prompt_id"]] = x
assert len(rat) == 900 and all(len(v) == 300 for v in by.values()) and all((x["category"] == "S") == (min(x["grammar"], x["consistency"], x["plot"]) >= 6) for x in rat)
assert len({x["reason"] for x in rat}) == 900


def wilson(k, N=300, z=1.96):
    q = k / N; c = (q + z * z / (2 * N)) / (1 + z * z / N); h = z * math.sqrt(q * (1 - q) / N + z * z / (4 * N * N)) / (1 + z * z / N); return 100 * (c - h), 100 * (c + h)


def mcnemar(b, c):
    return min(1, 2 * sum(math.comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c))


JS = "evaluation/blind_judgment/giudizi_blocchi/*.json + abbinamento_modelli.json"
okk = {m: {q: x["category"] == "S" for q, x in v.items()} for m, v in by.items()}; cor = {m: sum(v.values()) for m, v in okk.items()}; cat = lambda m, c: sum(x["category"] == c for x in by[m].values())
mean = lambda m, k_: st.mean(x[k_] for x in by[m].values())
for m in cor: C("6", "{} & {}/300 ({}%) & [{}; {}] & {} & {} & {}", m, cor[m], it(cor[m] / 3, 1), *[it(x, 1) for x in wilson(cor[m])], it(mean(m, "grammar"), 2), it(mean(m, "consistency"), 2), it(mean(m, "plot"), 2), src=JS)
C("6", "{} contro {}, e meno della metà di quella di TinyStories-8M, {}", cat("STERA 30M", "N"), cat("TinyStories-33M", "N"), cat("TinyStories-8M", "N"), src=JS)
C("S", "il {}% dei racconti di STERA 30M è giudicato corretto, contro il {}% di TinyStories-8M e il {}%", *[it(cor[m] / 3, 1) for m in ("STERA 30M", "TinyStories-8M", "TinyStories-33M")], src=JS)
C("S", "una NLL di {} nat per token, inferiore a quella dei checkpoint pubblici TinyStories-8M ({}) e TinyStories-33M ({})", *[it(nll[m], 3) for m in ("STERA 30M", "TinyStories-8M", "TinyStories-33M")], src=GS)
C("S", "44.0% of STERA 30M stories are judged correct, against 21.7% for TinyStories-8M and 48.3%", src=JS, cond=[round(cor[m] / 3, 1) for m in ("STERA 30M", "TinyStories-8M", "TinyStories-33M")] == [44.0, 21.7, 48.3])
C("S", "of 1.174 nats per token, lower than the public TinyStories-8M (1.515) and TinyStories-33M (1.324)", src=GS, cond=[round(nll[m], 3) for m in ("STERA 30M", "TinyStories-8M", "TinyStories-33M")] == [1.174, 1.515, 1.324])
pairs = [("STERA 30M", "TinyStories-33M"), ("STERA 30M", "TinyStories-8M"), ("TinyStories-33M", "TinyStories-8M")]; pids = sorted(okk["STERA 30M"]); rng = random.Random(20261124); res = {}
for a, b in pairs:
    ds = [int(okk[a][q]) - int(okk[b][q]) for q in pids]; bo = ds.count(1); co = ds.count(-1); boot = sorted(sum(rng.choices(ds, k=300)) / 3 for _ in range(25000))
    res[a, b] = [sum(ds) / 3, boot[624], boot[24374], bo, co, mcnemar(bo, co)]
for i, k in enumerate(sorted(res, key=lambda k: res[k][5])): res[k].append(min(1, (3 - i) * res[k][5]))
sg = lambda x, dec=1: ("+" if x > 0 else "-") + it(abs(x), dec)
for (a, b), x in res.items():
    C("6", "{} - {} & {} & [{}; {}] & {} / {} &", a.replace("TinyStories", "TS"), b.replace("TinyStories", "TS"), sg(x[0]), sg(x[1]), sg(x[2]), x[3], x[4], src=JS + " (bootstrap 25,000, seed 20261124; exact McNemar; Holm)")
x = res["STERA 30M", "TinyStories-33M"]; C("6", "{} / {} & {} \\\\", x[3], x[4], it(x[6], 2), src=JS); C("6", "sui {} prompt in cui i due modelli si comportano diversamente, {} favoriscono STERA 30M e {} il riferimento", x[3] + x[4], x[3], x[4], src=JS)
C("6", "{} / {} & <10^{{-8}}", *res["STERA 30M", "TinyStories-8M"][3:5], src=JS, cond=res["STERA 30M", "TinyStories-8M"][6] < 1e-8); C("6", "{} / {} & <10^{{-10}}", *res["TinyStories-33M", "TinyStories-8M"][3:5], src=JS, cond=res["TinyStories-33M", "TinyStories-8M"][6] < 1e-10)
C("6", "la differenza è di {} punti percentuali", it(res["STERA 30M", "TinyStories-8M"][0]), src=JS); C("6", "è di {} punti e non è statisticamente significativa", sg(x[0]), src=JS)
GM = {m: {q["id"]: q for q in g} for m, g in G.items()}; gp = sorted(GM["STERA 30M"]); rng = random.Random(20261125); nb_ = {}
for a, b in pairs:
    dif = lambda ix, m: sum(GM[m][q]["ref_nll_sum"] for q in ix) / sum(GM[m][q]["ref_target_tokens"] for q in ix)
    bs = sorted((lambda ix: dif(ix, a) - dif(ix, b))(rng.choices(gp, k=300)) for _ in range(10000)); nb_[a, b] = (nll[a] - nll[b], bs[249], bs[9749])
x = nb_["STERA 30M", "TinyStories-33M"]; C("6", "è di {} nat per token, con intervallo bootstrap al 95% [{}; {}]", *[sg(y, 3) for y in x], src=GS + " (bootstrap 10,000, seed 20261125)")
x = nb_["STERA 30M", "TinyStories-8M"]; C("6", "è di {} nat, con intervallo [{}; {}]", *[sg(y, 3) for y in x], src=GS)
C("5 6 8" if False else "8", "NLL TEST {}, inferiore a TinyStories-8M ({}) e TinyStories-33M ({})", *[it(nll[m], 3) for m in ("STERA 30M", "TinyStories-8M", "TinyStories-33M")], src=GS); C("8", "{}% di racconti corretti contro {}% e {}%", *[it(cor[m] / 3, 1) for m in ("STERA 30M", "TinyStories-8M", "TinyStories-33M")], src=JS)
C("8", "e di {} sui racconti TEST", it(nll["STERA 30M"], 3), src=GS); C("8", "nel {}% dei casi: il doppio di TinyStories-8M", it(cor["STERA 30M"] / 3), src=JS, cond=1.95 < cor["STERA 30M"] / cor["TinyStories-8M"] < 2.05); C("8 6", "e {} punti in meno di TinyStories-33M", 4, src=JS); C("6", "nel {}% dei casi", 44, src=JS)
for m, pr, lay in (("TinyStories-8M", ts8, 8), ("STERA 30M", P, 6), ("TinyStories-33M", ts33, 4)): C("5", "{} & {} & {} & {}", m, it(pr), it(4 * pr / 1e6, 3), lay, src="parameter counts, protocollo_test300.json")
# 8-bit low-rank variant
r8 = []
for f_ in sorted(glob.glob(str(R / "evaluation/variants/giudizio_rango8/giudizi_blocchi/*.json"))): r8 += json.loads(pathlib.Path(f_).read_text())["ratings"]
mp8 = {x["id"]: x["prompt_id"] for x in J("evaluation/variants/abbinamento_rango8.json")["map"]}; o8 = {mp8[x["id"]]: x["category"] == "S" for x in r8}; k8 = sum(o8.values()); b, c = sum(o8[q] and not okk["STERA 30M"][q] for q in pids), sum(okk["STERA 30M"][q] and not o8[q] for q in pids)
V8 = "evaluation/variants/giudizio_rango8/giudizi_blocchi/*.json"; J8 = J("evaluation/variants/risultati_rango8.json")["appaiato"]
C("6", "^{{*}} & {}/300 ({}%) & [{}; {}] & {} & {} & {}", k8, it(k8 / 3, 1), *[it(x, 1) for x in wilson(k8)], *[it(st.mean(x[q] for x in r8), 2) for q in ("grammar", "consistency", "plot")], src=V8)
C("6", "sono {} contro {}; sugli stessi prompt la differenza appaiata è di {} punti, con intervallo al 95% [{}; {}] e p={}", k8, cor["STERA 30M"], sg((b - c) / 3), sg(J8["ci95_pp"][0]), sg(J8["ci95_pp"][1]), it(mcnemar(b, c), 2), src=V8)
C("4", "({}% contro {}%, p={})", it(k8 / 3, 1), it(cor["STERA 30M"] / 3, 1), it(mcnemar(b, c), 2), src=V8); C("6", "ottiene il {}% di racconti corretti contro il {}%, una differenza non significativa (p={}", it(k8 / 3, 1), it(cor["STERA 30M"] / 3, 1), it(mcnemar(b, c), 2), src=V8); C("6", "{}% contro {}%, differenza non significativa", it(k8 / 3, 1), it(cor["STERA 30M"] / 3, 1), src=V8)
# reduced rank
RR = {}; mpr = {x["id"]: x for x in J("evaluation/variants/reduced_rank/abbinamento.json")["map"]}; RS = "evaluation/variants/reduced_rank/giudizio/sessione*/giudizi_blocchi/*.json"
for f_ in glob.glob(str(R / "evaluation/variants/reduced_rank/giudizio/sessione*/giudizi_blocchi/*.json")):
    for x in json.loads(pathlib.Path(f_).read_text())["ratings"]: RR.setdefault(mpr[x["id"]]["rango"], {})[mpr[x["id"]]["prompt_id"]] = x["category"] == "S"
rn = {x["rango"]: x["nll_test"] for x in J("evaluation/variants/reduced_rank/risultati_rango_ridotto.json")["risultati"]}; RM = J("evaluation/traceability/recheck_variants_mlx.json")
assert all(len(v) == 300 for v in RR.values()); assert all(abs(rn[k] - RM[f"rank_{k}"]) < 5e-5 for k in (64, 48, 32, 16, 8, 0))
C("6", "96 & {} & {}% & {}%", it(rn[96], 3), it(cor["STERA 30M"] / 3, 1), it(100 * save, 1), src=RS)
for k in (64, 48, 32, 16, 8, 0):
    q = sum(RR[k].values()); C("6", "{} & {} & {}% & {}%", k, it(rn[k], 3), it(q / 3, 1) if q else "0", it(100 * (1 - (P - Rsum * (96 - k)) / D), 1), src=RS + " + risultati_rango_ridotto.json, rechecked on MLX")
b, c = sum(RR[64][q] and not okk["STERA 30M"][q] for q in pids), sum(okk["STERA 30M"][q] and not RR[64][q] for q in pids); ci = J("evaluation/variants/reduced_rank/risultati_giudizio_rango_ridotto.json")["ranghi"]["64"]["vs_rango96"]["ci95_pp"]
C("6", "dal {}% al {}%, con una differenza appaiata di {} punti, intervallo al 95% [{}; {}] e p={}", it(cor["STERA 30M"] / 3, 1), it(sum(RR[64].values()) / 3, 1), sg((b - c) / 3, 0), sg(ci[0], 0), sg(ci[1], 0), e10(mcnemar(b, c)), src=RS)
C("6", "(p<10^{{-38}})", src=RS, cond=all(6 * mcnemar(0, cor["STERA 30M"]) < 1e-38 and not any(RR[k].values()) for k in (48, 32, 16, 8, 0))); C("4", "scende dal {}% al {}%", it(cor["STERA 30M"] / 3, 1), it(sum(RR[64].values()) / 3, 1), src=RS)
# scales, gains, 8 bit
SG = J("evaluation/variants/scales_gains/risultati.json"); pv, r0 = SG["prove"], SG["riferimento_fp32_cpu"]; SS = "evaluation/variants/scales_gains/risultati.json, rechecked on MLX"
for k, q in (("scale1", "scales_to_1"), ("guadagni1", "gains_to_1"), ("scale8", "scales_8bit"), ("guadagni8", "gains_8bit"), ("piccole8", "scales_gains_low_rank_8bit")): assert abs(pv[k] - RM[q]) < 5e-5
C("6", "Modello addestrato & {} & --", it(r0, 4), src=SS)
for lab_, k, dec in (("Scale riportate a 1", "scale1", 0), ("Guadagni riportati a 1", "guadagni1", 0), ("Scale a 8 bit", "scale8", 2), ("Guadagni a 8 bit", "guadagni8", 2), ("Scale, guadagni e low-rank a 8 bit", "piccole8", 2)): C("6", "{} & {} & {}%", lab_, it(pv[k], 4), sg(100 * (pv[k] / r0 - 1), dec), src=SS)
C("6", "porta la NLL da {} a {}; riportare i guadagni a 1 la porta a {}, oltre il valore di una distribuzione uniforme sul vocabolario ({})", it(r0, 3), it(pv["scale1"], 2), it(pv["guadagni1"], 2), it(math.log(50257), 2), src=SS); C("6", "rispettivamente dello {}% e dello {}%", it(100 * (pv["scale8"] / r0 - 1), 2), it(100 * (pv["guadagni8"] / r0 - 1), 2), src=SS)
C("4", "la NLL passa da {} a {} e il modello", it(r0, 3), it(pv["scale1"], 2), src=SS); C("4", "a 8 bit varia del {}%. Una componente che vale lo {}%", sg(100 * (pv["scale8"] / r0 - 1), 2), it(100 * nb / P, 2), src=SS)
C("4", "la NLL sale a {}, oltre il valore di una distribuzione uniforme sul vocabolario ({})", it(pv["guadagni1"], 2), it(math.log(50257), 2), src=SS); C("4", "valgono lo {}% dei parametri", it(100 * Rsum / P, 1), src=F); C("4", "la NLL varia del {}%; la variazione", sg(100 * (pv["guadagni8"] / r0 - 1), 2), src=SS)
C("8", "cambiano la NLL dello {}%", it(100 * (pv["piccole8"] / r0 - 1), 1), src=SS); C("3 6 8", "dello {}% dei", "0,5", src=F, cond=(nb + Rsum) / P < .005)
d8 = 100 * (RM["low_rank_8bit_mlx_group32"] / RM["trained_model"] - 1); c8 = 100 * (RM["low_rank_8bit_per_column"] / RM["trained_model"] - 1); R8 = "evaluation/traceability/recheck_variants_mlx.json"
C("4 6 7", "+{}%", it(d8, 3), src=R8); C("8", "cambia la NLL dello {}%", it(d8, 3), src=R8); C("S", "inferiore allo {}%", "0,03", src=R8, cond=max(d8, c8) < .03); C("S", "below 0.03%", src=R8, cond=max(d8, c8) < .03)
Q = W["quantized_low_rank_relative_error_of_dense_matrix"]; WS = "evaluation/traceability/weight_statistics.json"
C("4", "cambia in norma dello {}%", it(100 * Q["mlx_group32"], 2), src=WS); C("4", "meno preciso ({}%)", it(100 * Q["per_column"], 2), src=WS); C("7", "cambia dello {}% in norma", it(100 * Q["mlx_group32"], 2), src=WS)
# RowMask study
X = J("evaluation/variants/rowmask/results.json"); N, EN = X["nll_test"], X["energy"]; SC = J("evaluation/variants/rowmask/same_count.json")["nll_test"]; IV = J("evaluation/variants/rowmask/initial_values.json"); XS = "evaluation/variants/rowmask/{results,same_count,initial_values}.json"
rg = lambda s, dd=N: (min(v for k, v in dd.items() if k.startswith(s)), max(v for k, v in dd.items() if k.startswith(s)))
for lab_, v in (("Modello addestrato", "trained_model"), ("Senza blocchi RowMask23", "no_rowmask"), ("Senza low-rank", "no_low_rank"), ("Blocchi sostituiti dalla loro approssimazione low-rank", "rowmask_replaced_by_low_rank_same_values"), ("Senza diagonale", "no_diagonal"), ("Senza base XOR", "no_xor_base"), ("Senza correzioni", "no_corrections"),
                ("Senza il 10% delle correzioni, le più piccole", "drop_smallest_10pct_corrections"), ("Senza il 25% delle correzioni, le più piccole", "drop_smallest_25pct_corrections")): C("6", "{} & {}", lab_, it(N[v], 3), src=XS)
for lab_, s, dd in (("Senza il 10% delle correzioni, a caso", "drop_random_10pct", N), ("Senza il 25% delle correzioni, a caso", "drop_random_25pct", N), ("Senza 127 correzioni per blocco, a caso", "random_127", SC)): C("6", "{} & {} -- {}", lab_, *[it(y, 3) for y in rg(s, dd)], src=XS)
C("6", "Senza 127 correzioni per blocco, le più grandi & {}", it(SC["largest_127_corrections"], 3), src=XS)
C("6", "da {} a {}; senza il low-rank a {}", it(N["trained_model"], 3), it(N["no_rowmask"], 2), it(N["no_low_rank"], 2), src=XS)
C("6", "porta la NLL a {}, {} e {}, togliere il low-rank a {}, {} e {}", *[it(N[f"no_{a}_in_{g}"], 2) for a in ("rowmask", "low_rank") for g in ("embedding", "attention", "feed_forward")], src=XS)
C("6", "Senza la diagonale la NLL è {}", it(N["no_diagonal"], 3), src=XS); C("6", "127 per la base XOR ({}), 128 per la diagonale ({}) e 127 delle correzioni, scelte a caso ({} -- {} su tre semi) oppure le più grandi in valore assoluto ({})", it(N["no_xor_base"], 2), it(N["no_diagonal"], 3), *[it(y, 2) for y in rg("random_127", SC)], it(SC["largest_127_corrections"], 2), src=XS)
C("6 8 4" if False else "6 8", "{}% dei valori del modello", it(100 * nb * 127 / P, 1), src=F); C("6", "({}), e per la base", it(math.log(50257), 2), src="ln 50257", cond=min(N["no_xor_base"], N["no_corrections"]) > math.log(50257))
C("6", "Azzerando il 10% più piccolo la NLL sale dello {}%, azzerandone altrettante a caso di oltre il {}%", it(100 * (N["drop_smallest_10pct_corrections"] / N["trained_model"] - 1), 1), int(100 * (rg("drop_random_10pct")[0] / N["trained_model"] - 1)), src=XS)
C("6", "({} contro {}) ne conserva il {}% dell'energia, ma porta la NLL a {}", it(EN["low_rank_values"]), it(EN["rowmask_values"]), it(100 * EN["energy_kept"]), it(N["rowmask_replaced_by_low_rank_same_values"], 2), src=XS)
C("6 8", "passa da {} a {}", it(N["trained_model"], 3), it(N["no_rowmask"], 2), src=XS); C("6", "non li sostituisce ({})", it(N["rowmask_replaced_by_low_rank_same_values"], 2), src=XS)
bk = IV["nll_test_back_to_initial"]; dist = IV["distance_from_initial"]; sd = W["coordinate_sd_over_initial"]
C("4", "fra {} e {} volte quella di partenza, la base XOR di {} volte", it(sd["embedding"]["corrections"]), it(sd["embedding"]["diagonal"]), it(sd["embedding"]["xor_base"]), src=WS); C("4", "si allargano di {} volte", "2,4", src=WS, cond={it(sd[g][q], 1) for g in ("attention", "feed_forward") for q in ("diagonal", "corrections")} == {"2,4"})
C("4", "è di {} volte la deviazione standard iniziale nell'attention e di {} nel feed-forward", it(dist["attention/xor_base"]["rms_change_over_initial_sd"], 1), it(dist["feed_forward/xor_base"]["rms_change_over_initial_sd"], 1), src=XS)
C("4", "porta la NLL a {} (le correzioni a {}, la diagonale a {})", it(bk["xor_base"], 2), it(bk["corrections"], 2), it(bk["diagonal"], 2), src=XS); C("4", "circa il {}% delle coordinate della diagonale e delle correzioni", 5, src=WS, cond=all(round(100 * v) == 5 for v in W["embedding_outside_0.6"].values()))
C("4", "ha il {}% dell'energia della proiezione nelle matrici dell'attention e il {}% in quelle del feed-forward", it(100 * EN["attention"]["structured_over_total"]), it(100 * EN["feed_forward"]["structured_over_total"]), src=XS)
C("4", "fra il {}% e il {}%, mentre base XOR", 2, 3, src=XS, cond=all(.019 < EN[g]["diagonal"] < .03 for g in ("embedding", "attention", "feed_forward"))); C("4", "il {}% nell'embedding, il {}% nell'attention e il {}% nel feed-forward", *[it(100 * EN[g]["xor_base"]) for g in ("embedding", "attention", "feed_forward")], src=XS)
C("4", "conta però {} coordinate, il {}% dei valori di STERA 30M, contro le {} delle correzioni, il {}%", it(nb * 127), it(100 * nb * 127 / P, 1), it(nb * 2921), it(100 * nb * 2921 / P, 1), src=F)
s_, go, gi = W["scales"], W["gout"], W["gin"]
C("4", "(media {}) ma è larga, con deviazione standard {}", it(s_["mean"], 2), it(s_["sd"], 2), src=WS); C("4", "alcuni arrivano fino a {}", it(s_["max"], 1), src=WS); C("4", "una scala fra 0,5 e 2", src=WS, cond=s_["between_0.5_and_2"] > .9); C("4", "Distribuzione delle {} scale", it(s_["n"]), src=WS); C("4", "quante delle {} scale", it(s_["n"]), src=WS)
C("4", "dei {} guadagni di riga", it(go["n"]), src=WS); C("4", "dei {} guadagni di colonna", it(gi["n"]), src=WS); C("4", "con media {} e deviazione standard {}: il training", it(go["mean"], 2), it(go["sd"], 2), src=WS); C("4", "con media {} e deviazione standard {}. In entrambi", it(gi["mean"], 2), it(gi["sd"], 2), src=WS)
C("4", "qualche decina su decine di migliaia, raggiungono valori fra 3 e {}", it(max(go["max"], gi["max"]), 1), src=WS, cond=20 < go["above_3"] + gi["above_3"] < 100); lw = W["low_rank_norm_over_projection"]
C("4", "vale il {}% di quella di W nell'attention, il {}% nell'embedding e il {}% nel feed-forward", *[it(100 * lw[g]) for g in ("attention", "embedding", "feed_forward")], src=WS); sp = W["spectrum_median"]
C("4", "in mediana, il {}% della prima nell'attention e il {}% nel feed-forward", it(100 * sp["attention"]["s96_over_s1"]), it(100 * sp["feed_forward"]["s96_over_s1"]), src=WS); C("4", "scende subito a circa {}", it(sp["embedding"]["s2_over_s1"], 1), src=WS); C("4", "quasi piatta fra 0,2 e 0,1, e l'ultima direzione vale ancora l'{}%", it(100 * sp["embedding"]["s96_over_s1"]), src=WS, cond=.1 < W["embedding_spectrum"]["at_90"] < W["embedding_spectrum"]["at_30"] < .2)
C("4", "Il low-rank vale il {}% dei parametri", it(100 * lowrank / P), src=F); C("4", "da {} a {} MB", it(MB, 1), it(MB8, 1), src=F); C("6", "da {} a {} MB", it(MB, 1), it(MB8, 1), src=F)
# ------------------------------------------------------------------ bytes
for a, b, x, y in (("Compatto FP32", "TinyStories-33M FP32", MB, m33), ("Compatto FP32", "propria espansione FP32", MB, MBd), ("Low-rank a 8 bit", "TinyStories-33M FP32", MB8, m33), ("Low-rank a 8 bit", "propria espansione FP32", MB8, MBd)): C("7", "{} vs {} & {} & {} & {}%", a, b, it(x, 3), it(y, 3), it(100 * (1 - x / y), 2), src=F)
C("7", "piene, {} MB. La forma compatta degli stessi pesi occupa {} MB, meno della metà di TinyStories-33M ({} MB), e con il low-rank a 8 bit scende a {} MB, vicino a TinyStories-8M ({} MB)", it(MBd, 1), it(MB, 1), it(m33, 1), it(MB8, 1), it(m8, 1), src=F)
C("7", "Il {}% rispetto alla propria espansione densa", it(100 * save, 2), src=F); C("7", "garantiscono l'{}%", it(100 * (1 - (NC + 1) / 16384), 2), src=F); C("7", "Il {}% rispetto a TinyStories-33M", it(100 * (1 - MB / m33), 2), src=F)
C("7", "passa da {} a {} MB e il modello da {} a {} MB, il {}% in meno", it(4 * lowrank / 1e6, 1), it((b8 - 4 * (P - lowrank)) / 1e6, 1), it(MB, 3), it(MB8, 3), it(100 * (1 - MB8 / MBd), 2), src=F)
C("7", "circa {} MB per STERA 30M", it(16 * P / 1e6), src="16 bytes x parameters"); C("7", "circa {} MB. Activation", it(16 * D / 1e6), src="16 bytes x dense values"); C("7", "vale {} contro {} MB", it(MB, 3), it(MBd, 3), src=F); C("7", "occupano circa {} MB e vengono rilasciate", it(12 * d * d * 4 / 1e6), src="12 d^2 x 4 bytes")
C("7", "16384/3176≈{}", it(16384 / NC, 2), src="16384/3176"); C("7", "contiene {} miliardi", 6, src="12 GB / 2 bytes"); C("7", "occupano {} MB in FP32, il {}% in meno della propria espansione densa", it(MB, 3), it(100 * save, 2), src=F); C("7", "scendono a {} MB (-{}%)", it(MB8, 3), it(100 * (1 - MB8 / MBd), 2), src=F)
C("8", "-{}% garantito dai blocchi RowMask23; {} MB in FP32 contro {} MB dell'espansione densa (-{}%) e {} MB di TinyStories-33M (-{}%); {} MB", it(100 * (1 - NC / 16384), 1), it(MB, 3), it(MBd, 3), it(100 * save, 1), it(m33, 3), it(100 * (1 - MB / m33), 1), it(MB8, 1), src=F)
C("8", "garantiscono l'{}%", it(100 * (1 - (NC + 1) / 16384), 2), src=F); C("8", "Per STERA 30M vale il {}%", it(100 * save, 1), src=F); C("8", "porta i pesi a {} MB (-{}%", it(MB8, 1), it(100 * (1 - MB8 / MBd)), src=F); C("S", "portando i pesi a {} MB", it(MB8), src=F); C("S", "bringing the weights to 86 MB", src=F, cond=round(MB8) == 86)
# ------------------------------------------------------------------ timing, recomputed from the raw logs of the campaigns
CP = R / "systems/results/campagne_20261124"; last = lambda q: json.loads([l for l in pathlib.Path(q).read_text().splitlines() if l.startswith("{")][-1]); med = st.median
pair, percamp, perin = [], {}, {}
for c_ in range(1, 6):
    for o in (10, 25, 40, 55, 70, 85):
        a, b = last(CP / f"protocollo/c{c_}_appaiato/dense_{o}.log"), last(CP / f"protocollo/c{c_}_appaiato/stera_{o}.log")
        assert a["first"]["outputs"] == b["first"]["outputs"] == a["warm"]["outputs"] == b["warm"]["outputs"] and len(a["warm"]["outputs"]) == 101
        pair.append((c_, o, a["warm"], b["warm"])); perin.setdefault(o, set()).add(tuple(a["warm"]["outputs"]))
assert len(pair) == 30 and all(len(v) == 1 for v in perin.values())
ch = [100 * (b["decode_s"] / a["decode_s"] - 1) for _, _, a, b in pair]; cc = [med(x for x, q in zip(ch, pair) if q[0] == k) for k in range(1, 6)]; PS = "systems/results/campagne_20261124/protocollo/c*_appaiato/*.log (raw logs)"
for lab_, k in (("denso", 2), ("compatto", 3)): C("7", "STERA 30M {} & {} & {} & {}", lab_, it(1000 * med(q[k]["ttft_s"] for q in pair), 1), it(med(q[k]["decode_tps"] for q in pair), 2), it(med(q[k]["total_s"] for q in pair), 3), src=PS)
C("7", "è del {}%, con riduzioni osservate da {}% a {}% sulle 30 coppie; le mediane delle singole campagne sono comprese fra {}% e {}%", it(-med(ch), 1), it(-max(ch), 1), it(-min(ch), 1), it(-max(cc), 1), it(-min(cc), 1), src=PS)
C("7", "in tutte le 30 coppie, mentre il compatto impiega meno tempo totale in tutte le 30", src=PS, cond=all(a["ttft_s"] < b["ttft_s"] and a["total_s"] > b["total_s"] for _, _, a, b in pair))
C("S", "si riduce del {}%", it(-med(ch), 1), src=PS); C("S", "by 34.8%", src=PS, cond=it(-med(ch), 1) == "34,8"); C("7", "riduce del {}% il tempo mediano", it(-med(ch), 1), src=PS); C("8", "Decode -{}%", it(-med(ch), 1), src=PS); C("8", "in tutte le 30 coppie", src=PS); C("7", "tutti i 101 ID greedy", src=PS); C("7", "per un totale di 30 coppie", src=PS)


def warm(folder, name):
    return [last(q) for q in sorted(glob.glob(str(CP / folder / "c*" / f"{name}.log")) or glob.glob(str(CP / folder / name)))]


def stat(rows):
    return [med(x["warm"][k] for x in rows) for k in ("ttft_s", "decode_tps", "total_s")] + [med(x["compiled_request_memory"]["peak_footprint_sampled_bytes"] for x in rows) / 2 ** 20]


def load(folder, model, L_=None):
    out_ = []
    for o in (5, 35, 65): out_ += [last(q) for q in sorted(glob.glob(str(CP / folder / "c?" / (f"{model}_L{L_}_{o}.log" if L_ else f"{model}_{o}.log"))))]
    assert len(out_) == 15, (folder, model, L_, len(out_)); return out_


TB = {k: stat(load("confronto_mlx", k)) for k in ("8M-MLX", "STERA", "33M-MLX", "STERA-DENSO-MLX")}; CS = "systems/results/campagne_20261124/confronto_mlx/c*/*.log (raw logs)"
for lab_, k, mb in (("TinyStories-8M", "8M-MLX", m8), ("STERA 30M, compatto", "STERA", MB), ("TinyStories-33M", "33M-MLX", m33), ("STERA 30M, denso", "STERA-DENSO-MLX", MBd)): C("7", "{} & {} & {} & {} & {} & {}", lab_, it(mb, 3), it(1000 * TB[k][0], 1), it(TB[k][1], 1), it(TB[k][2], 3), it(TB[k][3]), src=CS)
PT = {}
for k in ("8M", "33M"):
    rows, eager = [], []
    for c_ in range(1, 6):
        for o in (5, 35, 65): rows.append(last(CP / f"protocollo/c{c_}_tre_modelli/{k}_{o}.log")); eager.append(last(CP / f"protocollo/c{c_}_tre_modelli/{k}_{o}_eager.log"))
    assert len(rows) == 15 and all(a["outputs"] == b["outputs"] for a, b in zip(rows, eager)); PT[k] = stat(rows)
    mlx = load("confronto_mlx", k + "-MLX"); ref = {a["prompt_sha256"]: a["outputs"] for a in eager}; assert all(x["outputs"] == ref[x["prompt_sha256"]] for x in mlx)
for lab_, k, mb in (("TinyStories-8M", "8M", m8), ("TinyStories-33M", "33M", m33)): C("7", "{} & {} & {} & {} & {} & {}", lab_, it(mb, 3), it(1000 * PT[k][0], 1), it(PT[k][1], 1), it(PT[k][2], 3), it(PT[k][3]), src="systems/results/campagne_20261124/protocollo/c*_tre_modelli/*.log (raw logs; tokens equal to the eager runs)")
C("7", "di un fattore fra {} e {}", it(TB["33M-MLX"][1] / PT["33M"][1], 1), it(TB["8M-MLX"][1] / PT["8M"][1], 1), src=CS)
LN = (32, 64, 128, 256, 384); cx = {(k, x): stat(load("contesto_mlx", k, x)) for k in ("STERA", "STERA-DENSO-MLX", "8M-MLX", "33M-MLX") for x in LN}; pf = {(k, x): stat(load("prefill_mlx", k, x)) for k in ("STERA", "STERA-ESP", "STERA-R8-ESP", "STERA-DENSO-MLX") for x in LN}
XS_ = "systems/results/campagne_20261124/contesto_mlx/c*/*.log (raw logs)"; FS = "systems/results/campagne_20261124/prefill_mlx/c*/*.log (raw logs)"
de = [cx["STERA", x][1] for x in LN]; re_ = [100 * (1 - cx["STERA-DENSO-MLX", x][1] / cx["STERA", x][1]) for x in LN]
C("7", "resta fra {} e {} token/s e la riduzione del tempo per token rispetto alla forma densa resta fra il {}% e il {}%", it(min(de)), it(max(de)), it(min(re_), 1), it(max(re_), 1), src=XS_)
C("7", "a 384 token impiega {} ms contro i {} ms della forma densa", it(1000 * pf["STERA", 384][0]), it(1000 * pf["STERA-DENSO-MLX", 384][0]), src=FS); C("7", "e a 384 token scende a {} ms", it(1000 * pf["STERA-ESP", 384][0]), src=FS)
for x in LN: C("7", "{} & {} & {} & {} & {}", x, *[it(1000 * pf[k, x][0], 1) for k in ("STERA", "STERA-ESP", "STERA-R8-ESP", "STERA-DENSO-MLX")], src=FS)
gap = lambda x: 1 - (pf["STERA-ESP", x][0] - pf["STERA-DENSO-MLX", x][0]) / (pf["STERA", x][0] - pf["STERA-DENSO-MLX", x][0])
C("7", "si riduce di circa due terzi a 256 token e di circa tre quarti a 384", src=FS, cond=abs(gap(256) - 2 / 3) < .03 and abs(gap(384) - .75) < .03); C("7 8", "riduce il divario di circa due terzi a 256 token", src=FS, cond=abs(gap(256) - 2 / 3) < .03)
C("7", "riduce il TTFT di circa il {}% per gli ingressi da 256 token in su", 40, src=FS, cond=all(.35 < 1 - pf["STERA-ESP", x][0] / pf["STERA", x][0] < .45 for x in (256, 384)))
C("7", "senza aumentare il picco di memoria", src=FS, cond=all(pf["STERA-ESP", x][3] < pf["STERA", x][3] for x in (256, 384)))
assert all(a["outputs"] == b["outputs"] for x in LN for a, b in zip(load("prefill_mlx", "STERA", x), load("prefill_mlx", "STERA-ESP", x)))
C("7", "scende da circa {} a {} ms, con gli stessi token generati", it(1000 * TB["STERA"][0]), it(1000 * pf["STERA", 256][0]), src=CS + "; " + FS)
PJ = J("systems/results/campagne_20261124/prefill_mlx/proiezioni_256_token.json"); C("7", "richiedono circa {} ms con il prodotto diretto sulle coordinate e {} ms", it(PJ["median_compact_ms"]), it(PJ["median_dense_ms"]), src="systems/results/campagne_20261124/prefill_mlx/proiezioni_256_token.json")
a, b = load("rango8_mlx", "STERA"), load("rango8_mlx", "STERA-R8"); va, vb = stat(a), stat(b); q = [100 * (y["warm"]["decode_tps"] ** -1 / x["warm"]["decode_tps"] ** -1 - 1) for x, y in zip(a, b)]; QS = "systems/results/campagne_20261124/rango8_mlx/c*/*.log (raw logs)"
C("7", "il decode passa da {} a {} token/s, con una riduzione del tempo per token del {}% (da -{}% a -{}% sulle 15 coppie), mentre il TTFT non cambia ({} e {} ms)", it(va[1], 1), it(vb[1], 1), it(-med(q), 1), it(-max(q), 1), it(-min(q), 1), it(1000 * va[0], 1), it(1000 * vb[0], 1), src=QS)
dv_ = sorted({next((i for i in range(101) if x["outputs"][i] != y["outputs"][i]), None) for x, y in zip(a, b)}, key=str); C("7", "Su due input su tre i token generati coincidono con quelli del modello FP32 per tutti i 101 passi, sul terzo si separano al passo {}", dv_[0] if dv_[0] is not None else dv_[1], src=QS, cond=set(dv_) == {37, None})
C("7", "scende da {} a {} MiB; il picco dell'intero processo resta invece di circa {} MiB", it(med(x["active_mib"] for x in a)), it(med(x["active_mib"] for x in b)), it(va[3]), src=QS); C("7 8", "più rapido del {}%", it(-med(q), 1), src=QS)
C("7", "in {} s, contro {} s della propria forma densa", it(pf["STERA-R8-ESP", 256][2], 2), it(pf["STERA-DENSO-MLX", 256][2], 2), src=FS); C("7", "Fino a {} posizioni", 384 + 100, src="384+100"); C("8", "fino a {} posizioni", 484, src="384+100")
E1 = J("systems/results/02_tre_modelli_mac/stima_token_corpus.json")["approx_tokens_per_pass_released_bpe"]; C("7", "circa {} milioni di token per passaggio e circa {} miliardi su 20 passaggi", it(E1 / 1e6), it(20 * E1 / 1e9, 1), src="systems/results/02_tre_modelli_mac/stima_token_corpus.json")
# ------------------------------------------------------------------ SSD, F10, Qwen
SD = J("systems/results/03_f10_ssd_qwen/evidenze_f10/ssd_validato/ssd_validato.json")["scenarios"]; DP = "systems/results/03_f10_ssd_qwen/evidenze_f10/ssd_validato/ssd_validato.json"
ss, sd_ = SD["compact_weight_payload"], SD["dense_equivalent_weights"]; tm = lambda x: med(y["seconds"] for y in x["samples"]); bwd = lambda x: med(y["effective_GB_per_s"] for y in x["samples"])
for lab_, x in (("Pesi compatti equivalenti F10", ss), ("Pesi densi equivalenti F10", sd_)): C("7", "{} & {} & {} & {}", lab_, it(x["samples"][0]["bytes_read"] / 1e9, 3), it(tm(x), 3), it(bwd(x), 3), src=DP)
C("7", "oltre il {}%", 99, src=DP, cond=min(y["driver_to_logical_ratio"] for x in (ss, sd_) for y in x["samples"]) > .99); C("7", "dell'ordine di {} s a quella banda; il reciproco, circa {} token/s", it(tm(sd_), 2), it(1 / tm(sd_), 3), src=DP); C("7", "rileggere integralmente {} GB", it(sd_["payload_bytes"] / 1e9, 3), src=DP)
C("7", "volume denso richiede {} s, contro {} s", it(tm(sd_), 2), it(tm(ss), 2), src=DP); C("7", "dei suoi {} GB dall'SSD richiede {} s, cioè circa {} token/s", it(sd_["payload_bytes"] / 1e9, 1), it(tm(sd_), 2), it(1 / tm(sd_), 2), src=DP); C("0", "circa {} GB/s contro 68 GB/s", it(bwd(ss), 1), src=DP); C("1", "circa {} GB/s in lettura", it(bwd(ss), 1), src=DP); C("7", "file temporaneo fisicamente allocato di {} MiB", 256, src=DP)
d10 = 7680; n10 = (50304 * d10 + 6 * 12 * 100 * 768 * 768 if False else 50304 * d10 + 6 * 12 * d10 * d10); bl = n10 // 16384; A10 = 2048 * d10 + 26 * d10 + 36 * d10; R10 = 50304 + d10 + 6 * 18 * d10; P10 = bl * NC + bl + R10 + 96 * R10 + A10; FJ = "formula of Proposition 4.6 with d=7680; systems/models/F10_H122000.json"
C("7", "per {} coordinate e {} valori delle proiezioni", it(bl * NC), it(n10), src=FJ); C("7", "occupano {} byte, cioè {} GiB", it(4 * P10), it(4 * P10 / 2 ** 30, 2), src=FJ); C("7", "occuperebbe {} GiB", it(4 * (n10 + A10) / 2 ** 30, 2), src=FJ); C("7", "{} GiB di pesi compatti contro {} GiB della forma densa", it(4 * P10 / 2 ** 30, 2), it(4 * (n10 + A10) / 2 ** 30, 2), src=FJ)
QW = J("systems/results/03_f10_ssd_qwen/SIMULAZIONE_QWEN_F10.json")["qwen_text_greedy_weights_bytes"] / 2 ** 30; C("7", "Qwen3.5-9B in BF16 ne occupa {}", it(QW, 2), src="SIMULAZIONE_QWEN_F10.json (headers of the official shards)"); C("7", "Pesi & {} GiB in FP32 & {} GiB in BF16", it(4 * P10 / 2 ** 30, 2), it(QW, 2), src=FJ)
KV = 3 * 2 * d10; C("7", "occuperebbero circa {} GiB", it(4 * P10 / 2 ** 30 + 65536 * KV * 4 / 2 ** 30), src="weights + 65,536 x 3 global layers x 2 x 7,680 x 4 bytes"); FC = "systems/results/campagne_20261127/f10_contesto/*.json"; F10 = {}
for x, kv in ((128, "fp32"), (512, "fp32"), (2000, "fp32"), (8000, "fp32"), (16000, "fp32"), (32000, "fp32"), (32000, "fp16"), (64000, "fp16")):
    rows = [J(f"systems/results/campagne_20261127/f10_contesto/f10_L{x}_{kv}_r{i}.json") for i in (1, 2, 3)]; F10[x, kv] = rows
    C("7", "{} & {} & {} & {} & {}", it(x) if x > 999 else x, kv.upper(), it(med(y["decode_tok_s"] for y in rows), 1), it(med(y["ms_mediana"] for y in rows)), it(med(y["mlx_picco_mib"] for y in rows) / 1024, 1), src=FC)
ctl = J("systems/results/campagne_20261127/f10_contesto/controllo_reale_8000.json")["ms_mediana_ultimi_24"]; m3 = [y["ms_mediana"] for y in F10[8000, "fp32"]]
C("7", "un tempo per token di {} ms, dentro l'intervallo osservato nelle tre esecuzioni, fra {} e {} ms", it(ctl), it(min(m3)), it(max(m3)), src=FC, cond=min(m3) < ctl < max(m3)); C("7", "da 4,0 a {} GiB", it(med(y["mlx_picco_mib"] for y in F10[32000, "fp32"]) / 1024, 1), src=FC)
QR = {x["run"]: x for x in J("systems/results/03_f10_ssd_qwen/RISULTATI_QWEN_SWLP_REALE.json")}; QP = "systems/results/03_f10_ssd_qwen/RISULTATI_QWEN_SWLP_REALE.json"
for lab_, k in (("256", "256_replica"), ("4.096", "4096")): C("7", "{} & {} & {} & {} & {}", lab_, it(QR[k]["ttft_s"], 2), it(QR[k]["decode_toks_s"], 3), it(QR[k]["os_peak_footprint_gib"], 2), it(QR[k]["drive_reads_gb_including_load"], 2), src=QP, cond=QR[k]["generated_tokens"] == 4)
C("7", "riporta {} token/s nel decode, contro {} con prefetch", it(QR["256_serial"]["decode_toks_s"], 3), it(QR["256_replica"]["decode_toks_s"], 3), src=QP); f1 = med(y["decode_tok_s"] for y in F10[128, "fp32"])
C("7", "contesto breve (token/s) & {} & {}", it(f1, 1), it(QR["256_replica"]["decode_toks_s"], 3), src=FC + "; " + QP); C("7", "contesto breve & {} s & {} s", it(med(y["ms_mediana"] for y in F10[128, "fp32"]) / 1000, 3), it(1 / QR["256_replica"]["decode_toks_s"], 1), src=FC + "; " + QP)
C("7", "(token/s) & {} (a 8.000) & {} (a 4.096)", it(med(y["decode_tok_s"] for y in F10[8000, "fp32"]), 1), it(QR["4096"]["decode_toks_s"], 3), src=FC + "; " + QP); C("7", "impiega circa {} s per token", it(1 / QR["256_replica"]["decode_toks_s"], 1), src=QP); C("7", "genera circa {} token/s", it(QR["256_replica"]["decode_toks_s"], 2), src=QP)
C("7", "a {} token/s con contesto breve e {} token/s a 64.000 token", it(f1, 1), it(med(y["decode_tok_s"] for y in F10[64000, "fp16"]), 1), src=FC)
C("7", "scende a circa {} token/s e a 64.000 a circa {}", it(med(y["decode_tok_s"] for y in F10[32000, "fp32"])), it(med(y["decode_tok_s"] for y in F10[64000, "fp16"])), src=FC)
C("7", "un token ogni {} ms", 80, src=FC, cond=abs(med(y["ms_mediana"] for y in F10[128, "fp32"]) - 80) < 2)
C("S", "con contesti di {} token", it(64000), src=FC); C("S", "with 64,000-token contexts", src=FC)
C("0", "da {} miliardi di parametri, una taglia oggi considerata ``piccola'' tra i modelli di uso generale. In mezza precisione (FP16, due byte per numero) i soli pesi occupano circa {} GB", 7, 7 * 2, src="7e9 x 2 bytes"); C("0", "almeno {} byte per parametro", 16, src="4 copies x 4 bytes")
C("8 3", "{}%-1,5 \\kappa" if False else "80,61%", src="1-3177/16384", cond=it(100 * (1 - (NC + 1) / 16384), 2) == "80,61"); C("2", "ignora completamente {} direzioni", 512 - 16, src="512-16"); C("2", "({}% per blocco)", it(100 * NC / 16384, 1), src="3176/16384"); C("8", "verso l'{}%", it(100 * (1 - (NC + 1) / 16384), 1), src="1-3177/16384")
# Table 4.3, cell by cell
raw = (R / "thesis/capitoli/03-formalismo.tex").read_text(); raw = raw[raw.index("i\\backslash j"):]; rows = [x for x in raw[:raw.index("\\end{tabular}")].split("\\\\") if "cellcolor" in x]; okt = len(rows) == 8
for i, row in enumerate(rows):
    for j, cell in enumerate(row.split("&")[1:]):
        crr = i > 0 and i != j and (i ^ j) in {1 + ((13 * k + 7 * i) % 127) for k in range(23)}
        okt &= ("$" + (f"d_{{{i}}}" if i == j else f"b_{{{i ^ j}}}" + ("{+}e" if crr else "")) + "$") in cell and ("steraBlu!30" if i == j else "steraArancio!40" if crr else "steraGrigio!12") in cell
C("3", "La riga 0 non ha correzioni", src="Table 4.3 compared cell by cell (64 cells) with the definition", cond=okt)
# ------------------------------------------------------------------ appendix
for lab_, h in (("checkpoint finale", J("evaluation/protocol/protocollo_test300.json")["modelli"]["STERA 30M"]["sha256"]), ("Tokenizer", DM["tokenizer_sha256"]), ("TEST300", hashlib.sha256((R / "evaluation/protocol/incipit_test300.json").read_bytes()).hexdigest()),
                ("TinyStories-33M", J("evaluation/protocol/protocollo_test300.json")["modelli"]["TinyStories-33M"]["sha256_pesi"]), ("TinyStories-8M", J("evaluation/protocol/protocollo_test300.json")["modelli"]["TinyStories-8M"]["sha256_pesi"])): C("A", "{} & {}\\dots", lab_, h[:16], src="SHA-256")


def main():
    bad = [c for c in CHECKS if not c[0]]
    for _, k, s, _, a, b in bad: print("FAIL", k, "|", s[:170], "|", a, b)
    rev = json.loads((pathlib.Path(__file__).parent / "uncovered_reviewed.json").read_text()) if (pathlib.Path(__file__).parent / "uncovered_reviewed.json").exists() else {}
    total = left = struct = 0; pending = {}
    STRUCT = {f_: [m.span() for _, q in PATTERNS for m in re.finditer(q, TEXT[f_])] for f_ in FILES}
    for f_ in FILES:
        for m in NUMBER.finditer(TEXT[f_]):
            total += 1
            if any(a <= m.start() and m.end() <= b for a, b in COVER[f_]): continue
            if any(a <= m.start() and m.end() <= b for a, b in STRUCT[f_]): struct += 1; continue
            ctx = TEXT[f_][max(0, m.start() - 45):m.end() + 30]
            left += 1
            if ctx not in rev.get(f_, {}): pending.setdefault(f_, []).append(ctx)
    n = sum(map(len, pending.values())); print(f"checks {len(CHECKS)}, failed {len(bad)}; numbers in the text {total}, covered by a check {total - left - struct}, names/definitions/settings {struct}, reviewed by hand {left - n}, unexplained {n}")
    return bad, pending


def table():
    rows = ["# Where every number of the thesis comes from", "",
            "Generated by `evaluation/traceability/verify_thesis_numbers.py`, which recomputes each value from the source on the right and checks that the",
            "thesis contains exactly that text (Italian number format). Run it from the repository root with `python3 evaluation/traceability/verify_thesis_numbers.py`.", "",
            f"Checks: {len(CHECKS)}, failed: {sum(not c[0] for c in CHECKS)}. Numbers that are names, definitions or settings are listed as patterns in `structural.py`;",
            "indices, formulas and layout values are listed in `uncovered_reviewed.json`.", "", "| Chapter | Text of the thesis | Source |", "|---|---|---|"]
    esc = lambda x: x.replace("|", "\\|").replace("<", "&lt;").replace("_", "\\_").replace("*", "\\*")
    seen = set()
    for ok, k, s, src, _, _ in CHECKS:
        if (k, s) not in seen and re.search(r"\d", s): seen.add((k, s)); rows.append(f"| {CHAPTER[k]} | {esc(s)} | {esc(src)} |" + ("" if ok else " **FAILED**"))
    (R / "docs/NUMBERS.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    bad, pending = main(); table()
    if "--pending" in sys.argv: print(json.dumps(pending, ensure_ascii=False, indent=0))
    sys.exit(bool(bad or pending))
