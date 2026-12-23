"""How many of the 300 TEST prompts also open a TRAIN story, and the NLL on the remaining ones.

A TRAIN story is assigned exactly as in training/prepare_data.py (hash of the normalized text, reserved DEV groups
excluded). Openings are compared word by word, ignoring case and punctuation. Writes prompt_overlap.json.
Usage: STERA_CORPUS=external/TinyStoriesV2-GPT4-train.txt python check_prompt_overlap.py
"""
import collections, hashlib, json, os, pathlib, re
R = pathlib.Path(__file__).resolve().parents[2]
SRC = pathlib.Path(os.environ.get("STERA_CORPUS", R / "external/TinyStoriesV2-GPT4-train.txt"))
words = lambda t: re.findall(r"[a-z0-9']+", t.lower())
group = lambda raw: hashlib.sha256(b" ".join(raw.split()).lower()).digest()
rows = json.loads((R / "evaluation/protocol/incipit_test300.json").read_text())
prompts = [words(r["prompt"]) for r in rows]
first = collections.defaultdict(list)
for i, p in enumerate(prompts):
    first[tuple(p[:4])].append(i)
data = SRC.read_bytes(); reserved = set()
for line in (R / "training/data/racconti_riservati_dev_2000.jsonl").read_text().splitlines():
    off = json.loads(line)["source_story_byte_offset"]; end = data.find(b"<|endoftext|>", off)
    reserved.add(group(data[off:end].strip()))
hits = [0] * len(rows); n = [0, 0, 0]
for raw in data.split(b"<|endoftext|>"):
    raw = raw.strip()
    if not raw: continue
    k = group(raw); b = int.from_bytes(k[:8], "little") % 10000
    s = 1 if k in reserved else (2 if b < 100 else 1 if b < 200 else 0); n[s] += 1
    if s: continue
    w = words(raw[:800].decode("utf-8", "ignore"))
    for i in first.get(tuple(w[:4]), ()):
        if w[:len(prompts[i])] == prompts[i]: hits[i] += 1
seen = {r["id"] for r, h in zip(rows, hits) if h}
def nll(f, keep):
    g = [json.loads(x) for x in (R / "evaluation/generations" / f).read_text().splitlines()]
    g = [x for x in g if keep(x["id"])]
    return sum(x["ref_nll_sum"] for x in g) / sum(x["ref_target_tokens"] for x in g)
out = {"split_stories": n, "prompts": len(rows), "prompts_opening_a_train_story": len(seen), "prompt_ids": sorted(seen),
       "nll": {m: {"all": nll(f, lambda i: True), "prompt_not_in_train": nll(f, lambda i: i not in seen), "prompt_in_train": nll(f, lambda i: i in seen)}
               for m, f in (("STERA30M", "stera30m.jsonl"), ("TinyStories-33M", "tinystories33m.jsonl"), ("TinyStories-8M", "tinystories8m.jsonl"))}}
(pathlib.Path(__file__).parent / "prompt_overlap.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "prompt_ids"}, indent=1))
