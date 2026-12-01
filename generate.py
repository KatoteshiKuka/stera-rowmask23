"""Write a story with STERA 30M (PyTorch; CPU, CUDA or MPS).

    python generate.py "Once upon a time, there was a little fox who"

Needs weights/stera30m_step122000.ckpt.gz (Release v1.0); the tokenizer is in systems/models/.
Same sampling as the thesis: top-k 40, temperature 0.75.
"""
import argparse, pathlib, sys
import torch
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "evaluation/protocol"))
import evaluate_model as E


def main():
    a = argparse.ArgumentParser(description="Write a story with STERA 30M.")
    a.add_argument("prompt", nargs="?", default="Once upon a time, there was a little fox who")
    a.add_argument("--tokens", type=int, default=180); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--temperature", type=float, default=0.75); a.add_argument("--top-k", type=int, default=40)
    a.add_argument("--device", default="cpu")
    a.add_argument("--checkpoint", default=str(ROOT / "weights/stera30m_step122000.ckpt.gz"))
    x = a.parse_args()
    if not pathlib.Path(x.checkpoint).exists():
        sys.exit("Checkpoint not found. Run:\n  gh release download v1.0 --repo KatoteshiKuka/stera-rowmask23 --pattern stera30m_step122000.ckpt.gz --dir weights")
    tok = Tokenizer.from_file(str(ROOT / "systems/models/tokenizer.json"))
    ids = [50256] + tok.encode(x.prompt, add_special_tokens=False).ids
    g = torch.Generator().manual_seed(x.seed)
    with torch.inference_mode():
        forward = E.load_stera30m(x.checkpoint, x.device)
        print(x.prompt, end="", flush=True); shown = ""; start = len(ids)
        for _ in range(min(x.tokens, 512 - start)):
            logits = forward(torch.tensor([ids], device=x.device))[0, -1].float().cpu()
            v, k = torch.topk(logits, x.top_k)
            nxt = int(k[torch.multinomial(torch.softmax(v / x.temperature, 0), 1, generator=g)])
            if nxt == 50256:
                break
            ids.append(nxt); text = tok.decode(ids[start:])
            if not text.endswith("�"):
                print(text[len(shown):], end="", flush=True); shown = text
    print()


if __name__ == "__main__":
    main()
