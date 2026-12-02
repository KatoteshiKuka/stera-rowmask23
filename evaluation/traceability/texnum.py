"""Plain-text form of the thesis sources: numbers as printed (Italian decimal comma, dot for thousands), no LaTeX markup."""
import pathlib, re

R = pathlib.Path(__file__).resolve().parents[2]
FILES = ["abstract", "capitoli/introduzione", "capitoli/00-contesto", "capitoli/01-elementi-teorici", "capitoli/02-revisione-della-letteratura",
         "capitoli/03-formalismo", "capitoli/04c-forward-backward", "capitoli/04d-motore", "capitoli/04-architettura", "capitoli/05-metodologia",
         "capitoli/06-risultati", "capitoli/06b-curva-pretraining", "capitoli/07-sistemi", "capitoli/08-conclusioni", "capitoli/appendice"]


def num(m):
    s = m.group(1)
    return f"{int(s):,}".replace(",", ".") if s.isdigit() and len(s) > 3 else s


def plain(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", " ", t, flags=re.S)
    t = re.sub(r"\\num\{([^}]*)\}", num, t)
    t = re.sub(r"\\(label|ref|autoref|eqref|cite|input|includegraphics|renewcommand|setlength|begin|end|cellcolor|rowcolor|vspace|resizebox|url)\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", t)
    t = t.replace("{,}", ",").replace("\\%", "%").replace("\\,", " ").replace("\;", " ").replace("~", " ").replace("$", "")
    t = re.sub(r"\\(textbf|emph|text|mathbf|texttt|mathrm|mbox|makecell)\{([^{}]*)\}", r"\2", t)
    t = t.replace("\\cdot", "·").replace("\\times", "×").replace("\\approx", "≈").replace("\\leq", "≤")
    return re.sub(r"\s+", " ", t)


TEXT = {f: plain((R / "thesis" / (f + ".tex")).read_text()) for f in FILES}
NUMBER = re.compile(r"(?<![\w])\d+(?:[.,]\d+)*")


def it(x, d=0):
    """Italian number format with d decimals (half-up rounding, as in the thesis)."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)
    s = f"{q:,.{d}f}" if d else f"{q:,.0f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


if __name__ == "__main__":
    import sys
    for f in sys.argv[1:]: print(TEXT[f])
