"""Numbers of the thesis that are names, definitions, settings or mathematical indices: they have no measured source.
Each pattern is a regular expression; a number inside a match is explained by the category on its left."""
PATTERNS = [
 ("model or product name", r"STERA 30M|TinyStories-(?:8|33)M|TS-(?:8|33)M|TinyStories 33M|RowMask23|Qwen3\.5-9B|F10|GPT-3\.5|GPT-[24]|Opus 5\.5|QuIP\\#|LittleBit-2|LLM\.int8\(\)|M1\b|P100|FP(?:16|32)|BF16|TF32|SHA-256|H[1-4]\b|F32|TEST300|WHT|B[1-4]\b|33M"),
 ("precision or format", r"(?:a|ai?|di|da|to|at|per|con|con i|e|o|a soli|32 a|rango|low-rank) (?:1|3--4|4|8|16|32)[ -]bits?|8[ -]bits?|\b8 o 4 bit|da 32 a 16 bit|rango 8 bit|3--4 bit|0,1 bit|4-bit"),
 ("block size (definition)", r"128\s*×\s*128|128\\times128|\b128\b|\b127\b|\b23\b|\b16\.?384\b|\b2\.?921\b|\b3\.?176\b|\b3\.?177\b|\b16\.?256\b|\b3\.?049\b|\b255\b|\b254\b|\b126\b|\b22\b"),
 ("model configuration (definition)", r"\b768\b|\b3\.?072\b|\b50\.?304\b|\b50\.?257\b|\b50\.?256\b|\b2\.?048\b|\b256\b|\b96\b|\b512\b|16 (?:attention )?head|16 head da 48|\b37 (?:matrici|proiezioni)|sei layer|160 head|7\.680|30\.720|\b48 componenti"),
 ("evaluation setting", r"\b300\b|\b900\b|k=40|temperature 0,75|\b180 nuovi|\b12 e 64 token|almeno 20 token|blocchi da 30|25\.000 repliche|10\.000 repliche|al 95%|95%|2,5%|97,5%|da 1 a 10|1--10|non superiore a [35]|almeno 6|geq6|\(IC 95|IC 95|\\mathbf 1|su tre semi|modulo 10\.000|da 0 a 99|da 100 a 199|2\.000 gruppi|da 0 a 299|1\.529\.514\.422|rango 1\b"),
 ("measurement setting", r"\b(?:32|64|128|256|384)(?:,| e| token|\b)(?= ?(?:token|e |\d|,|in ingresso|TTFT))|100 (?:token )?generati|100 token|101 (?:ID|passi)|30 coppie|15 (?:richieste|coppie)|batch 1\b|sotto 1,5|60 secondi|10 ms|16 ?GiB|16 GB|\b12 GB|1 MiB|64\.000|32\.000|16\.000|8\.000|2\.000|4\.096|24 token|blocchi di (?:16|64)|16 token|64 token|invece di 16|capacità 512|\b484\b|20 (?:epoche|passaggi|aggiornamenti)"),
]
