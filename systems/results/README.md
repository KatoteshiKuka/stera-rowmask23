# Archived results

The folders are kept exactly as recorded; file names and most reports are in Italian. This index describes them in English.

| Folder or file | Content | Used in the thesis |
|---|---|---|
| `campagne_20261124/protocollo/` | five paired timing campaigns, compact and dense engine, final checkpoint | yes |
| `campagne_20261124/confronto_mlx/` | like-for-like comparison with TinyStories on the same MLX engine | yes |
| `campagne_20261124/contesto_mlx/`, `prefill_mlx/`, `rango8_mlx/` | input length, prefill strategies, 8-bit low-rank term | yes |
| `campagne_20261124/protocollo_H122000_sotto_carico/` | same protocol, loaded system | no |
| `campagne_20261124/protocollo_H80000/`, `preliminari/` | earlier campaigns, checkpoint at 80,000 updates | no |
| `campagne_20261127/f10_contesto/` | fictitious F10 model, decode for contexts up to 64,000 tokens | yes |
| `campagne_20261127/diagnostica_*` | F10 runs discarded because the KV cache was copied at every step or the model was built on the GPU | no |
| `01_motore_compatto_vs_denso/REPORT_ATTRIBUZIONE_3MS.md` | where the decode advantage comes from, by group of layers (80,000 updates) | no |
| `01_motore_compatto_vs_denso/REPORT_H80000_MOTORI_OTTIMIZZATI.md` | end-to-end generation with both engines optimized (80,000 updates) | no |
| `01_motore_compatto_vs_denso/REPORT_REPLICA_H80000.md` | replication of the paired comparison (80,000 updates) | no |
| `02_tre_modelli_mac/REPORT_TRE_CHECKPOINT.md` | weights, training and inference of the three models (80,000 updates) | no |
| `03_f10_ssd_qwen/REPORT_QWEN_SWLP_REALE.md` | Qwen3.5-9B with layers read from disk (SWLP) | yes |
| `03_f10_ssd_qwen/evidenze_f10/ssd_validato/` | validated sequential SSD reads | yes |
| `03_f10_ssd_qwen/REPORT_F10_SSD_FP32_20261123.md` | earlier F10 prototype: memory residency and SSD read cost | no |
| `03_f10_ssd_qwen/REPORT_SIMULAZIONE_QWEN_F10.md` | simulation of Qwen and F10 memory, SSD and context | no |
| `03_f10_ssd_qwen/PROTOCOLLO_QWEN_SWLP_STORICO.md` | planning note on disk space for the Qwen test | no |
| `03_f10_ssd_qwen/evidenze_f10/**/SSD_STUDY_NOTE_20261123.md` | earlier SSD read tests; they report rates above the validated ones | no |
