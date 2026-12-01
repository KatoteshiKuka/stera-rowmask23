"""Bitwise comparison, on all 37 matrices of the final checkpoint, between the structured part rebuilt by the
expansion kernel of the MLX engine (systems/engines/prefill_expansion.py) and by the training code (PyTorch).
Usage (from the repository root): python evaluation/checks/check_expansion_kernel.py
"""
import pathlib, sys
R = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / "systems/engines"), str(R / "training")]
import numpy as np, torch
import prefill_expansion as PE
from ts68_core import RowMask23
from stera_h80000_fp32_tuned_sdpa_v63 import CompressedCompiled

m = CompressedCompiled(512).m
m.princ, m.corr = PE.block_maps()
z = np.load(R / "systems/models/H122000_fp32_weights.npz"); rm = RowMask23("cpu"); equal = total = 0
for n in [k[:-7] for k in z.files if k.endswith(".coords")]:
    t = lambda s: torch.from_numpy(z[n + s].copy())
    c = t(".coords").reshape(-1, 3176); rows, cols = z[n + ".gout"].size, z[n + ".gin"].size
    tile = (c.index_select(1, rm.base) + c.index_select(1, rm.residual) * rm.mask).reshape(-1, 128, 128) * t(".scales")
    W = tile.reshape(rows // 128, cols // 128, 128, 128).permute(0, 2, 1, 3).reshape(rows, cols)
    W = (W * t(".gout").reshape(rows, 1) * t(".gin").reshape(1, cols)).numpy()
    equal += np.array_equal(W.view(np.uint32), np.array(PE.expand(m, n)).view(np.uint32)); total += 1
print(f"bitwise identical matrices: {equal} of {total}")
assert equal == total == 37
