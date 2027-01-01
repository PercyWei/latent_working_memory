"""同一文档的两道已知问题。固定每题的读取量，按投影并集计费。"""

import ctypes
import time

import torch

from .paper_questions import BUDGET

EXTRA = (16, 64)


def storage_solver(path):
    solve = ctypes.CDLL(path).joint_storage
    solve.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 7
    solve.restype = ctypes.c_int
    return solve


def exchange_curve(a, b, solve):
    layers, heads, n = a.shape
    k = BUDGET
    # 输入保留原坐标，每类只需交出前 2K 个备选。
    ids = torch.cat([x.topk(2 * k).indices for x in (a + b, a, b)], -1)
    caps = torch.tensor(EXTRA, dtype=torch.int32)
    args = [caps, ids.cpu(), a.gather(-1, ids).cpu(), b.gather(-1, ids).cpu()]
    chosen = torch.empty(4, layers, heads, 2, k, dtype=torch.int64)
    gain = torch.empty(4, layers, heads, dtype=torch.float64)
    prices = torch.empty(2, dtype=torch.float64)
    start = time.perf_counter()
    rc = solve(layers * heads, n, k, *(x.data_ptr() for x in [*args, chosen, gain, prices]))
    elapsed = time.perf_counter() - start
    if rc:
        raise ValueError(f"并集预算求解或最优性证书失败 {rc}")
    return chosen.to(a.device), gain.to(a.device), prices.tolist(), elapsed


def overlap_masks(a, b, solve):
    k = BUDGET
    total = a + b
    shared = total.topk(k).indices
    selected, gains, price, elapsed = exchange_curve(a, b, solve)
    base = total.gather(-1, shared).sum(-1)
    masks = {"sum": (shared, shared)}
    stats = {"solver_seconds": elapsed}
    for j, extra in enumerate(EXTRA):
        pool = total.topk(k + extra).indices
        core = total.topk(k - extra).indices
        masks[f"pool{extra}"] = tuple(
            pool.gather(-1, x.gather(-1, pool).topk(k).indices) for x in (a, b)
        )
        masks[f"core{extra}"] = tuple(
            torch.cat((core, x.scatter(-1, core, -torch.inf).topk(extra).indices), -1)
            for x in (a, b)
        )
        for i, key in enumerate(("uniform", "global")):
            m = 2 * j + i
            left, right = selected[m].unbind(-2)
            masks[f"{key}{extra}"] = (left, right)
            val = a.gather(-1, left).sum(-1) + b.gather(-1, right).sum(-1)
            if (val - base - gains[m]).abs().max() > 1e-12:
                raise ValueError("双题投影清单与增广收益不一致")
        stats[f"price{extra}"] = price[j]
        for key in ("pool", "core"):
            left, right = masks[f"{key}{extra}"]
            val = a.gather(-1, left).sum(-1) + b.gather(-1, right).sum(-1)
            if (val - base - gains[2 * j]).max() > 1e-12:
                raise ValueError("等额最优分配被同预算的其他分配超过")
        if (gains[2 * j] - gains[2 * j + 1]).sum() > 1e-11:
            raise ValueError("全局分配收益比均分更低")
    return masks, stats
