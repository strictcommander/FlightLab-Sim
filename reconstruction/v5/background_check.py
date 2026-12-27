"""在同一批预留静态特征上对比联合优化前后的相机。只读已冻结的参数。"""
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np

from clips import manifest
from rig import _cross, _stats, _save_json, _RADIUS
from static_constraints import _bearing


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in ("K", "dist", "R", "t")}


def rays(r, c, uv):
    k = r["K"][c]
    if (k[0, 0] <= 0 or k[0, 0] != k[1, 1] or k[0, 1] != 0.
            or np.any(r["dist"][c, 2:] != 0)):
        raise ValueError("未实现的相机成像模型")
    return _bearing(uv, k, r["dist"][c])


def residual(r, i, j, uv):
    """对畸变原图坐标求极线误差的一阶距离，保留端点畸变雅可比。"""
    if not len(uv):
        return np.empty(0)
    def undistort(c, pix):
        u = rays(r, c, pix)
        a, b = r["dist"][c, :2]
        v = u[:, :2]
        q = np.einsum("ij,ij->i", v, v)
        term = (1. + a*q + b*q*q)[:, None, None] * np.eye(2)
        radial = (2.*a + 4.*b*q)[:, None, None] * v[:, :, None] * v[:, None, :]
        return u, np.linalg.inv(r["K"][c, 0, 0] * (term + radial))

    x, dx = undistort(i, uv[:, :2])
    y, dy = undistort(j, uv[:, 2:])
    rel = r["R"][j] @ r["R"][i].T
    trans = r["t"][j] - rel @ r["t"][i]
    if np.linalg.norm(trans) <= np.finfo(float).eps:
        raise ValueError("预留静态点对没有可辨识基线")
    e = _cross(trans) @ rel
    l = x @ e.T
    m = y @ e
    den = np.hypot(np.linalg.norm(np.einsum("ni,nij->nj", l[:, :2], dy), axis=1),
                   np.linalg.norm(np.einsum("ni,nij->nj", m[:, :2], dx), axis=1))
    value = np.full(len(den), np.nan)
    return np.divide(abs(np.einsum("ij,ij->i", y, l)), den, out=value, where=den > 0.)


def check(model, root, out):
    root = Path(root)
    order = json.loads((root/"order.json").read_text(encoding="utf-8"))
    key_order = order["canonical_to_local"]
    root = root/"canonical"
    source = read(root / "rig.npz")
    fixed = {k: a[key_order] for k, a in read(model).items()}
    settings = json.loads((root / "rig.json").read_text(encoding="utf-8"))
    streams = manifest()["streams"]
    if order["ids"] != [s["id"] for s in streams] or [order["ids"][i] for i in key_order] != sorted(order["ids"]):
        raise ValueError("静态与动态机位映射不一致")
    if settings["reserve_last"] or len(streams) != len(fixed["K"]):
        raise ValueError("需要全部机位的联合背景")
    for c, (h, w) in enumerate(settings["image_shapes"]):
        # 每台相机的像素中心矩形必须完全落在所用畸变模型的单调区域内。
        rays(fixed, c, np.array([[0, 0], [0, h-1], [w-1, 0], [w-1, h-1]], float))
    threshold = _RADIUS * settings["sigma_px"]
    def summary(a):
        return dict(_stats(a), total=len(a), within=int((a <= threshold).sum()))
    report = dict(radius_px=threshold, pairs={}, camera_order=order["canonical"],
                  metric="原始畸变像素上的一阶对称极线距离，含预留对应中的错配，不作物理准确度")
    values = {}
    with np.load(root/"pairs.npz", allow_pickle=False) as z, np.load(
            root/"held_background.npz", allow_pickle=False) as audit:
        for i, j in combinations(range(len(streams)), 2):
            key = f"c{i}_c{j}"
            h = z[key+"_held_out"]
            uv = z[key+"_xyxy"][h]
            a, b = (residual(r, i, j, uv) for r in (source, fixed))
            distinct = audit[key+"_distinct_sites"] if len(uv) else np.empty(0, bool)
            values[key+"_px"] = np.column_stack((a, b))
            values[key+"_distinct"] = distinct
            report["pairs"][key] = dict(initial=summary(a), frozen=summary(b),
                                        independent_before=summary(a[distinct]),
                                        independent_after=summary(b[distinct]))
            print(key, "预留", len(a), "优化前后半径内数量", int((a<=threshold).sum()), int((b<=threshold).sum()))
    with (out/"same_sites.npz").open("xb") as f:
        np.savez(f, **values)
    _save_json(out / "report.json", report)


if __name__ == "__main__":
    check(*sys.argv[1:], Path(os.environ.get("OUTPUT", "/out")))
