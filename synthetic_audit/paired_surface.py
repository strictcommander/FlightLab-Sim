"""同一组视线上的几何变化。只读两个已完成的表面评估，输出聚合数据。"""
import argparse
import json
from pathlib import Path
import numpy as np


def stats(v):
    n = len(v)
    if n == 0:
        return {"n": 0}
    q = np.percentile(v, [50, 95, 100])
    return dict(n=n, median=float(q[0]), p95=float(q[1]), maximum=float(q[2]), mean=float(np.mean(v)))


def read(folder):
    report = json.loads((folder / "surface_distance.json").read_text("utf8"))
    if report["status"] != "ok":
        raise ValueError("表面核验未正常结束")
    ordered = [tuple(v[k] for k in ("time", "frame", "camera", "physical", "group", "available",
                                      "w", "h", "pixels", "rays", "truth")) for v in report["views"]]
    with np.load(folder / "surface_distance.npz", allow_pickle=False) as d:
        view, pixel, truth, prediction = (d[k] for k in ("view", "pixel", "truth_z_m", "predicted_z_m"))
    if not (view.ndim == 1 and view.shape == pixel.shape == truth.shape == prediction.shape):
        raise ValueError("视线数组尺寸不符")
    if not (np.issubdtype(view.dtype, np.integer) and np.issubdtype(pixel.dtype, np.integer)
            and np.all((view >= 0) & (view < len(ordered)))):
        raise ValueError("视图标识越界")
    limits = np.asarray([r[8] for r in ordered])
    if not np.all((pixel >= 0) & (pixel < limits[view])):
        raise ValueError("像素标识越界")
    idx = np.lexsort((pixel, view))
    view, pixel, truth, prediction = [d[idx] for d in (view, pixel, truth, prediction)]
    if np.any((np.diff(view) == 0) & (np.diff(pixel) == 0)):
        raise ValueError("重复采样")
    if not (np.all(truth > 0) and np.all(prediction > 0) and np.all(np.isfinite(truth) | np.isfinite(prediction))):
        raise ValueError("无效深度")
    has = np.isfinite(truth)
    if not np.array_equal(np.bincount(view[has], minlength=len(ordered)), [r[10] for r in ordered]):
        raise ValueError("真值交点计数不符")
    fp = np.bincount(view[~has], minlength=len(ordered))
    return report, ordered, view[has], pixel[has], truth[has], prediction[has], fp


def cdf(old, new, target):
    # 分母是真实前景采样数。漏掉的视线即使放宽误差容限也不能算成功。
    steps = np.arange(0, 1001, dtype=float) / 1000
    pair = np.isfinite(old) & np.isfinite(new)
    counts = {}
    for name, errors in [("old", old), ("new", new), ("old_paired", old[pair]), ("new_paired", new[pair])]:
        ordered = np.sort(errors)
        counts[name] = np.searchsorted(ordered, steps, side="right").tolist()
    return dict(step_m=.001, minimum_m=0., maximum_m=1., target=int(target), paired=int(pair.sum()), counts=counts)


def compare(earlier, later):
    a, order, view, pixel, truth, p, f0 = read(earlier)
    b, order2, v2, w2, z2, q, f1 = read(later)
    if order != order2 or a["mode"] != b["mode"] or a["settings"] != b["settings"]:
        raise ValueError("视图、分组、抽样或训练模式不同")
    if not (np.array_equal(view, v2) and np.array_equal(pixel, w2) and np.array_equal(truth, z2)):
        raise ValueError("两批真值交点不完全相同，禁止配对")
    old, new = np.isfinite(p), np.isfinite(q)
    common = old & new
    e0, e1 = np.abs(p - truth), np.abs(q - truth)
    result = {}
    for name in ["all", *sorted(set(r[4] for r in order))]:
        use = np.array([name == "all" or r[4] == name for r in order])
        choose = use[view]
        pair = common & choose
        gain = choose & new & ~old
        loss = choose & old & ~new
        delta = e1[pair] - e0[pair]
        record = dict(views=int(use.sum()), rays=sum(r[9] for r, active in zip(order, use) if active),
                      truth=int(choose.sum()), old_hit=int((choose & old).sum()), new_hit=int((choose & new).sum()),
                      old_outside=int(f0[use].sum()), new_outside=int(f1[use].sum()),
                      common=int(pair.sum()), neither=int((choose & ~old & ~new).sum()),
                      old_m=stats(e0[pair]), new_m=stats(e1[pair]), paired_change_m=stats(delta),
                      better=int((delta < 0).sum()), worse=int((delta > 0).sum()), equal=int((delta == 0).sum()),
                      gained_m=stats(e1[gain]), lost_m=stats(e0[loss]))
        if record["common"] + record["neither"] + int(gain.sum()) + int(loss.sum()) != record["truth"]:
            raise ValueError("共同命中与各互斥分项不闭合")
        record["cdf"] = cdf(e0[choose], e1[choose], choose.sum())
        result[name] = record
    return dict(mode=a["mode"], samples=a["settings"], groups=result,
                meaning="首交深度沿相机光轴。变化量为后一次绝对误差减去前一次。以全部真实命中计覆盖。")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("earlier", "later", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    data = compare(args.earlier, args.later)
    with args.output.open("x", encoding="utf8") as fp:
        json.dump(data, fp, ensure_ascii=False, allow_nan=False, indent=2)
    print("共同命中", data["groups"]["all"]["common"])
