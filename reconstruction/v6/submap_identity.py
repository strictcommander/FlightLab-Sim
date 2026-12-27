"""把互斥相机组独立生成的点轨迹在联合优化前后对齐。

判定的是当前图像分辨率下两条轨迹是否可区分。这个判定既不要求同名，
也不假定两次亚像素测量必须没有系统偏差。所有原始检测和冲突均保留。
"""
import csv
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from clips import write_json
from grow import load_map, optimize, save
from movrig import observations
from resolve_ids import Evidence, Unresolved, require, rowcheck, uncertainty_factor
from static_constraints import load as static_load


def confidence(fit, count):
    # 使用原像点三角化的固定相机局部协方差，未把它当作外部真值。
    return float(uncertainty_factor(count)*fit[2])


def test_pair(ev, a, b, fits, row):
    left, right = ev.groups[a], ev.groups[b]
    def pixel_compatible(x, y, u, v, tag):
        d = np.linalg.norm(x[0]-y[0])
        width = min(x[3], y[3])
        limit = d + confidence(x, len(u)) + confidence(y, len(v))
        row[tag+"_separation"] = float(d)
        row[tag+"_upper"] = float(limit)
        row[tag+"_radius"] = float(width)
        return limit < width
    def independent(group):
        if len(np.unique(ev.c[group])) < 2:
            raise Unresolved("one_camera")
        return ev.fit(group)
    times = np.intersect1d(ev.t[left], ev.t[right])
    row.update(common=len(times))
    if len(times) < 4:
        return "no_time_split", None
    cut = int(times[len(times)//2])
    row["split"] = cut
    early_a, late_a = left[ev.t[left] < cut], left[ev.t[left] >= cut]
    early_b, late_b = right[ev.t[right] < cut], right[ev.t[right] >= cut]
    if not pixel_compatible(fits[a], fits[b], left, right, "all"):
        return "depth_indeterminate", None
    ea, la, eb, lb = map(independent, (early_a, late_a, early_b, late_b))
    p = pixel_compatible(ea, lb, early_a, late_b, "forward")
    q = pixel_compatible(la, eb, late_a, early_b, "reverse")
    if not (p and q):
        return "split_indeterminate", None
    # 双向跨组且跨时段核验。每行只作为一次目标，时钟与姿态共享，故不称盲测。
    target = np.r_[late_b, late_a, early_b, early_a]
    error = np.r_[ev.predict(ea[0], late_b), ev.predict(eb[0], late_a),
                  ev.predict(la[0], early_b), ev.predict(lb[0], early_a)]
    require(np.array_equal(np.sort(target), np.sort(np.r_[left, right])), "跨时段检验分母改变")
    row.update(transfer_rows=len(target), transfer_outside=int((error >= ev.safe[target]).sum()),
               transfer_max_px=float(error.max()), transfer_median_px=float(np.median(error)))
    together = ev.fit(target)
    joint = ev.predict(together[0], target)
    row["joint_outside"] = int(np.sum(joint >= ev.safe[target]))
    if row["transfer_outside"] or row["joint_outside"]:
        return "nonexclusive_projection", None
    return "equivalent", together[0]


def correspond(ev, boundary):
    require(0 < boundary < ev.n, "子图边界无效")
    cams_a = np.unique(ev.c[ev.p < boundary])
    cams_b = np.unique(ev.c[ev.p >= boundary])
    require(not len(np.intersect1d(cams_a, cams_b)), "两组机位发生重叠")
    fits, reasons = [], []
    for g in ev.groups:
        try:
            fits.append(ev.fit(g))
            reasons.append("measured")
        except Unresolved as exc:
            fits.append(None)
            reasons.append(str(exc))
    # 任一合格边的距离严格小于两端空间分辨半径中的较小值。
    # 反向也查询一次。只要一端有明确解，也能标记靠近它的欠约束编号。
    loc = np.array([p[0] if p is not None else ev.xyz[j] for j, p in enumerate(fits)])
    edges = set()
    for start, stop, first, last in [(0, boundary, boundary, ev.n), (boundary, ev.n, 0, boundary)]:
        tree = cKDTree(loc[first:last])
        for j in range(start, stop):
            f = fits[j]
            if f is None:
                continue
            for k in tree.query_ball_point(loc[j], f[3]+confidence(f, len(ev.groups[j]))):
                edges.add(tuple(sorted((j, int(k)+first))))
    records, centers = [], {}
    options = [set() for _ in range(ev.n)]
    for a, b in sorted(edges):
        row = dict(a=a, b=b)
        options[a].add(b)
        options[b].add(a)
        if fits[a] is None or fits[b] is None:
            verdict, x = "ill_conditioned", None
        else:
            try:
                verdict, x = test_pair(ev, a, b, fits, row)
            except Unresolved as e:
                verdict, x = str(e), None
        row["verdict"] = verdict
        if x is not None:
            centers[a, b] = x
        records.append(row)
    parent = np.arange(ev.n)
    xyz = ev.xyz.copy()
    for row in records:
        a, b = row["a"], row["b"]
        if row["verdict"] != "equivalent":
            continue
        # 只在相互唯一时消除子图重复号，未通过的竞争编号同样阻止合并。
        if options[a] != {b} or options[b] != {a}:
            row["verdict"] = "ambiguous_partner"
            continue
        parent[b] = a
        xyz[a] = centers[a, b]
    kept, new = np.unique(parent, return_inverse=True)
    return xyz[kept], new, records, reasons


def join(source, left_map, right_map, rigdir, dark, out):
    ev = Evidence(source, dark)
    r, x, poses, rows, ref, anchor = load_map(source)
    a, b = load_map(left_map), load_map(right_map)
    boundary = len(a[1])
    right_rows = b[3].copy()
    right_rows[:, 2] += boundary
    require(boundary+len(b[1]) == len(x) and np.array_equal(rows, np.vstack((a[3], right_rows))),
            "机组编号与输入轨迹不对应")
    points, mapping, records, reasons = correspond(ev, boundary)
    q = rows.copy()
    q[:, 2] = mapping[rows[:, 2]]
    rowcheck(q)
    require(np.array_equal(q[:, (0, 1, 3)], rows[:, (0, 1, 3)]), "观测行发生改变")
    obs = observations(dark, np.unique(q[:, 1]), np.unique(q[:, 0]))
    require(np.array_equal(ev.xy, np.array([obs[c, i][k, :2] for i, c, _, k in q])),
            "原图坐标发生改变")
    stats = dict(input_ids=len(x), distinct_output_ids=len(points), input_rows=len(rows), output_rows=len(q),
                 left_ids=boundary, right_ids=len(b[1]), fit=Counter(reasons),
                 verdicts=Counter(item["verdict"] for item in records),
                 condition="时间分开且子图机位互斥，固定相机与姿态。相同分辨域不保证物理同一。")
    header = ("a b common split all_separation all_upper all_radius forward_separation forward_upper "
              "forward_radius reverse_separation reverse_upper reverse_radius transfer_rows transfer_outside "
              "transfer_max_px transfer_median_px joint_outside verdict").split()
    with (out/"pairs.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(records)
    with (out/"id_map.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("input_id", "camera_group", "output_id", "rows", "fit"))
        writer.writerows([j, int(j>=boundary), k, len(ev.groups[j]), reasons[j]] for j, k in enumerate(mapping))
    static = static_load(rigdir, len(r["R"]))
    r, points, poses = optimize(r, points, poses, q, obs, ref, anchor, True, 1.5, 20, static=static)
    save(out/"joint.npz", r, points, poses, q, obs, ref, anchor)
    write_json(out/"association.json", stats)
    print("子图合并", len(x), "到", len(points), "保留观测", len(q), stats["verdicts"])


if __name__ == "__main__":
    join(*sys.argv[1:], Path(os.environ.get("OUTPUT", "/out")))
