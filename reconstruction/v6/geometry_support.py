"""在冻结的留出画面上核对空间支持。只计空间吻合的上界，不按距离重新指认身份。"""
import os
from pathlib import Path
import csv

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from clips import write_json
from grow import rig_project


def overlap(pred, detections):
    """点落入原片检测半径才连一条边，一次检测最多支持一个预测。"""
    n = len(pred)
    m = len(detections)
    if n == 0 or m == 0:
        return dict(any_match=0, one_to_one=0, unique_pair=0, ambiguous=0, edges=0)
    if (pred.shape != (n, 2) or detections.ndim != 2 or detections.shape[1] < 3
            or not np.isfinite(pred).all() or not np.isfinite(detections[:, :3]).all()
            or np.min(detections[:, 2]) <= 0):
        raise ValueError("无效预测位置或检测圆")
    grouped = cKDTree(pred).query_ball_point(detections[:, :2], detections[:, 2], return_sorted=True)
    degree_right = np.fromiter((len(items) for items in grouped), dtype=np.int64, count=m)
    left = np.fromiter((j for group in grouped for j in group), dtype=np.int64,
                       count=int(degree_right.sum()))
    right = np.repeat(np.arange(m), degree_right)
    degree_left = np.bincount(left, minlength=n)
    graph = csr_matrix((np.ones(len(left), np.int8), (left, right)), shape=(n, m))
    assigned = maximum_bipartite_matching(graph, perm_type="column")
    unique = (degree_left[left] == 1) & (degree_right[right] == 1)
    hits = int(np.count_nonzero(degree_left))
    return dict(any_match=hits, one_to_one=int((assigned >= 0).sum()), unique_pair=int(unique.sum()),
                ambiguous=hits - int(unique.sum()), edges=len(left))


def combined(rows):
    keys = ("candidates", "front", "on_sensor", "detected", "any_match", "one_to_one",
            "unique_pair", "ambiguous", "edges")
    sums = {k: sum(int(row[k]) for row in rows) for k in keys}
    return dict(images=len(rows), poses=sum(int(row["located"]) for row in rows), **sums,
                fraction=sums["one_to_one"] / sums["on_sensor"] if sums["on_sensor"] else None)


def inspect(rig, xyz, known, poses, detections, times, cameras, bgdir, out):
    if os.environ.get("PHASE") != "eval":
        raise PermissionError("几何交叉核对只对冻结模型执行")
    if len(times) < 2 or len(set(times)) != len(times):
        raise ValueError("缺少独立的非同时刻对照")
    if known.dtype != np.bool_ or known.shape != (len(xyz),):
        raise ValueError("身份表长度不符")
    # 同一机位按留出序列循环移动半段，构造保持检测数量和画面分布的异步对照。
    # 对照机会也可能碰巧同姿态，因此不将命中率差当作真实准确度。
    rows = []
    for c in cameras:
        bg = cv2.imread(str(Path(bgdir) / f"bg{c}.png"), cv2.IMREAD_GRAYSCALE)
        if bg is None:
            raise FileNotFoundError("无该机位的背景尺寸")
        h, w = bg.shape
        for t, i in enumerate(times):
            pair = (c, i)
            ok = pair in poses
            if ok:
                rot, trans = poses[pair]
                camera = (xyz @ rot.T + trans) @ rig["R"][c].T + np.asarray(rig["t"][c]).reshape(3)
                front = camera[:, 2] > 0
                projected = np.zeros((len(xyz), 2), float)
                if np.any(front):
                    projected[front], _ = rig_project(rig, xyz[front] @ rot.T + trans, c)
                if not np.isfinite(projected).all():
                    raise ValueError("射线投影出现非有限位置")
                u, v = projected.T
                inside = front & (u >= -.5) & (v >= -.5) & (u < w-.5) & (v < h-.5)
            else:
                front = inside = np.zeros(len(xyz), bool)
                projected = np.empty((len(xyz), 2))
            for label, active in (("all", np.ones(len(xyz), bool)), ("supported", known)):
                points = projected[inside & active]
                for control, k in (("same", i), ("shifted", times[(t + len(times)//2) % len(times)])):
                    raw = detections[c, k]
                    rows.append(dict(camera=int(c), index=int(i), image_index=int(k), located=int(ok),
                                     category=label, pairing=control, candidates=int(active.sum()),
                                     front=int((front & active).sum()), on_sensor=len(points), detected=len(raw),
                                     **overlap(points, raw)))
    with (out / "geometry_support.csv").open("x", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for label in ("all", "supported"):
        groups[label] = {}
        for control in ("same", "shifted"):
            selected = [r for r in rows if r["category"] == label and r["pairing"] == control]
            groups[label][control] = dict(total=combined(selected),
                per_camera={str(c): combined([r for r in selected if r["camera"] == c]) for c in cameras})
    write_json(out / "geometry_support.json", dict(groups=groups,
               meaning="全部落在画幅内的预测进入分母，包含背面和可能遮挡的点。最大匹配只给一对一空间吻合数量上界，不确认身份。"))
    print("几何配对上界", *(groups["supported"][k]["total"]["fraction"] for k in ("same", "shifted")))
