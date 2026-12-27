"""按原始时段迁移四机相对时差。仅对已求得的几何作条件诊断，不更新任何模型。"""
import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import expm

import bundle
from clips import manifest
from observability import _read, _json
from rigid_clock import AmbiguousIncrement, diagnose, rates, _axis
from timing import lag_scan


@dataclass(frozen=True)
class Series:
    state: tuple
    data: tuple
    indices: np.ndarray       # 求解时刻在本阶段清单中的下标
    base: tuple
    reference: int
    residual: np.ndarray
    rows: np.ndarray          # 保留真实检测编号，机位和时刻已转为本序列局部下标
    meta: dict
    ticks: np.ndarray
    ids: list
    order: np.ndarray         # 物理顺序对应清单流下标
    block: np.ndarray         # 本阶段清单中每一时刻的时间块


def prepare(state, data, indices, cameras, base, reference, error, meta, rows, blocks):
    if blocks < 2 or len(meta["streams"]) != 4 or not np.array_equal(cameras, np.arange(4)):
        raise ValueError("需要完整四机和至少两个时段")
    frames = np.asarray(meta["frames"])
    n = len(frames)
    if "source_indices" in meta or "scope" in meta:
        if (meta.get("scope") != "four_camera_training_times" or "source_indices" not in meta
                or list(meta["train"]) != list(range(n)) or meta["test"] or meta["background"]):
            raise ValueError("四机留时训练清单不完整")
    _axis(indices, frames, meta.get("source_indices"))
    # 留机调换会改变清单流顺序。所有数组、机位号、基线和时间戳必须共同变换。
    names = [s["id"] for s in meta["streams"]]
    if len(set(names)) != 4:
        raise ValueError("物理流标识重复")
    order = np.argsort(names)
    inverse = np.argsort(order)
    ids = [names[i] for i in order]
    ticks = np.asarray([meta["streams"][i]["ticks"] for i in order])
    if (meta["time_unit"] != "ns" or ticks.dtype.kind not in "iu" or ticks.shape != (4, n)
            or n == 0 or np.any(ticks[:, 1:] <= ticks[:, :-1])):
        raise ValueError("需要与原始帧号对应的严格递增纳秒时间戳")
    ticks = ticks.astype(np.int64, copy=False)
    # 使用完整清单的第一物理机时间跨度等分，空时段不重分。整数运算保留纳秒精度。
    first, last = int(ticks[0, 0]), int(ticks[0, -1])
    block = np.array([(int(t)-first)*blocks//(last-first+1) for t in ticks[0]], int)
    rig, xyz, rot, pos = state
    fi, ci, pi, uv = data
    if (rows.shape != (len(fi), 4) or not np.array_equal(rows[:, 0], indices[fi])
            or not np.array_equal(rows[:, 1], ci) or not np.array_equal(rows[:, 2], pi)
            or np.any(rows < 0) or any(len(np.unique(rows[:, [0, 1, k]], axis=0)) != len(fi)
                                       for k in (2, 3))):
        raise ValueError("机位、检测或点号与映射不一致")
    rig = {k: rig[k][order] for k in ("R", "t", "K", "dist")}
    mapped = np.column_stack((fi, inverse[ci], pi, rows[:, 3]))
    return Series((rig, xyz, rot, pos), (fi, inverse[ci], pi, uv), indices, tuple(inverse[list(base)]),
                  reference, error, mapped, meta, ticks, ids, order, block)


def subset(series, choose):
    # 显式重建本折的局部索引，不把留出帧、留出时钟或仅在留出段出现的点交给估计器。
    take = np.flatnonzero(choose[series.indices])
    fi, ci, pi, uv = series.data
    rows = np.flatnonzero(choose[series.indices[fi]])
    times = series.indices[take]
    pts, pid = np.unique(pi[rows], return_inverse=True)
    loc = np.searchsorted(take, fi[rows])
    rig, xyz, rot, pos = series.state
    seq = np.arange(len(times))
    source = np.asarray(series.meta.get("source_indices", np.arange(len(series.block))))[times]
    frames = np.asarray(series.meta["frames"])[times]
    ticks = series.ticks[:, times]
    meta = dict(frames=frames, source_indices=source, time_unit="ns",
                streams=[dict(id=name, ticks=t) for name, t in zip(series.ids, ticks, strict=True)])
    ref = np.flatnonzero(take == series.reference)
    q = np.column_stack((loc, ci[rows], pid, series.rows[rows, 3]))
    return Series((rig, xyz[pts], rot[take], pos[take]), (loc, ci[rows], pid, uv[rows]), seq,
                  series.base, int(ref[0]) if len(ref) else 0, series.residual[rows], q,
                  meta, ticks, series.ids, series.order, series.block[times])


def centers(s):
    # 三帧必须在同一时段，且来源清单、原帧及直接位姿都连续。
    link = _axis(s.indices, s.meta["frames"], s.meta["source_indices"]) & (np.diff(s.block) == 0)
    return np.flatnonzero(link[1:] & link[:-1])+1


def fit(s):
    keep = np.isin(s.data[0], centers(s))
    if not keep.any():
        return dict(status="unobservable", reason="no_continuous_triplet", centered_observations=0)
    # 只向既有诊断传入这些中心的观测。几何自由度、秩和左右差分判据与原诊断相同。
    data = tuple(x[keep] for x in s.data)
    d = diagnose(s.state, data, s.indices, np.arange(4), s.base, s.reference, s.residual[keep], s.meta)
    d.update(input_observations=len(s.rows), centered_times=len(centers(s)),
             centered_observations=int(keep.sum()))
    return d


def integer_checks(s):
    # 整帧方向与秒差方向不同。每一折只在其余时段对参考机双向核对，绝不读全局结论。
    pairs = []
    for c in range(1, 4):
        for a, b in ((0, c), (c, 0)):
            r = lag_scan(s.rows, s.data[3], s.state[0], a, b, s.meta, s.indices.tolist())
            pairs.append({k: r.get(k) for k in ("cameras", "common", "times", "status", "best_lag",
                                                "nonoverlapping_windows", "reason")})
    return dict(zero_confirmed=all(p["status"] == "identified" for p in pairs), checks=pairs)


def timing_summary(ticks):
    if not ticks.shape[1]:
        return None
    # 硬件起点可不同。其余时钟相对第一机的累计漂移单独报告，不能加到估计时差中。
    rel = ticks-ticks[:, :1]
    drift = (rel-rel[0]).astype(float)*1e-9
    return dict(first_tick_ns=ticks[:, 0], last_tick_ns=ticks[:, -1],
                elapsed_difference_end_s=drift[:, -1], elapsed_difference_range_s=np.ptp(drift, axis=1))


def candidate(d):
    # 中心差分在事前指定。即使被左右不一致否决，也可单列其条件预测，绝不冒充一致解。
    c = d.get("methods", {}).get("centered", {})
    if (c.get("status") != "local_estimate" or d.get("camera_nuisance_rank") != d.get("camera_columns")):
        return None
    half = 1.96*np.maximum(c["time_cluster_se_s"], c["id_cluster_se_s"])
    return np.r_[0., c["offset_s"]], np.r_[0., half]


def stats(dist):
    if not len(dist):
        return dict(n=0)
    return dict(n=len(dist), median_px=np.median(dist), mean_px=dist.mean(),
                p95_px=np.percentile(dist, 95), maximum_px=dist.max(), rms_px=np.sqrt(np.mean(dist**2)))


def _effects(values, times):
    # 每行是一条相同的冻结检测。原误差、正号、反号、零均值规范均使用同一分母。
    if not len(times):
        return dict(n=0)
    base, shifted, reverse, balanced, propagated, curvature = values.T
    labels, inv = np.unique(times, return_inverse=True)
    count = np.bincount(inv)
    gain = base**2-shifted**2
    by_frame = np.bincount(inv, weights=gain)/count
    def control(x):
        valid = np.isfinite(x)
        return dict(**stats(x[valid]), unavailable=int((~valid).sum()))
    return dict(n=len(times), times=len(labels), baseline=stats(base), prediction=stats(shifted),
                reversed_sign=control(reverse), mean_zero=control(balanced),
                delay_sensitivity=stats(propagated), nonlinear_remainder=stats(curvature),
                improved=int((shifted < base).sum()), worse=int((shifted > base).sum()),
                unchanged=int((shifted == base).sum()), improved_frames=int((by_frame > 0).sum()),
                mean_gain_px2=gain.mean(), frame_equal_gain_px2=by_frame.mean(),
                reverse_gain_px2=np.mean(base**2-reverse**2) if np.isfinite(reverse).all() else None,
                mean_zero_gain_px2=np.mean(base**2-balanced**2) if np.isfinite(balanced).all() else None)


def evaluate(s, d):
    # 先固定外部估计，再使用本段的参考运动场，绝不在本段调整时差或其他几何参数。
    center = centers(s)
    fi, ci, pi, uv = s.data
    rows = np.flatnonzero(np.isin(fi, center))
    report = dict(eligible_times=len(center), eligible_observations=len(rows),
                  by_camera_available=np.bincount(ci[rows], minlength=4), scored=0)
    clock = candidate(d)
    if clock is None or not len(rows):
        reason = "no_external_estimate" if clock is None else "no_target_window"
        return dict(report, status=reason), None
    delta, width = clock
    edges = np.union1d(center-1, center)
    dt = np.diff(s.ticks, axis=1)[:, edges].astype(float)*1e-9
    shortest = np.minimum(d["minimum_interval_s"], dt.min(axis=1))
    limit = np.minimum(shortest, shortest[0])/2
    balanced = delta-delta.mean()
    report.update(candidate_s=delta, marginal_sensitivity_s=width, half_intervals_s=limit)
    if np.any(np.abs(delta) >= limit):
        return dict(report, status="outside_local_interval"), None
    rig, xyz, rot, pos = s.state
    try:
        selected, fields = rates(rot, pos, s.indices, s.meta["frames"], s.ticks[0], s.meta["source_indices"])
    except AmbiguousIncrement:
        return dict(report, status="ambiguous_half_turn"), None
    if not np.array_equal(center, selected):
        raise ArithmeticError("测试时段的支持窗不一致")
    f, c, p = fi[rows], ci[rows], pi[rows]
    local = np.searchsorted(center, f)
    # 使用世界系左增量的完整矩阵指数，而非将拟合时的残差列直接当成验证结果。
    w, v = fields[0][:, :3], fields[0][:, 3:]
    hat = np.zeros((len(center), 4, 4))
    hat[:, :3, :3] = np.cross(w[:, None, :], np.eye(3)[None]).transpose(0, 2, 1)
    hat[:, :3, 3] = v
    Y = np.einsum("nij,nj->ni", rot[f], xyz[p])+pos[f]
    K, dist = rig["K"][c], rig["dist"][c]
    R, t = rig["R"][c], rig["t"][c]

    def camera(y):
        return np.einsum("nij,nj->ni", R, y)+t

    pred, J, _ = bundle.project_rows(camera(Y), K, dist, True)
    err = pred-uv[rows]
    if not np.allclose(err, s.residual[rows], atol=1.e-7, rtol=0):
        raise ArithmeticError("相机重排后冻结残差不一致")
    velocity = np.cross(w[local], Y)+v[local]
    speed = np.einsum("nij,nj->ni", J@R, velocity)
    sensitivity = np.linalg.norm(speed, axis=1)*width[c]
    distances = [np.linalg.norm(err, axis=1)]
    invalid = []
    for j, offset in enumerate((delta, -delta, balanced)):
        if np.any(np.abs(offset) >= limit):
            invalid.append(len(rows))
            distances.append(np.full(len(rows), np.nan))
            continue
        transform = expm(hat[:, None]*offset[None, :, None, None])
        T = transform[local, c]
        x = camera(np.einsum("nij,nj->ni", T[:, :3, :3], Y)+T[:, :3, 3])
        bad = ~np.isfinite(x).all(axis=1) | (x[:, 2] <= 0)
        invalid.append(int(bad.sum()))
        if bad.any():
            distances.append(np.full(len(rows), np.nan))
            continue
        shifted = bundle.project_rows(x, K, dist)-uv[rows]
        if not np.isfinite(shifted).all():
            raise ArithmeticError("投影出现非有限数")
        distances.append(np.linalg.norm(shifted, axis=1))
        if j == 0:
            remainder = np.linalg.norm(shifted-err-speed*delta[c, None], axis=1)
    report["failed_by_variant"] = invalid
    if invalid[0]:
        return dict(report, status="invalid_projection", failed_by_variant=invalid), None
    values = np.column_stack((*distances, sensitivity, remainder))
    frame = s.meta["frames"][f]
    status = "consistent" if (d["status"] == "local_subframe"
                              and np.all(d["sensitivity_low_s"] > -limit[1:])
                              and np.all(d["sensitivity_high_s"] < limit[1:])) else "centered_only"
    report.update(status=status, scored=len(rows), all=_effects(values, frame),
                  nonreference=_effects(values[c != 0], frame[c != 0]),
                  by_camera=[_effects(values[c == k], frame[c == k]) for k in range(4)])
    return report, (values, frame, c)


def compare_estimates(fit_doc, local_doc):
    a, b = candidate(fit_doc), candidate(local_doc)
    if a is None or b is None:
        return dict(available=False)
    train, test = a[0][1:], b[0][1:]
    width = a[1][1:]+b[1][1:]
    return dict(available=True, test_minus_train_s=test-train,
                sign_supported=(train*test > 0) & (np.abs(train) > a[1][1:]) & (np.abs(test) > b[1][1:]),
                same_nonzero_sign=train*test > 0, marginal_ranges_overlap=np.abs(test-train) <= width,
                both_consistent=fit_doc["status"] == local_doc["status"] == "local_subframe")


def _pool(scores):
    if not scores:
        return dict(blocks=0, all=dict(n=0), nonreference=dict(n=0), by_camera=[dict(n=0) for _ in range(4)])
    val, t, c = (np.concatenate(items) for items in zip(*scores, strict=True))
    return dict(blocks=len(scores), all=_effects(val, t), nonreference=_effects(val[c != 0], t[c != 0]),
                by_camera=[_effects(val[c == i], t[c == i]) for i in range(4)])


def analyze(state, data, indices, cameras, base, reference, error, meta, rows, blocks=5):
    series = prepare(state, data, indices, cameras, base, reference, error, meta, rows, blocks)
    all_scores, accepted, integer_supported, records = [], [], [], []
    for k in range(blocks):
        mask = series.block == k
        train = subset(series, ~mask)
        test = subset(series, mask)
        train_doc = fit(train)
        checks = integer_checks(train)
        # 本段估计在评分后才另算，不参与筛选预测或改变正负号。
        score, values = evaluate(test, train_doc)
        local_doc = fit(test)
        if values is not None:
            all_scores.append(values)
            if score["status"] == "consistent":
                accepted.append(values)
                if checks["zero_confirmed"]:
                    integer_supported.append(values)
        frames = np.asarray(meta["frames"])[mask]
        info = dict(block=k, manifest_times=len(frames), solved_times=len(test.indices),
                    input_observations=len(test.rows), counts=np.bincount(test.data[1], minlength=4),
                    raw_frame_bounds=[int(frames[0]), int(frames[-1])] if len(frames) else [],
                    clock=timing_summary(series.ticks[:, mask]), eligible_centers=test.meta["frames"][centers(test)],
                    other_blocks=train_doc, other_integer=checks, target_only=local_doc,
                    prediction=score, repeatability=compare_estimates(train_doc, local_doc))
        records.append(info)
    total = sum(d["input_observations"] for d in records)
    use = sum(d["prediction"]["eligible_observations"] for d in records)
    scored = sum(d["prediction"]["scored"] for d in records)
    if total != len(rows) or not 0 <= scored <= use <= total:
        raise ArithmeticError("分块分母不守恒")
    comparable = [d["repeatability"] for d in records if d["repeatability"]["available"]]
    signed = np.asarray([r["same_nonzero_sign"] for r in comparable], int).reshape(-1, 3)
    supported = np.asarray([r["sign_supported"] for r in comparable], int).reshape(-1, 3)
    overlap = np.asarray([r["marginal_ranges_overlap"] for r in comparable], int).reshape(-1, 3)
    return dict(scope=meta.get("scope", "four_camera_full"), applied_to_model=False,
                independent_geometry=False, unit="s", streams=series.ids, manifest_camera_indices=series.order,
                reference_camera=series.ids[0], parameter_cameras=series.ids[1:],
                original_first_camera=meta["streams"][0]["id"], clock=timing_summary(series.ticks),
                split="按第一物理流的纳秒时间跨度等分，原帧、来源下标和已解姿态均须连续。空块保留。",
                sign="正秒差表示同号帧较参考机更晚。正整帧 k 表示比较参考 f 与另一机 f+k。"
                     "目标残差为预测减实测，使用正时差左乘运动，零均值和反号只作对照。",
                qualification="仅时差估计跨块。相机、位姿、点、身份由原段共同求得，不能当作整段盲测。"
                              "时间戳可能为视频呈现时间。外参可吸收恒定扭转，同号帧假设不等于硬件同步。",
                uncertainty="使用其余块的聚类敏感性乘本段像点速度，未传播共享几何、时标和速度估计误差。"
                            "不同折训练集交叠，左右差分及重复性范围不提供独立置信度。",
                denominator="全部已建图观测按时段恰分一次。短窗和不可辨识折不补零。"
                            "一致解、额外同号帧证据和全部可评分中心估计为嵌套分母，不能相加。",
                manifest_times=len(series.block), solved_times=len(indices), blocks=blocks,
                input_observations=total, ineligible_observations=total-use,
                eligible_observations=use, unscored_eligible=use-scored,
                repeatability=dict(comparable_blocks=len(comparable),
                                   same_nonzero_sign_blocks=signed.sum(axis=0),
                                   both_ranges_exclude_zero_same_sign=supported.sum(axis=0),
                                   overlapping_blocks=overlap.sum(axis=0)),
                all_centered=_pool(all_scores), consistent=_pool(accepted),
                integer_confirmed_consistent=_pool(integer_supported), records=records)


def export(doc, out):
    with (out/"clock_transfer.json").open("x", encoding="utf-8") as f:
        json.dump(doc, f, default=_json, ensure_ascii=False, allow_nan=False, indent=2)
    with (out/"clock_transfer.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "stream", "manifest_camera", "first_frame", "last_frame", "input_n",
                    "eligible_n", "scored_n", "estimate_status", "prediction_status", "integer_confirmed",
                    "reference", "other_blocks_offset_s", "target_only_offset_s", "baseline_rms_px",
                    "prediction_rms_px", "prediction_p95_px", "mean_gain_px2", "frame_equal_gain_px2",
                    "reverse_gain_px2", "mean_zero_gain_px2", "delay_sensitivity_rms_px", "changed_for_better"])
        for item in doc["records"]:
            r = item["prediction"]
            train, test = candidate(item["other_blocks"]), candidate(item["target_only"])
            for i, name in enumerate(doc["streams"]):
                s = r["by_camera"][i] if "by_camera" in r else {}
                w.writerow([item["block"], name, doc["manifest_camera_indices"][i],
                            *(item["raw_frame_bounds"] or ["", ""]), item["counts"][i],
                            r["by_camera_available"][i], s.get("n", 0), item["other_blocks"]["status"],
                            r["status"], item["other_integer"]["zero_confirmed"], i == 0,
                            train[0][i] if train else None, test[0][i] if test else None,
                            s.get("baseline", {}).get("rms_px"), s.get("prediction", {}).get("rms_px"),
                            s.get("prediction", {}).get("p95_px"), s.get("mean_gain_px2"),
                            s.get("frame_equal_gain_px2"), s.get("reverse_gain_px2"), s.get("mean_zero_gain_px2"),
                            s.get("delay_sensitivity", {}).get("rms_px"), s.get("improved")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--scope", choices=("fold", "full"))
    args = parser.parse_args()
    if os.environ["PHASE"] not in ("full", "fold", "test"):
        raise ValueError("该诊断只接受四机建图分区")
    meta = manifest()
    fold = meta.get("scope") == "four_camera_training_times"
    if ((args.scope and (args.scope == "fold") != fold)
            or (os.environ["PHASE"] == "fold" and not fold)):
        raise ValueError("阶段与清单不匹配")
    with np.load(args.map, allow_pickle=False) as data:
        q = data["rows"]
    doc = analyze(*_read(args.map), meta, q, blocks=args.blocks)
    export(doc, Path(os.environ.get("OUTPUT", "/out")))
    print("时差分块条件诊断", doc["scope"], "一致解可评分块", doc["consistent"]["blocks"],
          "/", doc["blocks"], "全部观测", doc["input_observations"], "不回写模型")


if __name__ == "__main__":
    main()
