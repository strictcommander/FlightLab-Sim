"""冻结三机重建的局部可观测性诊断。只读输入，不修改估计值或观测集合。"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import linalg

import bundle


# 与本轮联合求解相同的 Cauchy 尺度。它不是实测的像点标准差。
SCALE_PX = 1.5
_EPS = np.finfo(np.float64).eps


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def _stats(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {"n": 0}
    return dict(n=len(v), minimum=v.min(), median=np.median(v), p90=np.percentile(v, 90), maximum=v.max())


def _read(path):
    with np.load(path, allow_pickle=False) as z:
        times = z["times"]
        rows = z["rows"]
        if len(rows) == 0 or len(times) == 0 or len(np.unique(times)) != len(times):
            raise ValueError("时刻索引必须非空且唯一")
        if rows.shape[1] != 4 or not np.issubdtype(rows.dtype, np.integer):
            raise ValueError("观测表要求时间、机位、空间点、图像检测编号四个整数列")
        lookup = {int(t): i for i, t in enumerate(times)}
        fi = np.asarray([lookup[int(t)] for t in rows[:, 0]], int)
        ci, pi = rows[:, 1], rows[:, 2]
        cameras = np.unique(ci)
        # 只读取参与本轮训练的机位，禁止把未参与观测的相机视作已定参数。
        mapping = {int(c): k for k, c in enumerate(cameras)}
        base = tuple(mapping[int(c)] for c in z["base"])
        ci = np.searchsorted(cameras, ci)
        rig = {name: np.asarray(z[name][cameras], float) for name in ("K", "dist", "R", "t")}
        xyz, rot, pos = (np.asarray(z[name], float) for name in ("xyz", "rot", "pos"))
        # reference 是四路采集的公共时间编号。缺帧及分区使其一般不等于已解数组下标。
        reference = lookup[int(z["reference"])]
        uv = np.asarray(z["xy"], float)
        saved = np.asarray(z["residual"], float)
    if len(rot) != len(times) or len(pos) != len(times) or not 0 <= reference < len(times):
        raise ValueError("姿态数量与参考索引不匹配")
    if np.min(pi) < 0 or np.max(pi) >= len(xyz) or not np.all(np.isfinite(uv)):
        raise ValueError("观测点编号或像素值无效")
    if not np.allclose(rig["K"][:, 0, 0], rig["K"][:, 1, 1]) or np.any(rig["dist"][:, 2:] != 0):
        raise ValueError("相机不满足原求解的等焦距径向成像模型")
    state = (rig, xyz, rot, pos)
    data = (fi, ci, pi, uv)
    error, depth = bundle.reprojection(*state, *data)
    if np.any(depth <= 0) or not np.isfinite(error).all():
        raise ValueError("存在无效投影，不能删点后计算")
    if error.shape != saved.shape or not np.allclose(error, saved):
        raise ValueError("重算残差与冻结结果不符，停止诊断")
    return state, data, times, cameras, base, reference, error


def _cross(x):
    a, b, c = x
    return np.array([[0., -c, b], [c, 0., -a], [-b, a, 0.]])


def _camera_tangent(rig, cameras, base):
    """以左乘旋转、世界系光心、log f、k1 为局部坐标。基线只取长度，不当作米。"""
    r, t = rig["R"], rig["t"]
    centers = -np.einsum("nji,nj->ni", r, t)
    a, b = base
    difference = centers[b] - centers[a]
    length = np.linalg.norm(difference)
    if not length > 0 or a == b:
        raise ValueError("参考基线长度必须为正")
    direction = difference / length
    # b 机光心只在单位球的二维切平面内移动，严格去掉尺度方向。
    tangent = linalg.null_space(direction[None, :])
    labels, maps = [], []
    dim = 8 * len(cameras) - 7
    raw = np.zeros((len(cameras), 9, dim + 1))
    offset = 0
    for i, name in enumerate(cameras):
        prefix = f"c{int(name)}_"
        mapping = np.zeros((8, dim))
        if i != a:
            mapping[:3, offset:offset+3] = np.eye(3)
            labels.extend(prefix + "rotation_" + axis for axis in "xyz")
            offset += 3
            basis = tangent if i == b else np.eye(3)
            mapping[3:6, offset:offset+basis.shape[1]] = basis
            suffix = ["u", "v"] if i == b else ["x", "y", "z"]
            labels.extend(prefix + "center_over_baseline_" + axis for axis in suffix)
            offset += basis.shape[1]
        mapping[6:8, offset:offset+2] = np.eye(2)
        labels.extend([prefix + "log_f", prefix + "k1"])
        offset += 2
        maps.append(mapping)
        # t = -R C。左乘旋转增量对平移项的导数为 -[t]×。
        raw[i, :3, :dim] = mapping[:3]
        raw[i, 3:6, :dim] = -_cross(t[i]) @ mapping[:3] - length * r[i] @ mapping[3:6]
        raw[i, 6:8, :dim] = mapping[6:8]
        # 末列是被约束掉的整体尺度，用于验证其在消去其他变量后确实不可见。
        raw[i, 3:6, dim] = -r[i] @ (centers[i] - centers[a])
    if offset != dim:
        raise ArithmeticError("相机切空间维数不一致")
    return raw.reshape(-1, dim+1), maps, labels, length, tangent


def _rank(s, rows, columns):
    if not len(s):
        return 0
    return int((s > s[0] * _EPS * max(rows, columns)).sum())


def _local_spaces(blocks, indices, count, excluded=None, describe=None):
    """分组正交化稀疏雅可比列。只消除列方向，不移除任何观测行。"""
    n, _, width = blocks.shape
    order = np.argsort(indices, kind="stable")
    boundaries = np.r_[0, np.cumsum(np.bincount(indices, minlength=count))]
    basis = np.zeros_like(blocks)
    active = np.zeros((count, width), bool)
    ranks = np.zeros(count, int)
    for g in range(count):
        take = order[boundaries[g]:boundaries[g+1]]
        local = blocks[take].reshape(-1, width)
        u, s, vt = np.linalg.svd(local, full_matrices=False)
        rank = _rank(s, *local.shape)
        ranks[g] = rank
        if describe is not None:
            describe(g, take, s, vt, rank)
        if g == excluded or rank == 0:
            continue
        active[g, :rank] = True
        basis[take, :, :rank] = u[:, :rank].reshape(-1, 2, rank)
    matrix = bundle.bsr_mat(basis, indices, count).tocsr()[:, active.ravel()]
    return matrix, ranks


def _pose_spaces(jf, state, data, times, cameras, reference, baseline, error, sigma):
    _, xyz, rot, _ = state
    fi, ci, pi, _ = data
    centroid = xyz.mean(axis=0)
    radius = np.sqrt(np.mean(np.sum((xyz - centroid) ** 2, axis=1)))
    if not radius > 0:
        raise ValueError("点模型半径为零，无法定义姿态无量纲单位")
    # 绕所有机体系点的质心旋转，平移单位取点云均方根半径，避免模型原点和单位影响条件数。
    j = jf.copy()
    pivot = rot @ centroid
    j[:, :, :3] -= np.cross(pivot[fi, None, :], jf[:, :, 3:6])
    j[:, :, 3:6] *= radius
    weights = 1. / (1. + np.sum(error ** 2, axis=1) / SCALE_PX ** 2)
    rows = []
    def describe(g, take, s, vt, rank):
        counts = np.bincount(ci[take], minlength=len(cameras))
        unique = np.unique(pi[take])
        pairs = np.unique(np.column_stack((pi[take], ci[take])), axis=0)
        shared = int((np.unique(pairs[:, 0], return_counts=True)[1] >= 2).sum())
        w = weights[take]
        row = dict(index=g, time=int(times[g]), reference_frame=bool(g == reference),
                   views=int((counts > 0).sum()), observations=len(take), points=len(unique),
                   multiview_points=shared, weighted_effective_n=w.sum() ** 2 / (w @ w) if len(w) else 0.,
                   rank=rank, condition=None, smallest_singular_value=float(s[-1]) if len(s) == 6 else 0.,
                   rotation_std_deg=None, centroid_std_over_baseline=None, centroid_std_over_radius=None,
                   all_rms_px=np.sqrt(np.mean(np.sum(error[take] ** 2, axis=1))) if len(take) else None)
        row.update({f"camera_{int(c)}_observations": int(n) for c, n in zip(cameras, counts)})
        if rank == 6:
            sensitivity = (vt.T / s) * sigma
            row.update(condition=s[0] / s[-1], rotation_std_deg=np.rad2deg(np.linalg.norm(sensitivity[:3])),
                       centroid_std_over_baseline=np.linalg.norm(sensitivity[3:]) * radius / baseline,
                       centroid_std_over_radius=np.linalg.norm(sensitivity[3:]))
        rows.append(row)
    qf, ranks = _local_spaces(j, fi, len(times), excluded=reference, describe=describe)
    return qf, ranks, rows, centroid, radius


def _eliminate(left, right, camera):
    """将相机导数正交投影到点与姿态的联合列空间之外，不使用阻尼或先验。"""
    # 两组局部正交基分别记为 U、V，先消元列数更多的一组。
    u, v = (left, right) if left.shape[1] >= right.shape[1] else (right, left)
    def complement(x):
        return x - u @ (u.T @ x)
    projected = complement(camera)
    info = dict(local_basis_columns=int(u.shape[1] + v.shape[1]), smaller_block=v.shape[1])
    if v.shape[1]:
        # H = Vᵀ(I-UUᵀ)V。只对该小矩阵作谱分解，避免形成巨型稠密观测矩阵。
        overlap = (u.T @ v).toarray()
        h = np.eye(v.shape[1]) - overlap.T @ overlap
        del overlap
        eigen, axes = linalg.eigh(h, driver="evd", overwrite_a=True)
        del h
        limit = _EPS * max(camera.shape[0], v.shape[1])
        active = eigen > limit
        info.update(min_eigenvalue=eigen[0], max_eigenvalue=eigen[-1], eigenvalue_tolerance=limit,
                    unresolved_overlap=int((~active).sum()), lowest_eigenvalues=eigen[:12])
        if eigen[0] < -limit:
            raise ArithmeticError("消元矩阵非半正定，不能给出相机不确定度")
        def remove(x):
            z = axes.T @ (v.T @ x)
            z[~active] = 0.
            z[active] /= eigen[active, None]
            return complement(x - v @ (axes @ z))
        projected = remove(projected)
        # 同一精确正交投影具有幂等性，第二次仅校正浮点舍入。
        projected = remove(projected)
    else:
        info.update(unresolved_overlap=0)
    info["nuisance_rank"] = int(info["local_basis_columns"] - info["unresolved_overlap"])
    info["orthogonality_defect"] = max(np.linalg.norm(left.T @ projected), np.linalg.norm(right.T @ projected)) / max(
        np.linalg.norm(camera), np.finfo(float).tiny)
    return projected, info


def _cluster_covariance(sensitivity, score, cluster, dof):
    names, idx = np.unique(cluster, return_inverse=True)
    if len(names) < 2 or dof <= 0:
        return None
    ix = np.repeat(idx, 2)
    grouped = np.column_stack([np.bincount(ix, weights=score[:, j], minlength=len(names))
                               for j in range(score.shape[1])])
    shifts = grouped @ sensitivity.T
    correction = (len(names) / (len(names) - 1.)) * (len(score) - 1.) / dof
    return correction * (shifts.T @ shifts)


def _uncertainty(maps, cameras, rig, covariances, base):
    result = {}
    for i, label in enumerate(cameras):
        f = float(rig["K"][i, 0, 0])
        k1 = float(rig["dist"][i, 0])
        entry = dict(focal_px=f, k1=k1, extrinsics_fixed=i == base[0],
                     center_radial_direction_fixed=i == base[1])
        for key, cov in covariances.items():
            if cov is None:
                continue
            local = maps[i] @ cov @ maps[i].T
            std = np.sqrt(np.diag(local))
            entry[key] = dict(focal_std_px=f * std[6], focal_relative_pct=100. * std[6],
                              k1_std=std[7], k1_relative_pct=100. * std[7] / abs(k1) if k1 else None,
                              rotation_std_deg=np.rad2deg(np.linalg.norm(std[:3])) if i != base[0] else None,
                              center_std_over_baseline=np.linalg.norm(std[3:6]) if i != base[0] else None)
        if covariances:
            # 逐项取较大灵敏度，只作局部风险提示，不当作置信上界。
            envelope = {}
            for field in entry["nominal"]:
                values = [entry[key][field] for key in covariances if key in entry and entry[key][field] is not None]
                envelope[field] = max(values) if values else None
            entry["envelope"] = envelope
        result[str(int(label))] = entry
    return result


def _camera_report(projected, raw, elimination, maps, labels, cameras, rig, base, data, residual, sigma):
    # 先按消元前的列范数作平衡，避免焦距、旋转、位移单位影响数值秩。
    norms = np.linalg.norm(raw, axis=0)
    units = np.where(norms[:-1] > 0., norms[:-1], 1.)
    probe = np.linalg.norm(projected[:, -1]) / norms[-1] if norms[-1] > 0. else None
    scaled = projected[:, :-1] / units
    u, s, vt = np.linalg.svd(scaled, full_matrices=False)
    dimension = len(labels)
    tol = max(_EPS * max(scaled.shape), elimination["orthogonality_defect"], probe or 0.) * max(1., s[0])
    rank = int(np.sum(s > tol))
    dof = len(scaled) - elimination["nuisance_rank"] - rank
    reasons = []
    if elimination["unresolved_overlap"]:
        reasons.append("点和位姿存在无法分辨的共同方向，相机秩仅为条件诊断")
    if rank != dimension:
        reasons.append("相机局部雅可比存在不可分辨方向")
    if dof <= 0:
        reasons.append("没有正的观测冗余自由度")
    if probe is None or probe > np.sqrt(_EPS * max(scaled.shape)):
        reasons.append("整体缩放方向未能验证为零方向")
    if elimination["orthogonality_defect"] > np.sqrt(_EPS * max(scaled.shape)):
        reasons.append("消元后正交性误差过大")
    details = dict(status="undetermined" if reasons else "locally_identifiable", reasons=reasons,
                   parameters=labels, dimension=dimension, conditional_rank=rank, rank=rank if not reasons else None,
                   residual_dof=dof if not elimination["unresolved_overlap"] else None, scale_null_relative_norm=probe,
                   column_norms=norms[:-1], singular_values=s, singular_tolerance=tol,
                   condition_normalized=s[0] / s[-1] if not reasons else None,
                   weakest_direction_normalized=vt[-1], elimination=elimination)
    covariances = {}
    if not reasons:
        # 投影后的 SVD 直接给出相机响应，不平方条件数，也不添加任何阻尼。
        sensitivity = (vt.T / s) / units[:, None]
        scores = u * residual.ravel()[:, None]
        fi, _, pi, _ = data
        covariances = dict(nominal=sigma ** 2 * (sensitivity @ sensitivity.T),
                           frame_cluster=_cluster_covariance(sensitivity, scores, fi, dof),
                           point_cluster=_cluster_covariance(sensitivity, scores, pi, dof))
    details["by_camera"] = _uncertainty(maps, cameras, rig, covariances, base)
    details["covariance"] = covariances
    return details


def _summary(rows):
    def grouped(group):
        return dict(n=len(group), rank_deficient_times=[r["time"] for r in group if r["rank"] < 6],
                    observations=_stats(r["observations"] for r in group),
                    condition=_stats(r["condition"] for r in group),
                    rotation_std_deg=_stats(r["rotation_std_deg"] for r in group),
                    centroid_std_over_baseline=_stats(r["centroid_std_over_baseline"] for r in group))
    def largest(field):
        known = [r for r in rows if r[field] is not None]
        selected = sorted(known, key=lambda r: -r[field])[:10]
        return [{key: row[key] for key in ("time", "views", "observations", "points", field)} for row in selected]
    counts = sorted({r["views"] for r in rows})
    return dict(all=grouped(rows), grouped_by_views={str(n): grouped([r for r in rows if r["views"] == n]) for n in counts},
                single_camera_times=[r["time"] for r in rows if r["views"] == 1],
                worst_condition=largest("condition"), largest_rotation_std=largest("rotation_std_deg"),
                largest_centroid_std=largest("centroid_std_over_baseline"))


def analyze(path):
    started = perf_counter()
    state, data, times, cameras, base, reference, error = _read(path)
    fi, ci, pi, _ = data
    rig, xyz, _, _ = state
    residual, jp, jf, jc = bundle.linearize(*state, *data, SCALE_PX)
    raw_tangent, maps, labels, length, tangent = _camera_tangent(rig, cameras, base)
    camera = bundle.bsr_mat(jc, ci, len(cameras)) @ raw_tangent
    del jc
    # 全量原始分量均方根与求解尺度取较大者，只定义保守的局部噪声情景。
    raw_rms = np.sqrt(np.mean(error ** 2))
    sigma = max(SCALE_PX, raw_rms)
    qf, franks, rows, centroid, radius = _pose_spaces(
        jf, state, data, times, cameras, reference, length, error, sigma)
    del jf
    qp, pranks = _local_spaces(jp, pi, len(xyz))
    del jp
    projected, elimination = _eliminate(qf, qp, camera)
    del qf, qp
    calibration = _camera_report(projected, camera, elimination, maps, labels, cameras, rig, base, data, residual, sigma)
    report = dict(status=calibration["status"], input_rows=len(fi), point_count=len(xyz), pose_count=len(times),
                  observed_camera_ids=cameras, reference_index=reference, reference_time=int(times[reference]),
                  baseline_pair=[int(cameras[i]) for i in base], baseline_length_model_units=length,
                  baseline_tangent_uv=tangent, coordinate_origin_body=centroid,
                  body_rms_radius_over_baseline=radius / length, absolute_scale="unobservable",
                  cauchy_scale_px=SCALE_PX, raw_component_rms_px=raw_rms, nominal_component_sigma_px=sigma,
                  unweighted_reprojection_px=_stats(np.linalg.norm(error, axis=1)),
                  point_rank_counts=np.bincount(pranks, minlength=4), pose_rank_counts=np.bincount(franks, minlength=7),
                  camera=calibration, poses=_summary(rows),
                  assumptions=[
                      "世界系固定首个基线机位的六自由度，机体系固定参考姿态六自由度。固定基线长度只消去一个尺度方向，不能恢复米制。",
                      "仅训练观测中的相机参与。等焦距、主点固定、仅考察一阶径向系数。模型的其他内参、时钟、对应关系均固定。",
                      "相机信息已正交消去全部点和非参考姿态。归一化条件数按消元前的列范数计算，局部满秩不代表全局唯一。",
                      "一阶近似固定原 Cauchy 权重。名义噪声取原始像素分量均方根与求解尺度的较大值，非实测仪器精度。",
                      "时刻和点编号分别聚类以显示相关误差敏感性，逐项较大值为参考，不能涵盖相关系统偏差或错配。",
                      "逐时刻位姿在相机和三维点固定时单独估计，参考时刻也计算。以所有三维点的共同质心为转轴、均方根半径为平移单位。",
                      "旋转和位置的不确定度按三个方向方差和开根号报告。没有单独的外部长度或时间依据。"
                  ], elapsed_seconds=perf_counter()-started)
    return report, rows


def main():
    parser = argparse.ArgumentParser(description="只读评估冻结训练模型的局部可辨识性")
    parser.add_argument("map", type=Path)
    args = parser.parse_args()
    out = Path(os.environ.get("OUTPUT", "/out"))
    out.mkdir(parents=True, exist_ok=True)
    report_file = out / "observability.json"
    pose_file = out / "pose_condition.csv"
    if report_file.exists() or pose_file.exists():
        raise FileExistsError("诊断文件已存在，禁止覆盖")
    report, rows = analyze(args.map)
    with pose_file.open("x", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with report_file.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, allow_nan=False, default=_json)
        fh.write("\n")
    camera = report["camera"]
    print("相机局部诊断", report["status"], camera["rank"], camera["dimension"],
          camera["condition_normalized"], camera["reasons"])
    print("姿态分组", report["poses"]["grouped_by_views"])
    print("耗时", report["elapsed_seconds"])


if __name__ == "__main__":
    main()
