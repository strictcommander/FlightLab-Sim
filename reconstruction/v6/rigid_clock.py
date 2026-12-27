"""以同步刚体运动诊断相机之间的亚帧时差，不移动图像，不修改三维解。"""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

import bundle
from clips import manifest
from observability import _read, _json, _camera_tangent, _local_spaces, _eliminate


_EPS = np.finfo(float).eps


class AmbiguousIncrement(ValueError):
    """半周转动没有唯一的主值旋转轴。"""


def left_log(rot1, pos1, rot2, pos2):
    """逐对计算 log(H₂ H₁⁻¹) 的世界系旋量，列序为旋转、平移。"""
    delta = Rotation.from_matrix(rot2) * Rotation.from_matrix(rot1).inv()
    w = delta.as_rotvec()
    theta = np.linalg.norm(w, axis=1)
    if np.any(np.pi-theta <= 3*_EPS*np.pi):
        raise AmbiguousIncrement("相邻姿态相差半周，无法确定转动方向")
    # D=R₂R₁ᵀ，d=p₂-Dp₁。平移对数是 J(w)⁻¹d，不能使用 p₂-p₁。
    # 由 D-I=J(w)[w]× 展开，避免接近静止时以两个大矩阵作差。
    # J⁻¹=I-[w]×/2+A[w]×²。小角度的 A 由同一解析式的泰勒展开计算。
    sq = theta**2
    A = np.empty_like(theta)
    small = sq < _EPS**.25
    x = sq[small]
    A[small] = 1/12 + x*(1/720 + x*(1/30240 + x/1209600))
    half = .5*theta[~small]
    A[~small] = (1-half/np.tan(half))/sq[~small]
    dp = pos2-pos1
    v = dp-np.cross(w, pos1+.5*dp)+A[:, None]*np.cross(w, np.cross(w, dp))
    return np.column_stack((w, v))


def _axis(indices, frames, source_indices):
    indices, frames = np.asarray(indices), np.asarray(frames)
    source = np.arange(len(frames)) if source_indices is None else np.asarray(source_indices)
    if (source.shape != frames.shape or indices.ndim != 1 or
            any(x.ndim != 1 or x.dtype.kind not in "iu" or np.any(x[1:] <= x[:-1])
                for x in (frames, indices, source)) or
            np.any(indices < 0) or np.any(indices >= len(frames))):
        raise ValueError("姿态、原始帧号或来源下标异常")
    return ((np.diff(indices) == 1) & (np.diff(frames[indices]) == 1)
            & (np.diff(source[indices]) == 1))


def rates(rot, pos, indices, frames, ticks, source_indices=None):
    # 仅计算完整三帧窗口所需的边。缺姿态、缺原帧和分区边界不作差分。
    consecutive = _axis(indices, frames, source_indices)
    dt = np.diff(np.asarray(ticks, np.int64)[indices]).astype(float)*1e-9
    if np.any(dt <= 0):
        raise ValueError("相邻时刻时间戳未严格递增")
    take = np.flatnonzero(consecutive[:-1] & consecutive[1:])+1
    if not len(take):
        return take, None
    edges = np.union1d(take-1, take)
    field = left_log(rot[edges], pos[edges], rot[edges+1], pos[edges+1])/dt[edges, None]
    minus = field[np.searchsorted(edges, take-1)]
    plus = field[np.searchsorted(edges, take)]
    left, right = dt[take-1, None], dt[take, None]
    # 两段均用空间扭转，属于同一个世界系切空间。按实际左右时间间隔消去一阶偏差。
    center = (right*minus + left*plus)/(left+right)
    return take, (center, minus, plus)


def cluster(influence, labels):
    ids, groups = np.unique(labels, return_inverse=True)
    if len(ids) < 2:
        return None
    score = np.zeros((len(ids), influence.shape[1]))
    np.add.at(score, groups, influence)
    return np.linalg.norm(score, axis=0)*np.sqrt(len(ids)/(len(ids)-1))


def profile(derivative, residual, fi, pi, original_norm, nuisance, relative_limit, differencing_floor):
    # 时差列先剔除未知几何量的影响。必须相对于消元前的量级检查秩。
    left, s, vh = np.linalg.svd(derivative, full_matrices=False)
    projection_floor = original_norm*max(relative_limit, max(derivative.shape)*_EPS)
    limit = projection_floor+differencing_floor
    rank = int(np.sum(s > limit))
    result = dict(rank=rank, unknowns=derivative.shape[1], singular_px_s=s, rank_limit=limit,
                  original_norm_px_s=original_norm, projection_floor_px_s=projection_floor,
                  differencing_floor_px_s=differencing_floor, status="unobservable",
                  distinct_times=len(np.unique(fi)), distinct_ids=len(np.unique(pi)))
    dof = len(residual)-nuisance-rank
    result["dof"] = dof
    if rank != derivative.shape[1]:
        return dict(result, reason="time_rank_deficient")
    if dof <= 0:
        return dict(result, reason="no_residual_freedom")
    inverse = (vh.T / s) @ left.T
    shift = -(inverse @ residual)
    fit = residual + derivative @ shift
    # 线性回归的聚类三明治误差。时刻、编号分别成组，单独报告，不能当作真值区间。
    influence = (inverse.T*fit[:, None]).reshape(len(fi), 2, -1).sum(axis=1)
    per_time = cluster(influence, fi)
    per_id = cluster(influence, pi)
    result.update(offset_s=shift, projection_condition=float(s[0]/s[-1]),
                  time_cluster_se_s=per_time, id_cluster_se_s=per_id,
                  before_profile_rms_px=float(np.sqrt(np.mean(residual**2))),
                  after_profile_rms_px=float(np.sqrt(np.mean(fit**2))))
    if per_time is not None and per_id is not None:
        result.update(status="local_estimate")
    else:
        result.update(reason="insufficient_clusters")
    return result


def _compare(note, answers, limit):
    # 各种差分来自同一组观测，不能把左右结果当作独立样本。逐机列出冲突。
    names = ("centered", "backward", "forward")
    offsets = np.stack([answers[k]["offset_s"] for k in names])
    bounds = np.stack([1.96*np.maximum(answers[k]["time_cluster_se_s"], answers[k]["id_cluster_se_s"])
                       for k in names])
    lows, highs = offsets-bounds, offsets+bounds
    low, high = lows.min(axis=0), highs.max(axis=0)
    within = (low > -limit) & (high < limit)
    difference = offsets[2]-offsets[1]
    disjoint = np.abs(difference) > bounds[1]+bounds[2]
    all_overlap = lows.max(axis=0) <= highs.min(axis=0)
    note.update(sensitivity_low_s=low, sensitivity_high_s=high, inside_half_frame=within,
                half_frame_limit_s=limit, forward_minus_backward_s=difference,
                one_sided_ranges_disjoint=disjoint, three_ranges_overlap=all_overlap)
    if not np.all(all_overlap):
        note.update(status="inconsistent_differences", reason="difference_ranges_disjoint")
    elif not np.all(within):
        note.update(status="outside_linear_domain", reason="outside_local_interval")
    else:
        note.update(status="local_subframe", offset_s=offsets[0])
    return note


def diagnose(state, data, indices, cameras, base, reference, error, meta):
    rig, xyz, rot, pos = state
    fi, ci, pi, uv = data
    nc = len(cameras)
    ticks = np.asarray([meta["streams"][int(i)]["ticks"] for i in cameras])
    frames = meta["frames"]
    source = meta.get("source_indices")
    if (meta.get("time_unit", "ns") != "ns" or ticks.dtype.kind not in "iu"
            or ticks.shape != (nc, len(frames)) or not np.all(ticks[:, 1:] > ticks[:, :-1])):
        raise ValueError("缺失有效的纳秒视频时钟")
    connected = _axis(indices, frames, source)
    selected = np.flatnonzero(connected[:-1] & connected[1:])+1
    ok = np.isin(fi, selected)
    note = dict(status="unobservable", input_observations=len(fi), centered_observations=int(ok.sum()),
                times=len(indices), centered_times=len(selected), cameras=cameras,
                reference_camera=int(cameras[0]), parameter_cameras=cameras[1:],
                sign="同号帧中曝光较第一机晚记为正秒差",
                origin="以第一机的实际时间戳间隔计算速度，非绝对曝光时钟",
                model="左乘 SE(3) 对数，未加权像素。仅消除原有刚体点、姿态和自由相机参数，不加入静态先验。",
                limitation="相邻转动使用小于半周的主值，不能检测整周混叠。恒定空间扭转可被未知外参吸收。"
                           "左右差分和聚类范围只反映局部敏感性，不能作同步精度保证。",
                independent_clock_reference=False, applied_to_model=False)
    if nc < 2 or not ok.any():
        return dict(note, reason="no_observed_continuous_window_or_camera_pair")
    edges = np.union1d(selected-1, selected)
    dt = np.diff(ticks[:, indices].astype(np.int64), axis=1)[:, edges].astype(float)*1e-9
    shortest = dt.min(axis=1)
    note.update(frame_period_s=np.median(dt, axis=1), interval_count=len(edges),
                minimum_interval_s=shortest, maximum_interval_s=dt.max(axis=1))

    # 只改变线性代数中的坐标表示。以点云质心为机体原点，以质心轨迹的均值为世界原点。
    # 用点云均方根半径平衡姿态列，防止人为改变机体坐标原点或长度单位影响秩。
    centroid = xyz.mean(axis=0)
    radius = np.sqrt(np.mean(np.sum((xyz-centroid)**2, axis=1)))
    if not radius > 0:
        return dict(note, reason="zero_body_extent")
    pivot = rot @ centroid
    path = pivot+pos
    centered = path-path.mean(axis=0)
    try:
        take, velocity = rates(rot, centered, indices, frames, ticks[0], source)
    except AmbiguousIncrement:
        return dict(note, reason="ambiguous_half_turn")
    if not np.array_equal(take, selected):
        raise ArithmeticError("直接差分的时刻集合不一致")

    # 仅限制微分域，所有观测仍然原样保留在主解中。
    fi, ci, pi, uv = (value[ok] for value in data)
    residual, jp, jf, jc = bundle.linearize(*state, fi, ci, pi, uv, np.inf)
    if not np.allclose(residual, error[ok], rtol=0, atol=1e-7):
        raise ValueError("原片单位误差核对失败")
    if not np.all(np.bincount(ci, minlength=nc) > 0):
        return dict(note, reason="missing_camera_on_centered_frames")
    jac, _, _, _, _ = _camera_tangent(rig, cameras, base)
    sensor = bundle.bsr_mat(jc, ci, nc) @ jac
    del jc
    width = nc-1
    columns = [sensor, residual.reshape(-1, 1)]
    # 末列是尺度零空间检验，不计入未知内外参。
    ncam = sensor.shape[1]-1
    norms = np.linalg.norm(sensor, axis=0)
    if np.any(norms <= 0):
        return dict(note, reason="zero_camera_or_scale_column")
    relative = (ci[:, None] == np.arange(1, nc))
    take = np.searchsorted(selected, fi)
    jf[:, :, :3] -= np.cross(pivot[fi, None, :], jf[:, :, 3:])
    jf[:, :, 3:] *= radius
    magnitudes = []
    for field in velocity:
        # 空间扭转作用为 y'=ω×y+v。bundle 的旋转列只作用于 R(X-质心)，
        # 剩余的 ω×质心位置必须与 v 一并传入独立平移列。
        body_rate = field.copy()
        body_rate[:, 3:] += np.cross(field[:, :3], centered[selected])
        body_rate[:, 3:] /= radius
        rate = np.einsum("nij,nj->ni", jf, body_rate[take])
        design = (rate[:, :, None]*relative[:, None]).reshape(-1, width)
        magnitudes.append(float(np.linalg.norm(design)))
        columns.append(design)

    # 由相邻两端姿态的浮点分辨率、空间尺度和最短步长估算差分的舍入量级。
    # 当运动趋于零时，单按差分后微小列的相对大小计算阈值会把舍入当作有效运动。
    extent = max(radius, np.linalg.norm(centered, axis=1).max())
    roundoff = (2*_EPS*jf.shape[2]/shortest[0]) * (
        np.linalg.norm(jf[:, :, :3]) + extent/radius*np.linalg.norm(jf[:, :, 3:]))
    gauge = int(reference) if np.any(fi == reference) else int(fi.min())
    note["coordinate_reference_index"] = int(indices[gauge])
    qf, _ = _local_spaces(jf, fi, len(indices), excluded=gauge)
    qp, _ = _local_spaces(jp, pi, len(xyz))
    del jf, jp
    matrix = np.column_stack(columns)
    del columns, design, sensor
    projected, info = _eliminate(qf, qp, matrix)
    del matrix, qf, qp
    probe = np.linalg.norm(projected[:, ncam])/norms[-1]
    scaled = projected[:, :ncam]/norms[:-1]
    left, s, _ = np.linalg.svd(scaled, full_matrices=False)
    del scaled
    eps = _EPS*max(projected.shape)
    defect = info["orthogonality_defect"]
    tol = max(eps, defect, probe)*max(1., s[0])
    rank = int(np.sum(s > tol))
    note.update(scale_probe=probe, unresolved_overlap=info["unresolved_overlap"],
                camera_nuisance_rank=rank, camera_columns=ncam, camera_rank_limit=tol,
                projection_defect=defect)
    if probe > np.sqrt(eps) or defect > np.sqrt(eps) or info["unresolved_overlap"]:
        return dict(note, reason="unresolved_geometry_projection")
    if rank == 0:
        return dict(note, reason="camera_rank_deficient")
    # 对预先平衡的相机列求正交补。保留最小有效奇异值对应的子空间误差量级，
    # 与消元前的时差列范数共同决定数值秩，避免在接近零的剩余量上重设相对标尺。
    relative_limit = max(eps, defect, probe, tol/s[rank-1])
    note["time_projection_relative_limit"] = relative_limit
    Q = left[:, :rank]
    block = projected[:, ncam+1:]
    block = block - Q @ (Q.T @ block)
    del Q, left, projected
    residual = block[:, 0]
    nuisance = rank + info["nuisance_rank"]
    answers = {}
    for i, label in enumerate(("centered", "backward", "forward")):
        d = block[:, 1+i*width:1+(i+1)*width]
        answers[label] = profile(d, residual, fi, pi, magnitudes[i], nuisance, relative_limit, roundoff)
    note["methods"] = answers
    if rank < ncam:
        return dict(note, reason="camera_rank_deficient")
    if any(a["status"] != "local_estimate" for a in answers.values()):
        return dict(note, reason="not_all_differences_identifiable")
    return _compare(note, answers, np.minimum(shortest[0], shortest[1:])/2)


def main():
    result = diagnose(*_read(sys.argv[1]), manifest())
    dest = Path(os.environ.get("OUTPUT", "/out"))
    with (dest/"rigid_clock.json").open("x", encoding="utf8") as fp:
        json.dump(result, fp, default=_json, ensure_ascii=False, allow_nan=False, indent=2)
    print("刚体时钟诊断", result["status"], "观测", result["centered_observations"], "/", result["input_observations"],
          "相对秒", result.get("offset_s"), "不改原片与位姿")


if __name__ == "__main__":
    main()
