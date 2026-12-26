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


def rates(rot, pos, indices, frames, ticks):
    # 仅采用原片编号连续、三个时刻均有直接位姿解的中心。拒绝跨间断差分。
    middle = np.arange(1, len(indices)-1)
    ids = np.asarray(frames)[indices]
    dt = np.diff(np.asarray(ticks, np.int64)[indices]).astype(float)*1e-9
    if np.any(dt <= 0) or np.any(np.diff(ids) <= 0):
        raise ValueError("时间或帧号未严格递增")
    consecutive = np.diff(ids) == 1
    take = middle[consecutive[1:] & consecutive[:-1]]
    if not len(take):
        return take, None
    def relative(a, b):
        # 左乘增量与重投影的位姿雅可比采用相同的世界轴。
        angle = Rotation.from_matrix(rot[a] @ rot[b].transpose(0, 2, 1)).as_rotvec()
        return np.column_stack((angle, pos[a]-pos[b]))
    left, right = dt[take-1, None], dt[take, None]
    minus = relative(take, take-1)/left
    plus = relative(take+1, take)/right
    center = (right*minus + left*plus)/(left+right)
    return take, (center, minus, plus)


def cluster(influence, labels):
    ids, groups = np.unique(labels, return_inverse=True)
    if len(ids) < 2:
        return None
    score = np.zeros((len(ids), influence.shape[1]))
    np.add.at(score, groups, influence)
    return np.linalg.norm(score, axis=0)*np.sqrt(len(ids)/(len(ids)-1))


def profile(derivative, residual, fi, pi, original_norm, nuisance):
    # 时差列先剔除未知几何量的影响。必须相对于消元前的量级检查秩。
    left, s, vh = np.linalg.svd(derivative, full_matrices=False)
    limit = original_norm*max(derivative.shape)*np.finfo(float).eps
    rank = int(np.sum(s > limit))
    result = dict(rank=rank, unknowns=derivative.shape[1], singular_px_s=s, rank_limit=limit,
                  status="unobservable", distinct_times=len(np.unique(fi)), distinct_ids=len(np.unique(pi)))
    dof = len(residual)-nuisance-rank
    if rank != derivative.shape[1] or dof <= 0:
        return result
    inverse = (vh.T / s) @ left.T
    shift = -(inverse @ residual)
    fit = residual + derivative @ shift
    # 线性回归的聚类三明治误差。时刻、编号分别成组，单独报告，不能当作真值区间。
    influence = (inverse.T*fit[:, None]).reshape(len(fi), 2, -1).sum(axis=1)
    per_time = cluster(influence, fi)
    per_id = cluster(influence, pi)
    result.update(dof=dof, offset_s=shift, projection_condition=float(s[0]/s[-1]),
                  time_cluster_se_s=per_time, id_cluster_se_s=per_id,
                  before_profile_rms_px=float(np.sqrt(np.mean(residual**2))),
                  after_profile_rms_px=float(np.sqrt(np.mean(fit**2))))
    if per_time is not None and per_id is not None:
        result.update(status="local_estimate")
    return result


def diagnose(state, data, indices, cameras, base, reference, error, meta):
    rig, xyz, rot, pos = state
    fi, ci, pi, uv = data
    nc = len(cameras)
    ticks = np.array([meta["streams"][int(i)]["ticks"] for i in cameras], np.int64)
    if ticks.shape != (nc, len(meta["frames"])) or not np.all(np.diff(ticks, axis=1) > 0):
        raise ValueError("缺失有效视频时钟")
    periods = np.median(np.diff(ticks, axis=1), axis=1)*1e-9
    selected, velocity = rates(rot, pos, indices, meta["frames"], ticks[0])
    ok = np.isin(fi, selected)
    note = dict(status="unobservable", input_observations=len(fi), centered_observations=int(ok.sum()),
                times=len(indices), centered_times=len(selected), cameras=cameras, frame_period_s=periods,
                reference_camera=int(cameras[0]), parameter_cameras=cameras[1:],
                sign="positive means camera exposes later for the same frame index",
                origin="fitted exposure timing relative to the first camera, not absolute clock time",
                model="local rigid motion, unweighted native pixels, point/pose/camera nuisance removed",
                independent_clock_reference=False, applied_to_model=False)
    if nc < 2 or not ok.any():
        return note
    # 只限制微分诊断的定义域，所有测量记录仍原样留在主解及交付表中。
    fi, ci, pi, uv = (value[ok] for value in data)
    residual, jp, jf, jc = bundle.linearize(*state, fi, ci, pi, uv, np.inf)
    if not np.allclose(residual, error[ok], rtol=0, atol=1e-7):
        raise ValueError("原片单位误差核对失败")
    if not np.all(np.bincount(ci, minlength=nc) > 0):
        return note
    jac, _, _, _, _ = _camera_tangent(rig, cameras, base)
    sensor = bundle.bsr_mat(jc, ci, nc) @ jac
    del jc
    width = nc-1
    columns = [sensor, residual.reshape(-1, 1)]
    # 末列是尺度零空间检验，不能将它算入未知内外参。
    ncam = sensor.shape[1] - 1
    norms = np.linalg.norm(sensor, axis=0)
    relative = (ci[:, None] == np.arange(1, nc))
    take = np.searchsorted(selected, fi)
    magnitudes = []
    for field in velocity:
        rate = np.einsum("nij,nj->ni", jf, field[take])
        design = (rate[:, :, None]*relative[:, None]).reshape(-1, width)
        magnitudes.append(float(np.linalg.norm(design)))
        columns.append(design)
    # 仅固定坐标规范所需的一个姿态。若参考时刻在有效域外，取第一个有效中心。
    gauge = int(reference) if np.any(fi == reference) else int(fi.min())
    note["coordinate_reference_index"] = int(indices[gauge])
    qf, _ = _local_spaces(jf, fi, len(indices), excluded=gauge)
    qp, _ = _local_spaces(jp, pi, len(xyz))
    del jf, jp
    matrix = np.column_stack(columns)
    del columns, design, sensor
    projected, info = _eliminate(qf, qp, matrix)
    del matrix, qf, qp
    if np.any(norms <= 0):
        return note
    probe = np.linalg.norm(projected[:, ncam])/norms[-1]
    scaled = projected[:, :ncam]/norms[:-1]
    left, s, _ = np.linalg.svd(scaled, full_matrices=False)
    del scaled
    eps = np.finfo(float).eps*max(projected.shape)
    tol = max(eps, info["orthogonality_defect"], probe)*max(1., s[0])
    rank = int(np.sum(s > tol))
    note.update(scale_probe=probe, unresolved_overlap=info["unresolved_overlap"])
    if probe > np.sqrt(eps) or info["unresolved_overlap"]:
        return note
    note.update(camera_nuisance_rank=rank, camera_columns=ncam,
                projection_defect=info["orthogonality_defect"])
    # 除去可被相机位姿和镜头参数解释的部分。刚体约束不要求两机同时看见同一粒点。
    Q = left[:, :rank]
    block = projected[:, ncam+1:]
    block = block - Q @ (Q.T @ block)
    del Q, left, projected
    residual = block[:, 0]
    nuisance = rank + info["nuisance_rank"]
    answers = {}
    for i, label in enumerate(("centered", "backward", "forward")):
        d = block[:, 1+i*width:1+(i+1)*width]
        answers[label] = profile(d, residual, fi, pi, magnitudes[i], nuisance)
    note["methods"] = answers
    if any(a["status"] != "local_estimate" for a in answers.values()) or rank < ncam:
        return note
    all_lows, all_highs = [], []
    for a in answers.values():
        bound = 1.96*np.maximum(a["time_cluster_se_s"], a["id_cluster_se_s"])
        all_lows.append(a["offset_s"]-bound)
        all_highs.append(a["offset_s"]+bound)
    low, high = np.min(all_lows, axis=0), np.max(all_highs, axis=0)
    # 该范围同时反映一阶差分选择和两类聚类误差，不能视为外部同步精度保证。
    limit = np.minimum(periods[0], periods[1:])/2
    within = (low > -limit) & (high < limit)
    note.update(offset_s=answers["centered"]["offset_s"], sensitivity_low_s=low, sensitivity_high_s=high,
                inside_half_frame=within, status="local_subframe" if np.all(within) else "outside_linear_domain")
    return note


def main():
    result = diagnose(*_read(sys.argv[1]), manifest())
    dest = Path(os.environ.get("OUTPUT", "/out"))
    with (dest/"rigid_clock.json").open("x", encoding="utf8") as fp:
        json.dump(result, fp, default=_json, ensure_ascii=False, allow_nan=False, indent=2)
    print("刚体时钟诊断", result["status"], "观测", result["centered_observations"], "/", result["input_observations"],
          "相对秒", result.get("offset_s"), "不改原片与位姿")


if __name__ == "__main__":
    main()
