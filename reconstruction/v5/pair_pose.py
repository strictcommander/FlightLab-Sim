"""冻结点位和相机后分组重估各帧姿态，检验结果对观测来源的依赖。"""
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from bundle import project_rows
from clips import manifest, write_json
from identity import summary
from observability import _read


def project(step, origin, size, local, rig, cameras, measured):
    # 用机体系点集均方根半径归一化位移，坐标变换不改变像素残差单位。
    rotation, dr = cv2.Rodrigues(step[:3])
    world = local @ rotation.T + origin + step[3:]*size
    r = rig["R"][cameras]
    sensor = np.einsum("nij,nj->ni", r, world) + rig["t"][cameras]
    if np.any(sensor[:, 2] <= 0):
        raise ArithmeticError("behind_camera")
    uv, j, _ = project_rows(sensor, rig["K"][cameras], rig["dist"][cameras], True)
    jt = j @ r
    dpos = np.einsum("kij,nj->nik", dr.reshape(3, 3, 3), local)
    jacobian = np.concatenate((jt @ dpos, size*jt), axis=2)
    return (uv-measured).ravel(), jacobian.reshape(-1, 6)


def solve_one(args):
    # 固定几何量，对全部可用观测做等权局部最小二乘，不剔除大残差。
    measured = args[-1]
    if not len(measured):
        return "absent", None, None
    if len(measured) < 3:
        return "insufficient", None, None
    def fun(d):
        return project(d, *args)
    try:
        if np.linalg.matrix_rank(fun(np.zeros(6))[1]) != 6:
            return "rank_deficient", None, None
        result = least_squares(lambda d: fun(d)[0], np.zeros(6), jac=lambda d: fun(d)[1], method="trf",
                               gtol=1e-9, xtol=1e-10, ftol=1e-10, max_nfev=100)
    except ArithmeticError as exc:
        if str(exc) != "behind_camera":
            raise
        return "behind_camera", None, None
    if not result.success or not np.isfinite(result.x).all():
        return "not_converged", None, None
    if np.linalg.matrix_rank(result.jac) < 6:
        return "rank_deficient", None, None
    return "solved", result.x, float(np.linalg.cond(result.jac))


def audit(path, selection, meta, dest):
    start = perf_counter()
    state, data, indices, cameras, _, _, error = _read(path)
    rig, xyz, rot, pos = state
    groups = json.loads(Path(selection).read_text())["groups"]
    if len(groups)!=2 or sorted(g for pair in groups for g in pair)!=cameras.tolist():
        write_json(dest/"pair_pose.json", dict(status="no_disjoint_partition", groups=groups))
        return
    fi, ci, pi, uv = data
    owner = np.isin(cameras[ci], groups[1]).astype(int)
    center = xyz.mean(axis=0)
    radius = float(np.sqrt(np.mean(np.sum((xyz-center)**2, axis=1))))
    if not radius>0:
        raise ValueError("空间点位无法确定长度单位")
    groups_at = [[[], []] for _ in indices]
    for k, (f,c) in enumerate(zip(fi, owner, strict=True)):
        groups_at[f][c].append(k)
    codes = [Counter(), Counter()]
    angles, shifts = [], []
    cross = [[], []]
    measured = np.full((len(fi),2),np.nan)
    fitted = np.full((len(fi),2),np.nan)
    lookup = dict(zip(map(int,indices), range(len(indices))))
    rows = []
    for t, frame in enumerate(meta["frames"]):
        line=dict(index=t, frame=frame)
        rows.append(line)
        if t not in lookup:
            for g in (0,1):
                line[f"state_{g}"]="no_joint_pose"
                codes[g]["no_joint_pose"]+=1
            continue
        f = lookup[t]
        origin = rot[f] @ center + pos[f]
        cells = [np.asarray(b,int) for b in groups_at[f]]
        items = [(origin, radius, (xyz[pi[k]]-center) @ rot[f].T, rig, ci[k], uv[k]) for k in cells]
        steps=[]
        for g, k in enumerate(cells):
            line[f"rows_{g}"]=len(k)
            status, step, condition = solve_one(items[g])
            line[f"state_{g}"] = status
            codes[g][status]+=1
            steps.append(step)
            if step is None:
                continue
            fitted[k] = project(step,*items[g])[0].reshape(-1,2)
            line[f"condition_{g}"] = condition
            line[f"fit_rms_{g}_px"] = float(np.sqrt(np.mean(np.sum(fitted[k]**2,axis=1))))
            other = cells[1-g]
            if not len(other):
                line[f"cross_{g}"]="no_target"
                continue
            try:
                predicted = project(step,*items[1-g])[0].reshape(-1,2)
            except ArithmeticError as exc:
                if str(exc)!="behind_camera":
                    raise
                line[f"cross_{g}"]="behind_camera"
                continue
            measured[other] = predicted
            cross[g].extend(other)
            line[f"cross_{g}"]="available"
            line[f"cross_rms_{g}_px"] = float(np.sqrt(np.mean(np.sum(predicted**2,axis=1))))
        if all(s is not None for s in steps):
            q0,q1=Rotation.from_rotvec(np.array(steps)[:,:3])
            angle=float(np.rad2deg((q0*q1.inv()).magnitude()))
            shift=float(np.linalg.norm(steps[0][3:]-steps[1][3:])*radius)
            angles.append(angle)
            shifts.append(shift)
            line.update(angle_deg=angle, center_shift_rel=shift)

    if len(set(cross[0])&set(cross[1])):
        raise ValueError("同一观测进入两组评分")
    stats=[]
    for g in (0,1):
        ids=np.array(cross[g],int)
        norm=np.linalg.norm(measured[ids],axis=1)
        stats.append(dict(source_cameras=groups[g], target_rows=int((owner!=g).sum()),
                          scored_rows=len(ids), scored_times=len(np.unique(fi[ids])), states=dict(codes[g]),
                          conditional_error_px=summary(norm), joint_error_same_rows_px=summary(np.linalg.norm(error[ids],axis=1))))
    fields=["index","frame","angle_deg","center_shift_rel"]
    for g in (0,1):
        fields.extend([f"rows_{g}",f"state_{g}",f"condition_{g}",f"fit_rms_{g}_px",f"cross_{g}",f"cross_rms_{g}_px"])
    with (dest/"pair_pose.csv").open("x", encoding="utf8", newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with (dest/"pair_pose.npz").open("xb") as fp:
        np.savez(fp,fit_residual=fitted,transfer_residual=measured,observation_group=owner)
    result=dict(status="conditional", fixed_geometry=True, independent_holdout=False, groups=groups,
                initialization="joint pose", weights="unweighted pixel error", observed_rows=len(fi),
                joint_pose_count=len(indices), total_times=len(rows), compared_times=len(angles),
                center_xyz_rel=center.tolist(), body_rms_radius_rel=radius, angle_deg=summary(angles),
                center_shift_rel=summary(shifts), checks=stats, elapsed_s=perf_counter()-start)
    write_json(dest/"pair_pose.json",result)
    print("共同局部可解时刻",len(angles),"/",len(rows),"姿态差",result["angle_deg"],"跨组投影数",[x["scored_rows"] for x in stats])


if __name__=="__main__":
    m=manifest()
    if os.environ.get("PHASE")!="full" or m.get("scope"):
        raise PermissionError("只用于完整解的条件检查")
    audit(sys.argv[1],sys.argv[2],m,Path(os.environ.get("OUTPUT","/out")))
