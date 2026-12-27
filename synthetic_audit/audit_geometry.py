"""固定一次世界和机体系规范。所有误差都读取冻结参数，不调整单个姿态或内参。"""
from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation

from audit_input import act, centers, check, stats


def angle(R):
    return np.rad2deg(Rotation.from_matrix(R).magnitude()) if R.size else np.empty(0)


def procrustes(source, target, scale=None):
    """仅允许正尺度和保向旋转。少于三个非共线对应时不给出唯一坐标系。"""
    info = dict(n=len(source), solved=False)
    if len(source) < 3:
        info["reason"] = "少于三个对齐对应"
        return None, info
    x, y = source.mean(axis=0), target.mean(axis=0)
    a, b = source - x, target - y
    mat = b.T @ a
    u, singular, vt = np.linalg.svd(mat)
    info["singular_values"] = singular
    if np.linalg.matrix_rank(mat) < 2:
        info["reason"] = "对齐对应共线或信息不足"
        return None, info
    sign = 1. if np.linalg.det(u @ vt) > 0. else -1.
    if sign < 0 and singular[1] - singular[2] <= np.finfo(float).eps*3*singular[0]:
        info["reason"] = "保向对齐存在同分旋转"
        return None, info
    q = u @ np.diag([1., 1., sign]) @ vt
    if scale is None:
        scale = (b * (a @ q.T)).sum() / np.sum(a*a)
    if not scale > 0.:
        info["reason"] = "尺度不为正"
        return None, info
    shift = y - scale * (q @ x)
    info.update(solved=True, scale=scale, rotation=q, translation_m=shift,
                fit_residual_m=stats(np.linalg.norm(scale*(source @ q.T)+shift-target, axis=1)))
    return (scale, q, shift), info


def camera_pairs(tr, m, raw, ideal, scale):
    result = []
    for i, j in combinations(range(len(raw)), 2):
        a, b = m.slots[[i, j]]
        r = m.R[i] @ m.R[j].T
        s = tr.R[a] @ tr.R[b].T
        target = np.linalg.norm(ideal[a]-ideal[b])
        observed = np.linalg.norm(raw[i]-raw[j])
        result.append(dict(pair=[tr.names[a], tr.names[b]], includes_blind=tr.blind in (a,b),
                      relative_orientation_deg=angle(r@s.T), relative_rotation_magnitude_error_deg=abs(angle(r)-angle(s)),
                      raw_baseline=observed, truth_baseline_m=target,
                      relative_length_error=None if scale is None or not target else scale*observed/target - 1.))
    return result


class Aligned:
    def __init__(self, tr, m, match, report):
        raw, ideal = centers(m), centers(tr)
        world, w = procrustes(raw[m.camera[tr.active]], ideal[tr.active])
        self.world = world
        self.body = None
        locked = match.map >= 0
        # 先按真值编号次序封存每第四个点。不根据模型匹配成功与否改变分组。
        self.body_hold = np.arange(len(tr.ids)) % 4 == 3
        self.fit = locked & ~self.body_hold[match.map]
        self.check = locked & ~self.fit
        self.error = np.full(m.np, np.nan)
        self.pose_error = np.full((m.nt, 2), np.nan)
        self.center_error = np.full(tr.nc, np.nan)
        self.axis_error = np.full(tr.nc, np.nan)
        w["fit_cameras"] = [tr.names[k] for k in tr.active]
        report["gauge"] = dict(world=w, scale_observable=False,
            length="仅评估器用非留机光心拟合单一正尺度和世界系。米制数值为对齐后误差，求解器无法获得绝对尺度。",
            body_fit="机体沿用世界尺度；根据关联锁定点的非封存子集只拟合固定刚性变换，未逐帧拟合。",
            body_hold_rule="真值数字编号排序后下标模四等于三。此子集只排除于机体系对齐，不排除身份学习。")
        scale = None
        if world is not None:
            scale, Q, v = world
            self.R = m.R @ Q.T
            self.t = scale*m.t - self.R @ v
            self.center_error[m.slots] = np.linalg.norm(scale*raw @ Q.T + v - ideal[m.slots], axis=1)
            self.axis_error[m.slots] = angle(self.R @ tr.R[m.slots].transpose(0,2,1))
        report["camera_pairs"] = camera_pairs(tr, m, raw, ideal, scale)
        cameras = report["cameras"] = {}
        for c, name in enumerate(tr.names):
            k = m.camera[c]
            entry = cameras[name] = dict(available=k >= 0, in_world_fit=c != tr.blind)
            if k < 0:
                continue
            entry.update(focal_error_px=m.K[k].diagonal()[:2] - tr.K[c].diagonal()[:2],
                         focal_relative_error=m.K[k].diagonal()[:2]/tr.K[c].diagonal()[:2] - 1.,
                         principal_error_px=m.K[k, :2, 2] - tr.K[c, :2, 2],
                         distortion_error=m.dist[k] - tr.dist[c])
            if world is not None:
                entry.update(center_error_m=self.center_error[c], orientation_error_deg=self.axis_error[c])
        report["model_points"] = dict(model=m.np, truth=len(tr.ids), fitted=int(self.fit.sum()),
            held_total=int(self.body_hold.sum()), held_matched=int(self.check.sum()), unmatched=int((~locked).sum()))
        # 机体系未知时仍能比较相邻时刻的旋转量。缺帧不跨越，也不做补齐。
        i = np.arange(max(tr.nt-1, 0))
        valid = (m.pose[i] >= 0) & (m.pose[i+1] >= 0)
        a, b = i[valid], i[valid]+1
        r = m.rot[m.pose[b]] @ m.rot[m.pose[a]].transpose(0,2,1)
        ref = tr.rot[b] @ tr.rot[a].transpose(0,2,1)
        trajectory = report["trajectory"] = dict(solved=m.nt, all_times=tr.nt,
            missing_times=np.flatnonzero(m.pose < 0), adjacent_possible=len(i), adjacent_solved=len(a),
            adjacent_angle_magnitude_error_deg=stats(np.abs(angle(r)-angle(ref))))
        if world is None:
            report["gauge"]["body"] = dict(solved=False, reason="共同世界尺度未确定")
            return
        trajectory["adjacent_relative_rotation_error_deg"] = stats(angle(Q @ r @ Q.T @ ref.transpose(0,2,1)))
        self.body, body_info = procrustes(m.xyz[self.fit], tr.xyz[match.map[self.fit]], scale=scale)
        report["gauge"]["body"] = body_info
        if self.body is None:
            return
        _, U, d = self.body
        self.xyz = scale * (m.xyz @ U.T) + d
        self.rot = Q @ m.rot @ U.T
        self.pos = scale * (m.pos @ Q.T) + v - self.rot @ d
        self.error[locked] = np.linalg.norm(self.xyz[locked] - tr.xyz[match.map[locked]], axis=1)
        report["model_points"].update(all_locked_m=stats(self.error[locked]), fit_m=stats(self.error[self.fit]),
                                      held_m=stats(self.error[self.check]))
        self.pose_error[:,0] = angle(self.rot @ tr.rot[m.times].transpose(0,2,1))
        self.pose_error[:,1] = np.linalg.norm(self.pos-tr.pos[m.times], axis=1)
        for label, seq in (("all", np.arange(tr.nt)), ("association", tr.assoc),
                           ("other_train", tr.train[1::2]), ("test", tr.test), ("background", tr.bg)):
            k = m.pose[seq]
            err = self.pose_error[k[k >= 0]]
            trajectory[label] = dict(expected=len(seq), solved=len(err), missing=int((k < 0).sum()),
                                     attitude_deg=stats(err[:,0]), origin_m=stats(err[:,1]))
        # 验证相似变换确实只变换坐标规范，原始相机空间三维向量应整体乘同一尺度。
        i, c, j, _ = m.rows.T
        p, k = m.pose[i], m.camera[c]
        old = act(m.R[k], act(m.rot[p], m.xyz[j], m.pos[p]), m.t[k])
        new = act(self.R[k], act(self.rot[p], self.xyz[j], self.pos[p]), self.t[k])
        check(np.allclose(scale*old, new, atol=1e-9, rtol=1e-10), "坐标规范改变了原始重投影")
