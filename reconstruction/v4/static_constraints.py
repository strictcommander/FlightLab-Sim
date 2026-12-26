"""同轮静态背景对刚体联合优化的相机约束。

背景点处于世界系，不随物体运动。与运动点共用 bundle.solve 的逐点 Schur 补，
使每次 LM 试探都在同一阻尼、同一活动相机切空间内进行。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import brentq


def _indices(values):
    if isinstance(values, (int, np.integer)):
        values = range(int(values))
    a = np.asarray(list(values))
    if (a.ndim != 1 or a.size < 2 or not np.issubdtype(a.dtype, np.integer)
            or a.min() < 0 or len(np.unique(a)) != len(a)):
        raise ValueError("至少需要两个不同的非负活动相机编号")
    return tuple(map(int, a))


def _bearing(uv, k, d):
    """在包含光轴的单调分支解 rd=r(1+k1*r²+k2*r⁴)，遇到转折点即报告不可逆。"""
    xy = (uv - k[:2, 2]) / k[0, 0]
    rd = np.linalg.norm(xy, axis=1)
    a, b = d[:2]
    def radial(r):
        return r * (1. + r * r * (a + b * r * r))
    critical = [float(z.real) for z in np.roots([5.*b, 3.*a, 1.]) if z.imag == 0. and z.real > 0.]
    if critical:
        upper = np.sqrt(min(critical))
        if radial(upper) <= rd.max():
            raise ValueError("原像点在径向模型的单调分支以外")
    else:
        upper = max(1., rd.max())
        while radial(upper) < rd.max():
            upper *= 2.
    radii = np.array([brentq(lambda r: radial(r) - value, 0., upper,
                             xtol=np.finfo(float).tiny, rtol=4. * np.finfo(float).eps) for value in rd])
    xy *= np.divide(radii, rd, out=np.ones_like(rd), where=rd > 0.)[:, None]
    return np.column_stack((xy, np.ones(len(xy))))


def _summary(errors):
    e = np.linalg.norm(errors, axis=1)
    return dict(n=len(e), median_px=float(np.median(e)), p90_px=float(np.percentile(e, 90)),
                rms_px=float(np.sqrt(np.mean(e ** 2))), max_px=float(e.max()))


@dataclass
class StaticConstraints:
    """xyz 是源标定世界系中的初始点。源参考基线长为一，无绝对长度单位。"""

    source_rig: dict
    baseline_pair: tuple
    active_cameras: tuple
    xyz: np.ndarray
    source_point_id: np.ndarray
    point_id: np.ndarray
    camera_id: np.ndarray
    feature_id: np.ndarray
    uv: np.ndarray
    source_count: int
    appended: int

    def _mapping(self, rig):
        n = len(rig["R"])
        ids = self.active_cameras
        # 未压缩的相机数组沿用原机号。紧凑子数组按请求顺序排列。
        if n == len(ids) and n != len(self.source_rig["R"]):
            return {c: i for i, c in enumerate(ids)}
        if n > max(ids):
            return {c: c for c in ids}
        raise ValueError("动态相机阵列与静态约束的活动机位不一致")

    def _data(self, rig):
        mapping = self._mapping(rig)
        ci = np.empty_like(self.camera_id)
        for c, i in mapping.items():
            ci[self.camera_id == c] = i
        return np.zeros_like(ci), ci, self.point_id, self.uv

    def _state(self, rig, sx):
        # 固定一个虚拟姿态为单位变换，静态点导数直接落在世界坐标和相机参数上。
        if sx.shape != self.xyz.shape or not np.isfinite(sx).all():
            raise ValueError("背景三维点的形状或数值无效")
        return rig, sx, np.eye(3)[None], np.zeros((1, 3))

    def initial(self, rig):
        """用当前活动机位进入动态世界系，允许选择不含首机的任意相机对。"""
        from bundle import camera_rows, project_rows
        mapping = self._mapping(rig)
        data = self._data(rig)
        _, ci, pi, uv = data
        if len(mapping) == len(self.source_rig["R"]) and all(
                np.array_equal(rig[k][i], self.source_rig[k][c])
                for k in self.source_rig for c, i in mapping.items()):
            sx = self.xyz.copy()
        else:
            # 独立双机和不同尺度的联合解均仅依靠当前活动相机重新交会原始视线。
            origins = np.empty((len(ci), 3))
            rays = np.empty_like(origins)
            for i in mapping.values():
                subset = ci == i
                k, d, r, t = (rig[name][i] for name in ("K", "dist", "R", "t"))
                if np.any(d[2:] != 0) or k[0, 0] != k[1, 1] or k[0, 0] <= 0:
                    raise ValueError("当前镜头模型不符合联合求解的等焦距径向成像定义")
                norm = _bearing(uv[subset], k, d)
                check = project_rows(norm, k[None], d[None])
                if not np.allclose(check, uv[subset], rtol=0., atol=np.sqrt(np.finfo(float).eps) * k[0, 0]):
                    raise ValueError("原始像点无法无歧义地反解为视线")
                origins[subset] = -r.T @ t
                rays[subset] = norm @ r
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            projector = np.eye(3) - rays[:, :, None] * rays[:, None, :]
            h = np.zeros((len(self.xyz), 3, 3))
            rhs = np.zeros_like(self.xyz)
            np.add.at(h, pi, projector)
            np.add.at(rhs, pi, np.einsum("nij,nj->ni", projector, origins))
            if np.any(np.linalg.matrix_rank(h) < 3):
                raise ValueError("静态对应的交会几何退化，不可跨系")
            sx = np.linalg.solve(h, rhs[:, :, None])[:, :, 0]
        _, _, v = camera_rows(*self._state(rig, sx), *data[:3])
        if np.any(v[:, 2] <= 0):
            raise ValueError("静态对应在当前坐标系下有非正深度，不可跨系")
        return sx

    def loss(self, rig, sx, scale):
        """同一 Cauchy 代价，试探点到相机背面时由联合优化拒绝该步。"""
        from bundle import loss
        return loss(self._state(rig, sx), self._data(rig), scale)

    def augment(self, blocks, rig, sx, idx, nframes, scale):
        """合并固定背景和运动点的法方程，不改输入；solve 返回的 dx 末段为背景点步长。"""
        from bundle import normal
        h, g, c, d, v = blocks
        idx = np.asarray(idx)
        if not np.issubdtype(idx.dtype, np.integer) or idx.ndim != 1 or d.shape != (len(idx), len(idx)):
            raise ValueError("活动参数编号与动态法方程不一致")
        offset = 6 * int(nframes)
        cols = np.flatnonzero(idx >= offset)
        local = idx[cols] - offset
        if not np.isin(local // 9, list(self._mapping(rig).values())).all():
            raise ValueError("动态法方程启用了本静态分区以外的相机")
        # 静态点没有物体姿态导数。虚拟姿态占六列，全部固定；相机列顺序与原实现一致。
        sh, sg, sc, sd, sv = normal(self._state(rig, sx), self._data(rig), scale, local + 6)
        gather = sparse.csr_matrix((np.ones(len(cols)), (np.arange(len(cols)), cols)),
                                   shape=(len(cols), len(idx)))
        # 两组独立三维点的 H 为块对角。合并后调用一次原 solve，恰好等价于逐组
        # 消去带阻尼的点块并将两个 Schur 补相加；相机对角阻尼也只计入一次。
        return (np.concatenate((h, sh)), np.concatenate((g, sg)),
                sparse.vstack((c, sc @ gather), format="csr"),
                (d + gather.T @ sd @ gather).tocsc(), v + gather.T @ sv)

    def report(self, rig, sx, scale):
        """初末各调用一次。统计固定的同一组原始观测，不按重投影误差再筛选。"""
        from bundle import reprojection
        err, z = reprojection(*self._state(rig, sx), *self._data(rig))
        if np.any(z <= 0) or not np.isfinite(err).all():
            raise ValueError("背景报告存在不可投影点")
        result = _summary(err)
        result.update(points=len(self.xyz), observations=len(err), active_cameras=list(self.active_cameras),
                      baseline_pair=list(self.baseline_pair), source_points=self.source_count,
                      appended_observations=self.appended, source_frame="Xc=R@Xw+t，源参考基线归一化为一，非米制",
                      per_camera={str(i): _summary(err[self.camera_id == i]) for i in self.active_cameras},
                      scale_px=float(scale), loss=self.loss(rig, sx, scale), min_depth=float(z.min()))
        return result


def load(rig_dir, active_cameras):
    """加载当轮 rig 的训练像点。支持独立参考目录、全机关联目录和独立留机目录。

    索引从零开始。传整数 n 等同于 range(n)。原始特征和空间点编号同时保留，
    用于检查观测的身份与分区。最后相机仅在显式激活时读取其训练对应。
    """
    root = Path(rig_dir)
    active = _indices(active_cameras)
    reference = root / "reference" / "rig.npz"
    path = root / "rig.npz"
    if reference.is_file():
        with np.load(reference, allow_pickle=False) as z:
            if max(active) < len(z["R"]):
                path = reference
    with np.load(path, allow_pickle=False) as z:
        source = {k: z[k] for k in ("K", "dist", "R", "t")}
        baseline = tuple(map(int, z["baseline_pair"]))
        xyz = np.asarray(z["X"], float)
        pi, ci, fi = (np.asarray(z[k], int) for k in ("point_id", "camera_id", "feature_id"))
        uv = np.asarray(z["uv"], float)
    count = len(source["R"])
    if max(active) >= count or len(baseline) != 2 or min(baseline) < 0 or max(baseline) >= count:
        raise ValueError("静态标定不包含请求的机位或基线")
    appended = 0
    if count-1 in active and count-1 not in ci:
        # 留机背景定位使用的二维点与参考三维点共享编号；原留出集始终不进求解。
        with np.load(root / "last_camera.npz", allow_pickle=False) as z:
            training = ~z["held_out"]
            extra = z["point_id"][training]
            pi = np.r_[pi, extra]
            ci = np.r_[ci, np.full(len(extra), count-1, int)]
            fi = np.r_[fi, z["feature_id"][training]]
            uv = np.vstack((uv, z["uv"][training]))
            appended = len(extra)
    if (pi.shape != ci.shape or ci.shape != fi.shape or uv.shape != (len(pi), 2)
            or np.any(pi < 0) or np.any(pi >= len(xyz)) or np.any(ci < 0) or np.any(ci >= count)
            or not np.isfinite(uv).all() or not np.isfinite(xyz).all()):
        raise ValueError("静态像点或三维点记录无效")
    for ids in (pi, fi):
        if len(np.unique(np.column_stack((ci, ids)), axis=0)) != len(pi):
            raise ValueError("一幅图中存在不唯一的背景点或特征编号")
    # 子阵列只含在至少两台活动相机内有观测的空间点。单视线无法给相机增加几何约束。
    requested = np.isin(ci, active)
    views = np.bincount(pi[requested], minlength=len(xyz))
    use = requested & (views[pi] >= 2)
    keep, local = np.unique(pi[use], return_inverse=True)
    if set(map(int, ci[use])) != set(active):
        raise ValueError("部分活动相机没有可跨机交会的静态对应")
    if appended:
        appended = int(use[-appended:].sum())
    return StaticConstraints(source, baseline, active, xyz[keep].copy(), keep,
                             local, ci[use], fi[use], uv[use], len(xyz), appended)
