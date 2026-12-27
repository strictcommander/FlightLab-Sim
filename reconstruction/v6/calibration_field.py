"""只在四路静态背景上更新最后一台相机；前三台是同轮冻结的参考系。

三维关联以原始像素联合优化；只有两视约束的对应使用带畸变导数的
Sampson 误差。共享图像特征的约束成组白化，避免重复计数。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from bundle import project_rows
from rig import Unobservable, _components, _cross, _spectrum, _stats


def _centers(cameras):
    return -np.einsum("nji,nj->ni", cameras[2], cameras[3])


def _seed(fixed, background):
    """投影到 SO(3) 后，以全部参考光心最小化相似变换残差，不指定某一条基线。"""
    src = _centers(background)
    dst = _centers(fixed)
    n = len(dst)
    old_mean, new_mean = src[:n].mean(axis=0), dst.mean(axis=0)
    old, new = src[:n] - old_mean, dst - new_mean
    relative = fixed[2].transpose(0, 2, 1) @ background[2][:n]
    u, s, vt = np.linalg.svd(relative.sum(axis=0))
    if np.linalg.matrix_rank(relative.sum(axis=0)) < 3:
        raise Unobservable("参考机的坐标系对齐不唯一")
    q = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    denom = (old * old).sum()
    if not denom > 0:
        raise Unobservable("背景参考机没有非零基线")
    scale = ((old @ q.T) * new).sum() / denom
    if not scale > 0:
        raise Unobservable("世界系相似变换不存在正尺度")
    center = new_mean + scale * (q @ (src[n] - old_mean))
    rotation = background[2][n] @ q.T
    camera = background[0][n].copy(), background[1][n].copy(), rotation, -rotation @ center
    report = dict(reference_cameras=n, positive_scale=scale, orientation_singular_values=s,
                  orientation_disagreement_deg=np.rad2deg(Rotation.from_matrix(relative @ q.T).magnitude()),
                  center_disagreement=np.linalg.norm(scale * (old @ q.T) - new, axis=1))
    return camera, report


def _bound(k):
    return 4. * k[0, 0] ** 2 / (27. * (k[:2, 2] @ k[:2, 2]))


def _change(camera, delta, unit):
    """左乘旋转、归一化光心、log f 和角点可逆域内的径向参数。"""
    k, d, r, t = camera
    updated = k.copy()
    updated[0, 0] = updated[1, 1] = k[0, 0] * np.exp(delta[6])
    coeff = d.copy()
    coeff[0] = _bound(updated) * np.expm1(np.log1p(d[0] / _bound(k)) + delta[7])
    center = -r.T @ t + unit * delta[3:6]
    rotation = Rotation.from_rotvec(delta[:3]).as_matrix() @ r
    return updated, coeff, rotation, -rotation @ center


def _target_jacobian(camera, local, projection, intrinsic, unit):
    k, d, r, _ = camera
    # 焦距增量也会改变以角点定义的径向参数界限。
    angular = np.cross(local[:, None, :], projection)
    center = -unit * (projection @ r)
    focal = intrinsic[:, :, 0] + 2. * d[0] * intrinsic[:, :, 1]
    radial = (_bound(k) + d[0]) * intrinsic[:, :, 1]
    return np.concatenate((angular, center, focal[:, :, None], radial[:, :, None]), axis=2)


def _student(sse, dimensions, sigma, balance):
    # 统一使用两自由度的 Student t；所有候选都参与，误配有界影响。
    denom = 2. * sigma ** 2
    factor = balance * (2. + dimensions) * sigma ** 2
    return .5 * np.sum(factor * np.log1p(sse / denom)), factor / (denom + sse)


class _Rays:
    """原始像点各自独立；同一特征对多条极线约束的误差相关。"""

    def __init__(self, fixed, extra, rays, shape, omit):
        self.rays = rays
        edges, record = {}, []
        for i, pair in extra.items():
            use = ~pair["held"]
            idx = pair["ids"][use]
            edges[i, 3] = idx
            for (a, b), src, tgt in zip(idx, pair["source"][use], pair["target"][use]):
                record.append((i, int(a), int(b), src, tgt))
        roots = _components(edges)
        self.blocks = []
        if not record:
            self.i = np.empty(0, int)
            self.groups = np.empty(0, int)
            self.sizes = np.empty(0, int)
            return
        group = np.asarray([roots[i, a] for i, a, _, _, _ in record])
        _, label = np.unique(group, axis=0, return_inverse=True)
        if omit is not None:
            # 同一特征连通组不得横跨敏感性检查的两个分区。
            pixel = np.array([row[4] for row in record])
            blocked = np.unique(label[_quadrants(pixel, shape) == omit])
            record = [entry for entry, keep in zip(record, ~np.isin(label, blocked)) if keep]
            label = label[~np.isin(label, blocked)]
        _, self.groups, self.sizes = np.unique(label, return_inverse=True, return_counts=True)
        self.i = np.array([row[0] for row in record], int)
        if not len(self.i):
            return
        self.target = np.asarray([row[4] for row in record])
        source = np.asarray([row[3] for row in record])
        self.center = _centers(fixed)[self.i]
        self.direction = np.empty((len(record), 3))
        self.deriv = np.empty((len(record), 3, 2))
        for i in np.unique(self.i):
            selection = self.i == i
            ray, derivative = rays(source[selection], fixed[0][i], fixed[1][i])
            self.direction[selection] = ray @ fixed[2][i]
            self.deriv[selection] = fixed[2][i].T[:, :2] @ derivative
        feature = np.asarray([e[:3] for e in record], int)
        for width in np.unique(self.sizes[self.sizes > 1]):
            rows = np.stack([np.flatnonzero(self.groups == g) for g in np.flatnonzero(self.sizes == width)])
            keys = feature[rows]
            shared = keys[:, :, None, :] == keys[:, None, :, :]
            self.blocks.append((rows, shared[:, :, :, :2].all(axis=3), shared[:, :, :, 2]))

    def residual(self, camera, *, details=False):
        if not len(self.i):
            return np.empty(0) if not details else (np.empty(0), np.empty(0, bool))
        k, d, r, t = camera
        y, dy = self.rays(self.target, k, d)
        # 基线取单位方向，一对相机对沿线距离不产生虚假信息。
        baseline = self.center @ r.T + t
        length = np.linalg.norm(baseline, axis=1)
        if np.any(length == 0.):
            raise Unobservable("重合光心没有可定义的极线")
        baseline /= length[:, None]
        x = self.direction @ r.T
        line = np.cross(baseline, x)
        value = (y * line).sum(axis=1)
        a = np.einsum("ni,nij->nj", np.cross(y, baseline) @ r, self.deriv)
        b = np.einsum("ni,nij->nj", line[:, :2], dy)
        denom2 = (a * a + b * b).sum(axis=1)
        if np.any(denom2 <= 0):
            raise Unobservable("存在退化极线，像素误差传播不确定")
        result = value / np.sqrt(denom2)
        for rows, left, right in self.blocks:
            da, db = a[rows], b[rows]
            cov = left * (da @ da.transpose(0, 2, 1)) + right * (db @ db.transpose(0, 2, 1))
            result[rows] = np.linalg.solve(np.linalg.cholesky(cov), value[rows, None])[:, :, 0]
        if not details:
            return result
        # 两条视线最近点的正深度仅作独立诊断，不据此删除任何观测。
        xx, yy, xy = (x*x).sum(axis=1), (y*y).sum(axis=1), (x*y).sum(axis=1)
        bx, by = (baseline*x).sum(axis=1), (baseline*y).sum(axis=1)
        positive = (xx * yy > xy ** 2) & (xy * by > yy * bx) & (xx * by > xy * bx)
        return result, positive

    def linearize(self, camera, unit, sigma, derivatives):
        residual = self.residual(camera)
        sse = np.bincount(self.groups, residual ** 2, minlength=len(self.sizes))
        cost, weight = _student(sse, self.sizes, sigma, self.balance)
        if not derivatives:
            return cost
        # 对含相关白化矩阵的完整残差作对称差分，避免忽略基线及畸变对标准化项的影响。
        jac = np.empty((len(residual), 8))
        eps = np.cbrt(np.finfo(float).eps)
        for j, delta in enumerate(np.eye(8) * eps):
            hi = self.residual(_change(camera, delta, unit))
            lo = self.residual(_change(camera, -delta, unit))
            jac[:, j] = (hi - lo) / (2. * eps)
        w = np.sqrt(weight[self.groups])
        return cost, residual * w, jac * w[:, None]


def _quadrants(uv, shape):
    return 2 * (uv[:, 1] >= shape[0] / 2.) + (uv[:, 0] >= shape[1] / 2.)


class _Anchors:
    """每个已编号静态点只有一个未知世界坐标，所有参考机和目标机的像点都是观测。"""

    def __init__(self, fixed, reference, tracks, shape, omit):
        select = np.ones(len(tracks["point_id"]), bool) if omit is None else _quadrants(tracks["uv"], shape) != omit
        ids = tracks["point_id"][select]
        if not len(ids):
            raise Unobservable("没有可确定基线距离的静态点")
        lookup = {int(p): i for i, p in enumerate(ids)}
        keep = np.isin(reference["point_id"], ids)
        self.index = np.array([lookup[int(p)] for p in reference["point_id"][keep]], int)
        self.source = reference["uv"][keep]
        self.target = tracks["uv"][select]
        self.initial = tracks["xyz"][select].copy()
        self.source_id = reference["camera_id"][keep]
        self.fixed = tuple(value[self.source_id] for value in fixed)
        self.sizes = np.bincount(self.index, minlength=len(ids))
        if np.any(self.sizes < 2):
            raise Unobservable("静态空间点缺少独立参考视线")

    def linearize(self, camera, xyz, unit, sigma, derivatives):
        k, d, r, t = self.fixed
        source = np.einsum("nij,nj->ni", r, xyz[self.index]) + t
        kt, dt, rt, tt = camera
        target = xyz @ rt.T + tt
        # 保证所有观测在前方，且位于一阶径向模型的正向单调分支。
        if (np.any(source[:, 2] <= 0) or np.any(target[:, 2] <= 0) or
                np.any(source[:, 2] ** 2 + 3. * d[:, 0] * (source[:, :2] ** 2).sum(axis=1) <= 0) or
                np.any(target[:, 2] ** 2 + 3. * dt[0] * (target[:, :2] ** 2).sum(axis=1) <= 0)):
            if derivatives:
                raise Unobservable("存在不满足正深度或畸变可逆性的静态对应")
            return np.inf
        src, ds, _ = project_rows(source, k, d, True)
        dst, dtj, di = project_rows(target, kt[None], dt[None], True)
        es, et = src - self.source, dst - self.target
        sse = (et * et).sum(axis=1) + np.bincount(self.index, (es * es).sum(axis=1), minlength=len(xyz))
        cost, weight = _student(sse, 2. * self.sizes - 1., sigma, self.balance)
        if not derivatives:
            return cost
        # 每个三维点只消去三个未知量。保留全部源像素，不将第一阶段的三维点当作无噪声真值。
        ps = (ds @ r) * np.sqrt(weight[self.index, None, None])
        pt = (dtj @ rt) * np.sqrt(weight[:, None, None])
        jc = _target_jacobian(camera, target, dtj, di, unit) * np.sqrt(weight[:, None, None])
        es *= np.sqrt(weight[self.index, None])
        et *= np.sqrt(weight[:, None])
        h = pt.transpose(0, 2, 1) @ pt
        g = np.einsum("nji,nj->ni", pt, et)
        np.add.at(h, self.index, ps.transpose(0, 2, 1) @ ps)
        np.add.at(g, self.index, np.einsum("nji,nj->ni", ps, es))
        cross = pt.transpose(0, 2, 1) @ jc
        return cost, h, g, cross, jc, et, ps, pt


def _balance(anchors, pairs):
    """以均匀抽取来源相机、再抽取独立标量约束的平均预测风险为目标。"""
    # 同一空间点的约束维数为像素标量总数减三。平均分摊到提供它的参考机位。
    source = anchors.source_id
    point = anchors.index
    dimensions = 2. * anchors.sizes - 1.
    allocation = dimensions[point] / anchors.sizes[point]
    budget = np.bincount(source, allocation, minlength=3) + np.bincount(pairs.i, minlength=3)
    active = budget > 0.
    weights = np.zeros_like(budget)
    weights[active] = budget.sum() / (active.sum() * budget[active])
    a = np.bincount(point, weights[source]) / anchors.sizes
    b = np.bincount(pairs.groups, weights[pairs.i]) / pairs.sizes
    # 连通组共享误差，按涉及的来源平均风险。Kish 有效样本量仅修正协方差的整体尺度。
    total = dimensions.sum() + pairs.sizes.sum()
    effective = total ** 2 / (dimensions @ (a*a) + pairs.sizes @ (b*b))
    anchors.balance = a * (effective / total)
    pairs.balance = b * (effective / total)
    return dict(source_scalar_allocation=budget, relative_source_weights=weights,
                scalar_equations=total, effective_equations=effective,
                method="按来源机位等权的平均几何预测风险；所有关联组保留，未按误差筛点")


def _normal(anchors, rays, camera, xyz, unit, sigma):
    a, h, g, cross, jc, et, ps, pt = anchors.linearize(camera, xyz, unit, sigma, True)
    b, er, jr = rays.linearize(camera, unit, sigma, True)
    jf = jc.reshape(-1, 8)
    d = jf.T @ jf + jr.T @ jr
    v = jf.T @ et.ravel() + jr.T @ er
    return a+b, (h, g, cross, d, v), (ps, pt, jc, jr)


def _step(blocks, damping):
    h, g, cross, d, v = blocks
    a = h + damping * np.eye(3) * h
    z = np.linalg.solve(a, np.concatenate((cross, g[:, :, None]), axis=2))
    flat = cross.reshape(-1, 8).T
    reduced = d + damping * np.diag(np.diag(d)) - flat @ z[:, :, :8].reshape(-1, 8)
    rhs = flat @ z[:, :, 8].ravel() - v
    dc = np.linalg.solve((reduced + reduced.T) / 2., rhs)
    dx = -z[:, :, 8] - z[:, :, :8] @ dc
    return dc, dx


def _profile(anchors, blocks, jacobians):
    # 保留实际投影后的残差列空间，不用加阻尼的正规矩阵判断可辨识性。
    h, _, cross, _, _ = blocks
    ps, pt, jc, jr = jacobians
    eliminated = np.linalg.solve(h, cross)
    source = -ps @ eliminated[anchors.index]
    target = jc - pt @ eliminated
    return np.vstack((source.reshape(-1, 8), target.reshape(-1, 8), jr))


def _solve(fixed, reference, tracks, extra, shape, sigma, rays_func, seed, unit, omit=None):
    anchors = _Anchors(fixed, reference, tracks, shape, omit)
    pairs = _Rays(fixed, extra, rays_func, shape, omit)
    balance = _balance(anchors, pairs)
    camera, xyz = seed, anchors.initial
    damping, evaluations = 1.e-3, 0
    history = []
    for _ in range(100):
        cost, blocks, derivatives = _normal(anchors, pairs, camera, xyz, unit, sigma)
        evaluations += 1
        if not history:
            history.append(cost)
        if not np.isfinite(cost):
            raise Unobservable("背景联合目标不为有限数")
        if cost <= np.finfo(float).eps:
            break
        # 试探步同时更新最后机位与全部背景点，只有总代价下降才接受。
        while damping < 1.e12:
            dc, dx = _step(blocks, damping)
            trial = _change(camera, dc, unit)
            value = anchors.linearize(trial, xyz + dx, unit, sigma, False)
            if np.isfinite(value):
                value += pairs.linearize(trial, unit, sigma, False)
            evaluations += 1
            if value < cost:
                camera, xyz = trial, xyz + dx
                damping /= 3.
                history.append(value)
                break
            damping *= 10.
        else:
            raise Unobservable("背景联合优化没有可接受的下降步")
        if cost - value <= 1.e-10 * max(1., cost):
            break
    else:
        raise Unobservable("背景联合优化未收敛")
    cost, blocks, derivatives = _normal(anchors, pairs, camera, xyz, unit, sigma)
    jac = _profile(anchors, blocks, derivatives)
    opt = dict(success=True, evaluations=evaluations+1, cost=cost, history=history, balance=balance,
               optimality=float(max(np.max(np.abs(blocks[1])), np.max(np.abs(blocks[4])))),
               message="固定参考机，联合优化静态点、目标机姿态、焦距和径向畸变")
    return camera, xyz, jac, pairs, opt


def _uncertainty(camera, jac, unit, sigma, fixed):
    info = _spectrum(jac)
    _, s, vt = np.linalg.svd(jac, full_matrices=False)
    if info["rank"] < 8:
        raise Unobservable("消去背景点后，目标机的八个局部方向未全部可辨识")
    inverse = (vt.T / s) * sigma
    k, d, r, t = camera
    center = -r.T @ t
    # 将左乘姿态和世界系光心的局部标准差映射回原有 rotvec、t、f、k1 接口。
    jacobian = np.zeros((8, 8))
    eps = np.cbrt(np.finfo(float).eps)
    for i, delta in enumerate(eps * np.eye(3)):
        p = Rotation.from_matrix(Rotation.from_rotvec(delta).as_matrix() @ r).as_rotvec()
        m = Rotation.from_matrix(Rotation.from_rotvec(-delta).as_matrix() @ r).as_rotvec()
        jacobian[:3, i] = (p - m) / (2. * eps)
    jacobian[3:6, :3] = -_cross(t)
    jacobian[3:6, 3:6] = -unit * r
    jacobian[6, 6] = k[0, 0]
    jacobian[7, 6] = 2. * d[0]
    jacobian[7, 7] = _bound(k) + d[0]
    info.update(local_std_rotvec_t_f_k1=np.linalg.norm(jacobian @ inverse, axis=1),
                rotation_std_deg=np.rad2deg(np.linalg.norm(inverse[:3])),
                center_std_over_reference_rms=np.linalg.norm(inverse[3:6]),
                baseline_relative_std=[], relative_length_unit=unit,
                assumption="固定前三机和对应关系，静态点已消元；局部灵敏度不含系统偏差或误配，不代表实测精度")
    for src in _centers(fixed):
        ray = center - src
        info["baseline_relative_std"].append(unit * np.linalg.norm(ray @ inverse[3:6]) / (ray @ ray))
    return info


def _geometry(camera, fixed, extra, rays_func, shape, sigma, unit):
    """单对机位的沿线距离严格不可见，只在剩余七维空间判秩。"""
    c = -camera[2].T @ camera[3]
    result = {}
    for i, item in extra.items():
        pair = _Rays(fixed, {i: item}, rays_func, shape, None)
        if not len(pair.i):
            result[f"c{i}_c3"] = {"count": 0}
            continue
        pair.balance = np.ones(len(pair.sizes))
        _, _, matrix = pair.linearize(camera, unit, sigma, True)
        _, positive = pair.residual(camera, details=True)
        direction = c - _centers(fixed)[i]
        null = np.zeros(8)
        null[3:6] = direction / np.linalg.norm(direction)
        basis = np.linalg.svd(null[None], full_matrices=True)[2][1:].T
        test = matrix @ basis
        result[f"c{i}_c3"] = dict(count=len(matrix), positive_depth=int(positive.sum()),
                                      baseline_distance="unobservable", angular_intrinsic=_spectrum(test),
                                      relative_null_residual=np.linalg.norm(matrix @ null) / np.linalg.norm(matrix))
    return result


def estimate(fixed, background, reference, tracks, extra, shape, sigma, rays_func, *, stability=True):
    """只使用训练分区，结果冻结后由调用方另行核验原始留出观测。"""
    centers = _centers(fixed)
    unit = np.sqrt(np.mean(np.sum((centers - centers.mean(axis=0)) ** 2, axis=1)))
    if not unit > 0 or not sigma > 0:
        raise Unobservable("参考基线或像素尺度不为正")
    seed, alignment = _seed(fixed, background)
    if not np.array_equal(seed[0][:2, 2], (np.asarray(shape[::-1]) - 1.) / 2.):
        raise ValueError("目标相机的主点不符合中心模型")
    if np.any(seed[1][1:] != 0) or seed[0][0, 0] != seed[0][1, 1]:
        raise ValueError("目标机需使用等焦距和一阶径向畸变")
    for k, d in zip((*fixed[0], seed[0]), (*fixed[1], seed[1])):
        if not k[0, 0] > 0 or not d[0] > -_bound(k):
            raise Unobservable("传感器角点超出径向单调分支")
    model, xyz, jac, pairs, optimization = _solve(
        fixed, reference, tracks, extra, shape, sigma, rays_func, seed, unit)
    uncertainty = _uncertainty(model, jac, unit, sigma, fixed)
    groups = []
    def predictions(camera):
        k, d, r, t = camera
        return project_rows(tracks["xyz"] @ r.T + t, k[None], d[None])
    if stability:
        # 只作训练区块影响诊断，所有试验从同一初始状态开始，不挑选区域解。
        for quadrant in range(4):
            try:
                candidate, _, a, _, _ = _solve(fixed, reference, tracks, extra, shape,
                                                sigma, rays_func, seed, unit, omit=quadrant)
                change = predictions(candidate) - predictions(model)
                spectrum = _spectrum(a)
                groups.append(dict(quadrant=quadrant, converged=True, focal_px=candidate[0][0, 0],
                                   k1=candidate[1][0], projection_change_px=_stats(np.linalg.norm(change, axis=1)),
                                   retained_scalar_residuals=len(a), jacobian=spectrum))
            except (Unobservable, np.linalg.LinAlgError) as exc:
                groups.append(dict(quadrant=quadrant, converged=False, reason=str(exc)))
    diagnostics = dict(optimization=optimization, uncertainty=uncertainty, stability=groups,
                       stability_scope="按目标像点分区，跨区共享特征整组移除。仅为训练影响检查，不是独立验证。",
                       seed_alignment=alignment, source_pair_geometry=_geometry(
                           model, fixed, extra, rays_func, shape, sigma, unit),
                       grouped_errors=dict(observations=len(pairs.i), components=len(pairs.sizes),
                                           correlated_components=int(np.sum(pairs.sizes > 1))))
    return seed, model, xyz, diagnostics
