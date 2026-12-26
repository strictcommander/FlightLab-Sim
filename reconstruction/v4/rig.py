"""仅从多路自动背景估计相机与相对尺度静态点云。

像素 (0,0) 是左上角像素中心。世界系取首台相机，X_c = R @ X_w + t。
尺度由初始化基线定义，不表示米。像素正方向为右、下，相机正 Z 朝前。
相机模型为方形像素、零斜切、光轴穿过图像中心，焦距与一阶径向畸变各机独立。
背景保留集按匹配连通分量划分，不用于估计几何、模型参数或挑选初始化。
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

_SEED = 271828
# 二维标准正态误差半径的 95% 分位，用于软损失和观测诊断。
_RADIUS = np.sqrt(-2 * np.log(0.05))


def _stats(v):
    v = np.asarray(v, float)
    good = v[np.isfinite(v)]
    if not len(good):
        return dict(n=0, invalid=int(v.size))
    return dict(n=int(good.size), invalid=int(v.size - good.size),
                median=float(np.median(good)), p90=float(np.percentile(good, 90)),
                rms=float(np.sqrt(np.mean(good * good))), max=float(good.max()))


def _save_json(path, obj):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    with path.open("x", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, allow_nan=False, indent=2, default=convert)
        fh.write("\n")


def _features(im, max_side, max_features):
    if im.ndim != 2 or im.dtype != np.uint8:
        raise ValueError("背景须为原始分辨率的单通道 uint8 图像")
    h, w = im.shape
    factor = min(1., max_side / max(h, w))
    small = cv2.resize(im, (round(w * factor), round(h * factor)), interpolation=cv2.INTER_AREA)
    kp, descriptors = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=.012).detectAndCompute(small, None)
    if not kp:
        return np.empty((0, 2)), np.empty((0, 128), np.float32)
    xy = np.asarray([p.pt for p in kp], float)
    xy = (xy + 0.5) * (np.array([w, h]) / small.shape[::-1]) - 0.5
    # RootSIFT 的欧氏距离等价于对归一化直方图使用 Hellinger 距离。
    d = np.sqrt(descriptors / np.maximum(1., descriptors.sum(axis=1, keepdims=True)))
    return xy, d


def _mutual(d1, d2, ratio):
    if min(len(d1), len(d2)) < 2:
        return np.empty((0, 2), np.int64)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def candidates(a, b):
        return {p.queryIdx: p.trainIdx for p, q in matcher.knnMatch(a, b, k=2)
                if p.distance < ratio * q.distance}
    ab, ba = candidates(d1, d2), candidates(d2, d1)
    return np.array([(i, j) for i, j in ab.items() if ba.get(j) == i], np.int64).reshape(-1, 2)


def _components(edges):
    parent = {}
    def find(key):
        node = key
        while parent.setdefault(node, node) != node:
            node = parent[node]
        while parent[key] != key:
            nxt = parent[key]
            parent[key] = node
            key = nxt
        return node
    for (i, j), pairs in edges.items():
        for a, b in pairs:
            x, y = find((i, int(a))), find((j, int(b)))
            if x != y:
                parent[max(x, y)] = min(x, y)
    return {k: find(k) for k in parent}



def _affine_features(im, max_side, max_features):
    import pycolmap as pc
    h, w = im.shape
    scale = min(1., max_side / max(h, w))
    small = cv2.resize(im, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    options = pc.FeatureExtractionOptions()
    options.use_gpu = False
    options.num_threads = 1
    options.max_image_size = max_side
    options.sift.estimate_affine_shape = True
    options.sift.first_octave = 0
    options.sift.peak_threshold = .002
    options.sift.max_num_features = max_features
    options.sift.max_num_orientations = 1
    extractor = pc.FeatureExtractor.create(options, pc.Device.cpu)
    kp, d = extractor.extract_from_uint8_array(np.ascontiguousarray(small))
    xy = np.array([(p.x - .5, p.y - .5) for p in kp], dtype=float).reshape(-1, 2)
    xy = (xy + .5) * (np.array([w, h]) / small.shape[::-1]) - .5
    return xy, np.asarray(d.data, np.float32)


def _merge_features(observations, affine, ratio, last_only=False):
    # 两类描述子只在同一提取器内部做双向匹配。保留原图亚像素坐标。
    points = [np.vstack((a[0], b[0])) for a, b in zip(observations, affine)]
    edges = {}
    for i, a in enumerate(observations):
        for j, b in enumerate(observations):
            if i >= j or (last_only and j != len(observations) - 1):
                continue
            e1 = _mutual(a[1], b[1], ratio)
            e2 = _mutual(affine[i][1], affine[j][1], ratio)
            edges[i, j] = np.vstack((e1, e2 + [len(a[0]), len(b[0])]))
    return points, edges


def _group_edges(features, edges, sigma):
    from scipy.spatial import cKDTree
    # 在同一路，将特征提取器给出的重复像点统一编号。只选实际观测的中心代表。
    compact, remap = [], []
    for index, xy in enumerate(features):
        nearby = cKDTree(xy).query_pairs(sigma, output_type="ndarray")
        node = _components({(index, index): nearby})
        groups = np.asarray([node.get((index, k), (index, k))[1] for k in range(len(xy))], int)
        original, mapped = np.unique(groups, return_inverse=True)
        compact.append(xy[original])
        remap.append(mapped)
    pairs = {}
    for (i, j), ids in edges.items():
        pair = np.unique(np.column_stack((remap[i][ids[:, 0]], remap[j][ids[:, 1]])), axis=0)
        pairs[i, j] = pair
    return compact, pairs


def _partition(edges):
    roots = _components(edges)
    groups = sorted(set(roots.values()))
    rng = np.random.default_rng(_SEED)
    withheld = {groups[k] for k in rng.permutation(len(groups))[:len(groups) // 5]}
    return {(i, j): np.asarray([roots[i, int(a)] in withheld for a, _ in pairs], bool)
            for (i, j), pairs in edges.items()}


def _hom(p):
    return np.column_stack((p, np.ones(len(p))))


def _sampson(f, a, b):
    x, y = _hom(a), _hom(b)
    fx, fty = x @ f.T, y @ f
    den = np.sum(fx[:, :2] ** 2 + fty[:, :2] ** 2, axis=1)
    return np.abs(np.sum(y * fx, axis=1)) / np.sqrt(np.maximum(den, np.finfo(float).tiny))


def _gric(sq_error, noise, dim, params):
    # 几何鲁棒信息准则。每对影像点有四个标量观测。
    n = len(sq_error)
    return float(np.minimum(sq_error / noise ** 2, 2 * (4 - dim)).sum()
                 + np.log(4.) * dim * n + np.log(4. * n) * params)


def _hom_error(h, a, b):
    # 同名点最优几何改正的一阶近似，同时计入两侧图像的定位噪声。
    u = _hom(a) @ h.T
    valid = np.abs(u[:, 2]) > np.finfo(float).eps
    err = np.full(len(a), np.inf)
    uv = u[valid, :2] / u[valid, 2:]
    j = (h[:2, :2] - uv[:, :, None] * h[2, :2]) / u[valid, 2:, None]
    dv = (uv - b[valid])[:, :, None]
    err[valid] = np.sum(dv * np.linalg.solve(j @ j.transpose(0, 2, 1) + np.eye(2), dv), axis=(1, 2))
    return err


def _geometry(features, edges, hold, sigma, out, report):
    arrays, fundamental, accepted = {}, {}, {}
    for (i, j), indices in edges.items():
        tag = f"c{i}_c{j}"
        pair = report["pairs"][tag] = {"tentative": len(indices), "held_out": int(hold[i, j].sum())}
        a = features[i][indices[:, 0]]
        b = features[j][indices[:, 1]]
        train = ~hold[i, j]
        arrays[tag + "_ids"] = indices
        arrays[tag + "_xyxy"] = np.column_stack((a, b))
        arrays[tag + "_held_out"] = hold[i, j]
        x, y = a[train], b[train]
        if len(x) < 8:
            pair["reason"] = "训练匹配不足八对"
            continue
        f, m = cv2.findFundamentalMat(x, y, cv2.USAC_MAGSAC, _RADIUS * sigma, .999, 20000)
        h, _ = cv2.findHomography(x, y, cv2.USAC_MAGSAC, np.sqrt(2.) * _RADIUS * sigma,
                                  maxIters=20000, confidence=.999)
        if h is not None:
            arrays[tag + "_H"] = h
            pair["gric_H"] = _gric(_hom_error(h, x, y), sigma, 2, 8)
        if f is None or f.shape != (3, 3) or m is None or not np.isfinite(f).all():
            pair["reason"] = "未获得可用的基础矩阵"
            continue
        arrays[tag + "_F"] = f
        m = m.ravel().astype(bool)
        used = np.zeros(len(indices), bool)
        used[train] = m
        arrays[tag + "_F_consensus"] = used
        dist = _sampson(f, a, b)
        arrays[tag + "_sampson_px"] = dist
        pair.update(inliers=int(m.sum()), train_sampson_px=_stats(dist[used]),
                    held_all_sampson_px=_stats(dist[~train]), gric_F=_gric(dist[train] ** 2, sigma, 3, 7))
        if m.sum() <= 8:
            pair["reason"] = "基础矩阵缺少冗余观测"
            continue
        if pair.get("gric_H", np.inf) <= pair["gric_F"]:
            pair["reason"] = "单应模型更优，平面或近似纯旋转无法独立确定极几何"
            continue
        fundamental[i, j] = f
        accepted[i, j] = indices[used]
    with (out / "pairs.npz").open("xb") as fh:
        np.savez(fh, **arrays)
    return fundamental, accepted


def _cross(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _intrinsics(shapes, f):
    k = np.repeat(np.eye(3)[None], len(f), axis=0)
    k[:, 0, 0] = k[:, 1, 1] = f
    k[:, :2, 2] = (shapes[:, ::-1] - 1) / 2.
    return k


def _spectrum(a):
    sv = np.linalg.svd(a, compute_uv=False)
    valid = len(sv) and sv[0] > 0
    rank = int(np.sum(sv > sv[0] * max(a.shape) * np.finfo(float).eps)) if valid else 0
    return {"rank": rank, "columns": a.shape[1], "singular_values": sv,
            "condition": float(sv[0] / sv[-1]) if rank == a.shape[1] else None}


class Unobservable(RuntimeError):
    """存在几何退化，不能报告完整的相机解。"""


def _focals(shapes, fundamental, accepted, report, features, closure):
    # 以图像长边作坐标单位。本质矩阵必须有两个相等的非零奇异值。
    # 归一化 Demazure 方程无须除以极点，避免沿光轴平移时的零分母。
    c = len(shapes)
    scales = shapes.max(axis=1).astype(float)
    norm = _intrinsics(shapes, scales)
    terms = [(i, j, norm[j].T @ f @ norm[i], np.sqrt(len(accepted[i, j])))
             for (i, j), f in fundamental.items()]
    if not terms:
        raise Unobservable("没有可用于自标定的非平面相机对")
    # 两台相机的光轴相交时，单独使用本质矩阵奇异值会出现连续的焦距解。
    # 加入三机旋转闭环，直接利用额外机位的独立约束。
    triangles = [(i, j, k) for i in range(c) for j in range(i+1, c) for k in range(j+1, c)
                 if closure and (i, j) in fundamental and (i, k) in fundamental and (j, k) in fundamental]
    anchors = {}
    for i, j, fn, _ in (terms if triangles else []):
        idx = accepted[i, j]
        u = (features[i][idx[:, 0]] - norm[i, :2, 2]) / scales[i]
        v = (features[j][idx[:, 1]] - norm[j, :2, 2]) / scales[j]
        _, anchors[i, j], _, _, _ = cv2.recoverPose(fn, u, v, np.eye(3), distanceThresh=1.e12)
    def residual(log_f):
        f = np.exp(log_f)
        errors, rotations = [], {}
        for i, j, fn, weight in terms:
            e = fn * np.array([f[j], f[j], 1.])[:, None] * np.array([f[i], f[i], 1.])
            e /= np.linalg.norm(e)
            errors.append(weight * (2 * (e @ e.T) @ e - e))
            if triangles:
                a, b, _ = cv2.decomposeEssentialMat(e)
                rotations[i, j] = a if np.sum(anchors[i, j] * (a - b)) >= 0 else b
        for i, j, k in triangles:
            variance = 1. / len(accepted[i, j]) + 1. / len(accepted[j, k]) + 1. / len(accepted[i, k])
            errors.append((rotations[j, k] @ rotations[i, j] - rotations[i, k]) / np.sqrt(2. * variance))
        return np.ravel(errors)
    sol = least_squares(residual, np.zeros(c), method="trf", max_nfev=150)
    diagnostics = _spectrum(sol.jac)
    f = scales * np.exp(sol.x)
    report["essential_constraints"] = dict(diagnostics, cost=sol.cost, success=sol.success,
                             focal_px=f, rotation_triangles=triangles, relative_residual=residual(sol.x).reshape(-1, 9))
    if diagnostics["rank"] < c or not np.isfinite(f).all():
        raise Unobservable("焦距初始化方程缺秩或返回非有限数")
    return _intrinsics(shapes, f)


def _extrinsics(k, fundamental, accepted, features, report):
    count = len(k)
    relative = {}
    for (i, j), indices in accepted.items():
        a = features[i][indices[:, 0]]
        b = features[j][indices[:, 1]]
        u = (a - k[i, :2, 2]) / k[i, 0, 0]
        v = (b - k[j, :2, 2]) / k[j, 0, 0]
        e = k[j].T @ fundamental[i, j] @ k[i]
        sing = np.linalg.svd(e, compute_uv=False)
        n, r, t, mask, _ = cv2.recoverPose(e, u, v, np.eye(3), distanceThresh=1.e12)
        diag = report["pairs"][f"c{i}_c{j}"]
        diag.update(essential_singular_values=sing, cheirality_count=n,
                    R_i_to_j=r, t_i_to_j=t.ravel())
        if 2 * n <= len(indices):
            diag["reason"] = "正深度不能给出严格多数的相对姿态"
            continue
        relative[i, j] = r, t.ravel(), np.sqrt(n)
    # 从最大支持生成树起步，再对所有闭环进行旋转平均。
    rot = {0: np.eye(3)}
    order = sorted(relative, key=lambda ij: -relative[ij][2])
    while len(rot) < count:
        for i, j in order:
            r = relative[i, j][0]
            if i in rot and j not in rot:
                rot[j] = r @ rot[i]
                break
            if i not in rot and j in rot:
                rot[i] = r.T @ rot[j]
                break
        else:
            raise Unobservable("通过正深度检验的相机图不连通")
    def unpack(p):
        return np.concatenate((np.eye(3)[None], Rotation.from_rotvec(p.reshape(-1, 3)).as_matrix()))
    def angle_error(p):
        rs = unpack(p)
        return np.concatenate([w * Rotation.from_matrix(rs[j] @ rs[i].T @ r.T).as_rotvec()
                               for (i, j), (r, t, w) in relative.items()])
    base = Rotation.from_matrix(np.stack([rot[i] for i in range(1, count)])).as_rotvec()
    opt = least_squares(angle_error, base.ravel())
    if not opt.success:
        raise Unobservable("相机旋转平均未收敛")
    rs = unpack(opt.x)
    # 从有向基线恢复相机中心。尺度固定为观测最多的一对沿估计方向的投影为一。
    eq, rays = [], {}
    for (i, j), (r, t, w) in relative.items():
        direction = -rs[j].T @ t
        block = np.zeros((3, count, 3))
        block[:, j] = np.eye(3)
        block[:, i] = -np.eye(3)
        d = block[:, 1:].reshape(3, -1)
        eq.append(w * (np.eye(3) - np.outer(direction, direction)) @ d)
        rays[i, j] = direction @ d
    lhs = np.vstack(eq)
    scale_row = rays[order[0]]
    # 线性约束严格消除一个尺度自由度。
    pivot = int(np.argmax(np.abs(scale_row)))
    free = np.arange(len(scale_row)) != pivot
    project = np.eye(len(scale_row))[:, free]
    project[pivot] = -scale_row[free] / scale_row[pivot]
    origin = np.zeros(len(scale_row))
    origin[pivot] = 1. / scale_row[pivot]
    a = lhs @ project
    rhs = -lhs @ origin
    pos, _, rank, _ = np.linalg.lstsq(a, rhs, rcond=None)
    report["translation_system"] = dict(_spectrum(a), initial_scale_pair=order[0])
    if rank < a.shape[1]:
        raise Unobservable("相机基线图存在未确定的相对尺度")
    centers = origin + project @ pos
    for (i, j), ray in rays.items():
        report["pairs"][f"c{i}_c{j}"]["directed_baseline"] = float(ray @ centers)
    if any(ray @ centers <= 0 for ray in rays.values()):
        raise Unobservable("多机有向基线不相容")
    return rs, np.r_[np.zeros(3), centers].reshape(count, 3), {ij: accepted[ij] for ij in relative}


def _landmarks(features, edges, k, r, c, report):
    components = {}
    for node, root in _components(edges).items():
        components.setdefault(root, []).append(node)
    consistent = [track for track in components.values() if len({a for a, _ in track}) == len(track)]
    report["components"] = dict(total=len(components), conflicting=len(components) - len(consistent))
    if not consistent:
        raise Unobservable("无跨机唯一匹配")
    pi = np.repeat(np.arange(len(consistent)), [len(track) for track in consistent])
    ci = np.asarray([a for track in consistent for a, _ in track], int)
    fi = np.asarray([b for track in consistent for a, b in track], int)
    uv = np.asarray([features[a][b] for track in consistent for a, b in track])
    dirs = _hom((uv - k[ci, :2, 2]) / k[ci, 0, 0, None])
    dirs = np.einsum("ni,nij->nj", dirs, r[ci])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    projector = np.eye(3) - dirs[:, :, None] * dirs[:, None, :]
    lhs = np.zeros((len(consistent), 3, 3))
    rhs = np.zeros((len(consistent), 3))
    np.add.at(lhs, pi, projector)
    np.add.at(rhs, pi, np.einsum("nij,nj->ni", projector, c[ci]))
    valid = np.linalg.matrix_rank(lhs) == 3
    points = np.zeros_like(rhs)
    points[valid] = np.linalg.solve(lhs[valid], rhs[valid, :, None])[..., 0]
    depth = np.sum(r[ci, 2] * (points[pi] - c[ci]), axis=1)
    valid[pi[depth <= 0]] = False
    report["components"].update(positive_depth=int(valid.sum()), failed_triangulation=int((~valid).sum()),
                                multiplicity=np.bincount(np.bincount(pi)[valid]))
    if not valid.any():
        raise Unobservable("无正深度可三角化背景点")
    keep = valid[pi]
    return points[valid], (np.cumsum(valid) - 1)[pi[keep]], ci[keep], uv[keep], fi[keep]


def _linearize(state, pi, ci, uv, sigma, jacobian=True, heavy_tail=False):
    r, c, k, distortion, xyz = state
    y = np.einsum("nij,nj->ni", r[ci], xyz[pi] - c[ci])
    if np.any(y[:, 2] <= 0):
        return np.inf, None
    norm = y[:, :2] / y[:, 2:]
    fs = k[ci, 0, 0, None]
    rr = np.sum(norm * norm, axis=1, keepdims=True)
    radial = 1 + distortion[ci, None] * rr
    centered = fs * radial * norm
    error = centered + k[ci, :2, 2] - uv
    scale2 = (_RADIUS * sigma) ** 2
    u = np.sum(error ** 2, axis=1) / scale2
    if heavy_tail:
        # 对跨视图重复纹理导致的长尾误差，采用 Cauchy 代价，保留每个观测。
        soft = 1. + u
        cost = .5 * scale2 * np.log1p(u).sum()
    else:
        soft = np.sqrt(1. + u)
        cost = scale2 * np.sum(u / (1. + soft))
    if not jacobian:
        return cost, error
    # 左乘旋转增量，世界坐标中心平移，焦距采用对数增量。
    dn = np.concatenate((np.broadcast_to(np.eye(2), (len(ci), 2, 2)), -norm[:, :, None]), axis=2)
    dd = radial[:, :, None] * np.eye(2) + 2 * distortion[ci, None, None] * norm[:, :, None] * norm[:, None, :]
    jy = (fs / y[:, 2:])[:, :, None] * (dd @ dn)
    jx = jy @ r[ci]
    jc = np.concatenate((np.cross(y[:, None, :], jy), -jx, centered[:, :, None], (fs * rr * norm)[:, :, None]), axis=2)
    weight = (1. / np.sqrt(soft))[:, None, None]
    return cost, (weight * jc, weight * jx, weight[:, 0] * error)


def _normal(jc, jx, err, pi, ci, n, count, active):
    p = jc.shape[2]
    camera_h = np.zeros((count, p, p))
    point_h = np.zeros((n, 3, 3))
    camera_g = np.zeros((count, p))
    point_g = np.zeros((n, 3))
    np.add.at(camera_h, ci, jc.transpose(0, 2, 1) @ jc)
    np.add.at(point_h, pi, jx.transpose(0, 2, 1) @ jx)
    np.add.at(camera_g, ci, np.einsum("nji,nj->ni", jc, err))
    np.add.at(point_g, pi, np.einsum("nji,nj->ni", jx, err))
    cross = np.zeros((n, 3, count, p))
    # 每个背景点在同一机位最多出现一次，已在建轨时检查。
    cross[pi, :, ci, :] = jx.transpose(0, 2, 1) @ jc
    h = np.zeros((count, p, count, p))
    idx = np.arange(count)
    h[idx, :, idx, :] = camera_h
    h = h.reshape(count * p, count * p)[np.ix_(active, active)]
    return h, point_h, camera_g.ravel()[active], point_g, cross.reshape(n, 3, count * p)[:, :, active]


def _schur(blocks, damping):
    # 每个点仅有三个未知量，使用 Schur 补消元后只需求解小型相机系统。
    h, v, g, b, w = blocks
    v1 = v + damping * np.eye(3) * np.diagonal(v, axis1=1, axis2=2)[:, :, None]
    v_inv = np.linalg.inv(v1)
    t = v_inv @ w
    y = (v_inv @ b[:, :, None])[:, :, 0]
    flat = w.reshape(-1, len(g)).T
    s = h + damping * np.diag(np.diag(h)) - flat @ t.reshape(-1, len(g))
    return (s + s.T) / 2, g - flat @ y.ravel(), t, y


def _update(state, dc, dx):
    r, c, k, distortion, xyz = state
    rk = Rotation.from_rotvec(dc[:, :3]).as_matrix() @ r
    km = k.copy()
    km[:, 0, 0] = km[:, 1, 1] = k[:, 0, 0] * np.exp(dc[:, 6])
    return rk, c + dc[:, 3:6], km, distortion + dc[:, 7], xyz + dx


def _bundle(state, pi, ci, uv, sigma, radial):
    count, n = len(state[0]), len(state[-1])
    active = np.ones((count, 8), bool)
    active[0, :6] = False
    # 固定距离原点最远的相机的最大坐标分量，消除全局尺度自由度。
    anchor, axis = np.unravel_index(np.argmax(np.abs(state[1])), state[1].shape)
    active[anchor, 3 + axis] = False
    active[:, 7] = radial
    active = active.ravel()
    dof = 2 * len(uv) - 3 * n - int(active.sum())
    if dof <= 0:
        raise Unobservable("联合优化的独立约束数不足")
    damping = 1.e-3
    initial_cost, first = _linearize(state, pi, ci, uv, sigma, False, heavy_tail=radial)
    converged = False
    accepted = 0
    for step in range(200):
        cost, jac = _linearize(state, pi, ci, uv, sigma, heavy_tail=radial)
        blocks = _normal(*jac, pi, ci, n, count, active)
        for trial in range(16):
            s, g, t, y = _schur(blocks, damping)
            dc = np.zeros(count * 8)
            dc[active] = np.linalg.solve(s, -g)
            dx = -y - t @ dc[active]
            trial_state = _update(state, dc.reshape(count, 8), dx)
            new_cost, _ = _linearize(trial_state, pi, ci, uv, sigma, False, heavy_tail=radial)
            if np.isfinite(new_cost) and new_cost <= cost:
                state = trial_state
                accepted += 1
                damping /= 3.
                converged = cost - new_cost <= 1.e-9 * max(1., cost)
                break
            damping *= 10.
        else:
            break
        if converged:
            break
    cost, jac = _linearize(state, pi, ci, uv, sigma, heavy_tail=radial)
    blocks = _normal(*jac, pi, ci, n, count, active)
    s, _, _, _ = _schur(blocks, 0.)
    diag = np.sqrt(np.diag(s))
    if not np.all(np.isfinite(diag)) or np.any(diag <= 0):
        raise Unobservable("相机信息矩阵对角元不为正")
    spectrum = _spectrum(s / diag[None, :] / diag[:, None])
    _, residual = _linearize(state, pi, ci, uv, sigma, False, heavy_tail=radial)
    diagnostics = dict(converged=converged, accepted_iterations=accepted, dof=dof, radial=radial,
                       initial_cost=initial_cost, final_cost=cost, initial_reprojection_px=_stats(np.linalg.norm(first, axis=1)),
                       reprojection_px=_stats(np.linalg.norm(residual, axis=1)), information=spectrum,
                       fixed_center_component=[anchor, axis])
    if spectrum["rank"] == spectrum["columns"]:
        # 条件标准差使用每个原始像素的建模噪声，未包含模型失配和系统误差。
        root = np.linalg.cholesky(s / diag[None, :] / diag[:, None])
        inverse = np.linalg.inv(root) / diag[None, :]
        covariance = (inverse.T @ inverse) * sigma ** 2
        uncertainty = np.zeros(count * 8)
        uncertainty[active] = np.sqrt(np.diag(covariance))
        diagnostics["local_std_rotation_center_logf_k1"] = uncertainty.reshape(count, 8)
    return state, residual, diagnostics



def _cycle_masks(edges):
    # 仅用描述子互查形成的三角闭环判定独立第三视图支持，不读任何几何残差。
    neighbors = {}
    for (i, j), ids in edges.items():
        for a, b in ids:
            neighbors.setdefault((i, int(a)), set()).add((j, int(b)))
            neighbors.setdefault((j, int(b)), set()).add((i, int(a)))
    return {(i, j): np.array([bool(neighbors[i, int(a)] & neighbors[j, int(b)])
                               for a, b in ids], bool)
            for (i, j), ids in edges.items()}


def _validate(state, edges, hold, features, shapes, sigma, report, out):
    r, c, k, distortion, xyz = state
    dist = np.zeros((len(k), 5))
    dist[:, 0] = distortion
    # 检查一阶径向模型的反函数能否覆盖传感器的像素中心。
    corner = np.linalg.norm((shapes - 1) / 2., axis=1) / k[:, 0, 0]
    monotone = (distortion >= 0) | ((-27. * distortion * corner ** 2) < 4.)
    report["radial_invertible_to_corners"] = monotone
    if not np.all(monotone):
        raise Unobservable("径向畸变模型在图像范围内非单值，禁止作为完整相机解使用")
    cycle = _cycle_masks(edges)
    withheld = {}
    train_sites = [set() for _ in features]
    for (i, j), indices in edges.items():
        fit = indices[~hold[i, j]]
        for ci, col in [(i, 0), (j, 1)]:
            train_sites[ci].update(map(tuple, features[ci][fit[:, col]]))
    for (i, j), indices in edges.items():
        test = indices[hold[i, j]]
        if not len(test):
            continue
        def undistort(camera, col):
            px = features[camera][test[:, col]]
            return cv2.undistortPoints(px[:, None, :], k[camera], dist[camera], P=k[camera]).reshape(-1, 2)
        rot = r[j] @ r[i].T
        trans = r[j] @ (c[i] - c[j])
        f = np.linalg.inv(k[j]).T @ _cross(trans) @ rot @ np.linalg.inv(k[i])
        err = _sampson(f, undistort(i, 0), undistort(j, 1))
        report["pairs"][f"c{i}_c{j}"].update(held_calibrated_sampson_px=_stats(err),
                                             held_calibrated_within_radius=int((err <= _RADIUS * sigma).sum()))

        # 同坐标多方向描述子不能作为独立像点重复参与验证。
        unique = np.array([tuple(features[i][a]) not in train_sites[i]
                           and tuple(features[j][b]) not in train_sites[j] for a, b in test], bool)
        independent = cycle[i, j][hold[i, j]] & unique
        summary = report["pairs"][f"c{i}_c{j}"]
        summary["held_distinct_sites_sampson_px"] = _stats(err[unique])
        summary["held_distinct_sites_within_radius"] = int((err[unique] <= _RADIUS * sigma).sum())
        withheld[f"c{i}_c{j}_distinct_sites"] = unique
        summary["held_three_view_sampson_px"] = _stats(err[independent])
        summary["held_three_view_within_radius"] = int((err[independent] <= _RADIUS * sigma).sum())
        withheld[f"c{i}_c{j}_sampson_px"] = err
        withheld[f"c{i}_c{j}_three_view"] = independent
    with (out / "held_background.npz").open("xb") as file:
        np.savez(file, **withheld)
    ref = report["translation_system"]["initial_scale_pair"]
    baseline = np.linalg.norm(c[ref[0]] - c[ref[1]])
    if baseline <= 0:
        raise Unobservable("联合解的参考基线为零")
    return r, c / baseline, k, dist, xyz / baseline


def _solve(shapes, features, edges, out, sigma, report):
    hold = _partition(edges)
    fundamental, accepted = _geometry(features, edges, hold, sigma, out, report)
    k = _focals(shapes, fundamental, accepted, report, features, report.get("mode") == "affine" or report.get("reserve_last", False))
    r, c, accepted = _extrinsics(k, fundamental, accepted, features, report)
    xyz, pi, ci, uv, fi = _landmarks(features, accepted, k, r, c, report)
    state = r, c, k, np.zeros(len(r)), xyz
    report["bundle"] = []
    for radial in [False, True]:
        state, residual, diagnostics = _bundle(state, pi, ci, uv, sigma, radial)
        report["bundle"].append(diagnostics)
    info = diagnostics["information"]
    report["candidate_focal_px"] = state[2][:, 0, 0]
    report["candidate_k1"] = state[3]
    if info["rank"] < info["columns"] or not diagnostics["converged"]:
        raise Unobservable("联合相机解缺秩或未收敛")
    r, c, k, dist, xyz = _validate(state, edges, hold, features, shapes, sigma, report, out)
    t = -np.einsum("nij,nj->ni", r, c)
    with (out / "rig.npz").open("xb") as fh:
        np.savez(fh, K=k, dist=dist, R=r, t=t, X=xyz, point_id=pi, camera_id=ci,
                 uv=uv, feature_id=fi, reprojection_error=residual, image_shapes=shapes,
                 baseline_pair=report["translation_system"]["initial_scale_pair"])
    report.update(status="ok", points=len(xyz), observations=len(uv),
                  per_camera_reprojection_px=[_stats(np.linalg.norm(residual[ci == i], axis=1)) for i in range(len(k))])



def _localize_last(shapes, edges, last_xy, sigma, report, reference, out):
    """只将最后一路静态观测定位到已冻结的参考相机和点，不修改前三路解。"""
    import pycolmap as pc
    last = len(shapes) - 1
    with np.load(reference / "rig.npz", allow_pickle=False) as file:
        values = {key: file[key] for key in file.files}
    ids = {(i, f): p for i, f, p in zip(values["camera_id"], values["feature_id"], values["point_id"])}
    seen, candidates = {}, {}
    for i in range(last):
        for a, b in edges[i, last]:
            if (i, a) not in ids:
                continue
            p = ids[i, a]
            seen.setdefault(p, set()).add(b)
            candidates.setdefault(b, set()).add(p)
    pairs = sorted((p, b) for p in seen for b in seen[p] if len(seen[p]) == len(candidates[b]) == 1)
    status = report["last_camera"] = dict(matched_points=len(seen), matched_pixels=len(candidates),
                                           unique_pairs=len(pairs), reference_frozen=True)
    if len(pairs) < 6:
        raise Unobservable("留机静态 2D–3D 同名点不足以单独求解并检验焦距、畸变和姿态")
    index, local = np.asarray(pairs, int).T
    xyz = values["X"][index]
    uv = last_xy[local]
    hold = np.zeros(len(pairs), bool)
    hold[np.random.default_rng(_SEED).permutation(len(pairs))[:len(pairs) // 5]] = True
    h, w = map(int, shapes[last])
    camera = pc.Camera.create_from_model_name(last, "SIMPLE_RADIAL", max(w, h), w, h)
    estimation = pc.AbsolutePoseEstimationOptions()
    estimation.estimate_focal_length = True
    estimation.ransac.max_error = _RADIUS * sigma
    estimation.ransac.random_seed = _SEED
    estimation.ransac.num_threads = 1
    refinement = pc.AbsolutePoseRefinementOptions()
    refinement.refine_focal_length = True
    refinement.refine_extra_params = True
    refinement.gradient_tolerance = 1.e-10
    # COLMAP 以左上像素边界为原点，OpenCV 以该像素中心为原点。
    pose = pc.estimate_and_refine_absolute_pose(uv[~hold] + .5, xyz[~hold], camera, estimation, refinement)
    if pose is None:
        raise Unobservable("留机背景点未能独立定位")
    consensus = np.zeros(len(pairs), bool)
    consensus[~hold] = np.asarray(pose["inlier_mask"], bool)
    status["consensus"] = int(consensus.sum())
    mat = pose["cam_from_world"].matrix()
    r, t = mat[:, :3], mat[:, 3]
    f, cx, cy, k1 = camera.params
    km = np.array([[f, 0., cx - .5], [0., f, cy - .5], [0., 0., 1.]])
    dist = np.array([k1, 0., 0., 0., 0.])
    px, jac = cv2.projectPoints(xyz, r, t, km, dist)
    err = px.reshape(-1, 2) - uv
    residual = np.linalg.norm(err, axis=1)
    z = xyz @ r[2] + t[2]
    jac = np.column_stack((jac[:, :6], f * (jac[:, 6] + jac[:, 7]), jac[:, 10]))
    jac = jac[np.repeat(consensus, 2)]
    info = _spectrum(jac)
    status.update(focal_px=f, k1=k1, training_all_px=_stats(residual[~hold]),
                  consensus_px=_stats(residual[consensus]), held_all_px=_stats(residual[hold]),
                  held_within_radius=int((residual[hold] <= _RADIUS * sigma).sum()), jacobian=info)
    with (out / "last_camera.npz").open("xb") as file:
        np.savez(file, point_id=index, feature_id=local, uv=uv, held_out=hold, consensus=consensus,
                 reprojection_error=err, depth=z)
    if info["rank"] < 8 or consensus.sum() <= 4 or not np.all(z[consensus] > 0) or f <= 0:
        raise Unobservable("留机位置或内参缺少有效冗余几何约束")
    if -27 * k1 * (((w - 1) / 2) ** 2 + ((h - 1) / 2) ** 2) >= 4 * f ** 2:
        raise Unobservable("留机的畸变模型在角点不可逆")
    for name, v in (("K", km), ("R", r), ("t", t), ("dist", dist)):
        values[name] = np.concatenate((values[name], v[None]))
    values["image_shapes"] = shapes
    with (out / "rig.npz").open("xb") as file:
        np.savez(file, **values)
    report.update(status="ok")


def calibrate(images, out, *, max_side=4096, max_features=6500, ratio=0.80, mode="sift", reserve_last=False):
    """由静态灰度背景估计相机。返回诊断，仅几何通过时写出 rig.npz。"""
    start = perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("自标定输出目录须为空")
    if mode not in {"sift", "affine"}:
        raise ValueError("特征模式仅支持 sift 或 affine")
    if reserve_last and len(images) < 3:
        raise ValueError("留机独立定位至少需要三路背景")
    if len(images) < 2:
        raise ValueError("自标定至少需要两路背景")
    shapes = np.asarray([im.shape for im in images], int)
    refs = len(images) - int(reserve_last)
    sigma = max(1., float(shapes[:refs].max()) / max_side)
    report = dict(status="unobservable", mode=mode, reserve_last=reserve_last, seed=_SEED, image_shapes=shapes, features=[],
                  max_side=max_side, max_features=max_features, ratio=ratio, sigma_px=sigma,
                  model="单焦距、方形像素、零斜切、固定图像中心、一阶径向畸变，机间不共享参数",
                  frame="Xc=R@Xw+t，第 0 路相机为世界系，参考基线长 1，无米制依据",
                  holdout="背景匹配按全局连通分量随机留出 1/5，不参与求解。所有输入机位均使用静态背景。",
                  pairs={})
    if reserve_last:
        report["holdout"] = "最后一路仅在参考相机和点固定后独立求位。背景匹配另留 1/5 进行验证。"
    try:
        cv2.setRNGSeed(_SEED)
        observations = [_features(im, max_side, max_features) for im in images[:refs]]
        affine = [_affine_features(im, max_side, max_features) for im in images[:refs]] if mode == "affine" else None
        report["features_seconds"] = perf_counter() - start
        xy = [x for x, _ in observations]
        if mode == "affine":
            xy, edges = _merge_features(observations, affine, ratio)
            xy, edges = _group_edges(xy, edges, sigma)
        else:
            edges = {(i, j): _mutual(observations[i][1], observations[j][1], ratio)
                     for i in range(refs) for j in range(i + 1, refs)}
        report["features"] = [len(x) for x in xy]
        report["matching_seconds"] = perf_counter() - start - report["features_seconds"]
        reference = out / "reference" if reserve_last else out
        reference.mkdir(exist_ok=True)
        _solve(shapes[:refs], xy, edges, reference, sigma, report)
        if reserve_last:
            report["status"] = "unobservable"
            observations.append(_features(images[-1], max_side, max_features))
            if mode == "affine":
                affine.append(_affine_features(images[-1], max_side, max_features))
                sites, pairs = _merge_features(observations, affine, ratio, last_only=True)
                sites, pairs = _group_edges(sites, pairs, sigma)
                target = sites[-1]
            else:
                target = observations[-1][0]
                pairs = {(i, refs): _mutual(observations[i][1], observations[-1][1], ratio) for i in range(refs)}
            report["features"].append(len(target))
            _localize_last(shapes, pairs, target, sigma, report, reference, out)
    except (Unobservable, np.linalg.LinAlgError) as exc:
        report.update(status="unobservable", reason=str(exc))
    report["elapsed_seconds"] = perf_counter() - start
    _save_json(out / "rig.json", report)
    return report
