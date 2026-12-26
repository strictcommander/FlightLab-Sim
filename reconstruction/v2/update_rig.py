"""固定已求得的前三台相机，仅从静态背景对最后一台重新定位。

输入坐标采用 OpenCV 像素中心约定，Xc = R @ Xw + t。相机编号从零开始。
留出集合沿用生成背景同名点时的分区。独立核验在拟合、稳定性检查后执行。
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import rig


_NAMES = ("K", "dist", "R", "t")


def _fixed(source):
    if isinstance(source, (str, Path)):
        with np.load(source, allow_pickle=False) as z:
            return _fixed(z)
    # 不读取其他字段或输入文件中可能存在的留机参数。
    values = tuple(np.asarray(source[key][:3], np.float64).copy() for key in _NAMES)
    for key, a, shape in zip(_NAMES, values, [(3, 3, 3), (3, 5), (3, 3, 3), (3, 3)]):
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"{key} 不是有效的三机参数")
    k, d, r, t = values
    if not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3)) or np.any(np.linalg.det(r) <= 0):
        raise ValueError("固定外参的旋转不合法")
    if np.any(k[:, 0, 0] <= 0) or not np.array_equal(k[:, 0, 0], k[:, 1, 1]):
        raise ValueError("要求固定相机为正焦距、方形像素")
    if np.any(d[:, 1:] != 0):
        raise ValueError("对应的成像模型只支持一阶径向畸变")
    return values


def _rays(uv, k, d):
    # 解一阶径向模型，并保留归一化光线对原图像素的导数。
    uv = np.asarray(uv, np.float64)
    if not len(uv):
        return np.empty((0, 3)), np.empty((0, 2, 2))
    xy = (uv - k[:2, 2]) / k[0, 0]
    rd = np.linalg.norm(xy, axis=1)
    if d[0] != 0:
        # 求三次方程 r + k1*r^3 = rd 在单调分支上的精确实根。
        a = np.sqrt(3. * abs(d[0]))
        q = 1.5 * a * rd
        if d[0] > 0:
            radius = 2. * np.sinh(np.arcsinh(q) / 3.) / a
        else:
            radius = 2. * np.sin(np.arcsin(q) / 3.) / a
        xy *= np.divide(radius, rd, out=np.ones_like(rd), where=rd != 0.)[:, None]
    r2 = np.sum(xy * xy, axis=1)
    deriv = np.eye(2) * (1. + d[0] * r2[:, None, None]) + 2 * d[0] * xy[:, :, None] * xy[:, None, :]
    return rig._hom(xy), np.linalg.inv(deriv) / k[0, 0]


def _triangulate(fixed, reference, ids):
    """按固定内外参重新三角化。所有输入的背景像点参与原始像素误差最小化。"""
    k, d, r, t = fixed
    centers = -np.einsum("nji,nj->ni", r, t)
    xyz, cov, errors, depths, angles, sse, dof = [], [], [], [], [], [], []
    for tid in ids:
        take = reference["point_id"] == tid
        ci = reference["camera_id"][take]
        uv = reference["uv"][take]
        if len(set(ci)) != len(ci) or len(ci) < 2:
            raise rig.Unobservable("参考背景轨迹存在相机冲突或观测不足")
        rays = np.stack([_rays(x[None], k[i], d[i])[0][0] @ r[i] for i, x in zip(ci, uv)])
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        angles.append(np.rad2deg(np.arccos(np.clip((rays @ rays.T).min(), -1., 1.))))
        proj = np.eye(3) - rays[:, :, None] * rays[:, None, :]
        start = np.linalg.solve(proj.sum(axis=0), np.einsum("nij,nj->i", proj, centers[ci]))
        def observation(x):
            residual, jacobian = [], []
            for i, point in zip(ci, uv):
                xy, jac = cv2.projectPoints(x.reshape(1, 3), r[i], t[i], k[i], d[i])
                residual.extend(xy.ravel() - point)
                jacobian.append(jac[:, 3:6] @ r[i])
            return np.asarray(residual), np.vstack(jacobian)
        sol = least_squares(lambda x: observation(x)[0], start, jac=lambda x: observation(x)[1], method="lm")
        if not sol.success:
            raise rig.Unobservable("有背景轨迹在固定三机下未能收敛")
        xyz.append(sol.x)
        cov.append(np.linalg.inv(sol.jac.T @ sol.jac))
        depths.append(np.min(r[ci, 2] @ sol.x + t[ci, 2]))
        errors.append(np.linalg.norm(sol.fun.reshape(-1, 2), axis=1))
        sse.append(sol.fun @ sol.fun)
        dof.append(2 * len(ci) - 3)
    return dict(xyz=np.asarray(xyz), cov=np.asarray(cov), min_depth=np.asarray(depths),
                source_error=np.concatenate(errors), max_angle_deg=np.asarray(angles),
                sse=np.asarray(sse), dof=np.asarray(dof))


def _background_data(images, settings, reference, table, base):
    """用相同提取器重建初始特征编号。额外证据与原始空间点和留出标识严格分离。"""
    if images is None:
        return {}, {}
    if len(images) != 4 or not np.array_equal([im.shape for im in images], settings["image_shapes"]):
        raise ValueError("背景输入与原始四路背景尺寸不一致")
    if settings["mode"] != "affine" or not settings["reserve_last"]:
        raise ValueError("追加匹配要求原始背景使用独立留机的仿射特征模式")
    size, limit, ratio = settings["max_side"], settings["max_features"], settings["ratio"]
    first = [rig._features(im, size, limit) for im in images]
    affine = [rig._affine_features(im, size, limit) for im in images]
    features, edges = rig._merge_features(first, affine, ratio, last_only=True)
    features, edges = rig._group_edges(features, edges, settings["sigma_px"])
    if [len(v) for v in features] != settings["features"]:
        raise ValueError("重提取的背景特征数量不一致，无法保证分区")
    blocked = {(int(i), int(a)) for i, a in zip(reference["camera_id"], reference["feature_id"])}
    blocked.update((3, int(a)) for a in table["all_feature_ids"])
    # 原始三机背景校验集亦不用于任何额外拟合。
    with np.load(base / "reference" / "pairs.npz", allow_pickle=False) as z:
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            tag = f"c{i}_c{j}"
            withheld = z[tag + "_ids"][z[tag + "_held_out"]]
            blocked.update((i, int(a)) for a in withheld[:, 0])
            blocked.update((j, int(b)) for b in withheld[:, 1])
    for i in range(3):
        mask = reference["camera_id"] == i
        if not np.array_equal(features[i][reference["feature_id"][mask]], reference["uv"][mask]):
            raise ValueError("参考特征编号无法复现")
    if not np.array_equal(features[3][table["feature_id"]], table["uv"]):
        raise ValueError("留机训练点编号无法复现")
    roots = rig._components(edges)
    excluded = {roots[v] for v in blocked if v in roots}
    isolated = {}
    for (i, j), ids in edges.items():
        mask = np.asarray([roots[i, int(a)] not in excluded for a in ids[:, 0]], bool)
        isolated[i, j] = ids[mask]
    hold = rig._partition(isolated)
    records = {}
    for (i, j), ids in isolated.items():
        target = ids[:, 1]
        key = f"c{i}_c{j}"
        records[i] = dict(tag=key, ids=ids, source=features[i][ids[:, 0]], target=features[j][target],
                          held=hold[i, j], original_count=len(edges[i, j]))
    return records, dict(total_components=len(set(roots.values())), excluded_components=len(excluded),
                         additional_components=len(set(roots.values()) - excluded))


def _params(x, shape):
    h, w = shape
    center = (np.array([w, h]) - 1.) / 2.
    f = np.exp(x[6])
    # 对负径向畸变严格约束极径的转折点在传感器之外。
    bound = 4. * f * f / (27. * (center @ center))
    d = np.array([bound * np.expm1(x[7]), 0., 0., 0., 0.])
    k = np.array([[f, 0., center[0]], [0., f, center[1]], [0., 0., 1.]])
    return k, d, Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6]


def _initial(fixed, background, shape):
    # 仅以本轮同一背景的留机解作为迭代起点，严格按首路坐标系和参考基线对齐。
    k, d, r, t = background
    _, _, fr, ft = fixed
    centers = -np.einsum("nji,nj->ni", r, t)
    newer = -np.einsum("nji,nj->ni", fr, ft)
    factor = np.linalg.norm(newer[1] - newer[0]) / np.linalg.norm(centers[1] - centers[0])
    center = newer[0] + fr[0].T @ r[0] @ (centers[3] - centers[0]) * factor
    rot = r[3] @ r[0].T @ fr[0]
    f = k[3, 0, 0]
    bound = 4. * f * f / (27. * np.sum(((np.asarray(shape) - 1.) / 2.) ** 2))
    return np.r_[Rotation.from_matrix(rot).as_rotvec(), -rot @ center, np.log(f), np.log1p(d[3, 0] / bound)]


def _prepare(fixed, extra, hold):
    k, d, r, t = fixed
    terms = []
    for i, item in extra.items():
        group = item["held"] == hold
        source = item["source"][group]
        target = item["target"][group]
        rays, jac = _rays(source, k[i], d[i])
        terms.append((i, rays, jac, target))
    return terms


def _epipolar(fixed, camera, terms):
    """带畸变导数的对称 Sampson 距离，按原图像素计。"""
    k, d, r, t = camera
    result = {}
    for i, rays, jac, target in terms:
        relative = r @ fixed[2][i].T
        translation = t - relative @ fixed[3][i]
        e = rig._cross(translation) @ relative
        target_rays, target_jac = _rays(target, k, d)
        l2 = rays @ e.T
        l1 = target_rays @ e
        numerator = (target_rays * l2).sum(axis=1)
        a = np.einsum("ni,nij->nj", l1[:, :2], jac)
        b = np.einsum("ni,nij->nj", l2[:, :2], target_jac)
        denom = np.sqrt((a * a + b * b).sum(axis=1))
        result[i] = numerator / denom
    return result


def _errors(camera, tracks):
    k, d, r, t = camera
    xy, jac = cv2.projectPoints(tracks["xyz"], r, t, k, d)
    err = xy.reshape(-1, 2) - tracks["uv"]
    derivative = jac[:, 3:6].reshape(-1, 2, 3) @ r
    scale = np.eye(2) + derivative @ tracks["cov"] @ derivative.transpose(0, 2, 1)
    whitened = np.linalg.solve(np.linalg.cholesky(scale), err[:, :, None])[:, :, 0]
    return err, whitened


def _robust(residual, radius):
    # Cauchy 代价按每个二维观测的整体范数计算，所有观测均保留。
    u = np.sum(residual ** 2, axis=1) / radius ** 2
    factor = np.sqrt(np.divide(np.log1p(u), u, out=np.ones_like(u), where=u != 0))
    return (residual * factor[:, None]).ravel()


def _fit(fixed, tracks, extra, shape, initial, sigma, drop_region=None):
    def selected(uv):
        if drop_region is None:
            return np.ones(len(uv), bool)
        quadrant = 2 * (uv[:, 1] >= shape[0] / 2.) + (uv[:, 0] >= shape[1] / 2.)
        return quadrant != drop_region
    keep = selected(tracks["uv"])
    train = {name: tracks[name][keep] for name in ("xyz", "cov", "uv", "sse", "dof")}
    terms = []
    for i, a, b, c in extra:
        subset = selected(c)
        terms.append((i, a[subset], b[subset], c[subset]))
    def residual(x):
        camera = _params(x, shape)
        _, standardized = _errors(camera, train)
        epi = _epipolar(fixed, camera, terms)
        # 在三维点消元后，以各点的源图像不一致度估计观测尺度。
        # 用固定单位像素噪声作两个先验自由度，逆卡方积分给出 Student t 预测代价。
        nu = 2. + train["dof"]
        denom = 2. * sigma ** 2 + train["sse"]
        standardized = standardized * np.sqrt((nu / denom))[:, None]
        point_cost = _robust(standardized, np.sqrt(nu))
        point_cost *= np.repeat(np.sqrt((nu + 2.) / nu), 2) * sigma
        return np.concatenate([point_cost] +
                              [_robust(v[:, None], rig._RADIUS * sigma) for v in epi.values()])
    return least_squares(residual, initial, x_scale="jac", max_nfev=160, ftol=1.e-10, xtol=1.e-10, gtol=1.e-10)


def _evidence(fixed_rig, background_dir):
    fixed = _fixed(fixed_rig)
    base = Path(background_dir)
    with (base / "rig.json").open(encoding="utf-8") as fh:
        metadata = json.load(fh)
    if metadata["status"] != "ok" or not metadata["reserve_last"]:
        raise ValueError("要求同一次严格留机背景标定的完整证据")
    settings = {k: metadata[k] for k in ("mode", "image_shapes", "features", "max_side", "max_features",
                                         "ratio", "sigma_px", "reserve_last")}
    with np.load(base / "rig.npz", allow_pickle=False) as z:
        background = tuple(z[name] for name in _NAMES)
    with np.load(base / "reference" / "rig.npz", allow_pickle=False) as z:
        reference = {key: z[key] for key in ("uv", "point_id", "camera_id", "feature_id")}
    with np.load(base / "last_camera.npz", allow_pickle=False) as z:
        training = ~z["held_out"]
        table = {key: z[key][training] for key in ("feature_id", "uv", "point_id")}
        table["all_feature_ids"] = z["feature_id"]
        if len(np.unique(z["point_id"])) != len(training):
            raise ValueError("同一个背景三维点出现多次")
    if len(np.unique(table["all_feature_ids"])) != len(table["all_feature_ids"]):
        raise ValueError("原始目标特征跨分区存在重复")
    tracks = _triangulate(fixed, reference, table["point_id"])
    tracks["uv"] = table["uv"]
    tracks["point_id"] = table["point_id"]
    return fixed, background, reference, settings, table, tracks


def _diagnose(fixed, camera, tracks, terms, sigma):
    err, standardized = _errors(camera, tracks)
    distances = np.linalg.norm(err, axis=1)
    depth = tracks["xyz"] @ camera[2][2] + camera[3][2]
    result = dict(all_reprojection_px=rig._stats(distances),
                  standardized_reprojection=rig._stats(np.linalg.norm(standardized, axis=1)),
                  within_radius=int((distances <= rig._RADIUS * sigma).sum()),
                  nonpositive_source_depth=int(np.sum(tracks["min_depth"] <= 0)),
                  nonpositive_target_depth=int(np.sum(depth <= 0)), epipolar={})
    for i, e in _epipolar(fixed, camera, terms).items():
        result["epipolar"][f"c{i}_c3"] = dict(sampson_px=rig._stats(np.abs(e)),
                                              within_radius=int(np.sum(np.abs(e) <= rig._RADIUS * sigma)))
    return result


def _stability(fixed, tracks, terms, shape, sol, sigma):
    """按图像中心分区，逐块留出训练观测，仅诊断，绝不替换全量结果。"""
    ref = _params(sol.x, shape)
    baseline, _ = _errors(ref, tracks)
    groups = []
    for block in range(4):
        check = _fit(fixed, tracks, terms, shape, sol.x.copy(), sigma, drop_region=block)
        camera = _params(check.x, shape)
        delta = _errors(camera, tracks)[0] - baseline
        groups.append(dict(quadrant=block, converged=bool(check.success), focal_px=camera[0][0, 0],
                           k1=camera[1][0], projection_change_px=rig._stats(np.linalg.norm(delta, axis=1)),
                           retained_scalar_residuals=len(check.fun), jacobian=rig._spectrum(check.jac)))
    return groups


def _uncertainty(sol, shape, sigma):
    jac = sol.jac
    info = rig._spectrum(jac)
    if info["rank"] != jac.shape[1]:
        raise rig.Unobservable("最后相机的静态约束缺秩")
    _, s, vt = np.linalg.svd(jac, full_matrices=False)
    inverse = vt.T / s
    covariance = sigma * sigma * (inverse @ inverse.T)
    k, d, _, _ = _params(sol.x, shape)
    center2 = np.sum(k[:2, 2] ** 2)
    conversion = np.eye(8)
    conversion[6, 6] = k[0, 0]
    conversion[7, 6] = 2. * d[0]
    conversion[7, 7] = 4. * k[0, 0] ** 2 / (27. * center2) + d[0]
    covariance = conversion @ covariance @ conversion.T
    info["local_std_rotvec_t_f_k1"] = np.sqrt(np.diag(covariance))
    info["assumption"] = "基于局部线性化，假定前三路标定固定，未涵盖镜头和背景系统误差"
    return info


def _record(out, fixed, camera, shapes, data, extra, held, report):
    values = {name: np.concatenate([a, v[None]]) for name, a, v in zip(_NAMES, fixed, camera)}
    for key, source in zip(_NAMES, fixed):
        if not np.array_equal(values[key][:3], source):
            raise ArithmeticError("前三台相机发生改变")
    if not np.all(np.isfinite(values["K"])) or not np.all(np.isfinite(values["dist"])):
        raise rig.Unobservable("相机解不是有限数")
    with (out / "rig.npz").open("xb") as fh:
        np.savez(fh, **values, image_shapes=np.asarray(shapes, int))
    arrays = {}
    for tag, tracks in [("training", data), ("held", held)]:
        for field in ("point_id", "uv", "xyz", "min_depth", "source_error", "max_angle_deg"):
            arrays[f"{tag}_{field}"] = tracks[field]
        arrays[f"{tag}_reprojection_error"] = _errors(camera, tracks)[0]
    for i, item in extra.items():
        for field in ("ids", "source", "target", "held"):
            arrays[f"c{i}_c3_{field}"] = item[field]
    with (out / "static_evidence.npz").open("xb") as fh:
        np.savez(fh, **arrays)
    report["status"] = "ok"


def update(fixed_rig, background_dir, out, *, images=None):
    """重定位最后一路。fixed_rig 为三机参数映射或 npz，background_dir 为严格留机背景目录。

    images 可提供同一次提取的静态灰度背景，增加与原三维对应集合不相交的极线约束。
    返回的 status 只表示数值解与几何检查是否通过，独立核验全部保存在报告内。
    """
    start = perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("rig.npz", "static_evidence.npz", "report.json")):
        raise FileExistsError("更新的相机结果必须放在新目录")
    base = Path(background_dir)
    fixed, background, reference, settings, table, tracks = _evidence(fixed_rig, base)
    shapes = settings["image_shapes"]
    shape = shapes[-1]
    sigma = float(settings["sigma_px"])
    report = dict(status="unobservable", blind_projection_verified=False, frozen_cameras=[0, 1, 2], updated_camera=3,
                  model="方形像素、主点取图像中心、仅拟合独立焦距和一阶径向畸变",
                  frame="Xc=R@Xw+t，坐标与尺度继承输入的三机模型，未引入米制依据",
                  sigma_px=sigma, radius_px=rig._RADIUS * sigma, mode="extra" if images is not None else "ties",
                  interpretation="数值收敛与局部满秩不能保证盲投影可靠。核验统计保留全部误配和大残差。",
                  source_training_px=rig._stats(tracks["source_error"]), ray_angle_deg=rig._stats(tracks["max_angle_deg"]))
    try:
        extra, partition = _background_data(images, settings, reference, table, base)
        terms = _prepare(fixed, extra, False)
        report["partitions"] = partition
        initial = _initial(fixed, background, shape)
        report["initial_training"] = _diagnose(fixed, _params(initial, shape), tracks, terms, sigma)
        sol = _fit(fixed, tracks, terms, shape, initial, sigma)
        report["optimization"] = dict(success=sol.success, evaluations=sol.nfev, cost=sol.cost,
                                      optimality=sol.optimality, message=sol.message)
        if not sol.success or not np.all(np.isfinite(sol.x)):
            raise rig.Unobservable("第四路相机静态几何拟合未收敛")
        camera = _params(sol.x, shape)
        report["uncertainty"] = _uncertainty(sol, shape, sigma)
        report["training"] = _diagnose(fixed, camera, tracks, terms, sigma)
        report["stability"] = _stability(fixed, tracks, terms, shape, sol, sigma)
        report["camera"] = dict(zip(_NAMES, camera))
        report["elapsed_before_holdout_seconds"] = perf_counter() - start
        # 此处已确定唯一结果。后续只做核验，未通过的点仍全部计入，不再更新相机。
        for v in camera:
            v.setflags(write=False)
        with np.load(base / "last_camera.npz", allow_pickle=False) as z:
            mask = z["held_out"]
            ids = z["point_id"][mask]
            xy = z["uv"][mask]
        if np.intersect1d(ids, table["point_id"]).size or len(ids) + len(table["point_id"]) != len(mask):
            raise ValueError("静态训练和留出空间点分区冲突")
        held = _triangulate(fixed, reference, ids)
        held.update(uv=xy, point_id=ids)
        report["held"] = _diagnose(fixed, camera, held, _prepare(fixed, extra, True), sigma)
        report["source_held_px"] = rig._stats(held["source_error"])
        _record(out, fixed, camera, shapes, tracks, extra, held, report)
    except (rig.Unobservable, np.linalg.LinAlgError) as exc:
        report["reason"] = str(exc)
    report["elapsed_seconds"] = perf_counter() - start
    rig._save_json(out / "report.json", report)
    return report
