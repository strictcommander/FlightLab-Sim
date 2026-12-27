"""原片候选的双视图畸变检验。仅诊断，不改标定、不接触留出坐标。

半对角长 s 用像素中心计算。主点在图像中心，方像素。先估 a，即畸变
角点在理想图上到主点的距离除以 s。以理想角点半径为单位的坐标 x 满足
    (p-c)/s = x [a + (1-a)|x|²],   0<a<3/2.
所以 beta=(1-a)/a³=k1(s/f)²。单对只报告 beta 和理想像素 F。
同一相机在不同对中必须通过共享参数的多视估计后才能接入相机求解。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2


class _Undetermined(Exception):
    """证据不足，禁止将中间解作为校正结果。"""


def _sensor(shapes):
    hw = np.asarray(shapes, float)
    if (hw.shape != (2, 2) or not np.isfinite(hw).all()
            or np.any(hw < 2) or np.any(hw != np.floor(hw))):
        raise ValueError("shapes 应为两幅图的整数高宽")
    c = (hw[:, ::-1] - 1.) / 2.
    return c, np.linalg.norm(c, axis=1)


def _raw(p, center, s):
    p = np.asarray(p, float)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError("候选必须是有限的 N×2 原始像素坐标")
    if np.any(p < 0) or np.any(p > 2. * center):
        raise ValueError("候选超出传感器像素中心范围")
    return (p - center) / s


def _inverse(d, s, a):
    # 三次方程的光轴连续分支，第二项是对原始像素的导数，第三项是对 a 的导数。
    if not 0. < a < 1.5:
        raise _Undetermined("角点不在径向模型的可逆域内")
    k = 1. - a
    z = (1.5 * np.sqrt(3. * abs(k) / a) / a) * np.linalg.norm(d, axis=1)
    if k < 0:
        # 传感器域和 a 的上界已保证 z≤1，仅消除角点处的浮点舍入。
        v = np.sin(np.arcsin(np.minimum(z, 1.)) / 3.)
    else:
        v = np.sinh(np.arcsinh(z) / 3.)
    x = d * (np.divide(3. * v, z, out=np.ones_like(z), where=z != 0) / a)[:, None]
    r2 = np.einsum("ij,ij->i", x, x)
    radial = a + 3. * k * r2
    if np.any(radial <= 0):
        raise _Undetermined("角点的逆变换在数值精度内奇异")
    jac = np.eye(2) - (2. * k / radial)[:, None, None] * x[:, :, None] * x[:, None, :]
    jac /= (s * (a + k * r2))[:, None, None]
    return x, jac, x * ((r2 - 1.) / radial)[:, None]


def _transform(c, s):
    t = np.repeat(np.eye(3)[None], 2, axis=0)
    t[:, :2, 2] = -c
    t[:, :2] /= s[:, None, None]
    return t


def _hom(x):
    return np.column_stack((x, np.ones(len(x))))


def _terms(g, left, right):
    x, dx, _ = left
    y, dy, _ = right
    u, v = _hom(x), _hom(y)
    l, r = v @ g, u @ g.T
    du = np.einsum("ni,nij->nj", l[:, :2], dx)
    dv = np.einsum("ni,nij->nj", r[:, :2], dy)
    den = np.sqrt(np.sum(du**2 + dv**2, axis=1))
    if np.any(den <= 0):
        raise _Undetermined("两侧同时处于极点，极线误差不可标准化")
    return u, v, l, r, den


def _error(kind, g, left, right):
    if kind == "F":
        u, _, l, _, den = _terms(g, left, right)
        return (np.sum(l * u, axis=1) / den)[:, None]
    x, dx, _ = left
    y, dy, _ = right
    # H 的两个约束一起白化，保留两端独立同方差原像素定位误差的贡献。
    w = _hom(x) @ g.T
    e = w[:, :2] - y * w[:, 2:]
    du = (g[:2, :2] - y[:, :, None] * g[2, :2]) @ dx
    dv = -w[:, 2:, None] * dy
    cov = du @ du.transpose(0, 2, 1) + dv @ dv.transpose(0, 2, 1)
    return np.linalg.solve(np.linalg.cholesky(cov), e[:, :, None])[:, :, 0]


def _chart(kind, g):
    # 固定最大系数，消掉矩阵的整体比例。F 的第三行由前两行线性组合，
    # 依左零向量最大分量选择行序，即使两个奇异值相等仍可用。
    if kind == "F":
        u, _, _ = np.linalg.svd(g)
        order = np.argsort(np.abs(u[:, -1]))
        coeff = -u[order[:2], -1] / u[order[2], -1]
        flat = g[order[:2]].ravel()
    else:
        flat, coeff = g.ravel(), np.empty(0)
    pivot = int(np.argmax(np.abs(flat)))
    if not abs(flat[pivot]) > 0:
        raise _Undetermined("初始化矩阵无法选取尺度")
    free = np.arange(len(flat)) != pivot
    p = np.r_[flat[free] / flat[pivot], coeff]

    def matrix(q):
        a = np.ones(len(flat))
        a[free] = q[:len(flat)-1]
        if kind == "H":
            return a.reshape(3, 3)
        result = np.empty((3, 3))
        result[order[:2]] = a.reshape(2, 3)
        result[order[2]] = q[-2:] @ result[order[:2]]
        return result
    return p, matrix


def _seed(kind, p, q, c, s, sigma, alpha, budget):
    # MAGSAC 只产生坐标图初值，返回的内点掩码从不进入拟合、打分或诊断。
    radius = sigma * np.sqrt(chi2.isf(alpha, 2))
    if kind == "F":
        raw, _ = cv2.findFundamentalMat(p, q, cv2.USAC_MAGSAC, radius, 1.-alpha, budget)
    else:
        raw, _ = cv2.findHomography(p, q, cv2.USAC_MAGSAC, np.sqrt(2.) * radius,
                                    maxIters=budget, confidence=1.-alpha)
    if raw is None or raw.shape != (3, 3) or not np.isfinite(raw).all():
        raise _Undetermined(kind + " 无有效初值")
    t = _transform(c, s)
    left = np.linalg.inv(t[1]).T if kind == "F" else t[1]
    return left @ raw @ np.linalg.inv(t[0])


def _fit(kind, radial, g0, d, s, sigma, weight, max_nfev):
    p, matrix = _chart(kind, g0)
    n = len(p)
    if radial:
        p = np.r_[p, 1., 1.]
    lo, hi = np.full_like(p, -np.inf), np.full_like(p, np.inf)
    lo[n:], hi[n:] = 0., 1.5
    raw = tuple(_inverse(v, r, 1.) for v, r in zip(d, s))

    def unpack(q):
        a = q[n:] if radial else np.ones(2)
        views = tuple(_inverse(v, r, u) for v, r, u in zip(d, s, a)) if radial else raw
        return matrix(q[:n]), a, views

    def pixels(q):
        g, _, views = unpack(q)
        return _error(kind, g, *views)

    # 以原像素为单位。先从当前误差的中位数估计连续化的起点，
    # 最终两种模型都在给定的单坐标 sigma 下使用各向同性 Cauchy 代价。
    e0 = pixels(p)
    pilot = np.median(np.linalg.norm(e0, axis=1)) / np.sqrt(chi2.ppf(.5, e0.shape[1]))
    stages = [pilot, sigma] if pilot > sigma else [sigma]
    costs = []
    for scale in stages:
        def robust(q):
            z = pixels(q) / scale
            zz = np.sum(z*z, axis=1)
            ratio = np.divide(np.log1p(zz), zz, out=np.ones_like(zz), where=zz > 0)
            return (z * np.sqrt(weight * ratio)[:, None]).ravel()

        opt = least_squares(robust, p, bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev)
        costs.append(dict(sigma_px=float(scale), nfev=opt.nfev, cost=opt.cost, status=opt.status))
        if not opt.success or not np.isfinite(opt.x).all():
            raise _Undetermined(f"{kind} 径向={radial} 求解未收敛，状态 {opt.status}")
        p = opt.x
    g, a, views = unpack(p)
    if np.linalg.matrix_rank(g) != (2 if kind == "F" else 3):
        raise _Undetermined(f"{kind} 径向={radial} 数值秩不满足模型")
    e = _error(kind, g, *views)
    # 与 rig 使用同一 GRIC。无几何关系时 d=4，零个相机参数。
    dimension = 4 - e.shape[1]
    norm2 = np.sum((e / sigma)**2, axis=1)
    effective = weight.sum()
    score = (weight @ np.minimum(norm2, 2. * (4 - dimension))
             + np.log(4.) * dimension * effective + np.log(4. * effective) * len(p))
    detail = dict(gric=float(score), parameters=len(p), stages=costs,
                  median_px=float(np.median(np.linalg.norm(e, axis=1))))
    return (g / np.linalg.norm(g), a, views, e), detail


def _information(fit, weight, sigma, alpha, report):
    g, a, views, e = fit
    u, v, l, r, den = _terms(g, *views)
    # 在秩二、单位 Frobenius 范数流形上取七维正交切基，避免固定系数影响诊断。
    left, sv, right = np.linalg.svd(g)
    normal = np.outer(left[:, 2], right[2])
    basis = np.linalg.qr(np.stack((g.ravel(), normal.ravel()), axis=1), mode="complete")[0][:, 2:]
    df = (v[:, :, None] * u[:, None, :]).reshape(-1, 9) @ basis
    da = np.column_stack((np.sum(l[:, :2] * views[0][2], axis=1),
                          np.sum(r[:, :2] * views[1][2], axis=1)))
    # 一阶几何误差在线性化点固定法向。保守检查仅用唯一端点、处在噪声带内的
    # 对应提供信息，所有候选仍参与拟合与模型打分，且按原顺序输出。
    standardized = (e[:, 0] / sigma)**2
    independent = (weight == 1.) & (standardized <= chi2.isf(alpha, 1))
    j = np.column_stack((df, da)) / (den * sigma * np.sqrt(1. + standardized))[:, None]
    j = j[independent]
    info = report["information"] = dict(independent_support=len(j), columns=9,
        assumption="给定对应与独立等方差像素噪声的条件局部线性诊断，不含模型错误、选择偏差或错配保证")
    if len(j) <= 9:
        raise _Undetermined("独立几何支持不足以检验九参数模型")
    _, values, vectors = np.linalg.svd(j, full_matrices=False)
    rank = int(np.sum(values > values[0] * max(j.shape) * np.finfo(float).eps))
    info.update(singular_values=values, rank=rank)
    if rank != 9:
        raise _Undetermined("极几何与径向校正的联合雅可比缺秩")
    # 九参数逆信息的右下块等于消去 F 后的二维逆信息。
    root = vectors.T / values
    cov = root @ root.T
    ca = cov[7:, 7:]
    radius = np.sqrt(chi2.isf(alpha, 9))
    span = radius * np.sqrt(np.diag(ca))
    null = float((a - 1.) @ np.linalg.solve(ca, a - 1.))
    # 联合椭球在 F 切空间的最大位移须小于 F 到秩一矩阵的 Frobenius 距离。
    movement = radius * np.linalg.svd(root[:7], compute_uv=False)[0]
    info.update(corner_covariance=ca, corner_interval=np.column_stack((a-span, a+span)),
                joint_radius2=radius**2, zero_radial_distance2=null,
                F_linear_displacement=movement, F_distance_to_rank1=sv[1])
    if np.any(a-span <= 0.) or np.any(a+span >= 1.5):
        raise _Undetermined("径向不确定范围到达不可逆边界")
    if movement >= sv[1]:
        raise _Undetermined("极几何局部误差界不足以排除秩一退化")
    if null <= radius**2:
        raise _Undetermined("给定像素噪声下不能排除无畸变解释")
    return independent


def _degree_weights(ids):
    # 同一特征的多个竞争对象不应被重复计为独立观测。任一端的总投票不超过一。
    degree = []
    for col in ids.T:
        _, inverse, count = np.unique(col, return_inverse=True, return_counts=True)
        degree.append(count[inverse])
    return 1. / np.maximum(*degree)


def estimate_pair(shapes, p, q, sigma, *, ids=None, alpha=.05, budget=20000, max_nfev=500):
    """单对训练坐标，顺序为左、右。sigma 是原图每坐标标准差（像素）。

    传入尚未经过几何筛选的候选。ids 是 N×2 整数特征号，用于限制一对多权重；
    省略时按相等坐标判重。alpha 只用于给定模型的局部诊断，不保证跨对显著性。
    status 为 supported 才含 estimate。该状态仅表示局部相对模型获支持，
    未证明基线、真实焦距、绝对深度、全局唯一性或跨相机共享畸变。
    """
    c, s = _sensor(shapes)
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = _raw(p, c[0], s[0]), _raw(q, c[1], s[1])
    if len(p) != len(q) or not np.isfinite(sigma) or sigma <= 0 or not 0 < alpha < 1:
        raise ValueError("左右候选数、像素噪声或显著性参数无效")
    if ids is None:
        ids = np.column_stack([np.unique(x, axis=0, return_inverse=True)[1] for x in d])
    ids = np.asarray(ids)
    if ids.shape != (len(p), 2) or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0):
        raise ValueError("候选特征号必须是非负整数对")
    weight = _degree_weights(ids)
    effective = float(weight.sum())
    report = dict(status="undetermined", candidates=len(p), effective_votes=effective,
                  competing_rows=int(np.sum(weight < 1.)), sigma_px=float(sigma), alpha=alpha,
                  scores={"free": 4. * np.log(4.) * effective}, models={})
    if effective <= 9:
        report["reason"] = "有效票数不足以检验九参数模型"
        return report
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            for kind in ("F", "H"):
                initial = _seed(kind, p, q, c, s, sigma, alpha, budget)
                for radial in (False, True):
                    tag = kind + ("k" if radial else "0")
                    fit, detail = _fit(kind, radial, initial, d, s, sigma, weight, max_nfev)
                    report["models"][tag] = detail
                    report["scores"][tag] = detail["gric"]
                    if tag == "Fk":
                        radial_fit = fit
            scores = report["scores"]
            rival = min((k for k in scores if k != "Fk"), key=scores.get)
            report["best_competitor"] = rival
            if scores["Fk"] >= scores[rival]:
                raise _Undetermined(dict(free="无关联模型更优或并列", F0="无畸变解释更优或并列",
                    Hk="畸变单应更优或并列，平面、纯旋转或低视差未排除",
                    H0="单应更优或并列，平面、纯旋转或低视差未排除")[rival])
            independent = _information(radial_fit, weight, sigma, alpha, report)
            g, a, views, residual = radial_fit
            t = _transform(c, s*a)
            ideal = t[1].T @ g @ t[0]
            beta = (1.-a) / a**3
            db = (2.*a-3.) / a**4
            covariance = db[:, None] * report["information"]["corner_covariance"] * db
            report["estimate"] = dict(beta=beta, beta_covariance=covariance, corner_ratio=a,
                    center_px=c, half_diagonal_px=s, F_ideal_px=ideal / np.linalg.norm(ideal),
                    ideal_px=np.stack([c[i]+s[i]*a[i]*views[i][0] for i in range(2)]),
                    sampson_px=residual[:, 0], independent_support=independent,
                    robust_weight=weight / (1.+(residual[:, 0]/sigma)**2))
            report["status"] = "supported"
    except (_Undetermined, np.linalg.LinAlgError, FloatingPointError, cv2.error) as exc:
        report["reason"] = str(exc)
    return report


def estimate_pairs(shapes, features, edges, hold, sigma, **options):
    """在 rig._partition(edges) 之后调用。只索引训练坐标，输出下标回指原候选行。"""
    if edges.keys() != hold.keys() or len(shapes) != len(features):
        raise ValueError("相机或留出分区不一致")
    seen = {}
    batches = {}
    for (i, j), raw in edges.items():
        ids, test = np.asarray(raw), np.asarray(hold[i, j])
        if (not 0 <= i < j < len(features) or ids.ndim != 2 or ids.shape[1] != 2
                or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0)
                or test.dtype != np.bool_ or test.shape != (len(ids),)):
            raise ValueError("候选编号或留出掩码不合法")
        for camera, col in zip((i, j), ids.T):
            if np.any(col >= len(features[camera])):
                raise ValueError("候选编号越界")
            for index, flag in zip(col, test):
                key = camera, int(index)
                if seen.setdefault(key, bool(flag)) != flag:
                    raise ValueError("留出分区切断了候选连通分量")
        rows = np.flatnonzero(~test)
        batches[i, j] = rows, ids[rows], int(test.sum())
    reports = {}
    for (i, j), (rows, ids, withheld) in batches.items():
        pair = estimate_pair([shapes[i], shapes[j]], features[i][ids[:, 0]],
            features[j][ids[:, 1]], sigma, ids=ids, **options)
        pair.update(train_rows=rows, held_out=withheld)
        reports[i, j] = pair
    return reports


def sampson_px(estimate, p, q):
    """给定冻结估计，返回另一组对应的有符号一阶几何误差，分母按原像素计算。"""
    c, s, a = (estimate[k] for k in ("center_px", "half_diagonal_px", "corner_ratio"))
    if len(p) != len(q):
        raise ValueError("左右坐标数不同")
    inv = np.linalg.inv(_transform(c, s*a))
    g = inv[1].T @ estimate["F_ideal_px"] @ inv[0]
    views = [_inverse(_raw(x, center, r), r, u) for x, center, r, u in zip((p, q), c, s, a)]
    return _error("F", g, *views)[:, 0]


def k1_for_focals(estimate, focal_px):
    """外部多视求解给定两机焦距后，转换到 OpenCV 的 k1，不替代多视估计。"""
    f = np.asarray(focal_px, float)
    if f.shape != (2,) or not np.isfinite(f).all() or np.any(f <= 0):
        raise ValueError("请输入两台相机的有限正焦距，单位像素")
    return estimate["beta"] * (f / estimate["half_diagonal_px"])**2


def validate_pairs(directory, output):
    """用当批静态候选单独审查畸变影响。只写报告，不根据留出像点选择或修正标定。"""
    import json
    from pathlib import Path
    from itertools import combinations
    directory, output = Path(directory), Path(output)
    meta = json.loads((directory/"rig.json").read_text(encoding="utf8"))
    shapes = np.asarray(meta["image_shapes"],int)
    sigma = float(meta["sigma_px"])
    samples, used = {}, {}
    with np.load(directory/"pairs.npz",allow_pickle=False) as data:
        for i,j in combinations(range(len(shapes)),2):
            key = f"c{i}_c{j}"
            ids,xy,test = [data[key+"_"+kind] for kind in ("ids","xyxy","held_out")]
            if (ids.shape!=(len(xy),2) or xy.shape!=(len(ids),4)
                    or test.dtype.kind!="b" or test.shape!=(len(ids),)):
                raise ValueError("静态对应表有误")
            for camera,col in zip((i,j),ids.T):
                for k,m in zip(col,test):
                    if used.setdefault((camera,int(k)),bool(m))!=m:
                        raise ValueError("一个背景特征出现在训练和留出两个分区")
            tag=key+"_sampson_px"
            raw=data[tag] if tag in data.files else None
            samples[key]=(i,j,ids,xy,test,raw)
    # 先统一拟合，任何留出误差都不允许反馈到拟合过程。
    fitted={}
    for name,(i,j,ids,xy,test,_) in samples.items():
        train=~test
        fitted[name]=estimate_pair(shapes[[i,j]],xy[train,:2],xy[train,2:],sigma,ids=ids[train])
    def stats(a):
        v=np.abs(a)
        if not np.isfinite(v).all():
            raise ArithmeticError("静态像差无效")
        return dict(n=len(v),median_px=float(np.median(v)) if len(v) else None,
                    p95_px=float(np.percentile(v,95)) if len(v) else None,
                    rms_px=float(np.sqrt(np.mean(v*v))) if len(v) else None)
    results={}
    for key,(i,j,ids,xy,test,raw) in samples.items():
        m=fitted[key]
        note=dict(status=m["status"],train=int((~test).sum()),held=int(test.sum()),
                  reason=m.get("reason"),initial_epipolar=stats(raw[test]) if raw is not None else None)
        if m["status"]=="supported":
            e=m["estimate"]
            trial=sampson_px(e,xy[test,:2],xy[test,2:]) if test.any() else np.zeros(0)
            note.update(radial_epipolar=stats(trial),beta=e["beta"].tolist(),
                        beta_covariance=e["beta_covariance"].tolist())
        results[key]=note
    doc=dict(pairs=results,scope="静态背景复核。同一候选子集，均含可能误配。两视图假设不等于多机整体标定或硬件参数。",
             used_for_model=False,unit="px",sigma_px=sigma)
    output.mkdir(parents=True,exist_ok=True)
    with (output/"radial_pairs.json").open("x",encoding="utf8") as f:
        json.dump(doc,f,ensure_ascii=False,allow_nan=False,indent=2)
    print("相机对",len(results),"局部径向模型可检",sum(x["status"]=="supported" for x in results.values()),flush=True)


if __name__=="__main__":
    import os
    import sys
    if len(sys.argv)!=2:
        raise SystemExit("radial_pairs.py <静态标定目录>")
    validate_pairs(sys.argv[1],os.environ["OUTPUT"])
