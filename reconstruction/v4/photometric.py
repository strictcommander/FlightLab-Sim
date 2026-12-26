"""只用当前一批投影几何和整数像素核验随刚体运动的纹理。

四个不同观测必须形成双向唯一匹配的闭环。两组不共享图像的射线对独立测深，
相互回投验证。同机位的静止纹理是假设竞争者，不把未知当作背景。
"""
from itertools import combinations
from pathlib import Path
import argparse
import json
import os
import time

import cv2
import numpy as np
from scipy.special import gammaincinv

from surface import _distort, _prepare, _project, _undistort, _unit


# 固定显著性水平。单轴、二维像点和三维交会各用对应自由度的卡方检验。
_Z, _PIX, _SPACE = np.sqrt(2*gammaincinv(np.array([.5, 1., 1.5]), .999))
_Q = 1./np.sqrt(12)
_HALF = 4
_Y, _X = np.mgrid[-_HALF:_HALF+1, -_HALF:_HALF+1]
_STEPS = np.column_stack([_X.ravel(), _Y.ravel()]).astype(np.int32)
_RING = np.max(abs(_STEPS), axis=1) >= 2
# 按不重叠 2×2 区域计独立灰度支持，中心 3×3 留作强度留验。
_DOF = int(_RING.sum()//4)
_CORR = max(.8, float(np.tanh(_Z/np.sqrt(_DOF-3))))
_EVIDENCE = np.log(19.)


def _jacobian(v, ray):
    """单位机体系光线在带畸变图像上的投影微分。"""
    q = ray @ v['R'].T
    x, y = (q[:, :2]/q[:, 2, None]).T
    _, _, a, b, c = _distort(x, y, v['d'], jac=True)
    dx = v['R'][0]-x[:, None]*v['R'][2]
    dy = v['R'][1]-y[:, None]*v['R'][2]
    u = v['K'][0, 0]*(a[:, None]*dx+b[:, None]*dy)
    w = v['K'][1, 1]*(b[:, None]*dx+c[:, None]*dy)
    return np.stack([u, w], axis=1)/q[:, 2, None, None]


def _features(view):
    v = _prepare(view)
    image = v['image']
    h, w = image.shape
    # 不平滑图像。用正交高频差分的中位绝对值估计灰度噪声。
    part = image[:h//2*2, :w//2*2]
    diag = (part[0::2, 0::2].astype(np.int16)+part[1::2, 1::2]
            -part[1::2, 0::2]-part[0::2, 1::2])
    noise = max(_Q, np.median(np.abs(diag))/1.3489795)
    detector = cv2.FastFeatureDetector_create(threshold=int(np.ceil(_Z*np.sqrt(2)*noise)),
                                             nonmaxSuppression=True)
    points = detector.detect(image, v['mask'])
    xy = np.array([p.pt for p in points], np.int32).reshape(-1, 2)
    keep = ((xy >= _HALF).all(1) & (xy < [w-_HALF, h-_HALF]).all(1))
    xy = xy[keep]
    sigma = float(view.get('reprojection_sigma_px', 0.))
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError('相机重投影标准差必须为非负有限值')
    sigma = np.hypot(sigma, _Q)
    if len(xy):
        uv = _undistort(xy, v)
        rays = _unit(np.column_stack([uv, np.ones(len(xy))]) @ v['R'])
    else:
        rays = np.empty((0, 3))
    jac = _jacobian(v, rays)
    jac2 = jac @ jac.transpose(0, 2, 1)
    small = np.sqrt(np.linalg.eigvalsh(jac2)[:, 0])
    scale = np.linalg.det(jac2)**.25
    if not np.all(np.isfinite(small) & (small > 0.)):
        raise ValueError('光线局部投影退化')
    v.update(xy=xy, rays=rays, jac=jac, scale=scale, noise=float(noise),
             sigma=sigma, angular=sigma/small, c=int(view['c']), i=int(view['i']))
    return v


def _epipolar(v, axis, basis):
    """同一三维点的两条光线和基线共面。以绕基线的角度建立极线检索表。"""
    ray = v['rays']
    angles = ray @ basis.T
    sine = np.linalg.norm(angles, axis=1)
    error = np.divide(v['angular'], sine, out=np.full(len(ray), np.inf), where=sine > 0.)
    theta = np.arctan2(angles[:, 1], angles[:, 0])
    u = _unit(axis-(ray@axis)[:, None]*ray)
    w = np.cross(ray, u)
    chart = v['jac'] @ np.stack((u, w), axis=2)
    return theta, error, chart/v['scale'][:, None, None]


def _baselines(a, b):
    delta = b['C']-a['C']
    length = np.linalg.norm(delta)
    if length == 0:
        return None
    axis = delta/length
    e = np.cross(np.eye(3)[np.argmin(abs(axis))], axis)
    e /= np.linalg.norm(e)
    return axis, np.stack((e, np.cross(axis, e)))


def _ranges(a, b, i, j):
    """射线最近点参数，保留正深度且交会角可分辨的观测。"""
    ua, ub = a['rays'][i], b['rays'][j]
    delta = b['C']-a['C']
    cosine = np.einsum('ij,ij->i', ua, ub)
    det = np.maximum(0., 1.-cosine*cosine)
    usable = det > _Z**2*(a['angular'][i]**2+b['angular'][j]**2)
    x, y = ua@delta, ub@delta
    da = (x-cosine*y)/np.where(usable, det, 1.)
    db = (cosine*x-y)/np.where(usable, det, 1.)
    return da, db, usable & (da > 0) & (db > 0)


def _candidates(a, b, aa, bb):
    theta, err, _ = aa
    phi, uncertainty, _ = bb
    valid = np.flatnonzero(np.isfinite(uncertainty) & (_Z*uncertainty < 1.))
    if not len(valid):
        return
    order = valid[np.argsort(phi[valid])]
    longitude = np.concatenate([phi[order]+offset for offset in (-2*np.pi, 0., 2*np.pi)])
    bound = np.max(uncertainty[order])
    good = np.flatnonzero(np.isfinite(err) & (_Z*err < 1.))
    for start in range(0, len(good), 512):
        p = good[start:start+512]
        width = _Z*np.hypot(err[p], bound)
        lower = np.searchsorted(longitude, theta[p]-width)
        upper = np.searchsorted(longitude, theta[p]+width, side='right')
        lengths = upper-lower
        rows = np.repeat(np.arange(len(p)), lengths)
        if not len(rows):
            continue
        k = lower[rows]+np.arange(len(rows))-(np.cumsum(lengths)-lengths)[rows]
        i, j = p[rows], order[k % len(order)]
        close = abs(longitude[k]-theta[i]) <= _Z*np.hypot(err[i], uncertainty[j])
        i, j = i[close], j[close]
        da, db, ok = _ranges(a, b, i, j)
        if ok.any():
            yield i[ok], j[ok], da[ok], db[ok]


def _raw(v, xy, basis=None):
    """只抓取整数位置原灰度，旋转尺度来自对应射线，无插值或标签传播。"""
    if basis is None:
        pos = xy[:, None]+_STEPS
    else:
        pos = xy[:, None]+np.rint(_STEPS.astype('f') @ basis.astype('f').transpose(0, 2, 1)).astype(np.int32)
    h, w = v['image'].shape
    x, y = pos[:, :, 0], pos[:, :, 1]
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    gray = np.zeros(x.shape, np.float32)
    gray[inside] = v['image'][y[inside], x[inside]]
    return gray, inside.all(axis=1)


def _strength(first, second, noise_a, noise_b):
    """外围纹理估计局部曝光增益和偏置，中心像素独立检验。"""
    a, b = first[:, _RING], second[:, _RING]
    ma, mb = a.mean(1), b.mean(1)
    a -= ma[:, None]
    b -= mb[:, None]
    sa = np.sqrt((a*a).mean(1))
    sb = np.sqrt((b*b).mean(1))
    good = (sa > noise_a) & (sb > noise_b)
    sa, sb = np.maximum(sa, noise_a), np.maximum(sb, noise_b)
    corr = np.clip((a*b).mean(1)/(sa*sb), -1., 1.)
    mid = first.shape[1]//2
    difference = (first[:, mid]-ma)/sa - (second[:, mid]-mb)/sb
    variance = np.maximum(2*(1-corr), (noise_a/sa)**2+(noise_b/sb)**2)
    accepted = good & (corr >= _CORR) & (difference**2 <= _Z**2*variance)
    return corr, accepted


def _match(a, b):
    """只保留两侧均有唯一可行候选的对应，不以最小误差挑选重复纹理。"""
    na, nb = len(a['xy']), len(b['xy'])
    ab, ba = np.full(na, -1, np.int32), np.full(nb, -1, np.int32)
    score = np.full(na, np.nan, np.float32)
    rivals_a = np.zeros(na, np.int32)
    rivals_b = np.zeros(nb, np.int32)
    base = _baselines(a, b)
    tried = 0
    if base is not None and na and nb:
        aa, bb = _epipolar(a, *base), _epipolar(b, *base)
        for i, j, da, db in _candidates(a, b, aa, bb):
            tried += len(i)
            for start in range(0, len(i), 2048):
                s = slice(start, start+2048)
                u, v = i[s], j[s]
                step_a, step_b = da[s]/a['scale'][u], db[s]/b['scale'][v]
                spacing = np.maximum(step_a, step_b)
                pa, va = _raw(a, a['xy'][u], aa[2][u]*(spacing/step_a)[:, None, None])
                pb, vb = _raw(b, b['xy'][v], bb[2][v]*(spacing/step_b)[:, None, None])
                corr, accept = _strength(pa, pb, a['noise'], b['noise'])
                take = va & vb & accept
                r, t = u[take], v[take]
                np.add.at(rivals_a, r, 1)
                np.add.at(rivals_b, t, 1)
                ab[r], ba[t], score[r] = t, r, corr[take]
    rows = np.flatnonzero(rivals_a == 1)
    rows = rows[rivals_b[ab[rows]] == 1]
    target = ab[rows]
    ab.fill(-1)
    ba.fill(-1)
    ab[rows], ba[target] = target, rows
    return ab, ba, score, rivals_a, rivals_b, tried


def _fixed_intensity(first, second, noise_a, noise_b):
    """固定相机的静态假设必须通过传感器噪声检验，不能由匹配残差放宽阈值。

    外围样本只估计统一曝光增益和偏置。余下九个像素单独检验，中心另查一次。
    """
    a, b = first[:, _RING].astype(float), second[:, _RING].astype(float)
    ma, mb = a.mean(1), b.mean(1)
    u, v = a-ma[:, None], b-mb[:, None]
    energy = (u*u).sum(1)
    gain = np.divide((u*v).sum(1), energy, out=np.zeros(len(a)), where=energy > 0)
    variance = noise_b**2 + gain**2*noise_a**2
    residual = v-gain[:, None]*u
    dof = a.shape[1]-2
    stable = (gain > 0) & ((residual*residual).sum(1) <= variance*2*gammaincinv(dof/2, .999))
    # 包括由外围估计增益和偏置带来的预测方差，不使用被检验样本调节噪声。
    inner = first[:, ~_RING]-ma[:, None]
    diff = second[:, ~_RING]-mb[:, None]-gain[:, None]*inner
    var = variance[:, None]*(1+1./a.shape[1]+inner**2/np.where(energy > 0, energy, 1.)[:, None])
    stable &= np.all(diff**2 <= _Z**2 * var, axis=1)
    return stable


def _same_camera(a, b):
    """固定相机同一像素处的静态假设。纹理相似但极线不可分辨时不作负证据。"""
    xy = a['xy']
    if (a['image'].shape != b['image'].shape or not np.array_equal(a['K'], b['K'])
            or not np.array_equal(a['d'], b['d'])):
        raise ValueError('同机位静态检验需要同一幅面和相同的内参、畸变')
    fixed = np.zeros(len(xy), bool)
    score = np.zeros(len(xy))
    base = _baselines(a, b)
    if base is None:
        return fixed, score
    axis = base[0]
    da = a['rays']
    db = (da @ a['R'].T) @ b['R']
    n1, n2 = np.cross(da, axis), np.cross(db, axis)
    residual = abs(np.sum(n1*db, axis=1))
    denom = np.hypot(a['angular']*np.linalg.norm(n2, axis=1),
                     b['sigma']/a['scale']*np.linalg.norm(n1, axis=1))
    contradicted = residual > _Z*denom
    for start in range(0, len(xy), 2048):
        part = slice(start, start+2048)
        first, ok1 = _raw(a, xy[part])
        second, ok2 = _raw(b, xy[part])
        corr, bright = _strength(first, second, a['noise'], b['noise'])
        stable = _fixed_intensity(first, second, a['noise'], b['noise'])
        fixed[part] = contradicted[part] & ok1 & ok2 & bright & stable
        score[part] = np.maximum(0., corr)
    return fixed, score


def _triangulate(a, b, i, j):
    da, db, ok = _ranges(a, b, i, j)
    if not ok.all():
        raise ValueError('三角交会输入存在不可分辨的射线')
    pa = a['C']+da[:, None]*a['rays'][i]
    pb = b['C']+db[:, None]*b['rays'][j]
    ja = a['jac'][i]/(da*a['sigma'])[:, None, None]
    jb = b['jac'][j]/(db*b['sigma'])[:, None, None]
    ia = ja.transpose(0, 2, 1) @ ja
    ib = jb.transpose(0, 2, 1) @ jb
    covariance = np.linalg.inv(ia+ib)
    points = (covariance @ (ia @ pa[:, :, None]+ib @ pb[:, :, None]))[:, :, 0]
    return points, covariance


def _quad(points, frames):
    """两对独立三角化后做三维一致性及双向重投影检验。"""
    a, b, c, d = frames
    x, cx = _triangulate(a, b, points[0], points[1])
    y, cy = _triangulate(c, d, points[2], points[3])
    delta = x-y
    distance = np.sum(delta*np.linalg.solve(cx+cy, delta[:, :, None])[:, :, 0], axis=1)
    valid = distance <= _SPACE**2
    worst = np.zeros(len(valid))
    for j, v in enumerate(frames):
        estimate, cov = (y, cy) if j < 2 else (x, cx)
        u, w, positive = _project(v, estimate)
        residual = np.column_stack([u, w])-v['xy'][points[j]]
        ray = estimate-v['C']
        jac = _jacobian(v, _unit(ray))/np.linalg.norm(ray, axis=1)[:, None, None]
        observed = jac @ cov @ jac.transpose(0, 2, 1) + np.eye(2)*v['sigma']**2
        mahal = np.sum(residual*np.linalg.solve(observed, residual[:, :, None])[:, :, 0], axis=1)
        # 交叉投影的误差还须落在本次真实检验的图像窗口内。
        err = np.linalg.norm(residual, axis=1)
        valid &= positive & (mahal <= _PIX**2) & (err <= _HALF)
        worst = np.maximum(worst, err)
    return valid, x, y, worst


def _groups(views, cams):
    """按观测方位选同机位的近邻曝光，再以另外两幅图提供独立基线。"""
    if all('dir' in v for v in views):
        directions = _unit(np.asarray([v['dir'] for v in views], float))
    else:
        # 未给物体中心方向时，直接比较相机光轴的方位。
        directions = np.stack([-v['R'][2] for v in cams])
    affinity = directions@directions.T
    pairs = set()
    for i, a in enumerate(cams):
        same = [j for j, b in enumerate(cams) if i != j and a['c'] == b['c'] and a['i'] != b['i']]
        for j in sorted(same, key=lambda k: (-affinity[i, k], abs(cams[k]['i']-a['i']), k))[:2]:
            pairs.add(tuple(sorted((i, j))))
    groups = []
    for i, j in sorted(pairs):
        overlap = np.minimum(affinity[i], affinity[j])
        others = [int(k) for k in np.argsort(-overlap, kind='stable') if k not in (i, j)]
        if len(others) >= 2:
            groups.append((i, j, others[0], others[1]))
    return sorted(pairs), groups


def _proof(group, cams, edges, score, static):
    a, b, c, d = group
    source = np.flatnonzero(edges[a, b] >= 0)
    indices = np.stack([source, edges[a, b][source], edges[a, c][source], edges[a, d][source]])
    indices = indices[:, np.all(indices >= 0, axis=0)]
    for i, j in ((1, 2), (1, 3), (2, 3)):
        indices = indices[:, edges[group[i], group[j]][indices[i]] == indices[j]]
    cycles = indices.shape[1]
    if not cycles:
        return None, (0, 0, 0)
    # 两个方向都必须有独立强度证据说明运动比固定像素更可信。
    dx = cams[a]['xy'][indices[0]]-cams[b]['xy'][indices[1]]
    observed = np.linalg.norm(dx, axis=1)
    moved = observed > _PIX*np.hypot(cams[a]['sigma'], cams[b]['sigma'])
    matched = score[a, b][indices[0]].astype(float)
    variance = np.maximum(1.-matched**2, np.finfo(np.float32).eps)
    fixed = np.maximum(static[a, b][indices[0]], static[b, a][indices[1]])
    log_gain = .5*_DOF*np.log(np.maximum(1.-fixed**2, np.finfo(np.float32).eps)/variance)
    moved &= log_gain > _EVIDENCE
    indices = indices[:, moved]
    n_motion = int(moved.sum())
    if not n_motion:
        return None, (cycles, 0, 0)
    good, x, y, err = _quad(indices, [cams[q] for q in group])
    result = dict(indices=indices[:, good], xyz_first=x[good], xyz_second=y[good],
                  cross_error_px=err[good], log_gain=log_gain[moved][good])
    return result, (cycles, n_motion, int(good.sum()))


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def _save_json(path, data):
    with path.open('x', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False, default=_json)


def _save_image(path, image):
    ok, buffer = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('无法编码证据图像')
    with path.open('xb') as file:
        file.write(buffer.tobytes())


def verify(views, out, *, xyz=None):
    """返回新视图和报告。可选本轮三维点仅用于重算已知点的掩码统计。"""
    start = time.perf_counter()
    out = Path(out)
    names = [str(view['name']) for view in views]
    if not views or len(names) != len(set(names)) or len(set((v['c'], v['i']) for v in views)) != len(views):
        raise ValueError('需要非空且互不重复的视图和曝光')
    if any(not name or name in ('.', '..') or '/' in name or '\\' in name for name in names):
        raise ValueError('无效的视图名')
    for path in ('views.json', 'photometric.json', 'source', 'witness', *(s+'.png' for s in names)):
        if (out/path).exists():
            raise FileExistsError(out/path)
    if xyz is not None:
        xyz = np.asarray(xyz, float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.all(np.isfinite(xyz)):
            raise ValueError('本轮核验点坐标无效')
    out.mkdir(parents=True, exist_ok=True)
    (out/'source').mkdir()
    (out/'witness').mkdir()
    cams = [_features(v) for v in views]
    pairs, groups = _groups(views, cams)
    n = [len(v['xy']) for v in cams]
    moving = [np.zeros(k, np.int32) for k in n]
    stationary = [np.zeros(k, np.int32) for k in n]
    rivals = [np.zeros(k, bool) for k in n]
    static, score, edges = {}, {}, {}
    active = sorted(set(pairs).union(tuple(sorted(q)) for group in groups for q in combinations(group, 2)))
    pair_report = []
    for i, j in active:
        a, b = cams[i], cams[j]
        ab, ba, rho, ra, rb, tried = _match(a, b)
        edges[i, j], edges[j, i] = ab, ba
        rivals[i] |= ra > 0
        rivals[j] |= rb > 0
        if (i, j) in pairs:
            score[i, j] = rho
            for r, s in ((i, j), (j, i)):
                fixed, corr = _same_camera(cams[r], cams[s])
                static[r, s] = corr
                stationary[r] += fixed
        pair_report.append(dict(views=[i, j], candidates=tried, mutual=int((ab >= 0).sum())))
    group_report = []
    for number, group in enumerate(groups):
        proof, stats = _proof(group, cams, edges, score, static)
        group_report.append(dict(views=group, cycles=stats[0], moving=stats[1], verified=stats[2]))
        if proof is None or not stats[2]:
            continue
        locations = []
        for k, i in enumerate(group):
            ids = proof['indices'][k]
            moving[i][ids] += 1
            locations.append(cams[i]['xy'][ids])
        with (out/'witness'/f'group_{number:04d}.npz').open('xb') as file:
            np.savez_compressed(file, views=group, xy=np.stack(locations), **proof)
    updated, metadata, summaries = [], [], []
    for j, (view, v) in enumerate(zip(views, cams)):
        mask = v['mask'].copy()
        x, y = v['xy'].T
        old = mask[y, x]
        # 同一位置若同时存在静止和刚性运动的证据，记录冲突，不据此增加或撤回。
        plus, minus = moving[j] > 0, stationary[j] >= 2
        conflict = minus & (plus | rivals[j])
        positive, negative = plus & ~conflict, minus & ~conflict
        add = positive & (old == 127)
        remove = negative & (old == 255)
        mask[y[add], x[add]] = 255
        mask[y[remove], x[remove]] = 127
        source = np.zeros_like(mask)
        source[y, x] = np.select([conflict, positive, negative], [4, 2, 3], default=1)
        name = names[j]
        _save_image(out/(name+'.png'), mask)
        _save_image(out/'source'/(name+'.png'), source)
        with (out/'witness'/(name+'.npz')).open('xb') as file:
            np.savez_compressed(file, xy=v['xy'], mask_before=old, moving=moving[j], stationary=stationary[j],
                                competing_match=rivals[j], source=source[y, x])
        summary = dict(name=name, candidates=n[j], noise_dn=v['noise'], sigma_px=float(v['sigma']),
                       moving=int(positive.sum()), static=int(negative.sum()), added=int(add.sum()),
                       withdrawn=int(remove.sum()), conflicts=int(conflict.sum()))
        summaries.append(summary)
        result = {k: obj for k, obj in view.items() if k not in ('image', 'mask', 'votes')}
        touch = bool(np.any(mask[[0, -1], :] == 255) or np.any(mask[:, [0, -1]] == 255))
        result.update(fg=int((mask == 255).sum()), unknown=int((mask == 127).sum()),
                      touches=touch, complete=bool(v['complete'] and not touch), photometric=summary)
        if xyz is not None:
            u, w, valid = _project(v, xyz)
            ix, iy = np.rint(u), np.rint(w)
            valid &= (ix >= 0) & (ix < mask.shape[1]) & (iy >= 0) & (iy < mask.shape[0])
            labels = mask[iy[valid].astype(int), ix[valid].astype(int)]
            result.update(conflicts=int((labels == 0).sum()), verified=int((labels == 255).sum()))
        else:
            for key in ('conflicts', 'verified'):
                if key in result:
                    result['input_'+key] = result.pop(key)
        metadata.append(result)
        updated.append(dict(result, image=view['image'], mask=mask))
    report = dict(views=summaries, pairs=pair_report, groups=group_report, threshold_ncc=_CORR,
                  source_codes={'0': '未测', '1': '有纹理但证据不足', '2': '刚性运动支持',
                                '3': '静止纹理与刚体矛盾', '4': '证据冲突，保留原标签'},
                  notes=['证据限于实测的整数像素中心。0 背景不改，未确认的未知区不扩张。',
                         '只有同机位两次静止检验均排除刚性解释且无竞争对应时，才将原前景撤为未知。',
                         '观测到的是纹理随所解刚体运动的一致性，无法据此鉴别化学成分或不可见部分。'])
    for key in ('candidates', 'moving', 'static', 'added', 'withdrawn', 'conflicts'):
        report[key] = sum(item[key] for item in summaries)
    report['seconds'] = time.perf_counter()-start
    _save_json(out/'views.json', metadata)
    _save_json(out/'photometric.json', report)
    return updated, report


if __name__ == '__main__':
    from fusion import read_views
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('map', type=Path, nargs='?')
    args = parser.parse_args()
    points = None
    if args.map is not None:
        with np.load(args.map, allow_pickle=False) as data:
            points = data['xyz']
    _, result = verify(read_views(args.root), Path(os.environ.get('OUTPUT', '/out')), xyz=points)
    print({key: result[key] for key in ('candidates', 'moving', 'static', 'added', 'withdrawn', 'conflicts', 'seconds')})
