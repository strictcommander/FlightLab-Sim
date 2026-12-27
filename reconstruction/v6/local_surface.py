"""由原片的双向纹理和异时异机交会测量局部表面元素，只输出有证据的位置与法向。

命令行依次传入 map.npz、暗点检测目录、identity.npz 和光度核验目录。
位置为机体系相对长度，法向朝向观测侧。两组共享本轮相机及刚体解。
"""
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import chi2

from bundle import project_rows
from clips import image, manifest, write_json
from detect_all import read
from grow import load_map
from surface import _undistort


# 原片整像素采样，不在畸变图或灰度图上做插值。窗口大小不表示斑点的尺寸。
_HALF, _PAD = 6, 18
_V, _U = np.mgrid[-_HALF:_HALF+1, -_HALF:_HALF+1]
_GRID = np.column_stack((_U.ravel(), _V.ravel()))
_RING = np.max(abs(_GRID), axis=1) >= 2
_MIDDLE = np.flatnonzero(~_RING)
_CHI = chi2.ppf(.999, np.arange(1, 4))
_TEXTURE = chi2.ppf(.999, (2*_HALF-1)**2)
_CORR, _ANGLE = .8, 15.
# 用每个 2×2 区块一个样本度量相关峰宽度，两个方向不重复计数。
_PROFILE = np.exp(chi2.ppf(.95, 2) / (_RING.sum()//4))
_Q = 1/np.sqrt(12.)
_TAGS = ('out_of_frame', 'background', 'static_or_conflict', 'weak_texture')


class Unknown(Exception):
    """图像证据不足和输入损坏必须分开处理。"""


def _unit(a):
    return a/np.linalg.norm(a, axis=-1, keepdims=True)


def _angle(cosine):
    return np.degrees(np.arccos(np.clip(cosine, -1., 1.)))


def _observe(cam, row, det, uv, g, mask, source):
    cx, cy = center = np.rint(uv).astype(int)
    if min(cx, cy, g.shape[1]-cx-1, g.shape[0]-cy-1) < _PAD:
        raise Unknown('out_of_frame')
    box = np.s_[cy-_PAD:cy+_PAD+1, cx-_PAD:cx+_PAD+1]
    core = np.s_[_PAD-_HALF:_PAD+_HALF+1, _PAD-_HALF:_PAD+_HALF+1]
    labels, types = mask[box], source[box]
    if not np.isin(labels, [0, 127, 255]).all() or types.max() > 4:
        raise ValueError('光度掩码或来源无效')
    if np.any(labels[core] == 0):
        raise Unknown('background')
    if np.any(types[core] >= 3):
        raise Unknown('static_or_conflict')
    patch = g[box].copy()
    a = patch[core].astype(float)
    # 原始正交差分必须在两个方向上都含可辨认的纹理。
    h = np.stack((a[1:-1, 2:]-a[1:-1, :-2], a[2:, 1:-1]-a[:-2, 1:-1]), -1).reshape(-1, 2)
    lo = np.linalg.eigvalsh(h.T@h)[0]
    noise = cam['noise']
    if lo <= 2*noise**2*_TEXTURE:
        raise Unknown('weak_texture')
    values = a.ravel()
    ring = values[_RING]
    if ring.std() <= np.sqrt(_CHI[0])*noise:
        raise Unknown('weak_texture')
    rays = _undistort(np.vstack((uv, center+_GRID)), cam)
    rays = np.column_stack((rays, np.ones(len(rays)))) @ cam['R']
    return dict(cam, row=row, det=det, uv=uv, center=center, direction=_unit(rays[0]),
                rays=rays[1:], patch=patch, clear=(labels != 0) & (types < 3),
                center_mask=labels[_PAD, _PAD], center_type=types[_PAD, _PAD],
                data=(values-ring.mean())/ring.std(), relative_noise=noise/ring.std())


def _observations(path, dark, identity, photo):
    r, x, poses, q, _, _ = load_map(path)
    with np.load(path, allow_pickle=False) as data:
        xy, err = data['xy'], data['residual']
    with np.load(identity, allow_pickle=False) as data:
        repeated = data['repeatable'].astype(bool)
    with Path(identity).with_name('points_3d.csv').open(encoding='utf-8') as fp:
        rows = [(int(d['id']), bool(d['possible_same_id']), [float(d[k]) for k in ('x_rel','y_rel','z_rel')])
                for d in csv.DictReader(fp)]
    if (repeated.shape != (len(x),) or [d[0] for d in rows] != list(range(len(x)))
            or not np.array_equal(np.array([d[2] for d in rows], dtype=x.dtype).reshape(-1, 3), x)):
        raise ValueError('身份编号或机体系坐标与本次建图不匹配')
    ties = np.array([d[1] for d in rows], bool)
    if not np.isfinite(err).all() or xy.shape != (len(q), 2) or err.shape != xy.shape:
        raise ValueError('图像测量表或残差不完整')
    meta = manifest()
    # 以各机全部原始观测残差的二维模中位数估计单坐标误差，保留像素量化下限。
    sigma = {int(c): float(max(_Q, np.median(np.linalg.norm(err[q[:, 1] == c], axis=1))
                               /np.sqrt(2*np.log(2)))) for c in np.unique(q[:, 1])}
    views = {}
    for v in json.loads((photo/'views.json').read_text(encoding='utf-8')):
        c, i = int(v['c']), int(v['i'])
        R, t = poses[i]
        values = (r['K'][c], r['dist'][c], r['R'][c]@R, r['R'][c]@t+r['t'][c])
        if ((c, i) in views or v['name'] != f'{c}_{i}'
                or v['original'] != meta['streams'][c]['files'][i]
                or not all(np.allclose(v[k], w, rtol=0, atol=1e-9)
                           for k, w in zip(('K','dist','R','t'), values))):
            raise ValueError('光度视图与本次建图或原片清单不一致')
        K, d, M, b = values
        if K[0, 0] != K[1, 1] or K[0, 1] or np.any(d[2:] != 0):
            raise ValueError('需要与 bundle 一致的方形像素双径向模型')
        noise = float(v['photometric']['noise_dn'])
        if not (np.isfinite(noise) and noise > 0):
            raise ValueError('灰度噪声无效')
        views[c, i] = dict(name=v['name'], c=c, i=i, K=K, d=d, R=M, t=b, C=-M.T@b, noise=noise)
    groups = defaultdict(list)
    count = [Counter() for _ in x]
    samples = [[] for _ in x]
    for row, (i, c, j, k) in enumerate(q):
        if (c, i) not in views:
            count[j]['uninspected'] += 1
        elif repeated[j] and not ties[j]:
            groups[c, i].append(row)
    for (c, i), idx in sorted(groups.items()):
        cam = dict(views[c, i], sigma=sigma[c])
        spots = read(dark, c, i)
        labels = q[idx, 3]
        if (len(np.unique(q[idx, 2])) != len(idx) or len(np.unique(labels)) != len(idx)
                or np.any(labels < 0) or not np.allclose(spots[labels, :2], xy[idx], atol=1e-5, rtol=0)):
            raise ValueError('原始检测编号重复或不匹配')
        g = image(c, i, meta)
        mask, source = [cv2.imread(str(p/(cam['name']+'.png')), cv2.IMREAD_UNCHANGED)
                        for p in (photo, photo/'source')]
        if not all(m is not None and m.shape == g.shape and m.dtype == np.uint8 for m in (mask, source)):
            raise ValueError('光度证据与原片尺寸或类型不匹配')
        for row in idx:
            _, _, j, k = q[row]
            try:
                samples[j].append(_observe(cam, row, k, xy[row], g, mask, source))
            except Unknown as exc:
                count[j][str(exc)] += 1
        del g, mask, source
    return x, q, repeated, ties, samples, count, sigma, len(groups)


def _split(obs):
    # 两个时间段不重叠，每段选不同相机。只按射线交角最大化较弱组的交会信息。
    pairs = []
    for a, b in combinations(obs, 2):
        if a['c'] != b['c']:
            gain = 1-abs(a['direction']@b['direction'])
            pairs.append((min(a['i'], b['i']), max(a['i'], b['i']), gain, (a, b)))
    best = None
    for t in sorted({u[1] for u in pairs}):
        left = max((u for u in pairs if u[1] <= t), key=lambda u: u[2], default=None)
        right = max((u for u in pairs if u[0] > t), key=lambda u: u[2], default=None)
        if left and right:
            key = sorted((left[2], right[2]))
            if best is None or key > best[0]:
                best = (key, (*left[3], *right[3]))
    if best is None:
        raise Unknown('insufficient_split')
    return best[1]


def _project(pair, x):
    # 用机体到相机的原始刚体姿态回投，保留畸变对位置不确定性的影响。
    R, C, K, d = [np.stack([v[k] for v in pair]) for k in ('R', 'C', 'K', 'd')]
    y = np.einsum('nij,nj->ni', R, x-C)
    if np.any(y[:, 2] <= 0):
        raise Unknown('behind_camera')
    uv, jac, _ = project_rows(y, K, d, True)
    return uv-np.stack([v['uv'] for v in pair]), jac@R


def _solve(h, b):
    if np.linalg.matrix_rank(h) < 3:
        raise Unknown('weak_parallax')
    return np.linalg.solve(h, b)


def _position(pair):
    # 各组直接用原始像点射线重建；初值和优化均不使用另一组测量或建图三维点。
    rays = np.stack([v['direction'] for v in pair])
    C = np.stack([v['C'] for v in pair])
    sigma = np.repeat([v['sigma'] for v in pair], 2)
    P = np.eye(3)-rays[:, :, None]*rays[:, None, :]
    x = _solve(P.sum(0), np.einsum('nij,nj->i', P, C))
    for _ in range(12):
        e, j = _project(pair, x)
        A, b = j.reshape(-1, 3)/sigma[:, None], e.ravel()/sigma
        h = A.T@A
        step = _solve(h, A.T@b)
        if np.linalg.norm(A@step) < 1e-7:
            break
        x = x-step
    else:
        raise Unknown('unstable_position')
    if b@b > _CHI[0]:
        raise Unknown('center_reprojection')
    cov = _solve(h, np.eye(3))
    if any((d@(x-c))**2 <= _CHI[0]*(d@cov@d) for d, c in zip(rays, C)):
        raise Unknown('weak_parallax')
    return x, cov, np.linalg.norm(e, axis=1)


def _transfer(x, cov, pair):
    e, J = _project(pair, x)
    for u, j, v in zip(e, J, pair):
        obs = j@cov@j.T+v['sigma']**2*np.eye(2)
        if u@np.linalg.solve(obs, u) > _CHI[1]:
            raise Unknown('center_transfer')
    return np.linalg.norm(e, axis=1)


def _warp(a, b, x, normals, inspect=False):
    """只取双向映射实际落入的原始像素；中心九像素不参与对比度和法向估计。"""
    n = len(normals)
    cost = np.full(n, np.inf)
    rho = np.full(n, np.nan)
    tested = np.zeros(n, bool)
    den = normals @ a['rays'].T
    num = normals @ (x-a['C'])
    visible = (num < 0) & (den.max(1) < 0)
    idx = np.flatnonzero(visible)
    if not len(idx):
        return cost, rho, tested
    # 原图射线与平面交点直接变换到另一台相机，不重采样图像。
    u, v, w = (a['rays']@b['R'].T).T
    dx, dy, dz = b['R']@(a['C']-b['C'])
    K, d = b['K'], b['d']
    z = num[idx, None]/den[idx]
    depth = z*w+dz
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        p, q = (z*u+dx)/depth, (z*v+dy)/depth
        r = p*p+q*q
        f = K[0, 0]*(1+r*(d[0]+r*d[1]))
        cx, cy = K[:2, 2]-b['center']
        uu, vv = np.rint(f*p+cx), np.rint(f*q+cy)
    inside = np.all((depth > 0) & (abs(uu) <= _PAD) & (abs(vv) <= _PAD), axis=1)
    ix, iy = uu[inside].astype(int)+_PAD, vv[inside].astype(int)+_PAD
    clear = b['clear'][iy, ix].all(1)
    idx = idx[inside][clear]
    if not len(idx):
        return cost, rho, tested
    y = b['patch'][iy[clear], ix[clear]].astype(float)
    ring = y[:, _RING]
    avg, sd = ring.mean(1), ring.std(1)
    contrast = sd > np.sqrt(_CHI[0])*b['noise']
    sd = np.maximum(sd, b['noise'])
    y = (y-avg[:, None])/sd[:, None]
    corr = np.clip((y[:, _RING]@a['data'][_RING])/_RING.sum(), -1., 1.)
    loss = np.maximum(2*(1-corr), a['relative_noise']**2+(b['noise']/sd)**2)
    rho[idx] = corr
    cost[idx[contrast]] = loss[contrast]
    if inspect:
        if n != 1:
            raise ValueError('独立回投只能使用冻结的单个法向')
        # 防止靠少量重复像素解释完整纹理。
        unique = np.unique(iy[clear]*(2*_PAD+1)+ix[clear]).size
        # 目标像素舍入误差按各位置的原片梯度传播。扣除外围平均量化分量，
        # 再按各中心像素加回；平坦位置不能借用邻近边缘的高方差。
        yy, xx = iy[clear][0], ix[clear][0]
        if max(abs(yy-_PAD).max(), abs(xx-_PAD).max()) == _PAD:
            return cost, rho, tested
        m = b['clear']
        if not (m[yy+1, xx] & m[yy-1, xx] & m[yy, xx+1] & m[yy, xx-1]).all():
            return cost, rho, tested
        g = b['patch'].astype(float)
        gx, gy = g[yy, xx+1]-g[yy, xx-1], g[yy+1, xx]-g[yy-1, xx]
        quant = (gx*gx+gy*gy)/(48*sd[0]**2)
        noise2 = a['relative_noise']**2+(b['noise']/sd[0])**2
        base = max(noise2, 2*(1-corr[0])-quant[_RING].mean())
        middle = (y[0, _MIDDLE]-a['data'][_MIDDLE])**2
        strength = np.all(middle <= _CHI[0]*(base+quant[_MIDDLE]))
        tested[idx] = contrast & (corr >= _CORR) & strength & (unique*2 >= len(_GRID))
    return cost, rho, tested


def _basis(axis):
    e = np.zeros(3)
    e[np.argmin(abs(axis))] = 1
    e = _unit(np.cross(axis, e))
    return np.stack((e, np.cross(axis, e), axis))


# 等面积半球粗采样，随后按局部切平面加密。不预设机体朝向或表面形状。
_I = np.arange(256)+.5
_Z = _I/len(_I)
_T = _I*np.pi*(3-np.sqrt(5))
_HEMISPHERE = np.column_stack((np.sqrt(1-_Z**2)*np.cos(_T), np.sqrt(1-_Z**2)*np.sin(_T), _Z))
_STEPS = np.mgrid[-4:5, -4:5].reshape(2, -1).T


def _normal(pair, x):
    a, b = pair
    axis = (a['C']-x)/np.linalg.norm(a['C']-x)+(b['C']-x)/np.linalg.norm(b['C']-x)
    if np.linalg.norm(axis) < 1e-10:
        raise Unknown('weak_parallax')
    directions = _HEMISPHERE @ _basis(_unit(axis))
    samples, errors = [], []
    for step in (2., .5, None):
        ab = _warp(a, b, x, directions)[0]
        ba = _warp(b, a, x, directions)[0]
        scores = (ab+ba)/2
        k = int(np.argmin(scores))
        if not np.isfinite(scores[k]):
            raise Unknown('no_common_patch')
        samples.append(directions)
        errors.append(scores)
        if step is None:
            break
        n = directions[k]
        directions = _unit(n+np.tan(np.radians(_STEPS*step))@_basis(n)[:2])
    # 两个方向任一失败即拒绝，近似同等解释的方向过宽时也不输出法向。
    samples, errors = np.vstack(samples), np.concatenate(errors)
    n = samples[np.argmin(errors)]
    spread = float(_angle(np.min(samples[errors <= errors.min()*_PROFILE]@n)))
    return n, spread


def _measure(obs, j, values):
    four = _split(obs)
    for k, key in [('view_rows', 'row'), ('camera', 'c'), ('frame', 'i'), ('detection', 'det'),
                   ('mask', 'center_mask'), ('source', 'center_type'), ('uv', 'uv')]:
        values[k][j] = [a[key] for a in four]
    groups = four[:2], four[2:]
    centers, cov, normals = [values[k][j] for k in ('group_xyz', 'covariance', 'group_normals')]
    for t, pair in enumerate(groups):
        centers[t], cov[t], values['fit_px'][j, t] = _position(pair)
    delta = centers[0]-centers[1]
    values['center_delta_rel'][j] = np.linalg.norm(delta)
    if delta@_solve(cov.sum(0), delta) > _CHI[2]:
        raise Unknown('position_disagreement')
    for t in range(2):
        values['transfer_px'][j, t] = _transfer(centers[t], cov[t], groups[1-t])
    for t, pair in enumerate(groups):
        normals[t], values['width_deg'][j, t] = _normal(pair, centers[t])
    angle = float(_angle(normals[0]@normals[1]))
    values['angle_deg'][j] = angle
    if max(values['width_deg'][j]) > _ANGLE:
        raise Unknown('normal_ambiguous')
    if angle > _ANGLE:
        raise Unknown('normal_disagreement')
    # 两组参数分别冻结，每组回投四幅图全部有向组合，包含异时跨机与反向检验。
    passed = True
    for t in range(2):
        for u, v in combinations(range(4), 2):
            for l, r in ((u, v), (v, u)):
                _, rho, ok = _warp(four[l], four[r], centers[t], normals[t:t+1], True)
                values['ncc'][j, t, l, r] = rho[0]
                values['checked'][j, t, l, r] = ok[0]
                passed &= bool(ok[0])
    if not passed:
        raise Unknown('texture_transfer')
    # 直接保留前段测量及后段独立复测，不平均、移动或填补。
    values['xyz'][j], values['normals'][j] = centers[0], normals[0]
    values['valid'][j] = True


def _save(out, a, report):
    with (out/'local_surface.npz').open('xb') as fp:
        np.savez_compressed(fp, **a)
    with (out/'local_surface.csv').open('x', encoding='utf-8', newline='') as fp:
        w = csv.writer(fp)
        names = ('id','status','repeatable','ambiguous','observations','uninspected', *_TAGS,
                 'eligible','view_rows','camera','frame','detection','mask','source','uv','fit_px',
                 'transfer_px','center_delta_rel','width_deg','angle_deg','ncc_min','tested','accepted')
        w.writerow([*names, 'x_rel','y_rel','z_rel','nx','ny','nz'])
        def cell(v):
            if np.ndim(v):
                return '|'.join(map(str, np.ravel(v)))
            return v
        for j in a['id']:
            w.writerow([*[cell(a[k][j]) for k in names], *a['xyz'][j], *a['normals'][j]])
    with (out/'local_surface.ply').open('x', encoding='ascii') as fp:
        print('ply\nformat ascii 1.0\ncomment measured points in relative body units', file=fp)
        print('element vertex', int(a['valid'].sum()), file=fp)
        for name in ('x','y','z','nx','ny','nz'):
            print('property double', name, file=fp)
        print('property int id\nend_header', file=fp)
        for j in np.flatnonzero(a['valid']):
            print(*a['xyz'][j], *a['normals'][j], j, file=fp)
    write_json(out/'local_surface.json', report)


def measure(path, dark, identity, photo, out):
    start = time.monotonic()
    x, q, repeated, ties, obs, counts, sigma, used = _observations(path, dark, identity, Path(photo))
    n = len(x)
    a = dict(id=np.arange(n), valid=np.zeros(n, bool), status=np.full(n, '', 'U36'),
             repeatable=repeated, ambiguous=ties, observations=np.bincount(q[:, 2], minlength=n),
             eligible=np.array(list(map(len, obs)), int), checked=np.zeros((n, 2, 4, 4), bool))
    for key in ('uninspected', *_TAGS):
        a[key] = np.array([v[key] for v in counts], int)
    for key in ('view_rows','camera','frame','detection','mask','source'):
        a[key] = np.full((n, 4), -1, int)
    for key, shape in dict(xyz=(3,), normals=(3,), uv=(4, 2), group_xyz=(2, 3), covariance=(2, 3, 3),
                           group_normals=(2, 3), fit_px=(2, 2), transfer_px=(2, 2), center_delta_rel=(),
                           width_deg=(2,), angle_deg=(), ncc=(2, 4, 4), ncc_min=()).items():
        a[key] = np.full((n, *shape), np.nan)
    for j in range(n):
        try:
            if not repeated[j]:
                raise Unknown('not_repeatable')
            if ties[j]:
                raise Unknown('ambiguous_id')
            if len(obs[j]) < 4:
                raise Unknown('too_few_patches')
            _measure(obs[j], j, a)
            a['status'][j] = 'supported'
        except Unknown as exc:
            a['status'][j] = str(exc)
        if np.any(np.isfinite(a['ncc'][j])):
            a['ncc_min'][j] = np.nanmin(a['ncc'][j])
    a['tested'] = np.sum(np.isfinite(a['ncc']), axis=(1, 2, 3))
    a['accepted'] = np.sum(a['checked'], axis=(1, 2, 3))
    valid = a['valid']
    report = dict(total=n, supported=int(valid.sum()), unknown=int((~valid).sum()), inspected_views=used,
                  counts=dict(Counter(a['status'].tolist())), patch_exclusions={k:int(a[k].sum()) for k in _TAGS},
                  uninspected=int(a['uninspected'].sum()), sigma_px=sigma, seconds=time.monotonic()-start,
                  controls=dict(ncc_min=_CORR, angle_limit_deg=_ANGLE, profile_ratio=float(_PROFILE),
                                patch_px=2*_HALF+1, chi2_quantile=.999, directed_checks=24),
                  notes=['机体系相对长度。每个有效元素是一个原片测得的位置和朝向观测侧的法向，无连接或补面。',
                         '编号沿用本轮建图。两组各两台相机，前段为报告值，后段独立复测。时间、相机、检测、建图行均从零开始。',
                         '不读轮廓体几何；掩码仅排除明确背景、静止或冲突。127仍须原片双向通过，未配掩码的观测未检视。',
                         '每组固定参数对四张原图全部有向组合核验。中心九个源像素另验强度。每组角度峰宽与复测夹角上限均为15度。',
                         '组间共享位姿、标定及身份。协方差只含条件像点分量，峰宽用于检查可辨识性，均不代表绝对精度。',
                         '仅valid为真的xyz、normals是输出；group_xyz等保留未通过检查的中间量用于审计，缺测为NaN或-1。'])
    _save(Path(out), a, report)
    return report


if __name__ == '__main__':
    result = measure(*sys.argv[1:], Path(os.environ.get('OUTPUT', '/out')))
    print({k: result[k] for k in ('total','supported','unknown','counts','seconds')})
