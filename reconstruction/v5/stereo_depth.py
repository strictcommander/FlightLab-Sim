"""固定训练姿态上的多基线局部测深。

所有距离沿用输入机体系的相对单位。原始轮廓仅定义参考采样点和局部切平面。
同一测点至少由两组不共享图像的立体基线独立测得。没有证据的位置保留 NaN。
"""
import json
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from surface import _prepare, _project, _cross, _unit, _clear_rays


# 搜索半径为一个格子的体对角线。中心前后均搜索，避免把包络强制作为上界。
_RADIUS = np.sqrt(3.)
_OFFSETS = np.linspace(-_RADIUS, _RADIUS, 33)
_DH = _OFFSETS[1] - _OFFSETS[0]
_MIN_NCC = .80
_PAIRS = 3
_VIEWS = _PAIRS * 2
# 95% 卡方分位数，自由度为有效独立基线数减一。
_CHI = np.array([0., 0., 3.841459, 5.991465])


def training_sigma(residual):
    """由本轮训练像点残差确定误差尺度，两轴各自去中位数后合并估计。"""
    err = np.asarray(residual, float)
    if err.ndim != 2 or err.shape[1] != 2 or not len(err) or not np.isfinite(err).all():
        raise ValueError('训练残差必须为 N×2 的有限像素值')
    return float(np.median(abs(err - np.median(err, axis=0))) / .6744897501960817)


def _stencil(radius, n):
    a = np.linspace(-radius, radius, n)
    return np.stack(np.meshgrid(a, a), axis=2).reshape(-1, 2)


def _chart(x, n, pitch, steps):
    """用统一物理尺度的采样图覆盖切平面，两轴均以格距为单位。"""
    axis = np.eye(3)[np.argmin(abs(n), axis=1)]
    u = _unit(np.cross(n, axis))
    v = np.cross(n, u)
    return x[:, None] + pitch * (u[:, None]*steps[:, 0, None] + v[:, None]*steps[:, 1, None])


def _score_views(cams, x, n, pitch):
    """在匹配之前评定各图是否支持纹理测量，不以最终深度挑图。"""
    chart = _chart(x, n, pitch, _stencil(1., 5))
    score = np.zeros((len(x), len(cams)), np.float32)
    for i, v in enumerate(cams):
        look = _unit(v['C']-x)
        inc = np.sum(look*n, axis=1)
        # 切面上任意一条轴缩短到原尺度的四分之一以下会使像素量化误差放大。
        take = np.flatnonzero(inc >= .25)
        if not len(take):
            continue
        u, w, ok = _project(v, chart[take].reshape(-1, 3))
        sx = u.astype('f').reshape(len(take), -1)
        sy = w.astype('f').reshape(len(take), -1)
        m = cv2.remap(v['mask'], sx, sy, cv2.INTER_LINEAR, borderValue=127)
        inside = (m == 255) & ok.reshape(m.shape)
        gray = cv2.remap(v['image'], sx, sy, cv2.INTER_LINEAR).astype(np.float32)
        cnt = inside.sum(1)
        mean = (gray*inside).sum(1)/np.maximum(cnt, 1)
        energy = np.sum(((gray-mean[:, None])*inside)**2, axis=1)
        # 预期可用的图像能量随投影面积、有效像素比例及局部方差增加。
        k = v['K']
        density = k[0, 0]*k[1, 1]*inc[take] / (x[take] @ v['R'][2]+v['t'][2])**2
        allow = inside[:, m.shape[1]//2] & (cnt*2 >= m.shape[1]) & (energy >= cnt)
        score[take, i] = np.where(allow, np.sqrt(energy*density), 0.)
    return score


def _choose(cams, x, quality):
    """贪心匹配互斥基线，每幅图至多进入同一顶点的一次测量。"""
    centers = np.stack([v['C'] for v in cams])
    rays = _unit((centers[None]-x[:, None]).reshape(-1, 3)).reshape(len(x), len(cams), 3)
    selected = np.full((len(x), _VIEWS), -1, np.int16)
    rows = np.arange(len(x))
    score = quality.copy()
    for slot in range(_VIEWS):
        if slot % 2 == 0:
            candidate = score
        else:
            source = rays[rows, selected[:, slot-1]]
            cosine = np.einsum('nij,nj->ni', rays, source).clip(0., 1.)
            # 三角测量灵敏度正比于交会角正弦，同侧可共视面积随夹角余弦减小。
            candidate = score * cosine * np.sqrt(1.-cosine**2)
        j = candidate.argmax(1)
        has = candidate[rows, j] > 0
        selected[has, slot] = j[has]
        score[rows, j] = 0.
        if slot == 0:
            score *= np.einsum('nij,nj->ni', rays, rays[rows, j]).clip(0., 1.)
    return selected


def _profiles(v, patch, anchor, pitch, levels):
    """沿固定参考光线做精确的透视平面扫描，含径向和切向畸变。"""
    middle = patch[:, patch.shape[1]//2]
    distance = np.linalg.norm(middle - anchor, axis=1)
    # p(s)=p(0)+s*(p(0)-C_ref)/|X-C_ref|，参考图中每一条光线固定。
    right = (patch - anchor[:, None]) @ v['R'].T
    start = right + (anchor @ v['R'].T + v['t'])[:, None]
    step = right * (pitch / distance)[:, None, None]
    f = np.asarray(levels, np.float32)[:, :, None]
    def component(i):
        return start[:, None, :, i].astype('f') + step[:, None, :, i].astype('f')*f
    z = component(2)
    ok = z > 0.
    x, y = component(0)/np.where(ok, z, 1.), component(1)/np.where(ok, z, 1.)
    k1, k2, p1, p2, k3 = v['d'].astype('f')
    r2 = x*x + y*y
    radial = 1 + r2*(k1+r2*(k2+r2*k3))
    k = v['K'].astype('f')
    u = k[0, 0]*(x*radial + 2*p1*x*y + p2*(r2+2*x*x)) + k[0, 2]
    w = k[1, 1]*(y*radial + p1*(r2+2*y*y) + 2*p2*x*y) + k[1, 2]
    sx, sy = u.reshape(len(x), -1), w.reshape(len(x), -1)
    m = cv2.remap(v['mask'], sx, sy, cv2.INTER_LINEAR, borderValue=127)
    img = cv2.remap(v['image'], sx, sy, cv2.INTER_LINEAR)
    return img.reshape(x.shape), (m.reshape(x.shape) == 255) & ok


def _sample(cams, selected, patch, anchor, pitch, levels):
    shape = (len(patch), _VIEWS, levels.shape[1], patch.shape[1])
    gray = np.zeros(shape, np.uint8)
    valid = np.zeros(shape, bool)
    for j in np.unique(selected):
        if j >= 0:
            ii, slot = np.nonzero(selected == j)
            gray[ii, slot], valid[ii, slot] = _profiles(
                cams[j], patch[ii], anchor[ii], pitch, levels[ii])
    return gray, valid


def _ncc(left, right, common):
    """两张图像仅比较同一物理位置的共同有效采样，中心像素必须可见。"""
    num = common.sum(-1, dtype=np.int32)
    a, b = left.astype('f'), right.astype('f')
    a *= common
    b *= common
    count = np.maximum(num, 1).astype('f')
    ma, mb = a.sum(-1)/count, b.sum(-1)/count
    aa = np.maximum(0., (a*a).sum(-1)-count*ma*ma)
    bb = np.maximum(0., (b*b).sum(-1)-count*mb*mb)
    ab = (a*b).sum(-1)-count*ma*mb
    ok = (common[..., common.shape[-1]//2] & (num*2 >= common.shape[-1])
          & (aa >= count) & (bb >= count))
    rho = np.where(ok, ab/np.sqrt(np.maximum(aa*bb, 1.)), -np.inf)
    return np.minimum(1., rho), num


def _sensitivity(cams, selected, x, normal, pitch, pixel_sigma):
    """把影像重投影的不确定性沿两条视线传到参考深度，单位为格距。"""
    centers = np.stack([v['C'] for v in cams])[selected]
    rays = centers-x[:, None]
    distance = np.linalg.norm(rays, axis=-1)
    rays /= distance[:, :, None]
    facing = np.einsum('ijk,ik->ij', rays, normal)
    # 参考深度变化一个单位时，不同相机对同一切面纹理的相对滑移。
    factor = facing[:, :1] / np.where(facing > 0, facing, 1.)
    parallax = rays * factor[:, :, None]
    delta = parallax[:, 0::2] - parallax[:, 1::2]
    sensitivity = np.linalg.norm(delta, axis=-1)
    focal = np.array([min(v['K'][0, 0], v['K'][1, 1]) for v in cams])[selected]
    sigma = pixel_sigma[selected]*distance / (focal * np.where(facing > 0, facing, 1.) * pitch)
    sigma_ab = np.hypot(sigma[:, 0::2], sigma[:, 1::2])
    return np.divide(sigma_ab, sensitivity, out=np.full_like(sensitivity, np.inf), where=sensitivity > 0)


def _estimates(corr, noise, gray, support):
    """每一基线单独寻峰，使用二维灰度的增益和偏置消元后的剖面似然。"""
    ii, jj = np.indices(corr.shape[:2])
    k = corr.argmax(-1)
    best = corr[ii, jj, k]
    j = k.clip(1, len(_OFFSETS)-2)
    # 在同一组共同可见的样本上重新比较峰顶与左右邻居，防止遮挡边界移入移出制造假峰。
    mask = support[:, 0::2] & support[:, 1::2]
    common = np.logical_and.reduce([mask[ii, jj, j+s] for s in (-1, 0, 1)])
    def local_peak(step):
        left = gray[ii, 2*jj, j+step]
        right = gray[ii, 2*jj+1, j+step]
        return _ncc(left, right, common)[0]
    a, b, c = (local_peak(step) for step in (-1, 0, 1))
    ok = (k == j) & np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    ok &= (best >= _MIN_NCC) & (b >= _MIN_NCC) & (b > a) & (b > c)
    a, b, c = (np.where(ok, v, 0.).astype(float) for v in (a, b, c))
    curvature = np.where(ok, 2*b-a-c, 1.)
    estimate = _OFFSETS[j] + .5*_DH*(c-a)/curvature
    # 非相邻局部极大值必须能在 95% 水平上同主峰区分，包括搜索边界。
    local = np.ones(corr.shape, bool)
    local[:, :, 1:] &= corr[:, :, 1:] >= corr[:, :, :-1]
    local[:, :, :-1] &= corr[:, :, :-1] >= corr[:, :, 1:]
    local &= np.arange(corr.shape[-1]) != k[:, :, None]
    competitor = np.maximum(0., np.where(local, corr, -np.inf).max(-1)).astype(float)
    effective = np.maximum(common.sum(-1)-2., 1.)
    residual = np.maximum(1.-b*b, np.finfo(np.float32).eps)
    likelihood = effective*np.log(np.maximum(1.-competitor**2, np.finfo(np.float32).eps)/residual)
    unique = ok & (likelihood > _CHI[2])
    photo_var = _DH**2 * residual / (effective*curvature*np.where(ok, b, 1.))
    sigma = np.sqrt(noise**2 + photo_var)
    usable = unique & (np.abs(estimate)+1.96*sigma < _RADIUS)
    return estimate, sigma, usable, best, ok, unique

def _solve(cams, samples, x, normal, selected, pitch, pixel_sigma, result):
    """不同图像对各自测深。相互矛盾时整点拒收，不挑一部分较接近的深度。"""
    centers = np.stack([v['C'] for v in cams])
    anchor = centers[selected[:, 0]]
    patch = _chart(x, normal, pitch, _stencil(1., 9))
    levels = np.broadcast_to(_OFFSETS, (len(x), len(_OFFSETS)))
    gray, valid = _sample(cams, selected, patch, anchor, pitch, levels)
    rho, _ = _ncc(gray[:, 0::2], gray[:, 1::2], valid[:, 0::2] & valid[:, 1::2])
    geom = _sensitivity(cams, selected, x, normal, pitch, pixel_sigma)
    depth, sigma, use, best, peaked, unique = _estimates(rho, geom, gray, valid)
    n = use.sum(1)
    for key, trial in (('peak_pairs', peaked), ('unique_pairs', unique), ('usable_pairs', use)):
        result[key][samples] = trial.sum(1)
    result['candidate_views'][samples] = selected
    result['pair_peak_ncc'][samples] = np.where(np.isfinite(best), best, np.nan)
    result['pair_depth'][samples] = np.where(use, depth*pitch, np.nan)
    result['pair_sigma'][samples] = np.where(use, sigma*pitch, np.nan)
    weights = np.where(use, 1./sigma**2, 0.)
    total = weights.sum(1)
    total = np.where(total > 0., total, 1.)
    mean = np.sum(weights * depth, axis=1)/total
    chi = np.sum(weights*(depth-mean[:, None])**2, axis=1)
    ok = (n >= 2) & (chi <= _CHI[n])
    if not ok.any():
        return
    result['consistent'][samples[ok]] = True
    # 在合并后的深度重新投影，用参与测量的所有视图两两互检。不在此步另寻最佳帧。
    among = np.repeat(use[ok], 2, axis=1)
    ids = np.where(among, selected[ok], -1)
    # 光线由第一幅参考图定义，该图必须留在最终观测中。
    inside = among[:, 0].copy()
    g, m = _sample(cams, ids, patch[ok], anchor[ok], pitch, mean[ok, None])
    weakest = np.ones(len(ids))
    for a in range(_VIEWS):
        for b in range(a+1, _VIEWS):
            rows = np.flatnonzero(among[:, a] & among[:, b])
            if not len(rows):
                continue
            score, _ = _ncc(g[rows, a, 0], g[rows, b, 0], m[rows, a, 0] & m[rows, b, 0])
            weakest[rows] = np.minimum(weakest[rows], score)
    inside &= weakest >= _MIN_NCC
    j = np.flatnonzero(ok)[inside]
    dest = samples[j]
    result['valid'][dest] = True
    supported = ids[inside]
    order = np.argsort(supported < 0, axis=1, kind='stable')
    result['views'][dest] = np.take_along_axis(supported, order, axis=1)
    result['min_ncc'][dest] = weakest[inside]
    result['shift'][dest] = pitch * mean[j]
    result['xyz'][dest] = x[j] + pitch*mean[j, None]*_unit(x[j]-anchor[j])
    # 按实际组间差异放宽不确定性，不用重复图像人为提高精度。
    inflation = np.maximum(1., chi[j]/(n[j]-1))
    result['sigma'][dest] = pitch*np.sqrt(inflation/total[j])


def _batch(ids, cams, points, norms, state, origin, pitch, pixel_sigma, result):
    x, normal = points[ids], norms[ids]
    quality = _score_views(cams, x, normal, pitch)
    candidates = (quality > 0).sum(1)
    result['eligible_views'][ids] = candidates
    ids = ids[candidates >= 4]
    if not len(ids):
        return
    selected = _choose(cams, points[ids], quality[candidates >= 4])
    centers = np.stack([v['C'] for v in cams])
    row, col = np.nonzero(selected >= 0)
    clear = _clear_rays(points[ids[row]], centers[selected[row, col]], state, origin, pitch)
    selected[row[~clear], col[~clear]] = -1
    complete = (selected.reshape(-1, _PAIRS, 2) >= 0).all(axis=-1)
    result['visible_pairs'][ids] = complete.sum(1)
    selected[~np.repeat(complete, 2, axis=1)] = -1
    order = np.argsort(~complete, axis=1, kind='stable')
    selected = selected.reshape(-1, _PAIRS, 2)[np.arange(len(selected))[:, None], order].reshape(-1, _VIEWS)
    ready = complete.sum(1) >= 2
    ids, selected = ids[ready], selected[ready]
    for k in range(0, len(ids), 192):
        sub = ids[k:k+192]
        _solve(cams, sub, points[sub], norms[sub], selected[k:k+192], pitch, pixel_sigma, result)


def measure(views, mesh_path, evidence_path, out, *, sample_stride=1):
    """在原包络每个顶点独立测深。sample_stride 仅供均匀抽样诊断。"""
    start = time.perf_counter()
    out = Path(out)
    if any((out/name).exists() for name in ('stereo_depth.npz', 'stereo_depth.json')):
        raise FileExistsError('拒绝覆盖已有测深结果')
    if sample_stride < 1 or int(sample_stride) != sample_stride or len(views) < 4:
        raise ValueError('需要正整数采样间距和至少四个不同视图')
    cams = [_prepare(v) for v in views]
    keys = [v['name'] for v in cams]
    if len(set(keys)) != len(cams):
        raise ValueError('重复视图不能提供独立基线')
    if all('c' in v and 'i' in v for v in views):
        if len({(v['c'], v['i']) for v in views}) != len(views):
            raise ValueError('同一时刻的同一相机不能重复计数')
    # 相机误差若由训练校准另行估计，和像素格量化误差以方差相加。
    sigma_input = np.asarray([float(v.get('reprojection_sigma_px', 0.)) for v in views])
    if not np.all(np.isfinite(sigma_input) & (sigma_input >= 0.)):
        raise ValueError('重投影噪声必须为非负有限值')
    pixel_sigma = np.hypot(sigma_input, 1./np.sqrt(12))
    with np.load(mesh_path, allow_pickle=False) as m:
        x, f = m['envelope_vertices'], m['faces']
    with np.load(evidence_path, allow_pickle=False) as e:
        state, origin = e['grid_state'], e['grid_origin']
        pitch = float(e['grid_pitch'])
        if keys != list(e['view_names']):
            raise ValueError('视图顺序不符合原始轮廓包络证据')
    normal = np.zeros_like(x)
    area = _cross(x, f)
    for i in range(3):
        np.add.at(normal, f[:, i], area)
    normal = _unit(normal)
    result = {key: np.zeros(len(x), np.int16) for key in
              ('eligible_views', 'visible_pairs', 'peak_pairs', 'unique_pairs', 'usable_pairs')}
    result.update({key: np.zeros(len(x), bool) for key in ('sampled', 'valid', 'consistent')})
    result.update({key: np.full(len(x), np.nan) for key in ('sigma', 'shift', 'min_ncc')})
    result['xyz'] = np.full((len(x), 3), np.nan)
    for key in ('views', 'candidate_views'):
        result[key] = np.full((len(x), _VIEWS), -1, np.int16)
    for key in ('pair_depth', 'pair_sigma', 'pair_peak_ncc'):
        result[key] = np.full((len(x), _PAIRS), np.nan, np.float32)
    sample = np.arange(0, len(x), sample_stride)
    result['sampled'][sample] = True
    nworkers = min(3, int(os.environ.get('THREAD_LIMIT', '1')))
    if hasattr(os, 'sched_getaffinity'):
        nworkers = min(nworkers, len(os.sched_getaffinity(0)))
    def work(k):
        _batch(sample[k:k+4096], cams, x, normal, state, origin, pitch, pixel_sigma, result)
    with ThreadPoolExecutor(max_workers=nworkers) as pool:
        for _ in pool.map(work, range(0, len(sample), 4096)):
            pass
    # 深度合并后再查一次实际测量位置与所用图像之间的视线。未知格也不能作为可见证据。
    valid = result['valid']
    before = int(valid.sum())
    pairs = result['views']
    r, c = np.nonzero(pairs >= 0)
    centers = np.stack([v['C'] for v in cams])
    clear = _clear_rays(result['xyz'][r], centers[pairs[r, c]], state, origin, pitch)
    valid[r[~clear]] = False
    result['views'][~valid] = -1
    for key in ('xyz', 'sigma', 'min_ncc', 'shift'):
        result[key][~valid] = np.nan
    result['normal_offset'] = np.sum((result['xyz']-x)*normal, axis=1)
    def stats(values):
        return np.percentile(values[valid], [5, 50, 95]).tolist() if valid.any() else None
    report = dict(vertices=len(x), sampled=len(sample), stride=int(sample_stride),
                  visible_views=len(cams), grid_pitch=pitch, workers=nworkers,
                  texture_four=int((result['eligible_views'] >= 4).sum()),
                  consistent=int(result['consistent'].sum()), valid=int(valid.sum()),
                  occluded_after_fit=before-int(valid.sum()),
                  ratio=float(valid.sum()/len(sample)),
                  normal_offset_p05_median_p95=stats(result['normal_offset']),
                  abs_shift_p05_median_p95=stats(abs(result['shift'])),
                  shift_p05_median_p95=stats(result['shift']),
                  sigma_p05_median_p95=stats(result['sigma']),
                  ncc_p05_median_p95=stats(result['min_ncc']),
                  input_pixel_sigma=sigma_input.tolist(), threshold=_MIN_NCC,
                  description=[
                      '与 envelope_vertices 同序，xyz 和 sigma 使用原相对单位。无证据时为 NaN，索引 -1 表示未使用。',
                      'shift 为沿第一条参考视线从包络到独立测量的有符号距离，远离相机为正。',
                      'normal_offset 以原包络外法向为正。所有深度误差均为相对单位。',
                      '两两不共享图像的基线独立测量后检验深度一致性，最终在同一深度上检查所有视图对。',
                      'sigma 是给定训练姿态与局部切面模型的条件标准差，包含量化、输入像点误差和组间离散度，不代表绝对标定精度。'])
    if all('c' in v for v in views):
        report['multiple_physical_cameras'] = sum(
            len({views[j]['c'] for j in row if j >= 0}) >= 2 for row in result['views'][valid])
    for key in ('visible_pairs', 'peak_pairs', 'unique_pairs', 'usable_pairs'):
        report[key] = int((result[key] >= 2).sum())
    out.mkdir(parents=True, exist_ok=True)
    with (out/'stereo_depth.npz').open('xb') as file:
        np.savez_compressed(file, **result, view_names=np.asarray(keys), pitch=pitch)
    report['seconds'] = time.perf_counter()-start
    with (out/'stereo_depth.json').open('x', encoding='utf-8') as file:
        json.dump(report, file, allow_nan=False, ensure_ascii=False, indent=2)
    return report
