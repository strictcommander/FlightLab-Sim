"""机体系三值轮廓与逐点视线证据。

轮廓只约束可行空间，不推断表面深度。视线核验只承认交叉复测通过的图像
证据。外包络、体素占用及未核实的单个检测都不能作为直接可见或遮挡的证明。
"""
import csv
import json
from pathlib import Path

import numpy as np


def mask_votes(views, r=None, x=None, p=None, q=None):
    """兼容 fusion.calibrate_votes。移除旧权重，保证包围盒收缩时未知也不扣分。"""
    summary = []
    for v in views:
        v.pop('votes', None)
        m = v['mask']
        summary.append(dict(name=v['name'], foreground=int((m == 255).sum()),
                            unknown=int((m == 127).sum()), background=int((m == 0).sum()),
                            rule='前景支持可行区域，背景排斥，未知弃权'))
    return summary


def classify(cams, xyz):
    """兼容 surface._classify 的已准备相机。返回 -1，0 或前景计数。

    确定背景可排除格点。完整视图画幅外属于搜索域外，不计作切割面。
    这里的票数仅供恢复外包络，不能用于核实输入点自身。
    """
    from surface import _mask
    count = np.zeros(len(xyz), np.int32)
    domain = np.ones(len(xyz), bool)
    live = np.arange(len(xyz))
    for cam in cams:
        if not len(live):
            break
        m, valid = _mask(cam, xyz[live], return_valid=True)
        if cam['complete']:
            domain[live] &= valid
        count[live] += m == 255
        count[live[m == 0]] = -1
        live = live[m != 0]
    count[~domain & (count >= 0)] = 0
    return count


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _local_pixels(local, rows, keys, n):
    """只取两组各自测量、交叉回投全部通过的原片观测。禁止从掩码生成正例。"""
    uv = np.full((n, len(keys), 2), np.nan)
    if local is None:
        return uv
    _require(np.array_equal(local['id'], np.arange(n)), '局部表面点号不匹配')
    valid = np.asarray(local['valid'])
    _require(valid.dtype == bool and valid.shape == (n,), '局部核验标志无效')
    ii = np.flatnonzero(valid)
    if not len(ii):
        return uv
    check = local['checked'][ii]
    _require(check.shape == (len(ii), 2, 4, 4) and check.dtype == bool
             and check[:, :, ~np.eye(4, dtype=bool)].all(), '双向纹理复测证据不完整')
    _require(np.all(local['repeatable'][ii]) and not np.any(local['ambiguous'][ii]),
             '局部观测身份缺少跨时段复测或存在歧义')
    ids = local['view_rows'][ii]
    _require(ids.shape == (len(ii), 4) and ids.dtype.kind in 'iu'
             and np.all((ids >= 0) & (ids < len(rows))), '原始观测行无效')
    selected = rows[ids]
    frames, cams, points, detected = selected.transpose(2, 0, 1)
    _require(np.all(points == ii[:, None]) and np.array_equal(frames, local['frame'][ii])
             and np.array_equal(cams, local['camera'][ii])
             and np.array_equal(detected, local['detection'][ii]), '局部测量的相机、时间或点号不匹配')
    _require(np.all(cams[:, ::2] != cams[:, 1::2])
             and np.all(frames[:, :2].max(1) < frames[:, 2:].min(1)), '两组测量须异机且时间不重叠')
    pixels = local['uv'][ii]
    _require(pixels.shape == (len(ii), 4, 2) and np.isfinite(pixels).all(), '缺少原片像点')
    for j, item, coords in zip(ii, selected, pixels):
        for (t, c, _, _), measured in zip(item, coords):
            if (c, t) in keys:
                uv[j, keys[c, t]] = measured
    return uv


def _footprint(cam, x, radius, extra):
    """投影球的保守像素包围盒，包含像素半格。越出画幅或跨焦平面时弃权。

    相机系扰动的欧氏范数不超过 r。归一化投影 p 的扰动是
    (δxy - p δz)/(z + δz)，范数至多 r sqrt(1 + |p|²)/(z-r)。
    在整个投影盘上以畸变导数的范数上界传播，再加入独立给定的像点误差界。
    """
    from surface import _distort
    R, K, t = cam['R'], cam['K'], cam['t']
    q = x@R.T+t
    z = q[:, 2]
    eps = 64*np.finfo(float).eps
    guard = eps*(np.linalg.norm(x, axis=1)+np.linalg.norm(t))
    r = radius+guard
    good = (z > r) & np.isfinite(extra) & np.isfinite(r)
    p = q[:, :2]/np.where(good, z, 1.)[:, None]
    p[~good] = 0.
    rho = np.linalg.norm(p, axis=1)
    dr = np.divide(r, z-r, out=np.zeros_like(z), where=good)*np.hypot(1., rho)
    b = rho+dr
    a1, a2, t1, t2, a3 = abs(cam['d'])
    lip = 1+3*a1*b**2+5*a2*b**4+7*a3*b**6+8*(t1+t2)*b
    f = np.diag(K)[:2]
    u, v, a, skew, d = _distort(*p.T, cam['d'], jac=True)
    pixel = np.column_stack((u, v))*f + K[:2, 2]
    error = (lip*dr)[:, None]*f+extra[:, None]+eps*(abs(pixel)+f)
    # 畸变局部折叠时，像点不能唯一对应一条空间射线。
    good &= (a > 0) & (a*d-skew**2 > 0)
    low = np.ceil(pixel-error-.5)
    high = np.floor(pixel+error+.5)
    good &= (low >= 0).all(1) & (high < cam['mask'].shape[::-1]).all(1)
    box = np.full((len(x), 4), -1, int)
    box[good] = np.hstack((low[good], high[good])).astype(int)
    # 投影的精确雅可比用于条件几何诊断，包含切向和径向项。
    D = np.stack((a, skew, skew, d), 1).reshape(-1, 2, 2)
    J = (D*f[None, :, None])@(R[:2]-p[:, :, None]*R[2])
    J /= np.where(good, z, 1.)[:, None, None]
    J[~good] = 0
    pixel[~good] = np.nan
    error[~good] = np.nan
    return box, pixel, error, z, r, J


def _inspect(cam, box, seeds, first):
    """仅在全部可能落点具有一致证据时采信。未知与未覆盖区域不外推。"""
    n = len(box)
    labels = np.full(n, 127, np.uint8)
    bounds = np.full((n, 2), np.nan)
    if first is not None:
        first = np.asarray(first)
        _require(first.shape == cam['mask'].shape+(2,) and first.dtype.kind == 'f',
                 '独立首层深度区间须为 H×W×2 浮点数组')
    for j in np.flatnonzero(box[:, 0] >= 0):
        l, t, h, b = box[j]
        area = np.s_[t:b+1, l:h+1]
        if not seeds[j]:
            patch = cam['mask'][area]
            if np.all(patch == 0):
                labels[j] = 0
            elif np.all(patch == 255):
                labels[j] = 255
        if first is not None:
            lo, hi = first[area].reshape(-1, 2).T
            missing = np.isnan(lo) & np.isnan(hi)
            _require((missing | ((lo > 0) & np.isfinite(hi) & (lo <= hi))).all(),
                     '首层深度应为正且区间有序，缺测须双 NaN')
            if not missing.any():
                bounds[j] = lo.min(), hi.max()
    return labels, bounds


def _geometry(J, direct):
    """只对直接支持的实测射线计算秩和单位像素扰动下最差可观测方向。"""
    n = len(J)
    rank = np.zeros(n, int)
    worst = np.full(n, np.nan)
    for j in range(n):
        A = J[j, direct[j]].reshape(-1, 3)
        if len(A):
            sv = np.linalg.svd(A, compute_uv=False)
            rank[j] = np.count_nonzero(sv > np.finfo(float).eps*max(A.shape)*sv[0])
            if rank[j] == 3:
                worst[j] = 1/sv[-1]
    return rank, worst


def audit(views, xyz, rows, *, radius, pixel_error, local=None, first_z=None, out=None):
    """逐原片视线核验。views 为 fusion.read_views 的原始字典，rows 为建图观测表。

    radius 是点位置和外参扰动在相机系内的合成欧氏误差上界，标量、N 或 N×V。
    pixel_error 是未计入 radius 的标定、检测及配准像素误差上界，标量、V 或 N×V。
    缺少经验证的误差界时传 NaN，该射线不判断。单个标准差并非误差上界。

    local 可直接传入 np.load 打开的 local_surface.npz。first_z 可选，为
    {(相机号, 时刻): H×W×2}。每个像元须有独立证实、覆盖整个像元的最近
    不透明表面的相机 Z 深度区间，缺测为双 NaN。外壳、网格占用、非首层
    稀疏深度和由待测点本身导出的深度均不符合此输入约定。
    """
    from surface import _prepare
    x, rows = np.asarray(xyz, float), np.asarray(rows)
    _require(x.ndim == 2 and x.shape[1] == 3 and np.isfinite(x).all(), '三维点格式不正确')
    n, m = len(x), len(views)
    _require(m > 0 and rows.ndim == 2 and rows.shape[1] == 4 and rows.dtype.kind in 'iu'
             and np.all(rows >= 0) and np.all(rows[:, 2] < n), '建图观测表格式或编号不正确')
    keys = {(int(v['c']), int(v['i'])): k for k, v in enumerate(views)}
    _require(len(keys) == m, '同一原片不可重复计票')
    if first_z is not None:
        _require(set(first_z).issubset(keys), '首层深度的相机或时间不匹配')
    rad = np.asarray(radius, float)
    if rad.ndim == 1:
        _require(rad.size == n, '误差半径须逐点指定')
        rad = rad[:, None]
    rad = np.broadcast_to(rad, (n, m))
    extra = np.broadcast_to(np.asarray(pixel_error, float), (n, m))
    for e in (rad, extra):
        _require(np.all(np.isnan(e) | (np.isfinite(e) & (e >= 0))), '误差上界须为非负值或 NaN')
    # 保守排除所有可能用本点作为分割种子的观测，不仅排除通过筛选的子集。
    seeds = np.zeros((n, m), bool)
    for t, c, j, _ in rows:
        if (c, t) in keys:
            seeds[j, keys[c, t]] = True
    measured = _local_pixels(local, rows, keys, n)
    data = dict(id=np.arange(n), camera=np.array([k[0] for k in keys]), frame=np.array([k[1] for k in keys]),
                seed=seeds, measured_uv=measured, radius=rad, pixel_error=extra)
    data['label'] = np.full((n, m), 127, np.uint8)
    data['box'] = np.full((n, m, 4), -1, int)
    for key in ('uv', 'pixel_bound', 'target_z', 'first_z'):
        data[key] = np.full((n, m, 2), np.nan)
    J = np.zeros((n, m, 2, 3))
    for pair, k in keys.items():
        v = dict(views[k])
        v.pop('votes', None)
        cam = _prepare(v)
        box, pixel, bound, z, r, J[:, k] = _footprint(cam, x, rad[:, k], extra[:, k])
        first = None if first_z is None else first_z.get(pair)
        data['label'][:, k], data['first_z'][:, k] = _inspect(cam, box, seeds[:, k], first)
        data['uv'][:, k], data['box'][:, k] = pixel, box
        data['pixel_bound'][:, k] = bound
        usable = box[:, 0] >= 0
        data['target_z'][usable, k] = np.column_stack((z[usable]-r[usable], z[usable]+r[usable]))
    # 单独记录前衬。仅当实测区间严格分离时判断次序；区间重叠不能证明同一物面。
    box = data['box']
    usable = box[:, :, 0] >= 0
    photo = np.isfinite(measured).all(2) & usable
    in_box = (abs(measured-data['uv']) <= data['pixel_bound']).all(2)
    front = data['first_z'][:, :, 1] < data['target_z'][:, :, 0]
    free = data['first_z'][:, :, 0] > data['target_z'][:, :, 1]
    bg = data['label'] == 0
    fg = data['label'] == 255
    # 若前衬挡住了未曾直接测到的点，只能说明不能由该图看到它。
    # 若另一份证据声称它在该图可见，则两种证据矛盾，不能裁定谁正确。
    conflict = bg | free | (photo & (front | ~in_box))
    direct = photo & ~conflict
    state = direct.astype(np.int8)-conflict.astype(np.int8)
    rank, worst = _geometry(J, direct)
    cameras = data['camera']
    distinct = np.stack([direct[:, cameras == c].any(1) for c in np.unique(cameras)], 1).sum(1)
    data.update(usable=usable, front=front, free=free, pixel_conflict=photo & ~in_box, state=state,
                support=direct.sum(1), support_cameras=distinct, support_fraction=direct.mean(1),
                foreground=fg.sum(1), background=bg.sum(1), front_count=front.sum(1),
                conflicts=conflict.sum(1), unknown=(state == 0).sum(1), rank=rank,
                observable=rank == 3, worst_rel_per_px=worst)
    data['status'] = np.select([conflict.any(1), rank == 3, direct.any(1)],
                               ['conflict', 'supported', 'weak_geometry'], default='unknown')
    if out is not None:
        save(out, data)
    return data


def save(out, data):
    """保留逐点、逐图的原始分类和不确定区间。任何已有结果均拒绝覆盖。"""
    folder = Path(out)
    files = [folder/('ray_evidence'+ext) for ext in ('.npz', '.csv', '_views.csv', '.json')]
    if any(path.exists() for path in files):
        raise FileExistsError('已有同名视线证据文件')
    n, m = data['state'].shape
    with files[0].open('xb') as fp:
        np.savez_compressed(fp, **data)
    names = ('id', 'status', 'support', 'support_cameras', 'support_fraction', 'foreground',
             'background', 'front_count', 'conflicts', 'unknown', 'rank', 'observable', 'worst_rel_per_px')
    with files[1].open('x', encoding='utf-8', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(names)
        w.writerows(zip(*(data[key] for key in names)))
    names = ('state', 'seed', 'label', 'usable', 'front', 'free', 'pixel_conflict')
    with files[2].open('x', encoding='utf-8', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['id','camera','frame',*names,'u','v','measured_u','measured_v',
                    'z_low','z_high','first_low','first_high'])
        for j in range(n):
            for k in range(m):
                w.writerow([j, data['camera'][k], data['frame'][k], *[data[key][j, k] for key in names],
                            *data['uv'][j, k], *data['measured_uv'][j, k],
                            *data['target_z'][j, k], *data['first_z'][j, k]])
    report = dict(points=n, views=m, states={str(k): int((data['state'] == k).sum()) for k in (-1, 0, 1)},
                  points_by_status={k:int((data['status'] == k).sum())
                                    for k in ('supported','conflict','weak_geometry','unknown')},
                  notes=['state 为直接图像支持 1，明确矛盾 -1，未知 0。前衬会阻止直接可见判断，单独存在不否定空间点。',
                         '所有建图观测对应的本点掩码均弃权。其余掩码 127 或误差范围跨标签时弃权。前景只表示轮廓相容。',
                         '支持度为直接支持图数除以全部输入图数，非正确概率。任一矛盾均保留，不用多数票抵消。',
                         '深度沿相机正 Z 方向，机体系长度为相对单位。首层深度缺测为 NaN，未用轮廓体宣称遮挡。',
                         '秩和最弱方向的单位像素灵敏度只在直接支持视线计算，共享标定和姿态，不能代表真实精度。'])
    with files[3].open('x', encoding='utf-8') as fp:
        json.dump(report, fp, ensure_ascii=False, allow_nan=False, indent=2)
