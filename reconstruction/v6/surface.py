"""从训练图像恢复轮廓包络及局部多视角立体证据。单位沿用相对机体系。

外参满足 Xc=R@X+t。像素中心为整数，掩模中 255 为主体，0 为背景，
127 及图外为未知。未观测处不造面。测得的黑点只在网格冻结后核验。
"""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree

from ray_evidence import classify as _classify


def _prepare(view):
    image, mask = np.asarray(view['image']), np.asarray(view['mask'])
    if image.ndim != 2 or image.dtype != np.uint8 or mask.shape != image.shape:
        raise ValueError('图像及掩模必须是同尺寸的单通道图')
    if mask.dtype != np.uint8 or np.any((mask != 0) & (mask != 127) & (mask != 255)):
        raise ValueError('掩模只允许 0、127、255')
    r = np.asarray(view['R'], float).reshape(3, 3)
    k = np.asarray(view['K'], float).reshape(3, 3)
    t = np.asarray(view['t'], float).reshape(3)
    d = np.asarray(view['dist'], float).reshape(5)
    if not all(np.isfinite(x).all() for x in (r, k, t, d)):
        raise ValueError('相机参数包含非有限值')
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or np.linalg.det(r) <= 0:
        raise ValueError('R 必须是右手旋转')
    if min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]) or k[0, 1] or k[1, 0]:
        raise ValueError('需要 OpenCV 零斜切针孔内参')
    return dict(image=image, mask=mask, R=r, K=k, t=t, d=d, C=-r.T @ t,
                name=str(view['name']), complete=bool(view.get('complete', True)))


def _distort(x, y, d, jac=False):
    """径向、切向畸变及其解析雅可比。"""
    k1, k2, p1, p2, k3 = d
    r2 = x*x + y*y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2*k3))
    u = x * radial + 2*p1*x*y + p2*(r2+2*x*x)
    w = y * radial + p1*(r2+2*y*y) + 2*p2*x*y
    if not jac:
        return u, w
    derivative = 2 * (k1 + r2 * (2*k2 + 3*k3*r2))
    a = radial + derivative*x*x + 2*p1*y + 6*p2*x
    b = derivative*x*y + 2*p1*x + 2*p2*y
    c = radial + derivative*y*y + 6*p1*y + 2*p2*x
    return u, w, a, b, c


def _undistort(uv, v):
    """牛顿法反求归一化射线；不收敛或出现折叠时显式失败。"""
    k = v['K']
    sx, sy = (uv.reshape(-1, 2) - k[:2, 2]).T / np.diag(k)[:2, None]
    x, y = sx.copy(), sy.copy()
    for _ in range(30):
        u, w, a, b, c = _distort(x, y, v['d'], jac=True)
        det = a*c - b*b
        if not np.all((det > 0) & (a > 0)):
            raise ValueError(v['name'] + ' 畸变在像域内发生折叠')
        dx, dy = u-sx, w-sy
        if max(abs(dx).max()*k[0, 0], abs(dy).max()*k[1, 1]) <= 1e-8:
            return np.column_stack([x, y])
        x -= (c*dx-b*dy)/det
        y -= (a*dy-b*dx)/det
    raise ValueError(v['name'] + ' 反畸变未收敛')


def _bounds(cams):
    """用完整视图的保守外锥求有界搜索域，不用黑点极值猜机身尺寸。"""
    centers = np.stack([v['C'] for v in cams])
    base = centers.mean(0)
    scale = np.max(np.linalg.norm(centers - base, axis=1))
    if scale == 0:
        raise ValueError('所有投影中心重合，深度不可观测')
    ang = np.arange(16) * (np.pi / 8)
    axes = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    aa, bb = [], []
    for v in cams:
        if not v['complete']:
            continue
        # 未知区可以包含机体，因此取前景与未知的并集。包含每个边界像素四角。
        edges = cv2.findContours((v['mask'] != 0).astype(np.uint8),
                                 cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
        if not edges:
            raise ValueError(v['name'] + ' 完整视图没有任何可用区域')
        xy = np.concatenate(edges).reshape(-1, 2).astype(float)
        upper = np.full(len(axes), -np.inf)
        for start in range(0, len(xy), 8192):
            uv = xy[start:start+8192, None, :] + [[-.5,-.5], [.5,-.5], [.5,.5], [-.5,.5]]
            norm = _undistort(uv, v)
            upper = np.maximum(upper, (norm.reshape(-1, 2) @ axes.T).max(0))
        a = np.vstack((axes @ v['R'][:2] - upper[:, None] * v['R'][2], -v['R'][2]))
        aa.append(a)
        bb.append(a @ ((v['C'] - base) / scale))
    if len(aa) < 2:
        raise ValueError('至少需要两个完整视图约束搜索域')
    a, b = np.vstack(aa), np.concatenate(bb)
    limits = []
    for direction in np.vstack([np.eye(3), -np.eye(3)]):
        result = linprog(direction, A_ub=a, b_ub=b, bounds=(None, None), method='highs')
        if not result.success:
            raise ValueError('轮廓外锥不相交或未能限制深度：' + result.message)
        limits.append(result.fun)
    lo, hi = base + np.array(limits[:3]) * scale, base - np.array(limits[3:]) * scale
    if not np.all(hi > lo):
        raise ValueError('轮廓锥交集退化')
    return lo, hi


def _project(v, xyz):
    """OpenCV 五参数径向、切向畸变。图后方的点一律视作未知。"""
    q = xyz @ v['R'].T + v['t']
    z = q[:, 2]
    ok = z > 0
    x, y = (q[:, :2] / np.where(ok, z, 1.)[:, None]).T
    xd, yd = _distort(x, y, v['d'])
    k = v['K']
    return k[0, 0]*xd+k[0, 2], k[1, 1]*yd+k[1, 2], ok


def _mask(v, xyz, *, return_valid=False):
    u, w, valid = _project(v, xyz)
    h, b = v['mask'].shape
    valid &= (u >= -.5) & (w >= -.5) & (u < b-.5) & (w < h-.5)
    state = np.full(len(xyz), 127, np.uint8)
    state[valid] = v['mask'][(w[valid]+.5).astype(int), (u[valid]+.5).astype(int)]
    return (state, valid) if return_valid else state


def _coords(ids, shape, origin, pitch):
    return np.column_stack(np.unravel_index(ids, shape)) * pitch + origin


def _limit_boxes(cams,lo,hi,steps=64):
    """用保守投影盒收窄搜索域。只排除整盒无物体证据或落在确定背景的区域。"""
    length=np.max(hi-lo)/steps
    shape=np.ceil((hi-lo)/length).astype(int)
    c=np.indices(shape).reshape(3,-1).T
    centers=lo+(c+.5)*length
    rad=length*np.sqrt(3)*.5
    live=np.arange(len(centers))
    possible=np.zeros(len(centers),np.int32)
    for v in cams:
        if not len(live):
            raise ValueError('外锥不支持三维区域')
        h,w=v['mask'].shape
        q=centers[live]@v['R'].T+v['t']
        z=q[:,2]
        above=z>rad
        denom=np.maximum(z-rad,1e-8)
        rho=np.linalg.norm(q[:,:2],axis=1)/np.maximum(z,1e-8)
        dr=rad*(1+rho)/denom
        # 畸变映射雅可比范数的保守上界，覆盖整个外接球。
        r=np.where(above,rho+dr,0.)
        a,b,p,q2,d=abs(v['d'])
        lip=1+3*a*r**2+5*b*r**4+7*d*r**6+8*(p+q2)*r
        delta=max(v['K'][0,0],v['K'][1,1])*lip*dr+1
        u,y,_=_project(v,centers[live])
        def ends(s,n):
            lower=np.where(above,s-delta,0)
            upper=np.where(above,s+delta,n)
            return np.clip(np.floor(lower),0,n).astype(int),np.clip(np.ceil(upper)+1,0,n).astype(int),((lower>=0)&(upper<n))
        x0,x1,xin=ends(u,w)
        y0,y1,yin=ends(y,h)
        def exists(mask):
            table=cv2.integral(mask.astype(np.uint8),sdepth=cv2.CV_32S)
            return table[y1,x1]-table[y0,x1]-table[y1,x0]+table[y0,x0]>0
        any_surface=exists(v['mask']==255)
        possible[live]+=any_surface
        reject=above&xin&yin&~exists(v['mask']!=0)
        live=live[~reject]
    live=live[possible[live]>=2]
    if not len(live):
        raise ValueError('没有跨视角共同支持的体素')
    return np.maximum(lo,centers[live].min(axis=0)-length*.5),np.minimum(hi,centers[live].max(axis=0)+length*.5)


def _volume(cams, lo, hi, cells):
    pitch = float(np.max(hi - lo) / cells)
    shape = tuple(np.ceil((hi - lo) / pitch).astype(int) + 4)
    origin = lo - 1.5*pitch
    state = np.empty(np.prod(shape), np.int8)
    for first in range(0, len(state), 98304):
        ids = np.arange(first, min(first+98304, len(state)))
        vote = _classify(cams, _coords(ids, shape, origin, pitch))
        state[ids] = np.where(vote < 0, -1, vote >= 2)
    return state.reshape(shape), origin, pitch


def _triangles(state):
    """沿各立方体一致的体对角线分成六个四面体，共享相交边，未知处不封口。"""
    shape = np.array(state.shape)
    shift = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    mn, mx = np.ones(shape-1, np.int8), -np.ones(shape-1, np.int8)
    for i, j, k in shift:
        sub = state[i:i+shape[0]-1, j:j+shape[1]-1, k:k+shape[2]-1]
        np.minimum(mn, sub, out=mn)
        np.maximum(mx, sub, out=mx)
    start = np.ravel_multi_index(np.nonzero((mn == -1) & (mx == 1)), shape)
    del mn, mx
    corners = start[:, None] + np.ravel_multi_index(shift.T, shape)
    del start
    triangles = []
    for p, q in ((1, 3), (3, 2), (2, 6), (6, 4), (4, 5), (5, 1)):
        tet = corners[:, [0, p, q, 7]]
        signs = state.ravel()[tet]
        code = (signs > 0) @ np.array([1, 2, 4, 8], np.int8)
        code[np.any(signs == 0, axis=1)] = 0
        for key in range(1, 15):
            selected = tet[code == key]
            if not len(selected):
                continue
            ins = [j for j in range(4) if key & (1 << j)]
            ext = [j for j in range(4) if j not in ins]
            def edge(a, b):
                return selected[:, ext[a]] * state.size + selected[:, ins[b]]
            if len(ins) == 2:
                a, b, c, d = edge(0,0), edge(0,1), edge(1,1), edge(1,0)
                triangles.extend((np.column_stack([a, b, c]), np.column_stack([a, c, d])))
            else:
                triangles.append(np.column_stack([edge(i, j) for i in range(len(ext))
                                                  for j in range(len(ins))]))
    if not triangles:
        raise ValueError('没有由确定前景和背景界定的表面，检查观测及空间分辨率')
    # 保持有向边编码及首次排序不变，避免排序时仍保留全部临时面表。
    del corners, tet, signs, code, selected
    encoded = np.vstack(triangles).ravel()
    del triangles
    edges, inv = np.unique(encoded, return_inverse=True)
    return edges // state.size, edges % state.size, inv.reshape(-1, 3)


def _unit(x):
    n = np.linalg.norm(x, axis=1)
    return x / np.where(n > 0, n, 1.)[:, None]


def _cross(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    return np.cross(b-a, c-a)


# 只限制临时数组大小。块内沿用原来的相机顺序、数值类型和判定。
_FACE_BLOCK = 65536
_VERTEX_BLOCK = 32768


def _blocks(n, size):
    for i in range(0, n, size):
        yield slice(i, min(i+size, n))


def _edge_block(cams, a, b, iterations):
    """每条体素边独立二分，保留原二分方向和未知标签的含义。"""
    lo, hi = a.copy(), b.copy()
    for _ in range(iterations):
        middle = (lo+hi)*.5
        rejected = _classify(cams, middle) < 0
        lo[rejected] = middle[rejected]
        hi[~rejected] = middle[~rejected]
    constraint = np.zeros(len(a), np.int32)
    support = np.zeros(len(a), np.int32)
    allowed = np.ones(len(a), bool)
    for v in cams:
        s, valid = _mask(v, hi, return_valid=True)
        # 与 _classify(hi) >= 2 等价：无背景、完整视图未出界且前景数足够。
        # 同一遍投影同时统计前景和背景，无须为这个判断再次投影 hi。
        allowed &= s != 0
        if v['complete']:
            allowed &= valid
        foreground = s == 255
        support += foreground
        # 夹界的原条件为 lo 是背景，且 hi 或 b 是前景。只投影尚未定值的 b。
        low = _mask(v, lo) == 0
        control = low & foreground
        pending = np.flatnonzero(low & ~foreground)
        if len(pending):
            control[pending] = _mask(v, b[pending]) == 255
        constraint += control
    return (hi+lo)*.5, allowed & (support >= 2), constraint, support


def _compact_faces(faces, allowed):
    """按原面序压实，再按旧顶点号升序重编号。仅改动本轮私有的面索引数组。"""
    used = np.zeros(len(allowed), bool)
    size = 0
    for block in _blocks(len(faces), _FACE_BLOCK):
        part = faces[block]
        kept = part[np.all(allowed[part], axis=1)]
        # 布尔索引先完成本块拷贝，写指针始终不超过已经读完的区间。
        faces[size:size+len(kept)] = kept
        used[kept] = True
        size += len(kept)
    if not size:
        raise ValueError('未获得背景排斥和多机体素支持形成的交界')
    # 非负密集编号可直接建映射。flatnonzero 与排好序的 unique 输出完全同序。
    ids = np.flatnonzero(used)
    remap = np.empty(len(allowed), np.intp)
    remap[ids] = np.arange(len(ids), dtype=np.intp)
    for block in _blocks(size, _FACE_BLOCK):
        faces[block] = remap[faces[block]]
    return ids, faces[:size]


def _hull(cams, state, origin, pitch, iterations):
    outside, inside, faces = _triangles(state)
    n = len(outside)
    vertices = np.empty((n, 3), float)
    allowed = np.empty(n, bool)
    constraint = np.empty(n, np.int32)
    support = np.empty(n, np.int32)
    for block in _blocks(n, _VERTEX_BLOCK):
        a = _coords(outside[block], state.shape, origin, pitch)
        b = _coords(inside[block], state.shape, origin, pitch)
        vertices[block], allowed[block], constraint[block], support[block] = _edge_block(
            cams, a, b, iterations)
    total = len(faces)
    used, faces = _compact_faces(faces, allowed)
    vertices = vertices[used]
    end = _coords(inside[used], state.shape, origin, pitch)
    towards_outside = _coords(outside[used], state.shape, origin, pitch) - end
    # 各面只取第一个顶点原网格边的朝向，分块不会改变面的顺序或绕序。
    for block in _blocks(len(faces), _FACE_BLOCK):
        part = faces[block]
        flip = np.sum(_cross(vertices, part) * towards_outside[part[:, 0]], axis=1) < 0
        part[flip] = part[flip, ::-1]
    return vertices, faces, end, constraint[used], support[used], total-len(faces)


def _select_block(cams, vertices, normals):
    """同一块中缓存单位方向和上一次的最小交会角得分。"""
    n = len(vertices)
    idx = np.full((n, 3), -1, np.int32)
    front = np.empty((len(cams), n), np.float32)
    directions = np.empty((len(cams), n, 3), float)
    best = np.zeros(n)
    for i, v in enumerate(cams):
        direction = _unit(v['C'] - vertices)
        directions[i] = direction
        # 初始得分仍先写入原有的 float32 表，再按双精度比较。平分取先出现的视图。
        front[i] = np.where(_mask(v, vertices) == 255, np.sum(direction * normals, axis=1), 0)
        score = front[i].astype(float)
        improve = score > best
        idx[improve, 0] = i
        best[improve] = score[improve]
    rows = np.arange(n)
    diversity = np.ones((len(cams), n))
    for k in (1, 2):
        best.fill(0.)
        previous = directions[idx[:, k-1], rows]
        for i in range(len(cams)):
            # 交角因子非负，非正初分不可能严格胜过从零起算的最大值。
            eligible = (front[i] > 0) & (idx[:, 0] != i)
            if k == 2:
                eligible &= idx[:, 1] != i
            live = np.flatnonzero(eligible)
            if not len(live):
                continue
            # 第三轮的可选集合是第二轮的子集，沿用第一次 minimum 的精确结果。
            sine2 = np.sum(np.cross(directions[i, live], previous[live])**2, axis=1)
            factor = np.minimum(diversity[i, live], sine2)
            if k == 1:
                diversity[i, live] = factor
            score = front[i, live].astype(float)
            score *= factor
            improve = score > best[live]
            chosen = live[improve]
            idx[chosen, k] = i
            best[chosen] = score[improve]
    return idx, np.sum(front > 0, axis=0)


def _select(cams, vertices, faces):
    """分块获取三角面法向，保持先按角点再按面次序累加的浮点顺序。"""
    normals = np.zeros_like(vertices)
    area = np.empty((len(faces), 3), vertices.dtype)
    for block in _blocks(len(faces), _FACE_BLOCK):
        area[block] = _cross(vertices, faces[block])
    for c in range(3):
        np.add.at(normals, faces[:, c], area)
    del area
    normals = _unit(normals)
    idx = np.empty((len(vertices), 3), np.int32)
    count = np.empty(len(vertices), np.intp)
    for block in _blocks(len(vertices), _VERTEX_BLOCK):
        idx[block], count[block] = _select_block(cams, vertices[block], normals[block])
    return normals, idx, count


def _clear_rays(vertices, centers, state, origin, pitch):
    """沿视线以半格间隔检查包络自遮挡。跳过与顶点相邻的一个格子。"""
    n = len(vertices)
    good = np.ones(n, bool)
    p = (vertices-origin) / pitch
    delta = (centers-vertices) / pitch
    travel = np.linalg.norm(delta, axis=1)
    unit = _unit(delta)
    live = np.arange(n)
    shape = np.asarray(state.shape)
    # 只查询包围盒内的射线段；格外无已证实的包络占用。
    for distance in np.arange(np.sqrt(3), np.linalg.norm(shape)+1, .5):
        if not len(live):
            break
        q = np.floor(p[live] + distance*unit[live] + .5).astype(int)
        inside = np.all((q >= 0) & (q < shape), axis=1) & (distance < travel[live])
        live = live[inside]
        blocked = state[tuple(q[inside].T)] != -1
        good[live[blocked]] = False
        live = live[~blocked]
    return good


def _patches(cams, idx, positions):
    """对同一局部切面上的实体采样点做三次独立投影及双线性灰度采样。"""
    n, levels, pixels, _ = positions.shape
    colors = np.empty((n, 3, levels, pixels), np.float32)
    visible = np.ones((n, levels, pixels),bool)
    for i in np.unique(idx):
        ids, slots = np.nonzero(idx == i)
        v = cams[i]
        u, w, ok = _project(v, positions[ids].reshape(-1, 3))
        sx = u.astype(np.float32).reshape(len(ids), -1)
        sy = w.astype(np.float32).reshape(len(ids), -1)
        m = cv2.remap(v['mask'], sx, sy, cv2.INTER_LINEAR, borderValue=127)
        # 三幅图只使用联合可见的同一组采样点。未知不提供纹理信息。
        visible[ids] &= (m.reshape(-1, levels, pixels)==255) & ok.reshape(-1,levels,pixels)
        gray = cv2.remap(v['image'], sx, sy, cv2.INTER_LINEAR)
        colors[ids, slots] = gray.reshape(-1, levels, pixels)
    count=visible.sum(axis=-1)
    # 归一化相关在相同的像素子集上计算。共同支持不足半个窗口时没有可比纹理。
    colors *= visible[:,None]
    mean=colors.sum(axis=-1)/np.maximum(count,1)[:,None]
    colors -= mean[:,:,:,None]*visible[:,None]
    length = np.sqrt(np.sum(colors*colors, axis=-1))
    valid = (count*2>=pixels) & (length.min(axis=1)>=np.sqrt(count))
    colors /= np.where(length > 0, length, 1.)[:, :, :, None]
    return colors, valid


def _stereo(cams, vertices, end, normals, idx, state, origin, pitch, min_ncc):
    """只在跨越表面的网格边上估计局部深度，不外推被遮挡的凹陷。"""
    result = vertices.copy()
    peaks = np.full(len(vertices), np.nan, np.float32)
    matched = np.zeros(len(vertices), bool)
    sample = np.full(len(vertices), -1, np.int8)
    centers = np.stack([v['C'] for v in cams])
    focal = np.array([np.sqrt(v['K'][0, 0] * v['K'][1, 1]) for v in cams])
    forward = np.array([v['R'][2] for v in cams])
    eligible = np.flatnonzero(np.all(idx >= 0, axis=1))
    for slot in range(3):
        clear = _clear_rays(vertices[eligible], centers[idx[eligible, slot]], state, origin, pitch)
        eligible = eligible[clear]
    # 两端是检验邻居。内部候选从包络沿相交边向内延伸，最大位移为剩余边长的 7/8。
    fractions = np.arange(-1, 9) / 8.
    xy = np.stack(np.meshgrid(np.arange(-4, 5), np.arange(-4, 5)), axis=2).reshape(-1, 2)
    for start in range(0, len(eligible), 256):
        which = eligible[start:start+256]
        p, n, cam = vertices[which], normals[which], idx[which]
        first = cam[:, 0]
        size = np.sum((p-centers[first])*forward[first], axis=1) / focal[first]
        e1 = _unit(np.cross(n, np.eye(3)[np.argmin(np.abs(n), axis=1)]))
        e2 = np.cross(n, e1)
        offsets = (xy[:, 0, None] * e1[:, None, :] + xy[:, 1, None] * e2[:, None, :]) * size[:, None, None]
        hypotheses = p[:, None, :] + fractions[:, None]*(end[which]-p)[:, None, :]
        patches, valid = _patches(cams, cam, hypotheses[:, :, None, :]+offsets[:, None, :, :])
        scores = np.stack([np.sum(patches[:, a]*patches[:, b], axis=-1)
                           for a, b in ((0, 1), (0, 2), (1, 2))], axis=1)
        scores = np.where(valid[:, None, :], scores, -np.inf)
        winners = scores.argmax(axis=2)
        chosen = winners[:, 0]
        rows = np.arange(len(which))
        peak = scores[rows, :, chosen].min(axis=1)
        peaks[which] = np.where(np.isfinite(peak), peak, np.nan)
        # 三幅图两两匹配，共享同一组纹理。要求三对的唯一峰一致且位于搜索区间内部。
        unique = (scores == scores.max(axis=2, keepdims=True)).sum(axis=2) == 1
        accept = (np.all(winners == chosen[:, None], axis=1) & unique.all(axis=1)
                  & (peak >= min_ncc) & (chosen > 0) & (chosen < len(fractions)-1)
                  & valid[rows, np.maximum(chosen-1, 0)] & valid[rows, np.minimum(chosen+1, len(fractions)-1)])
        row = rows[accept]
        candidate = hypotheses[row, chosen[row]]
        inside = _classify(cams, candidate) >= 3
        dest = which[row[inside]]
        result[dest] = candidate[inside]
        sample[dest] = chosen[row[inside]]
        matched[dest] = True
    return result, matched, peaks, sample, int(len(eligible))


def _closest(point, triangles):
    """精确检查面内正投影和三条线段，避免用最近顶点近似到面的距离。"""
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    den = np.sum(normal**2, axis=1)
    if (den == 0).any():
        raise ValueError('网格有退化三角形')
    u = np.sum(np.cross(point-a, c-a)*normal, axis=1) / den
    v = np.sum(np.cross(b-a, point-a)*normal, axis=1) / den
    foot = a + u[:, None]*(b-a) + v[:, None]*(c-a)
    best = np.where((u >= 0) & (v >= 0) & (u+v <= 1), np.sum((point-foot)**2, axis=1), np.inf)
    for x, y in ((a, b), (b, c), (c, a)):
        t = np.sum((point-x)*(y-x), axis=1) / np.sum((y-x)**2, axis=1)
        near = x + t.clip(0, 1)[:, None]*(y-x)
        d2 = np.sum((near-point)**2, axis=1)
        better = d2 < best
        foot[better], best[better] = near[better], d2[better]
    i = int(best.argmin())
    dot = np.dot(normal[i], point-foot[i]) / np.sqrt(den[i])
    return i, foot[i], float(np.sqrt(best[i])), float(dot)


def _verify(cams, xyz, vertices, faces, confidence, pitch):
    # 逐面取相同的重心与最大平方半径；仅在全局最大值确定后开一次平方。
    centers = np.empty((len(faces), 3), vertices.dtype)
    largest = vertices.dtype.type(0.)
    for block in _blocks(len(faces), _FACE_BLOCK):
        triangles = vertices[faces[block]]
        centers[block] = triangles.mean(axis=1)
        r2 = np.sum((triangles-centers[block, None])**2, axis=2).max()
        largest = np.maximum(largest, r2)
    radius = float(np.sqrt(largest))
    tree = cKDTree(centers)
    masks = np.array([_mask(v, xyz) for v in cams])
    rows = []
    for j, point in enumerate(xyz):
        # 任意更近三角形的中心到查询点的距离都不大于此界。保留所有原始点。
        upper = float(tree.query(point)[0]) + radius
        ids = np.asarray(tree.query_ball_point(point, np.nextafter(upper, np.inf)))
        k, foot, d, offset = _closest(point, vertices[faces[ids]])
        f = int(ids[k])
        fg = int(np.count_nonzero(masks[:, j] == 255))
        bg = int(np.count_nonzero(masks[:, j] == 0))
        if bg:
            state = 'background_conflict'
        elif fg < 2:
            state = 'unknown'
        elif d > np.sqrt(3)*pitch:
            state = 'outside_surface_band'
        elif confidence[f] == 1:
            state = 'near_stereo_face'
        else:
            state = 'near_envelope'
        rows.append((j, *point, f, *foot, d, offset, d/pitch, fg, bg, len(cams)-fg-bg, confidence[f], state))
    return rows


def _save_ply(path, vertices, faces, confidence):
    with path.open('xb') as stream:
        stream.write(('ply\nformat binary_little_endian 1.0\n'
                      f'element vertex {len(vertices)}\nproperty double x\nproperty double y\nproperty double z\n'
                      f'element face {len(faces)}\nproperty list uchar int vertex_indices\n'
                      'property float confidence\nend_header\n').encode('ascii'))
        # 原始字节序、字段排列和输出次序不变，分块写避免为整个网格复制字节。
        for block in _blocks(len(vertices), _VERTEX_BLOCK):
            stream.write(vertices[block].astype('<f8', copy=False).tobytes())
        dtype = [('n', 'u1'), ('ids', '<i4', (3,)), ('confidence', '<f4')]
        for block in _blocks(len(faces), _FACE_BLOCK):
            records = np.empty(len(faces[block]), dtype=dtype)
            records['n'], records['ids'], records['confidence'] = 3, faces[block], confidence[block]
            stream.write(records.tobytes())


def reconstruct(views, xyz, out, *, cells=112, iterations=4, min_ncc=.8):
    """生成相对坐标网格、分项证据及点位核验表；不覆盖已有文件。

    cells 是最长方向的网格格数，iterations 是轮廓边二分次数。min_ncc 为
    三对灰度零均值归一化相关系数的共同下限。视图可选 complete=False，
    表示裁切导致未完整包含主体，该图仍参加投影约束，但不限制搜索外锥。
    """
    start = time.perf_counter()
    if len(views) < 2 or not 0 < min_ncc <= 1 or cells < 2 or iterations < 1:
        raise ValueError('至少需要两个视图及有效的采样参数')
    cams = [_prepare(v) for v in views]
    xyz = np.asarray(xyz, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.all(np.isfinite(xyz)):
        raise ValueError('xyz 应为 M×3 有限坐标')
    out = Path(out)
    names = ('mesh.npz', 'mesh.ply', 'surface_evidence.npz', 'surface_points.csv', 'surface.json')
    if any((out/name).exists() for name in names):
        raise FileExistsError('表面输出目录包含同名文件，拒绝覆盖')
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = _bounds(cams)
    lo, hi = _limit_boxes(cams,lo,hi)
    lo, hi = _limit_boxes(cams,lo,hi,steps=96)
    print("可证实搜索范围",(hi-lo).round(4),flush=True)
    state, origin, pitch = _volume(cams, lo, hi, cells)
    volume_done = time.perf_counter()
    hull, faces, end, constraints, support, omitted = _hull(cams, state, origin, pitch, iterations)
    hull_done = time.perf_counter()
    normals, choices, front_count = _select(cams, hull, faces)
    vertices, matched, peaks, sample, eligible = _stereo(
        cams, hull, end, normals, choices, state, origin, pitch, min_ncc)
    stereo_done = time.perf_counter()
    # 每面置信度是获得三视图深度匹配的顶点比例，不解释为概率。
    tex_count = matched[faces].sum(axis=1)
    face_counts = np.bincount(tex_count, minlength=4)
    confidence = (tex_count / 3.).astype(np.float32)
    rows = _verify(cams, xyz, vertices, faces, confidence, pitch)
    with (out/'mesh.npz').open('xb') as stream:
        np.savez(stream, vertices=vertices, faces=faces.astype(np.int32), confidence=confidence,
                 envelope_vertices=hull, stereo_supported=matched, same_view_bracketed=constraints>0)
    _save_ply(out/'mesh.ply', vertices, faces, confidence)
    with (out/'surface_evidence.npz').open('xb') as stream:
        np.savez(stream, grid_state=state, grid_origin=origin, grid_pitch=pitch,
                 view_names=np.asarray([v['name'] for v in cams]), boundary_views=constraints,
                 foreground_views=support, front_views=front_count, stereo_views=choices,
                 stereo_min_ncc=peaks, stereo_sample=sample, interior_edge_end=end)
    with (out/'surface_points.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('index', 'x', 'y', 'z', 'nearest_face', 'near_x', 'near_y', 'near_z',
                         'distance', 'normal_offset', 'distance_in_cells', 'foreground_views',
                         'background_views', 'unknown_views', 'face_confidence', 'status'))
        writer.writerows(rows)
    times = [start, volume_done, hull_done, stereo_done, time.perf_counter()]
    report = {
        'views': len(cams), 'vertices': len(vertices), 'faces': len(faces),
        'pitch': pitch, 'cells': cells, 'iterations': iterations, 'min_ncc': min_ncc,
        'grid_shape': list(state.shape), 'grid_unknown': int((state == 0).sum()),
        'grid_interior': int((state == 1).sum()), 'excluded_uncertain_boundary_faces': omitted,
        'stereo_candidates': eligible, 'stereo_vertices': int(matched.sum()),
        'moved_vertices': int((sample > 1).sum()), 'stereo_faces': int(face_counts[3]),
        'envelope_only_faces': int(face_counts[0]),
        'faces_by_matched_vertices': face_counts.tolist(),
        'same_view_bracketed_faces': int(np.all(constraints[faces]>0,axis=1).sum()),
        'point_count': len(rows),
        'point_status': {key: sum(row[-1] == key for row in rows) for key in sorted({r[-1] for r in rows})},
        'point_distance_median': float(np.median([row[8] for row in rows])) if rows else None,
        'point_distance_max': max((row[8] for row in rows), default=None),
        'seconds': dict(zip(('volume', 'hull', 'stereo', 'verify_write'), np.diff(times).tolist())),
        'total_seconds': times[-1] - start,
        '说明': [
            '外包络在有多视图支持的可行体与实测背景之间。未获同视图内外证据的外界面仅是上界，不能充当观测面。',
            '每幅图按投影所在的像素分类。任一明确背景都排除该格点，未知既不支持也不排除。',
            'same_view_bracketed 要求同一视图看到一条体素边内外的前景和背景。面上三个顶点的证据可来自不同视图。',
            '坐标及距离沿用输入机体系相对单位。点序号、视图序号、面序号从 0 开始。',
            '格点位置为 grid_origin + grid_pitch * [i,j,k]。-1 为背景，0 为证据不足，1 为至少两幅前景且没有背景冲突。',
            '图外和 127 不作背景投票。只有在所有完整视图视场内才支持建面，未知格点不参与造面，开放边界不补面。',
            '轮廓交集给出体积外包络。真实凹陷和遮挡区域仍可能未知，无纹理证据的面不算实测表面。',
            'faces_by_matched_vertices 依次列出有 0、1、2、3 个纹理测深顶点的面数。confidence 是顶点比例，不能据此确认整个面。',
            '视线按半格检查，自遮挡受空间采样限制。二分精度不等于物理精度。stereo_sample 为 -1 表示无匹配。1 至 8 对应从包络到内部边端等分八份的 0 至 7/8 位置。',
            '三维点坐标未参与造面，分割使用刚性观测。near 表示到最近三角面不超过一个格子体对角线，不能证明物理接触。normal_offset 沿该面外法向取正。'
        ]
    }
    with (out/'surface.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return report
