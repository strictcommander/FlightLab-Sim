"""独立的时序纹理证据。读取范围限于已有训练位姿的相机和时间。

以光流观测运动，不以几何预测初始化光流。近邻帧估逆深度，
远邻帧只检验，不参与深度拟合。无纹理、遮挡或运动不可辨时不扩张前景。
"""
from math import log, sqrt
from statistics import NormalDist

import cv2
import numpy as np
from scipy.special import gammaincinv

from clips import image


# 使用 21×21 光流测量窗口，单元宽度取其中心半窗。每个像素只检验一次。
_WINDOW = 21
_CELL = _WINDOW // 2 + 1
_HALF = _CELL // 2
_Q = sqrt(1/6)
_N = NormalDist()
_TWO = sqrt(-2*log(0.001))
_ONE = _N.inv_cdf(0.9995)
# Fisher 相关系数变换，按不重叠的 3×3 采样单元计独立自由度。
_CORR = np.tanh(_ONE / sqrt((_CELL//3)**2 - 3))
_dy, _dx = np.mgrid[-_HALF:_HALF+1, -_HALF:_HALF+1]
_DX, _DY = _dx.ravel().astype(np.float32), _dy.ravel().astype(np.float32)


def _model(c, i, j, rig, poses):
    """从同一台相机两个时刻的实测机体位姿得到相对视角。"""
    A, b = rig["R"][c], rig["t"][c]
    Ri, ti = poses[i]
    Rj, tj = poses[j]
    R = A @ Rj @ Ri.T @ A.T
    t = A @ tj + b - R @ (A @ ti + b)
    return R, t


def _rays(xy, K, D):
    uv = cv2.undistortPoints(np.asarray(xy, np.float64).reshape(-1, 1, 2), K, D)
    return np.column_stack((uv.reshape(-1, 2), np.ones(len(uv))))


def _cells(gray, mask):
    """仅选有双向梯度证据的位置，不指定材料灰度、位置或形状。"""
    h, w = gray.shape
    yy, xx = np.mgrid[_HALF:h-_HALF:_CELL, _HALF:w-_HALF:_CELL]
    x, y = xx.ravel(), yy.ravel()
    valid = mask[y, x] != 0
    x, y = x[valid], y[valid]
    # 正交小波的对角高频分量，局部估计传感器噪声。
    g = gray[:h//2*2, :w//2*2]
    hh = g[::2, ::2].astype(np.int16) + g[1::2, 1::2] - g[::2, 1::2] - g[1::2, ::2]
    mad = cv2.medianBlur(np.minimum(255, np.abs(hh)).astype(np.uint8), _CELL)
    noise = np.maximum(_Q, mad[y//2, x//2] / 1.3489795)
    # OpenCV 的三阶 Sobel 归一化后，独立灰度噪声的梯度方差为该值。
    var = 0.75 * (noise / 255)**2
    eigen = cv2.cornerMinEigenVal(gray, _WINDOW, ksize=3)[y, x]
    dof = (_WINDOW//3)**2
    threshold = var * (2*gammaincinv(dof/2, 0.999)/dof)
    use = eigen > threshold
    xy = np.column_stack((x[use], y[use])).astype(np.float32)
    return xy, noise[use]


def _patches(gray, xy):
    """双线性读取观测值，不对标签或位移场插值。"""
    return cv2.remap(gray, xy[:, 0:1]+_DX, xy[:, 1:2]+_DY,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)


def _match(gray, second, xy, noise):
    """正反向独立跟踪和纹理相关性检验。"""
    kw = dict(winSize=(_WINDOW, _WINDOW), maxLevel=4)
    uv, f, _ = cv2.calcOpticalFlowPyrLK(gray, second, xy, None, **kw)
    back, b, _ = cv2.calcOpticalFlowPyrLK(second, gray, uv, None, **kw)
    valid = (f.ravel() != 0) & (b.ravel() != 0)
    valid &= np.isfinite(uv).all(axis=1) & np.isfinite(back).all(axis=1)
    valid &= (uv >= _HALF).all(axis=1) & (uv < np.asarray(gray.shape[::-1])-_HALF-1).all(axis=1)
    fb = np.linalg.norm(back-xy, axis=1)
    valid &= fb <= _TWO * _Q
    ids = np.flatnonzero(valid)
    for start in range(0, len(ids), 4096):
        s = ids[start:start+4096]
        a, d = _patches(gray, xy[s]), _patches(second, uv[s])
        a -= a.mean(axis=1, keepdims=True)
        d -= d.mean(axis=1, keepdims=True)
        aa = np.einsum("ij,ij->i", a, a)
        dd = np.einsum("ij,ij->i", d, d)
        ad = np.einsum("ij,ij->i", a, d)
        valid[s] &= (ad > _CORR*np.sqrt(aa*dd)) & (aa > noise[s]**2 * a.shape[1])
    return uv, valid, fb


def _measure(gray, second, xy, noise, rays, K, D, model, trusted):
    """以双图极线约束检验运动，并构造每个点的独立逆深度方程。"""
    uv, valid, fb = _match(gray, second, xy, noise)
    R, t = model
    rotated = rays @ R.T
    obs = _rays(uv, K, D)
    f = np.asarray([K[0, 0], K[1, 1]])
    right = np.cross(t, rotated)
    left = np.cross(obs, t) @ R
    norm = np.sqrt(np.sum((right[:, :2]/f)**2 + (left[:, :2]/f)**2, axis=1))
    valid &= (norm > np.finfo(float).eps) & np.isfinite(norm)
    epi = np.full(len(xy), np.inf)
    epi[valid] = np.abs((obs[valid]*right[valid]).sum(axis=1))/norm[valid]
    ref = valid & trusted
    # 只用输入中原本有支持的纹理估计该时刻的亚像素测量离散量。
    if not ref.any():
        return None
    sigma = max(_Q, float(np.median(epi[ref])) / 0.67448975)
    B = (t[:2] - obs[:, :2]*t[2])*f
    d = (obs[:, :2]*rotated[:, 2:] - rotated[:, :2])*f
    return dict(uv=uv, valid=valid, epi=epi, sigma=sigma, fb=fb, B=B, d=d,
                az=rotated[:, 2], tz=float(t[2]))


def _geometry(xy, tracks):
    """近邻估计深度，远邻只作独立时间检验。负类需要持续的运动矛盾。"""
    near = tracks[:2]
    info = sum((p["B"]**2).sum(axis=1) / p["sigma"]**2 for p in near)
    num = sum((p["B"]*p["d"]).sum(axis=1) / p["sigma"]**2 for p in near)
    rho = np.divide(num, info, out=np.zeros_like(info), where=info > 0)
    observable = (rho > 0) & np.isfinite(rho) & (rho*np.sqrt(info) > _ONE)
    fits, rejects, measured = [], [], []
    for p in tracks:
        denom = p["az"] + p["tz"] * rho
        residual = np.linalg.norm(p["B"]*rho[:, None] - p["d"], axis=1)
        extrapolation = np.divide((p["B"]**2).sum(axis=1), info,
                                  out=np.zeros_like(info), where=info > 0)
        se = np.sqrt(2*p["sigma"]**2 * denom**2 + extrapolation)
        moving = np.linalg.norm(p["uv"]-xy, axis=1) > _TWO * p["sigma"]
        measured.append(p["valid"])
        fits.append(p["valid"] & moving & (denom > 0) & (residual <= _TWO*se)
                    & (p["epi"] <= _ONE*p["sigma"]))
        rejects.append(p["valid"] & (p["epi"] > _ONE*p["sigma"] + p["fb"]))
    test = np.logical_and.reduce(measured[:2]) & np.logical_or.reduce(measured[2:])
    positive = (observable & fits[0] & fits[1] & np.logical_or.reduce(fits[2:])
                & ~np.logical_or.reduce(rejects[2:]))
    negative = (rejects[0] & rejects[1] & np.logical_or.reduce(rejects[2:])
                & ~np.logical_or.reduce(fits[2:]))
    # 用于像素验证的每个时刻，必须独立支持相应几何结论。
    for p, yes, no in zip(tracks, fits, rejects):
        p["witness"] = (positive & yes) | (negative & no)
    return positive, negative, test


def _pixels(out, gray, frames, xy, noise, tracks, positive, negative):
    """每个候选像素都要有独立灰度观测，不把整块或整条轮廓直接填成主体。"""
    ids = np.flatnonzero(positive | negative)
    for start in range(0, len(ids), 2048):
        s = ids[start:start+2048]
        source = _patches(gray, xy[s])
        grid = source.reshape(-1, _CELL, _CELL)
        dy, dx = np.gradient(grid, axis=(1, 2))
        var = 2*noise[s, None]**2 + _Q**2 * (dx*dx+dy*dy).reshape(source.shape)
        close = np.ones(source.shape, bool)
        far = np.zeros(source.shape, bool)
        gain = np.zeros_like(source)
        for k, (p, frame) in enumerate(zip(tracks, frames)):
            shifted = _patches(frame, p["uv"][s])
            fixed = _patches(frame, xy[s])
            aligned = (shifted - source)**2 / var
            static = (fixed - source)**2 / var
            observed = p["witness"][s, None] & (aligned <= _ONE**2)
            if k < 2:
                close &= observed
            else:
                far |= observed
            gain += np.where(observed, (static - aligned)/2, 0)
        verified = close & far
        plus = verified & positive[s, None] & (gain > log(19))
        minus = verified & negative[s, None]
        col = (xy[s, 0:1]+_DX).astype(np.int32)
        row = (xy[s, 1:2]+_DY).astype(np.int32)
        old = out[row, col]
        add = plus & (old == 127)
        remove = minus & (old == 255)
        out[row[add], col[add]] = 255
        out[row[remove], col[remove]] = 127


def classify(c, i, mask, rig, poses, meta, gray, *, full=False):
    """返回新三值掩码、实测计数和可选的同机多时刻深度表。输入掩码原样保留。

    0 为可靠背景，127 为遮挡或未知，255 为已有或经多时刻支持的刚体材料。
    资料不足的原因通过状态字段明示；不能把证据不足算作通过。
    """
    c, i = int(c), int(i)
    allowed = set(range(len(meta['frames']))) if full else set(map(int, meta['train']))
    count = len(meta['streams']) if full else meta['blind']
    if c not in range(count) or i not in allowed or i not in poses:
        raise ValueError("只允许已解训练图及训练相机")
    if (mask.ndim != 2 or mask.shape != gray.shape or mask.dtype != np.uint8
            or gray.dtype != np.uint8 or not mask.size
            or np.any((mask != 0) & (mask != 127) & (mask != 255))):
        raise ValueError("需提供同尺寸的八位灰度图和三值掩码")
    out = mask.copy()
    times = sorted(allowed.intersection(poses))
    k = times.index(i)
    js = [int(times[k+d]) for d in (-1, 1, -2, 2) if 0 <= k+d < len(times)]
    metrics = dict(c=c, i=i, neighbors=js, cells=0, tested=0, consistent=0,
                   contradicted=0, added=0, rejected=0, status="缺少前后独立训练观测")
    if k == 0 or k == len(times)-1 or len(js) < 3:
        return out, metrics, None
    xy, noise = _cells(gray, mask)
    metrics["cells"] = len(xy)
    if not len(xy):
        metrics["status"] = "没有可辨识的双向纹理"
        return out, metrics, None
    trusted = mask[xy[:, 1].astype(int), xy[:, 0].astype(int)] == 255
    K, D = rig["K"][c], rig["dist"][c]
    rays = _rays(xy, K, D)
    tracks, frames, models = [], [], []
    for j in js:
        frame = image(c, j, meta)
        model = _model(c, i, j, rig, poses)
        track = _measure(gray, frame, xy, noise, rays, K, D, model, trusted)
        if track is None:
            metrics["status"] = "缺少原有支持区的有效光流或相对运动不可辨"
            return out, metrics, None
        models.append(model)
        tracks.append(track)
        frames.append(frame)
    # 这份表只用于独立检查，不参与掩码、标记点位或位姿的计算。
    depth = None
    if len(tracks) == 4:
        from motion_depth import from_tracks
        depth = from_tracks(xy, rays, trusted, tracks, models, js, K, D, _TWO)
    positive, negative, tested = _geometry(xy, tracks)
    _pixels(out, gray, frames, xy, noise, tracks, positive, negative)
    metrics.update(tested=int(tested.sum()), consistent=int(positive.sum()),
                   contradicted=int(negative.sum()), added=int(((mask==127)&(out==255)).sum()),
                   rejected=int(((mask==255)&(out==127)).sum()),
                   epipolar_sigma=[float(p["sigma"]) for p in tracks],
                   valid=[int(p["valid"].sum()) for p in tracks],
                   status="完成" if tested.any() else "缺少可共同检验的轨迹")
    return out, metrics, depth
