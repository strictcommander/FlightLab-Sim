"""只使用单幅训练图、背景统计量和独立刚性观测的前景与暗点检测。

坐标 (x, y) 按列、行排列，左上角像素中心为 (0, 0)。
单帧的主体标签仅表示暗点支持的运动区域，不能证明物体身份。
跨帧与跨机验证完成后，应再调用 refine 以刚性轨迹重建支持区域。
"""

from math import pi, sqrt
from statistics import NormalDist

import cv2
import numpy as np


# 两次独立八位量化之差的标准差。统计量不能小于这个分辨率。
_Q = sqrt(1.0 / 6.0)
_N = NormalDist()
_LINK = _N.inv_cdf(0.975)


def _photometry(gray, bg, sigma):
    """用稳健直线估计全帧亮度变化。固定网格只用于曝光估计。"""
    stride = max(1, int(sqrt(gray.size / 65536)))
    rows = np.s_[::stride, ::stride]
    x = bg[rows].astype(np.float64).ravel()
    y = gray[rows].astype(np.float64).ravel()
    sig = sigma if np.isscalar(sigma) else sigma[rows].ravel()
    gain, offset = 1.0, np.median(y - x)
    # Tukey 双权估计。常量背景中增益不可辨，只能识别整体亮度变化。
    for _ in range(5):
        residual = y - gain * x - offset
        scale = np.maximum(sig, np.median(np.abs(residual)) / 0.67448975)
        weight = np.maximum(1.0 - (residual / (4.685 * scale)) ** 2, 0.0) ** 2
        total = weight.sum()
        if total <= 0:
            raise ValueError("没有可辨识的背景曝光样本")
        mx = (weight * x).sum() / total
        my = (weight * y).sum() / total
        dx = x - mx
        norm = (weight * dx * dx).sum()
        if norm > 0:
            gain = (weight * dx * (y - my)).sum() / norm
        offset = my - gain * mx
    return np.clip(np.arange(256) * gain + offset, 0, 255).astype(np.float32)


def _motion(gray, bg, sigma):
    """显著的单像素或局部同向变化作为种子，低阈值像素仅作连通。"""
    lookup = _photometry(gray, bg, sigma)
    high = _N.inv_cdf(1 - 0.05 / (4 * gray.size))
    z = cv2.LUT(bg, lookup)
    np.subtract(gray, z, out=z)
    z /= sigma
    # 3×3 独立标准化残差和的标差是 3。图外无测量，不复制边缘。
    mean = cv2.boxFilter(z, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    np.abs(z, out=z)
    np.abs(mean, out=mean)
    weak = cv2.compare(z, _LINK, cv2.CMP_GE)
    strong = cv2.bitwise_or(cv2.compare(z, high, cv2.CMP_GE),
                            cv2.compare(mean, 3 * high, cv2.CMP_GE))
    del mean, z
    count, labels = cv2.connectedComponents(weak, connectivity=8)
    active = np.zeros(count, bool)
    active[labels[strong != 0]] = True
    active[0] = False
    return labels, active, strong


def _spot(gray, sigma, xy, rect):
    """以周围灰度减去像素灰度，估计墨点覆盖率和亚像素一阶矩。"""
    x, y, w, h = map(int, rect)
    margin = max(2, int(np.ceil(sqrt(len(xy) / pi) / 2)))
    x0, y0 = max(x - margin, 0), max(y - margin, 0)
    x1, y1 = min(x + w + margin, gray.shape[1]), min(y + h + margin, gray.shape[0])
    patch = gray[y0:y1, x0:x1]
    fg = np.zeros(patch.shape, np.uint8)
    fg[xy[:, 1] - y0, xy[:, 0] - x0] = 1
    # 外环只用同幅图的局部表面，不用旧背景的颜色假设。
    ring = cv2.dilate(fg, None, iterations=margin) - cv2.dilate(fg, None)
    r = patch[ring != 0]
    if r.size < 3:
        return None
    core = gray[xy[:, 1], xy[:, 0]]
    shoulder = float(np.median(r))
    ink = float(np.median(core))
    diff = shoulder - ink
    if diff <= 0:
        return None
    noise = sigma if np.isscalar(sigma) else float(np.median(sigma[xy[:, 1], xy[:, 0]]))
    # 两个中位数之差的正态近似标准误。只过滤缺乏暗化证据的区域。
    uncertainty = noise * sqrt((pi / 2) * (1 / r.size + 1 / core.size))
    if diff < 3 * uncertainty:
        return None
    coverage = np.clip((shoulder - patch.astype(np.float32)) / diff, 0, 1)
    coverage *= cv2.dilate(fg, None)
    moments = cv2.moments(coverage)
    mass = moments['m00']
    if mass <= 0:
        return None
    cx, cy = moments['m10'] / mass, moments['m01'] / mass
    xx, yy, cross = moments['mu20'], moments['mu02'], moments['mu11']
    # 紧凑性只影响排序，不将投影拉长的斑点剔除。
    compact = 2 * sqrt(max(0.0, xx * yy - cross ** 2)) / max(xx + yy, 1e-12)
    closure = np.mean(r > (shoulder + ink) / 2)
    spread = max(noise, 1.4826022 * np.median(np.abs(r.astype(np.float32)-shoulder)))
    quality = compact * closure * diff / (diff + spread)
    center = float(cv2.getRectSubPix(patch, (1, 1), (cx, cy), patchType=cv2.CV_32F)[0, 0])
    return (x0 + cx, y0 + cy, sqrt(mass / pi), quality, diff/shoulder,
            shoulder, spread, ink, center, w, h)


def _proposals(gray, mask):
    """在高斯金字塔每一层用等效的局部亮暗对比检测不同尺度的暗谷。"""
    level, scale = gray, 1
    # 二维正交小波的对角高频分量。估计当帧噪声，避免把原背景的
    # 高置信度直接套到新出现的低信噪比物体上。
    h, w = gray.shape
    src = gray[:h//2*2, :w//2*2]
    detail = (src[::4, ::4].astype(np.int16) + src[1::4, 1::4]
              - src[::4, 1::4] - src[1::4, ::4])
    read_noise = max(_Q, float(np.median(np.abs(detail))) / 1.3489795) if detail.size else _Q
    del detail
    # 两个独立灰度之差在全图的单侧显著性界；不凭候选数量截断。
    limit = sqrt(2) * _N.inv_cdf(1 - 0.05 / gray.size) * read_noise
    kernel = np.ones((9, 9), np.uint8)
    output = []
    while min(level.shape) >= 3:
        upper = cv2.morphologyEx(level, cv2.MORPH_CLOSE, kernel)
        lower = cv2.erode(level, kernel)
        drop = cv2.subtract(upper, level)
        # 只有双侧亮度均支持的暗谷能产生闭运算差值。取局部半高面。
        binary = cv2.compare(drop, limit, cv2.CMP_GE)
        binary &= cv2.compare(drop, cv2.subtract(level, lower), cv2.CMP_GE)
        binary &= cv2.dilate(mask, None)
        count, labs, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        area = stats[:, cv2.CC_STAT_AREA]
        selected = np.flatnonzero(area[1:] >= 3) + 1
        if selected.size:
            yy, xx = np.nonzero(binary)
            ll = labs[yy, xx]
            darkness = drop[yy, xx].astype(float)
            def sums(value):
                return np.bincount(ll, value, minlength=count)[selected]
            weight = sums(darkness)
            x = sums(xx * darkness) / weight
            y = sums(yy * darkness) / weight
            contrast = weight / sums(upper[yy, xx])
            a = area[selected]
            # 两个方向的方差明确由像素支持计算，不强制圆形。
            u = sums(xx * xx * darkness) / weight - x*x
            v = sums(yy * yy * darkness) / weight - y*y
            uv = sums(xx * yy * darkness) / weight - x*y
            compact = 2 * np.sqrt(np.maximum(0, u*v - uv*uv)) / np.maximum(1e-12, u+v)
            quality = compact * contrast * weight / (weight + read_noise * a)
            radii = np.sqrt(a / pi)
            output.append(np.column_stack((x*scale, y*scale, radii*scale, quality,
                                            contrast, selected, weight / a,
                                            sums(upper[yy, xx]) / a, np.full_like(x, scale))))
        del labs, binary, upper, lower, drop
        level = cv2.pyrDown(level)
        mask = cv2.dilate(mask, None)[::2, ::2]
        scale *= 2
    return np.concatenate(output) if output else np.empty((0, 9))


def _candidates(gray, sigma, motion):
    """灰度矩给出初值，在原图上重估暗斑中心、尺度和质量。"""
    proposals = _proposals(gray, motion)
    used = np.zeros_like(gray)
    found = []
    for row in proposals[np.argsort(-proposals[:, 3], kind='stable')]:
        x, y, radius, quality, contrast, _, drop, shoulder, scale = row
        col, line = int(round(x)), int(round(y))
        if used[line, col]:
            continue
        extent = int(np.ceil(2 * radius + scale))
        x0, y0 = max(0, col-extent), max(0, line-extent)
        x1, y1 = min(gray.shape[1], col+extent+1), min(gray.shape[0], line+extent+1)
        sub = gray[y0:y1, x0:x1]
        threshold = float(shoulder - drop/2)
        if gray[line, col] >= threshold:
            continue
        # 只访问包含中心的连通区，不标记局部窗口里所有无关的结构。
        bin_ = cv2.compare(sub, threshold, cv2.CMP_LT)
        count, _, _, (a, b, w, h) = cv2.floodFill(
            bin_, None, (col-x0, line-y0), 1, flags=8)
        if count < 3 or (a == 0 or b == 0 or a+w == sub.shape[1] or b+h == sub.shape[0]):
            continue
        dy, dx = np.where(bin_[b:b+h, a:a+w] == 1)
        points = np.column_stack((x0+a+dx, y0+b+dy))
        ind = (points[:, 1], points[:, 0])
        if np.any(used[ind]):
            continue
        spot = _spot(gray, sigma, points, (x0+a, y0+b, w, h))
        if spot is None:
            continue
        if not np.any(motion[ind]):
            continue
        used[ind] = 1
        found.append((*spot[:3], spot[3]*spot[4], *spot[4:]))
    return np.asarray(found, np.float32).reshape(-1, 11), used


def _carrier(gray, motion, strong, features, ink):
    """按局部承载表面的灰度分布和暗点密度区分相接的运动物体。

    同一连通分量可能同时含主体、遮挡物及投影。显著变化只是必要条件，
    还须有高于均匀空间分布的局部暗点密度以及匹配的局部灰度。
    """
    mask = motion * np.uint8(127)
    if not len(features):
        return mask
    x, y, _, quality, contrast, shoulder, spread = features[:, :7].T
    weight = quality * contrast
    if not weight.sum() > 0:
        return mask
    area = cv2.countNonZero(motion)
    # 带宽按运动面积和加权有效样本数估计。网格只估计局部统计量，
    # 不对原图、原始坐标或轮廓插值。
    n_eff = weight.sum() ** 2 / weight.dot(weight)
    bandwidth = sqrt(area / (pi * n_eff))
    step = max(1, int(bandwidth / 4))
    height, width = gray.shape
    gh, gw = int(np.ceil(height / step)), int(np.ceil(width / step))
    cell_x = np.minimum((x * gw / width).astype(int), gw-1)
    cell_y = np.minimum((y * gh / height).astype(int), gh-1)
    grid = np.zeros((gh, gw, 3), np.float32)
    moments = np.column_stack((weight, weight * shoulder,
                               weight * (shoulder ** 2 + spread ** 2)))
    np.add.at(grid, (cell_y, cell_x), moments)
    grid = cv2.GaussianBlur(grid, (0, 0), bandwidth / step, borderType=cv2.BORDER_CONSTANT)
    den, mean, second = cv2.split(grid)
    expected = weight.sum() * gray.size / (area * gh * gw)
    good = den > expected
    den[den == 0] = 1
    mean /= den
    std = np.sqrt(np.maximum(0, second / den - mean * mean))
    lower = np.clip(np.floor(mean - _LINK * std), 0, 255).astype(np.uint8)
    upper = np.clip(np.ceil(mean + _LINK * std), 0, 255).astype(np.uint8)
    carrier = cv2.resize(good.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    carrier &= cv2.compare(gray, cv2.resize(lower, (width, height)), cv2.CMP_GE)
    carrier &= cv2.compare(gray, cv2.resize(upper, (width, height)), cv2.CMP_LE)
    # 墨点本来就比承载面暗，独立保存其实际覆盖，不能拿表面灰度删点。
    carrier |= ink
    mask[(carrier & motion & strong) != 0] = 255
    return mask


def detect(gray, bg, sigma):
    """输出 0 背景、127 不确定、255 有暗点支持的显著运动区域。

    spots 各列是 x、y、等面积半径、[0,1] 质量分和相对局部对比度。
    不按预设数量、尺寸、外形或位置裁切候选，输出顺序按质量递减。
    """
    mask, detailed = detect_detail(gray, bg, sigma)
    return mask, detailed[:, :5].copy()


def detect_detail(gray, bg, sigma):
    """同 detect，额外六列为环带灰度中位数、带噪声下限的环带稳健标准差、
    暗点中位灰度、中心双线性灰度、半高轮廓外接矩形宽、高。灰度均为八位量级。
    """
    if (gray.ndim != 2 or gray.dtype != np.uint8 or bg.dtype != np.uint8
            or bg.shape != gray.shape or not gray.size):
        raise ValueError("原图和背景必须是同尺寸非空八位灰度图")
    sigma = np.asarray(sigma, np.float32)
    if sigma.shape not in ((), gray.shape) or not np.isfinite(sigma).all() or sigma.min() < 0:
        raise ValueError("噪声须为非负有限标量或同尺寸数组")
    sigma = max(float(sigma), _Q) if sigma.ndim == 0 else np.maximum(sigma, _Q)
    labels, active, strong = _motion(gray, bg, sigma)
    if not active.any():
        return np.zeros_like(gray), np.empty((0, 11), np.float32)
    motion = active.astype(np.uint8)[labels]
    del labels, active
    features, ink = _candidates(gray, sigma, motion)
    mask = _carrier(gray, motion, strong, features, ink)
    order = np.argsort(-features[:, 3], kind="stable")
    return mask, features[order]


def _seeds(mask, spots, xy):
    """只把已有观测足迹用作种子，不外推物体形状。"""
    seed = np.zeros(mask.shape, np.uint8)
    if xy is None:
        return seed
    xy = np.asarray(xy, float)
    if not xy.size:
        return seed
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("种子须为有限的 N×2 坐标")
    for x, y in xy:
        col, row = int(round(x)), int(round(y))
        if not (0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]):
            continue
        radius = 0
        if len(spots):
            dist2 = (spots[:, 0] - x) ** 2 + (spots[:, 1] - y) ** 2
            idx = int(np.argmin(dist2))
            if dist2[idx] <= spots[idx, 2] ** 2:
                radius = int(spots[idx, 2])
        cv2.circle(seed, (col, row), radius, 1, -1)
    seed[mask == 0] = 0
    return seed


def refine(mask, spots, rigid_xy, rejected_xy=None, gray=None):
    """只传播已证实的刚性或异运动证据。未匹配不等于异运动。

    同一连通区有相互矛盾的轨迹时，利用原图梯度分水岭分开；
    如未提供原图，该连通区保留为不确定，不能直接用于轮廓核验。
    """
    if gray is not None and (gray.shape != mask.shape or gray.dtype != np.uint8):
        raise ValueError("原图应为与掩码相同尺寸的八位灰度图")
    positive = _seeds(mask, spots, rigid_xy)
    negative = _seeds(mask, spots, rejected_xy)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    has_pos = np.zeros(count, bool)
    has_neg = np.zeros(count, bool)
    has_pos[labels[positive != 0]] = True
    has_neg[labels[negative != 0]] = True
    out = np.where(mask != 0, np.uint8(127), np.uint8(0))
    clear = (has_pos & ~has_neg)[labels]
    out[clear & (mask == 255)] = 255
    if gray is None:
        return out
    for k in np.flatnonzero(has_pos & has_neg):
        x, y, w, h, _ = map(int, stats[k])
        roi = np.s_[y:y+h, x:x+w]
        part = labels[roi] == k
        seeds = positive[roi].astype(np.int32) + 2 * negative[roi]
        seeds[~part] = 3
        # 图外不复制任何证据。扩边只给分水岭提供算法要求的边界。
        marks = cv2.copyMakeBorder(seeds, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=3)
        image = cv2.copyMakeBorder(gray[roi], 1, 1, 1, 1, cv2.BORDER_REPLICATE)
        cv2.watershed(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), marks)
        ok = part & (marks[1:-1, 1:-1] == 1) & (mask[roi] == 255)
        out[roi][ok] = 255
    return out
