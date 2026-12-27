"""由跨帧和跨机验证的观测提取保守轮廓。未观测处不参与表面雕刻。

输入不包含飞机外形、材料颜色、姿态、尺寸或点数。各坐标的顺序为列、行，
原点为左上像素中心。只有实际通过独立刚性检验的可见点才可传入 rigid_xy。
"""

from math import ceil, sqrt
from statistics import NormalDist

import cv2
import numpy as np
from scipy.special import gammaincinv

from observations import _photometry, _Q


_N = NormalDist()
_CLEAN = _N.inv_cdf(0.975)
_LOOSE = _N.inv_cdf(0.9995)
# 一次比较中心像素和八邻域的灰度差，采用双侧家族错误率 1%。
_EDGE = sqrt(2) * _N.inv_cdf(1 - 0.01 / 16)
# 独立标准正态残差平方和的分位数。边界的采样数不同，不能复制边缘。
_CHI2 = np.r_[0, 2*gammaincinv(np.arange(1, 10)/2, 0.999)].astype(np.float32)


def _inputs(gray, bg, sigma, spots, rigid_xy, other_xy):
    if (gray.ndim != 2 or not gray.size or gray.dtype != np.uint8
            or bg.shape != gray.shape or bg.dtype != np.uint8):
        raise ValueError("输入和背景必须是同尺寸非空八位灰度图")
    noise = np.asarray(sigma, np.float32)
    if noise.shape not in ((), gray.shape) or not np.isfinite(noise).all() or noise.min() < 0:
        raise ValueError("噪声必须是非负有限的标量或同尺寸数组")
    noise = max(float(noise), _Q) if not noise.ndim else np.maximum(noise, _Q)
    features = np.asarray(spots, float)
    if not features.size:
        features = np.empty((0, 5))
    if (features.ndim != 2 or features.shape[1] not in (5, 11)
            or not np.isfinite(features).all() or np.any(features[:, 2] <= 0)):
        raise ValueError("暗点观测应为有限的 N×5 或 N×11 数组，半径必须为正")
    coords = []
    for xy in (rigid_xy, other_xy):
        if xy is None or not np.size(xy):
            coords.append(np.empty((0, 2)))
            continue
        data = np.asarray(xy, float)
        if data.ndim != 2 or data.shape[1] != 2 or not np.isfinite(data).all():
            raise ValueError("观测坐标必须是有限的 N×2 数组")
        coords.append(data)
    return noise, features, *coords


def _evidence(gray, bg, noise):
    """原图与稳健曝光校正后的背景比较，分别检验单像素与局部统计量。"""
    lookup = _photometry(gray, bg, noise)
    z = cv2.LUT(bg, lookup)
    np.subtract(gray, z, out=z)
    z /= noise
    # 背景噪声经过整数取整。用整幅的稳健尺度校正低估的噪声，
    # 不把局部的物体运动解释为传感器噪声。
    factor = max(1.0, float(np.median(np.abs(z[::8, ::8]))) / 0.67448975)
    z /= factor
    np.square(z, out=z)
    energy = cv2.boxFilter(z, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    counts = cv2.boxFilter(np.ones_like(gray), -1, (3, 3), normalize=False,
                           borderType=cv2.BORDER_CONSTANT)
    changed = cv2.compare(energy, cv2.LUT(counts, _CHI2_256), cv2.CMP_GT)
    strong = cv2.compare(z, _LOOSE**2, cv2.CMP_GT)
    possible = cv2.compare(z, _CLEAN**2, cv2.CMP_GT)
    # 当局部样本偏离背景却不能确定具体像素时，只保留变化嫌疑。
    # 正态背景的逐像素对数似然，略去与表面模型共同的归一化常数。
    z *= -0.5
    z -= np.log(noise) + np.log(factor)
    return cv2.bitwise_not(strong | changed), strong, (possible & changed) | strong, z


_CHI2_256 = np.pad(_CHI2, (0, 256 - len(_CHI2)))


def _exterior(static):
    """背景须由统计上相容的邻接路径连到画面外缘。

    被运动区域包围的暗斑、亮斑和低对比区域不能仅凭单点残差认成背景。
    这里不把任何封闭区域填成机体，悬而未决的像素仍为 127。
    """
    count, labels = cv2.connectedComponents(static, connectivity=4)
    classes = np.full(count, 127, np.uint8)
    for border in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        classes[border] = 0
    classes[0] = 127
    return classes[labels]


def _anchors(gray, noise, features, xy, moving, positive):
    """用实测暗斑的灰度和外环取样。其它未匹配的点不参与建模。"""
    h, w = gray.shape
    core = np.zeros_like(gray)
    surface = np.zeros_like(gray)
    materials = []
    for x, y in xy:
        ix, iy = int(round(x)), int(round(y))
        if not (0 <= ix < w and 0 <= iy < h):
            continue
        core[iy, ix] = 255
        match = None
        if len(features):
            d2 = (features[:, 0] - x)**2 + (features[:, 1] - y)**2
            i = int(np.argmin(d2))
            if d2[i] <= features[i, 2]**2:
                match = features[i]
        # 没有原图斑点观测时，不用投影坐标猜测正类表面灰度。
        if match is None and positive:
            continue
        radius = float(match[2]) if match is not None else 1.0
        size = ceil(2 * radius + 1)
        x0, y0 = max(0, ix-size), max(0, iy-size)
        x1, y1 = min(w, ix+size+1), min(h, iy+size+1)
        roi = np.s_[y0:y1, x0:x1]
        patch = gray[roi]
        yy, xx = np.ogrid[y0:y1, x0:x1]
        rr = (xx - x)**2 + (yy - y)**2
        ring = (rr > (radius+0.5)**2) & (rr <= (2*radius+1)**2)
        if match is not None and len(match) == 11:
            mean, spread, ink = map(float, match[5:8])
        else:
            sample = patch[ring] if match is not None else patch.ravel()
            if not sample.size:
                continue
            mean = float(np.median(sample))
            spread = 1.4826022 * float(np.median(np.abs(sample.astype(float)-mean)))
            ink = float(gray[iy, ix])
        sd = max(_Q, spread, noise if np.isscalar(noise) else float(noise[iy, ix]))
        if match is not None and ink < mean:
            # 从刚性观测中心沿半高界面提取真实暗斑，避免直接画实心圆。
            dark = cv2.compare(patch, (mean + ink)/2, cv2.CMP_LE)
            if dark[iy-y0, ix-x0]:
                cv2.floodFill(dark, None, (ix-x0, iy-y0), 1, flags=8)
                core[roi][dark == 1] = 255
        if positive and (mean - ink) <= _CLEAN * sd:
            continue
        # 环带本身也必须有变化证据。混入背景的部分不能充当表面种子。
        consistent = np.abs(patch.astype(np.float32)-mean) <= _CLEAN * sd
        witness = ring & consistent & (moving[roi] != 0)
        if witness.any():
            surface[roi][witness] = 255
            materials.append((mean, sd))
    return core, surface, materials


def _appearance(materials):
    """同一物体允许多种亮度。检验灰度与任一实测承载表面是否相容。"""
    data = np.asarray(materials)
    mu, sd = data[:, 0, None], data[:, 1, None]
    z = np.abs((np.arange(256)-mu) / sd)
    idx = np.argmin(z, axis=0)
    distance = z[idx, np.arange(256)]
    edge = np.minimum(255, _EDGE * sd[idx, 0]).astype(np.uint8)
    upper = np.max(-0.5*z*z - np.log(sd), axis=0)
    return distance, edge, upper.astype(np.float32)


def _competing(gray, compatible, background, static, materials, upper):
    """同一小邻域共享一种表面亮度分布，不能逐像素任意更换材料。

    对每个环带模型计算整个邻域的似然，再按种子数量归一化混合。
    利用样本数、和与平方和这三个充分统计量合并完全相同的计算。
    """
    def local_sum(image):
        return cv2.boxFilter(image, cv2.CV_32F, (3, 3), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)
    # 单点最有利的模型给出混合似然严格上界，先筛去确定的背景。
    limit = float(np.log(19))
    evidence = local_sum(background)
    bound = local_sum(cv2.LUT(gray, upper))
    ambiguous = compatible & cv2.bitwise_not(static)
    test = (compatible != 0) & (static != 0) & (evidence <= bound+limit)
    del bound
    if not test.any():
        return ambiguous
    sums = cv2.boxFilter(gray, cv2.CV_16U, (3, 3), normalize=False,
                         borderType=cv2.BORDER_CONSTANT)
    squares = cv2.sqrBoxFilter(gray, cv2.CV_32F, (3, 3), normalize=False,
                               borderType=cv2.BORDER_CONSTANT)
    counts = cv2.boxFilter(np.ones_like(gray), -1, (3, 3), normalize=False,
                           borderType=cv2.BORDER_CONSTANT)
    atoms, mass = np.unique(np.asarray(materials), axis=0, return_counts=True)
    means, sd = atoms.T
    log_weights = np.log(mass / mass.sum())
    # 局部统计在整幅原图上完成。分段仅限制排序和索引的内存，无拼接边界。
    block = 1 << 18
    for start in range(0, gray.size, block):
        idx = np.flatnonzero(test.ravel()[start:start+block]) + start
        if not idx.size:
            continue
        # 八位图 3×3 邻域中，平方和小于 2^20，灰度和小于 2^12。
        key = counts.ravel()[idx].astype(np.int64) << 12
        key += sums.ravel()[idx]
        key <<= 20
        key += squares.ravel()[idx].astype(np.int64)
        unique, inverse = np.unique(key, return_inverse=True)
        n = (unique >> 32).astype(float)
        total = ((unique >> 20) & 4095).astype(float)
        sum2 = (unique & 1048575).astype(float)
        density = np.full(len(unique), -np.inf)
        for mu, scale, w in zip(means, sd, log_weights):
            error = sum2 - 2*mu*total + mu*mu*n
            ll = w - np.log(scale)*n - error/(2*scale*scale)
            np.logaddexp(density, ll, out=density)
        ambiguous.ravel()[idx] = evidence.ravel()[idx] <= density[inverse] + limit
    return ambiguous


def _body(gray, possible, strong, pos, neg, background, static):
    """沿有亮度和运动支持的路径传播种子，竞争分量保留为不确定。"""
    ink, surface, materials = pos
    reject, other, _ = neg
    body = cv2.bitwise_and(ink, cv2.bitwise_not(reject | other))
    if not materials:
        return body, None
    distance, edge, upper = _appearance(materials)
    permissive = distance <= _LOOSE
    clean = distance <= _CLEAN
    # 按相邻样本的测量误差作亮度跃迁检验，不强制物体外形连续。
    high = cv2.subtract(cv2.dilate(gray, None), gray)
    low = cv2.subtract(gray, cv2.erode(gray, None))
    smooth = cv2.compare(cv2.max(high, low), cv2.LUT(gray, edge), cv2.CMP_LE)
    compatible = smooth & cv2.LUT(gray, permissive.astype(np.uint8))
    # 即便背景与物体碰巧等亮，相容的表面路径仍可能贯通。不以亮度
    # 接近背景为由雕去这类区域。没有独立变化证据时也不确认为主体。
    contested = _competing(gray, compatible, background, static, materials, upper)
    count, labels = cv2.connectedComponents(contested, connectivity=4)
    del contested
    possible_surface = np.zeros(count, np.uint8)
    possible_surface[labels[surface != 0]] = 255
    possible_surface[0] = 0
    ambiguous = possible_surface[labels]
    del labels
    graph = possible & compatible
    count, labels = cv2.connectedComponents(graph, connectivity=4)
    # 异运动证据只否决它实际所在的连通区，不排除别处颜色相近的物体。
    accept = np.zeros(count, np.uint8)
    accept[labels[surface != 0]] = 255
    accept[labels[(reject | other) != 0]] = 0
    accept[0] = 0
    reliable = cv2.LUT(gray, clean.astype(np.uint8)*255) & strong
    body |= accept[labels] & reliable
    return body, ambiguous


def segment(gray, bg, sigma, spots, rigid_xy, other_xy=None, *, background_ok):
    """返回 uint8 掩码。0 为背景，255 为刚性目标支持，127 为遮挡或未知。

    background_ok 的 255 仅表示背景在多数预留时刻可复现，不保证物理上无遮挡。
    spots 可传 observations.detect_detail 的 N×11 或 detect 的 N×5。
    rigid_xy 必须为当帧实际观测。other_xy 只传独立证实的异运动观测，
    未通过匹配、暂时不可见或仅有姿态投影的点不得冒充异运动观测。
    """
    noise, features, xy, other = _inputs(gray, bg, sigma, spots, rigid_xy, other_xy)
    static, strong, possible, background = _evidence(gray, bg, noise)
    if (background_ok.shape != gray.shape or background_ok.dtype != np.uint8
            or np.any((background_ok != 0) & (background_ok != 255))):
        raise ValueError("背景支持必须为同尺寸的二值图")
    # 背景须同时满足跨时刻稳定、当前像素相容和外缘连通。未知不作前景。
    mask = _exterior(cv2.bitwise_and(static, background_ok))
    if not len(xy):
        return mask
    pos = _anchors(gray, noise, features, xy, strong, True)
    neg = _anchors(gray, noise, features, other, strong, False)
    body, ambiguous = _body(gray, possible, strong, pos, neg, background, static)
    if ambiguous is not None:
        mask[ambiguous != 0] = 127
    mask[(neg[0] | neg[1]) != 0] = 127
    mask[body != 0] = 255
    return mask
