"""中心主点、方像素、单径向系数的可逆域和基线规范变换。"""
import numpy as np


def sensor_valid(k, radial):
    """判断单调主分支是否覆盖整个传感器像素中心。

    该项目的 K 主点固定在图像正中央，最远像素中心半径由主点决定。
    k1 < 0 时首个极值的畸变半径平方为 -4/(27 k1)。
    """
    f = k[:, 0, 0]
    if not np.array_equal(k[:, 1, 1], f) or np.any(k[:, 0, 1] != 0):
        raise ValueError("此判定只适用于方像素无倾斜的中心主点相机")
    ok = np.isfinite(k).all(axis=(1, 2)) & np.isfinite(radial) & (f > 0)
    radius2 = np.sum(k[:, :2, 2]**2, axis=1)
    return ok & ((radial >= 0) | (-27*radial*radius2 < 4*f*f))


def visible_domain(k, radial, camera, xyz):
    """训练观测必须有正深度，且位于同一单调分支。"""
    if not np.all(sensor_valid(k, radial)) or not np.all(np.isfinite(xyz)):
        return False
    z = xyz[:, 2]
    r2 = np.einsum("ij,ij->i", xyz[:, :2], xyz[:, :2])
    return bool(np.all(z > 0) and np.all(z*z + 3*radial[camera]*r2 > 0))


def baseline_jacobian(centers, reference):
    """光心按基线长度归一化。对所有相机保留共同尺度引入的交叉项。"""
    a, b = map(int, reference)
    chord = centers[b]-centers[a]
    length = np.linalg.norm(chord)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("相机基线不可用")
    grad = np.zeros_like(centers, dtype=float)
    grad[b] = chord/length
    grad[a] = -grad[b]
    return np.eye(centers.size)/length - np.outer(centers, grad)/length**2


def normalized_covariance(covariance, active, centers, reference):
    n = len(centers)*8
    jac = np.eye(n)
    cols = np.arange(n).reshape(-1, 8)[:, 3:6].ravel()
    jac[np.ix_(cols,cols)] = baseline_jacobian(centers, reference)
    u = jac[:, active]
    full = u @ covariance @ u.T
    return (full + full.T)/2
