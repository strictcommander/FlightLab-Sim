"""以秒为自变量的刚体扰动。所有相机共用同一段运动，不用帧号推进随机流。"""
import math

import numpy as np


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _modes(seed, group, lo, hi, corner, weights):
    # 按频带分层取样。频率和相位只在初始化时生成，用同一套整数运算与界面对齐。
    state = (seed + group*2654435769) & 0xffffffff

    def draw():
        nonlocal state
        state = (1664525*state + 1013904223) & 0xffffffff
        return (state + 0.5)/4294967296

    result = []
    for axis, weight in enumerate(weights):
        waves = []
        for j in range(12):
            f = lo + (hi-lo)*(j+draw())/12
            phase = 2*math.pi*draw()
            # 谱功率按 (1+(f/fc)^2)^(-5/6) 衰减，高频不再引入白噪声。
            amp = (1+(f/corner)**2)**(-5/12)
            waves.append((f, phase, amp))
        # 不同频率正弦的长时均方值等于各振幅平方和的一半。
        norm = math.sqrt(sum(a*a for _, _, a in waves)/2)*math.hypot(*weights)
        for f, phase, amp in waves:
            result.append((axis, 2*math.pi*f, phase, amp*weight/norm))
    return result


def _response(waves, resonance, damping):
    # 稳态二阶响应，直流增益为一。保留不同频率的相位滞后，避免在首帧突启。
    result = []
    for axis, omega, phase, amp in waves:
        ratio = omega/(2*math.pi*resonance)
        x, y = 1-ratio*ratio, 2*damping*ratio
        result.append((axis, omega, phase-math.atan2(y, x), amp/math.hypot(x, y)))
    return result


def _sample(waves, t, scale):
    v = [0., 0., 0.]
    for axis, omega, phase, amp in waves:
        v[axis] += amp*math.sin(omega*t+phase)
    return [a*scale for a in v]


def _exponential(v):
    # 旋转向量指数映射，旋转分量按右手系给出，四元数为 xyzw。
    angle = math.hypot(*v)
    k = math.sin(angle/2)/angle if angle else 0.5
    return v[0]*k, v[1]*k, v[2]*k, math.cos(angle/2)


def _multiply(a, b):
    x, y, z, w = a
    i, j, k, s = b
    return (w*i+x*s+y*k-z*j, w*j-x*k+y*s+z*i,
            w*k+x*j-y*i+z*s, w*s-x*i-y*j-z*k)


class Disturbance:
    """风速为世界系输入。等效运动响应只作实验设定，不代表某一机型的气动辨识。"""
    def __init__(self, spec):
        _require(isinstance(spec, dict) and set(spec) == {
            "model", "enabled", "seed", "gust_mps", "attitude_deg", "position_mm"
        } and spec.get("model") == "harmonic/1", "运动扰动字段或版本不正确")
        _require(type(spec["enabled"]) is bool, "运动扰动开关须为布尔值")
        seed = spec["seed"]
        _require(type(seed) is int and 0 <= seed < 2**32, "运动种子须为 0 至 4294967295 的整数")
        for name, limit in (("gust_mps", 10), ("attitude_deg", 30), ("position_mm", 1000)):
            value = spec[name]
            _require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= limit,
                     f"扰动 {name} 的强度须在 0 至 {limit} 之间")
        self.spec = dict(spec)
        self.wind = spec["gust_mps"]
        self.angle = math.radians(spec["attitude_deg"])
        self.shift = spec["position_mm"]/1000
        self.active = spec["enabled"] and max(self.wind, self.angle, self.shift) > 0
        self.air = _modes(seed, 1, .16, 1.55, .52, (.78, 1, .68)) if self.wind else []
        self.drift = _response(self.air, .78, .78)
        self.tilt = _response(self.air, 1.27, .65)
        self.vibration = _modes(seed, 2, 5, 10.5, 8, (1, .8, .55)) if self.angle else []
        self.translation = _modes(seed, 3, 1.65, 4.8, 2.5, (.85, 1, .72)) if self.shift else []

    def components(self, t):
        # 气流影响位置与倾转，两者来自同一输入，具有不同的相位和幅值。
        flow = _sample(self.drift, t, self.wind)
        drift = [a*b for a, b in zip(flow, (.071, .095, .064))]
        x, y, z = _sample(self.tilt, t, self.wind)
        tilt = [-.17*y, .09*x-.085*z, .08*y]
        return drift, tilt, _sample(self.vibration, t, self.angle), _sample(self.translation, t, self.shift)

    def apply(self, t, p, q):
        if not self.active:
            return p, q
        drift, tilt, vibration, shift = self.components(t)
        moved = p + drift + shift if self.wind or self.shift else p
        if self.wind or self.angle:
            # 世界系气流左乘，机体自身的高频微振右乘，不对欧拉角逐轴相加。
            v = _multiply(_multiply(_exponential(tilt), q), _exponential(vibration))
            q = np.array(v)/math.hypot(*v)
        return moved, q

    def record(self, t):
        return [*_sample(self.air, t, self.wind), *(a for xyz in self.components(t) for a in xyz)]
