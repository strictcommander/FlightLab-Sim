"""多机全局快门成像。长度为米，角度为弧度，配置时间为整数纳秒。"""
from bisect import bisect_right
from copy import deepcopy
from fractions import Fraction

import numpy as np


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _array(value, shape):
    a = np.asarray(value, dtype=np.float64)
    _check(a.shape == shape and np.isfinite(a).all(), f"需要有限数组，形状为 {shape}")
    return a


def _integer(value, lower=None):
    _check(type(value) is int and (lower is None or value >= lower), f"不合法的整数 {value}")
    return value


class _Trajectory:
    """位置和未折回的欧拉角分别作三次 Hermite 插值，导数按秒给出。"""

    def __init__(self, nodes):
        self.times = [_integer(k["t_ns"]) for k in nodes]
        _check(len(nodes) >= 2 and all(a < b for a, b in zip(self.times, self.times[1:])),
               "轨迹至少需要两个时间严格递增的节点")
        self.pose = np.array([np.r_[_array(k["xyz_m"], (3,)), _array(k["rpy_rad"], (3,))]
                              for k in nodes])
        self.rate = np.array([np.r_[_array(k["v_m_s"], (3,)), _array(k["rpy_rate_rad_s"], (3,))]
                              for k in nodes])

    def at(self, t):
        _check(self.times[0] <= t <= self.times[-1], f"轨迹未覆盖 {t} ns")
        i = min(len(self.times) - 2, bisect_right(self.times, t) - 1)
        dt = self.times[i+1] - self.times[i]
        s = float((t - self.times[i]) / dt)
        p = ((1+2*s)*(1-s)**2*self.pose[i] + (3-2*s)*s*s*self.pose[i+1]
             + dt*1e-9*s*(1-s)*((1-s)*self.rate[i] - s*self.rate[i+1]))
        # 机头向前，右翼向右，腹部向下。主动旋转 Rz(yaw) Ry(pitch) Rx(roll)。
        cr, cp, cy = np.cos(p[3:])
        sr, sp, sy = np.sin(p[3:])
        R = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                      [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                      [-sp, cp*sr, cp*cr]])
        return R, p[:3]


def _brown(x, y, dist):
    k1, k2, p1, p2, k3 = dist
    r2 = x*x + y*y
    scale = 1 + r2*(k1 + r2*(k2 + r2*k3))
    return (x*scale + 2*p1*x*y + p2*(r2+2*x*x),
            y*scale + p1*(r2+2*y*y) + 2*p2*x*y)


def _inverse_brown(xd, yd, dist):
    # 用解析雅可比解像素中心的入射方向。反解不收敛或畸变折叠时拒绝出图。
    if not dist.any():
        return xd, yd
    k1, k2, p1, p2, k3 = dist
    x, y = xd, yd
    for _ in range(20):
        u, v = _brown(x, y, dist)
        du, dv = u - xd, v - yd
        r2 = x*x + y*y
        scale = 1 + r2*(k1 + r2*(k2 + r2*k3))
        slope = 2*(k1 + r2*(2*k2 + 3*r2*k3))
        a = scale + slope*x*x + 2*p1*y + 6*p2*x
        b = slope*x*y + 2*p1*x + 2*p2*y
        d = scale + slope*y*y + 6*p1*y + 2*p2*x
        det = a*d - b*b
        _check((a > 0).all() and (det > 0).all(), "畸变在求解域内非正定")
        if max(np.max(np.abs(du)), np.max(np.abs(dv))) <= 1e-13:
            return x, y
        x, y = x - (d*du-b*dv)/det, y - (a*dv-b*du)/det
    raise ValueError("畸变反解未收敛")


class _Camera:
    def __init__(self, c):
        self.c = c
        self.w = _integer(c["width"], 1)
        self.h = _integer(c["height"], 1)
        self.K = _array(c["K"], (3, 3))
        _check(self.K[0, 0] > 0 and self.K[1, 1] > 0 and self.K[1, 0] == 0
               and np.array_equal(self.K[2], [0, 0, 1]), "需要上三角针孔内参")
        self.dist = _array(c["dist"], (5,))
        self.R = _array(c["R_cw"], (3, 3))
        self.t = _array(c["t_cw_m"], (3,))
        _check(np.max(np.abs(self.R @ self.R.T - np.eye(3))) < 1e-9
               and np.linalg.det(self.R) > 0, "相机外参旋转无效")
        self.samples = _integer(c["samples"], 1)
        self.exposure = _integer(c["exposure_ns"], 0)
        _integer(c["offset_ns"])
        for frame in c["drop_frames"]:
            _integer(frame, 0)
        _check(np.isfinite([c["jitter_ns"], c["noise_dn"]]).all()
               and c["jitter_ns"] >= 0 and c["noise_dn"] >= 0
               and 0 <= c["drop_probability"] <= 1, "相机随机参数无效")
        v, u = np.indices((self.h, self.w), dtype=float)
        yd = (v - self.K[1, 2]) / self.K[1, 1]
        xd = (u - self.K[0, 2] - self.K[0, 1]*yd) / self.K[0, 0]
        x, y = _inverse_brown(xd.ravel(), yd.ravel(), self.dist)
        self.rays = np.column_stack((x, y, np.ones_like(x)))
        self.mask = np.zeros((self.h, self.w), bool)
        for rect in c["occluders"]:
            l, top, r, bottom = [_integer(a) for a in rect]
            _check(0 <= l < r <= self.w and 0 <= top < bottom <= self.h, "遮挡矩形越界")
            self.mask[top:bottom, l:r] = True
        self.glow = self.light(u, v)

    def light(self, u, v):
        glow = np.zeros_like(u, dtype=float)
        for disk in self.c["glare"]:
            x, y, radius, peak = _array(disk, (4,))
            _check(radius > 0 and peak >= 0, "无效反光参数")
            glow += peak*np.maximum(0, 1 - ((u-x)**2+(v-y)**2)/radius**2)**2
        return glow

    def project(self, rays):
        x, y = _brown(rays[:, 0], rays[:, 1], self.dist)
        return np.column_stack((x, y)) @ self.K[:2, :2].T + self.K[:2, 2]


class _Face:
    """双面不透明凸平面，黑点是平面内的圆形涂层。"""

    def __init__(self, cfg):
        self.paint = cfg.get("paint", "both")
        _check(self.paint in {"positive", "negative", "both"}, "未知的涂层方向")
        self.dn = _integer(cfg["dn"], 0)
        _check(self.dn <= 255, "机体灰度越界")
        self.v = _array(cfg["vertices_m"], (len(cfg["vertices_m"]), 3))
        _check(len(self.v) >= 3, "面至少需要三个顶点")
        edges = np.roll(self.v, -1, axis=0) - self.v
        normal = np.cross(edges[0], edges[1])
        lengths = np.linalg.norm(edges, axis=1)
        _check(lengths.min() > 0 and np.linalg.norm(normal) > 0, "退化面")
        self.normal = normal / np.linalg.norm(normal)
        self.inward = np.cross(self.normal, edges) / lengths[:, None]
        self.border = np.sum(self.v * self.inward, axis=1)
        _check(np.max(np.abs((self.v-self.v[0]) @ self.normal)) < 1e-10
               and (self.v @ self.inward.T >= self.border - 1e-10).all(),
               "面必须是顶点有序的凸平面")
        self.dots = []

    def place(self, index, p, radius):
        _check(np.isfinite(radius) and radius > 0
               and abs((p - self.v[0]) @ self.normal) < 1e-10
               and (p @ self.inward.T - self.border >= radius - 1e-10).all(),
               "圆点必须完整位于指定面内")
        for _, q, other in self.dots:
            _check(np.linalg.norm(p-q) >= radius+other, "同面黑点重叠")
        self.dots.append((index, p, radius))

    def intersect(self, R, t, origin, rays, depth, dn, owner):
        # 在未畸变的像平面筛选候选射线。跨过相机平面的面须逐条求交。
        camera = self.v @ R.T + t
        if camera[:, 2].max() <= 0:
            return
        if camera[:, 2].min() > 0:
            xy = camera[:, :2] / camera[:, 2:]
            x0, y0 = xy.min(axis=0)
            x1, y1 = xy.max(axis=0)
            ids = np.flatnonzero((rays[:, 0] >= x0) & (rays[:, 0] <= x1)
                                 & (rays[:, 1] >= y0) & (rays[:, 1] <= y1))
        else:
            ids = np.arange(len(rays))
        direction = rays[ids] @ R
        denom = direction @ self.normal
        num = (self.v[0] - origin) @ self.normal
        front = denom * num > 0
        d = num / denom[front]
        ids, direction = ids[front], direction[front]
        p = origin + d[:, None]*direction
        keep = (d < depth[ids]) & (p @ self.inward.T >= self.border - 1e-12).all(axis=1)
        ids, p = ids[keep], p[keep]
        depth[ids], dn[ids], owner[ids] = d[keep], self.dn, -1
        # 背面依然不透光，单面涂层只在指向相机的一侧出现。
        if (self.paint == "positive" and num >= 0) or (self.paint == "negative" and num <= 0):
            return
        for index, center, radius in self.dots:
            dot = ids[np.sum((p-center)**2, axis=1) <= radius**2]
            owner[dot], dn[dot] = index, 20


def _runs(mask):
    # 行索引、起始像素、结束像素的下一列。允许同一行有多个可见区段。
    rows, cols = np.nonzero(np.diff(mask, axis=1, prepend=False, append=False))
    return np.column_stack((rows[::2], cols[::2], cols[1::2])).tolist()


class Engine:
    """公开标定、私有点位和流式帧接口。调用方负责将真值与公开数据隔离。"""

    def __init__(self, cfg):
        cfg = deepcopy(cfg)
        self.seed = _integer(cfg["seed"], 0)
        self.count = _integer(cfg["frame_count"], 1)
        self.start = _integer(cfg["start_ns"])
        self.period = _integer(cfg["period_ns"], 1)
        self.motion = _Trajectory(cfg["trajectory"])
        fields = ("camera_id", "width", "height", "K", "dist", "R_cw", "t_cw_m", "exposure_ns")
        self.calibration = [{k: c[k] for k in fields} for c in cfg["cameras"]]
        ids = [c["camera_id"] for c in self.calibration]
        _check(len(set(ids)) == len(ids) >= 2 and all(isinstance(i, str) and i for i in ids),
               "至少需要两台相机且名称唯一")
        self.cameras = [_Camera(c) for c in cfg["cameras"]]
        aircraft = cfg["aircraft"]
        self.faces = {f["name"]: _Face(f) for f in aircraft["surfaces"]}
        _check(len(self.faces) == len(aircraft["surfaces"]), "表面名称重复")
        mirror = aircraft["symmetric"]
        _check(type(mirror) is bool, "symmetric 需要布尔值")
        self.markers = []
        names = set()
        for m in aircraft["markers"]:
            p = _array(m["xyz_b_m"], (3,))
            _check(not mirror or p[1] >= 0, "开启对称时只填写中线和正 Y 侧黑点")
            for side in ([1, -1] if mirror and p[1] > 0 else [1]):
                name = m["point_id"] + ("_mirror" if side < 0 else "")
                _check(name and name not in names, "黑点标识为空或重复")
                names.add(name)
                center = p * [1, side, 1]
                radius = m["radius_m"]
                self.faces[m["surface"]].place(len(self.markers), center, radius)
                self.markers.append(dict(point_id=name, xyz_b_m=center.tolist(), radius_m=radius))
        _check(self.markers, "缺少黑点")
        self.xyz = np.array([m["xyz_b_m"] for m in self.markers])

    def _sample(self, cam, t, midpoint, dropped):
        R_wb, t_wb = self.motion.at(t)
        R, shift = cam.R @ R_wb, cam.R @ t_wb + cam.t
        origin = -R.T @ shift
        rays = cam.rays
        if midpoint:
            # 中心可见性单独用连续投影射线求交，不依赖最近像素颜色。
            world = self.xyz @ R_wb.T + t_wb
            p = self.xyz @ R.T + shift
            ahead = p[:, 2] > 0
            centers = np.zeros_like(p)
            centers[ahead] = p[ahead] / p[ahead, 2:]
            uv = cam.project(centers)
            # 强桶形畸变可能将远离光轴的方向折回图内。只接受与渲染同一分支的中心。
            in_view = (ahead & (uv[:, 0] >= -.5) & (uv[:, 0] < cam.w-.5)
                       & (uv[:, 1] >= -.5) & (uv[:, 1] < cam.h-.5))
            if cam.dist.any() and in_view.any():
                yd = (uv[in_view, 1] - cam.K[1, 2]) / cam.K[1, 1]
                xd = (uv[in_view, 0] - cam.K[0, 2] - cam.K[0, 1]*yd) / cam.K[0, 0]
                x, y = _inverse_brown(xd, yd, cam.dist)
                _check(np.max(np.abs(np.column_stack((x, y))-centers[in_view, :2])) < 1e-10,
                       "畸变投影存在多值，点中心与渲染射线不一致")
            rays = np.vstack((rays, centers))
        depth = np.full(len(rays), np.inf)
        dn = np.full(len(rays), 110.0)
        owner = np.full(len(rays), -1, dtype=np.int32)
        for face in self.faces.values():
            face.intersect(R, shift, origin, rays, depth, dn, owner)
        n = cam.h * cam.w
        frame = dn[:n].reshape(cam.h, cam.w)
        frame[cam.mask] = 130
        if not midpoint:
            return frame, None
        support = owner[:n].reshape(cam.h, cam.w)
        support[cam.mask] = -1
        lit = cam.light(uv[:, 0], uv[:, 1]) > 0
        points = []
        for i, (u, v) in enumerate(uv):
            inside = ahead[i] and -.5 <= u < cam.w-.5 and -.5 <= v < cam.h-.5
            if dropped:
                reason = "dropped"
            elif not ahead[i]:
                reason = "behind_camera"
            elif not inside:
                reason = "outside"
            elif owner[n+i] != i:
                reason = "self_occluded"
            elif cam.mask[int(np.floor(v+.5)), int(np.floor(u+.5))]:
                reason = "occluded"
            else:
                reason = "visible"
            points.append(dict(point_id=self.markers[i]["point_id"], xyz_w_m=world[i].tolist(),
                               uv_px=uv[i].tolist() if ahead[i] else None,
                               visible=reason == "visible", reason=reason,
                               glare=bool(not dropped and inside and lit[i]),
                               support_runs=[] if dropped else _runs(support == i)))
        return frame, dict(t_mid_ns=t, R_wb=R_wb.tolist(), t_wb_m=t_wb.tolist(), points=points)

    def _capture(self, cam, index, frame_id):
        c = cam.c
        nominal = self.start + frame_id*self.period

        # 时间抖动、丢帧和读出噪声各用独立随机流。
        def rng(stream):
            return np.random.default_rng([self.seed, index, frame_id, stream])

        t = nominal + c["offset_ns"] + round(rng(0).normal(0, c["jitter_ns"]))
        dropped = frame_id in c["drop_frames"] or rng(1).random() < c["drop_probability"]
        public = dict(camera_id=c["camera_id"], frame_id=frame_id, timestamp_ns=nominal,
                      dropped=bool(dropped))
        _check(2*t-cam.exposure >= 2*self.motion.times[0]
               and 2*t+cam.exposure <= 2*self.motion.times[-1], "曝光区间超出轨迹")
        center, truth = self._sample(cam, t, True, dropped)
        truth.update(camera_id=c["camera_id"], frame_id=frame_id)
        if dropped:
            return public, truth, None

        # 矩形曝光窗按等长子区间中点求积。真值始终取中心，不随采样数改变。
        image = np.zeros_like(center)
        count = cam.samples
        for j in range(count):
            numerator = (2*j+1-count) * cam.exposure
            if numerator == 0:
                image += center
            else:
                subtime = t + Fraction(numerator, 2*count)
                image += self._sample(cam, subtime, False, False)[0]
        image /= count
        image += cam.glow
        if c["noise_dn"]:
            image += rng(2).normal(0, c["noise_dn"], image.shape)
        return public, truth, np.clip(np.rint(image), 0, 255).astype(np.uint8)

    def frames(self):
        """按帧号、相机配置顺序返回公开记录、私有真值和原始灰度图或 None。"""
        for frame_id in range(self.count):
            for index, cam in enumerate(self.cameras):
                yield self._capture(cam, index, frame_id)
