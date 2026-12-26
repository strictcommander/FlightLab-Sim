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


def _inverse_brown(xd, yd, dist, min_steps=0):
    # 用解析雅可比解像素中心的入射方向。反解不收敛或畸变折叠时拒绝出图。
    if not dist.any():
        return xd, yd, 0
    k1, k2, p1, p2, k3 = dist
    x, y = xd, yd
    for step in range(20):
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
        if step >= min_steps and max(np.max(np.abs(du)), np.max(np.abs(dv))) <= 1e-13:
            return x, y, step
        x, y = x - (d*du-b*dv)/det, y - (a*dv-b*du)/det
    raise ValueError("畸变反解未收敛")


_TILE = 256


class _Camera:
    def __init__(self, c, background):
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
        self.background = background
        self.rects = []
        for rect in c["occluders"]:
            l, top, r, bottom = [_integer(a) for a in rect]
            _check(0 <= l < r <= self.w and 0 <= top < bottom <= self.h, "遮挡矩形越界")
            self.rects.append((l, top, r, bottom))
        for disk in c["glare"]:
            _, _, radius, peak = _array(disk, (4,))
            _check(radius > 0 and peak >= 0, "无效反光参数")
        self.tiles = [(x, y, min(x+_TILE, self.w), min(y+_TILE, self.h))
                      for y in range(0, self.h, _TILE) for x in range(0, self.w, _TILE)]
        self.bounds = np.empty((len(self.tiles), 4))
        self.steps = 0
        # 保持全画幅 Newton 迭代次数。发现更慢的块时，用同一轮次重算先前的块。
        steps = np.full(len(self.tiles), -1)
        while (steps < self.steps).any():
            for i in np.flatnonzero(steps < self.steps):
                x, y, steps[i] = self._grid(i, bounds=True)
                self.steps = max(self.steps, int(steps[i]))
                self.bounds[i] = x.min(), y.min(), x.max(), y.max()
        self.cache = {}

    def _grid(self, i, bounds=False):
        l, top, r, bottom = self.tiles[i]
        # 无畸变时归一化变换为仿射，四角即给出精确范围。
        if bounds and not self.dist.any():
            u = np.array([l, r-1, l, r-1], float)
            v = np.array([top, top, bottom-1, bottom-1], float)
        else:
            v, u = np.mgrid[top:bottom, l:r]
        yd = (v - self.K[1, 2]) / self.K[1, 1]
        xd = (u - self.K[0, 2] - self.K[0, 1]*yd) / self.K[0, 0]
        return _inverse_brown(xd.ravel(), yd.ravel(), self.dist, self.steps)

    def rays(self, i):
        if i not in self.cache:
            x, y, steps = self._grid(i)
            _check(steps == self.steps, "像素反解与分块包围盒不一致")
            if len(self.cache) == 8:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = np.column_stack((x, y, np.ones_like(x)))
        return self.cache[i]

    def blocked(self, u, v):
        x, y = int(np.floor(u+.5)), int(np.floor(v+.5))
        return any(l <= x < r and top <= y < bottom for l, top, r, bottom in self.rects)

    def light(self, u, v):
        glow = np.zeros(np.broadcast(u, v).shape, dtype=float)
        for x, y, radius, peak in self.c["glare"]:
            glow += peak*np.maximum(0, 1 - ((u-x)**2+(v-y)**2)/radius**2)**2
        return glow

    def project(self, rays):
        x, y = _brown(rays[:, 0], rays[:, 1], self.dist)
        return np.column_stack((x, y)) @ self.K[:2, :2].T + self.K[:2, 2]


class _TextureCamera:
    """将可见的机体点投回提供纹理的原始相机。"""

    def __init__(self, c, textures):
        self.K = _array(c["K"], (3, 3))
        self.dist = _array(c["dist"], (5,))
        self.R = _array(c["R_cb"], (3, 3))
        self.t = _array(c["t_cb_m"], (3,))
        _check(self.K[0, 0] > 0 and self.K[1, 1] > 0 and self.K[1, 0] == 0
               and np.array_equal(self.K[2], [0, 0, 1]), "纹理相机内参无效")
        _check(np.max(np.abs(self.R @ self.R.T - np.eye(3))) < 1e-9
               and np.linalg.det(self.R) > 0, "纹理相机旋转无效")
        _check(isinstance(textures, dict) and textures, "缺少纹理图")
        self.ids = {}
        self.images = []
        for name, image in textures.items():
            _check(isinstance(name, str) and name and isinstance(image, np.ndarray)
                   and image.ndim == 2 and image.dtype == np.uint8 and image.size,
                   "纹理键须为非空字符串，纹理须为单通道 uint8")
            self.ids[name] = len(self.images)
            self.images.append(np.asarray(image))

    def sample(self, index, points):
        p = points @ self.R.T + self.t
        _check((p[:, 2] > 0).all(), "机体点在纹理相机后方")
        x, y = _brown(p[:, 0]/p[:, 2], p[:, 1]/p[:, 2], self.dist)
        u, v = (np.column_stack((x, y)) @ self.K[:2, :2].T + self.K[:2, 2]).T
        return self.bilinear(index, u, v)

    def bilinear(self, index, u, v):
        a = self.images[index]
        h, w = a.shape
        _check(((u >= 0) & (u <= w-1) & (v >= 0) & (v <= h-1)).all(),
               f"纹理 {index} 投影超出原图像素中心范围")
        x0, y0 = u.astype(np.intp), v.astype(np.intp)
        x1, y1 = np.ceil(u).astype(np.intp), np.ceil(v).astype(np.intp)
        du, dv = u-x0, v-y0
        return ((1-dv)*((1-du)*a[y0, x0] + du*a[y0, x1])
                + dv*((1-du)*a[y1, x0] + du*a[y1, x1]))


def _spread_dots(faces):
    """按球到凸面的欧氏距离分配同组圆点，允许跨三角片。"""
    from scipy.spatial import cKDTree

    dots = [dot for f in faces for dot in f.dots]
    if not dots:
        return
    centers = np.array([d[1] for d in dots])
    radii = np.array([d[2] for d in dots])
    tree = cKDTree(centers)
    max_r = radii.max()
    for i, j in tree.query_pairs(2*max_r, p=np.inf):
        _check(np.sum((centers[i]-centers[j])**2) > (radii[i]+radii[j])**2,
               "同组点支持球相交或相切")
    for face in faces:
        v = face.v
        lower, upper = v.min(axis=0), v.max(axis=0)
        # 外包立方体仅用于排除不相交候选，随后逐球做精确判断。
        candidates = tree.query_ball_point((lower+upper)/2, np.max(upper-lower)/2 + max_r,
                                           p=np.inf)
        face.dots = []
        edge = np.roll(v, -1, axis=0) - v
        lengths2 = np.sum(edge**2, axis=1)
        for j in candidates:
            p = centers[j]
            height = (p-v[0]) @ face.normal
            if abs(height) > radii[j]:
                continue
            foot = p-height*face.normal
            if not (foot @ face.inward.T >= face.border).all():
                # 垂足在面外时，最近点位于一条有限边上。
                s = np.clip(np.sum((p-v)*edge, axis=1)/lengths2, 0, 1)
                if np.sum((v+s[:, None]*edge-p)**2, axis=1).min() > radii[j]**2:
                    continue
            face.dots.append(dots[j])


def _triangle_uv(uv, lengths, distance):
    """用三个子三角形的面积插值，原图和视频使用相同的边界定义。"""
    # 边 0、1、2 的对角分别是顶点 2、0、1。非负面积给出凸组合，边界也在纹理范围内。
    c, a, b = (np.abs(distance)*lengths).T
    ab = a+b
    # 先算边上坐标，再插到对顶点。位于第三顶点时，整条对边的权重为零。
    t = np.divide(b, ab, out=np.zeros_like(b), where=ab > 0)
    edge = uv[..., 0, :]+t[:, None]*(uv[..., 1, :]-uv[..., 0, :])
    return edge+(c/(ab+c))[:, None]*(uv[..., 2, :]-edge)


class _Face:
    """双面不透明凸平面，黑点是平面内的圆形涂层。"""

    def __init__(self, cfg, camera):
        self.texture = None
        if "texture" in cfg:
            key = cfg["texture"]
            _check(camera is not None and isinstance(key, str) and key in camera.ids,
                   f"面 {cfg['name']} 的纹理图不存在")
            self.texture = camera.ids[key]
        self.paint = cfg.get("paint", "both" if self.texture is None else "positive")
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
        self.uv = None
        if "uv_px" in cfg:
            _check(self.texture is not None and len(self.v) == 3, "逐顶点纹理坐标只适用于带纹理的三角面")
            uv = _array(cfg["uv_px"], (3, 2))
            h, w = camera.images[self.texture].shape
            _check(((uv >= 0) & (uv <= [w-1, h-1])).all(), "三角面纹理顶点越界")
            # 边 i 对应顶点 (i+2)%3。边长与交点到边的距离相乘即两倍子三角形面积。
            self.uv = (uv, lengths, camera)
        self.dots = []

    def place(self, index, p, radius):
        if self.texture is not None:
            _check(np.isfinite(radius) and radius > 0
                   and abs((p-self.v[0]) @ self.normal) < 1e-10
                   and (p @ self.inward.T >= self.border-1e-10).all(),
                   "纹理黑点中心必须在指定面内")
            self.dots.append((index, p, radius))
            return
        _check(np.isfinite(radius) and radius > 0
               and abs((p - self.v[0]) @ self.normal) < 1e-10
               and (p @ self.inward.T - self.border >= radius - 1e-10).all(),
               "圆点必须完整位于指定面内")
        for _, q, other in self.dots:
            _check(np.linalg.norm(p-q) >= radius+other, "同面黑点重叠")
        self.dots.append((index, p, radius))

    def bounds(self, R, t):
        # 正深度凸面的归一化投影仍为凸多边形。跨相机平面时，投影范围无界。
        camera = self.v @ R.T + t
        if camera[:, 2].max() <= 0:
            return None
        if camera[:, 2].min() <= 0:
            return -np.inf, -np.inf, np.inf, np.inf
        xy = camera[:, :2] / camera[:, 2:]
        x0, y0 = xy.min(axis=0)
        x1, y1 = xy.max(axis=0)
        return x0, y0, x1, y1

    def mark_texture(self, p, ids, owner):
        if not self.dots or not len(ids):
            return
        from scipy.spatial import cKDTree
        # 查询相交立方体内的采样点，最终仍以每个点自己的三维半径精确判定。
        _, centers, radii = zip(*self.dots)
        hits = cKDTree(p).query_ball_point(centers, radii, p=np.inf)
        for (index, center, radius), local in zip(self.dots, hits):
            if local:
                local = np.asarray(local)
                inside = np.sum((p[local]-center)**2, axis=1) <= radius**2
                owner[ids[local[inside]]] = index

    def intersect(self, R, origin, bounds, rays, depth, dn, owner, tex, support):
        x0, y0, x1, y1 = bounds
        ids = np.flatnonzero((rays[:, 0] >= x0) & (rays[:, 0] <= x1)
                             & (rays[:, 1] >= y0) & (rays[:, 1] <= y1))
        direction = rays[ids] @ R
        denom = direction @ self.normal
        num = (self.v[0] - origin) @ self.normal
        front = denom * num > 0
        d = num / denom[front]
        ids, direction = ids[front], direction[front]
        p = origin + d[:, None]*direction
        edge_distance = p @ self.inward.T - self.border
        keep = (d < depth[ids]) & (edge_distance >= -1e-12).all(axis=1)
        ids, p = ids[keep], p[keep]
        depth[ids], dn[ids], owner[ids] = d[keep], self.dn, -1
        if tex is not None:
            tex[ids] = -1
        # 背面依然不透光，单面涂层只在指向相机的一侧出现。
        if (self.paint == "positive" and num >= 0) or (self.paint == "negative" and num <= 0):
            return
        if self.texture is not None:
            if tex is not None and len(ids):
                if self.uv is None:
                    tex[ids] = self.texture
                else:
                    uv, lengths, camera = self.uv
                    coords = _triangle_uv(uv, lengths, edge_distance[keep])
                    dn[ids] = camera.bilinear(self.texture, *coords.T)
            if support:
                self.mark_texture(p, ids, owner)
            return
        for index, center, radius in self.dots:
            dot = ids[np.sum((p-center)**2, axis=1) <= radius**2]
            owner[dot], dn[dot] = index, 20


class _View:
    """一个曝光时刻的机体姿态和各面在未畸变像平面上的范围。"""

    def __init__(self, engine, cam, t):
        self.camera = engine.texture_camera
        self.R_wb, self.t_wb = engine.motion.at(t)
        self.R = cam.R @ self.R_wb
        self.shift = cam.R @ self.t_wb + cam.t
        self.origin = -self.R.T @ self.shift
        self.faces = []
        for face in engine.faces.values():
            box = face.bounds(self.R, self.shift)
            if box is not None:
                self.faces.append((face, box))

    def schedule(self, cam, jobs, weight):
        # 在反畸变后的坐标系精确排除无交图块，不对畸变轮廓作直线近似。
        left, top, right, bottom = cam.bounds.T
        tiles = {}
        for face, box in self.faces:
            x0, y0, x1, y1 = box
            for i in np.flatnonzero((right >= x0) & (left <= x1) & (bottom >= y0) & (top <= y1)):
                tiles.setdefault(i, []).append((face, box))
        for i, faces in tiles.items():
            jobs.setdefault(i, []).append((self, faces, weight))

    def trace(self, rays, faces, dn=None, support=True):
        depth = np.full(len(rays), np.inf)
        owner = np.full(len(rays), -1, dtype=np.int32)
        tex = None
        if dn is None:
            dn = np.empty(len(rays))
        elif self.camera is not None:
            tex = np.full(len(rays), -1, dtype=np.int32)
        for face, box in faces:
            face.intersect(self.R, self.origin, box, rays, depth, dn, owner, tex, support)
        # 深度比较完成后仅对最终露出的表面取样，连续几何中心不采颜色。
        if tex is not None:
            for key in np.unique(tex[tex >= 0]):
                ids = np.flatnonzero(tex == key)
                p = self.origin + depth[ids, None]*(rays[ids] @ self.R)
                dn[ids] = self.camera.sample(key, p)
        return owner, depth


def _record_runs(points, support, left, top):
    # 同一行可有多个区段，黑点相邻时也必须按编号断开。
    rows, starts = np.nonzero((support >= 0) & (np.diff(support, axis=1, prepend=-1) != 0))
    _, ends = np.nonzero((support >= 0) & (np.diff(support, axis=1, append=-1) != 0))
    for y, a, b in zip(rows, starts, ends):
        points[support[y, a]]["support_runs"].append([int(y+top), int(a+left), int(b+left+1)])


def _merge_runs(points):
    # 跨块相接的同一行段必须恢复为原始的半开区间。
    for p in points:
        runs = []
        for y, a, b in sorted(p["support_runs"]):
            if runs and runs[-1][0] == y and runs[-1][2] == a:
                runs[-1][2] = b
            else:
                runs.append([y, a, b])
        p["support_runs"] = runs


class Aircraft:
    """统一装配表面与黑点。预览和原图采用同一套点位及跨面覆盖规则。"""

    def __init__(self, aircraft, textures=None):
        self.texture_camera = None
        if any("texture" in f for f in aircraft["surfaces"]):
            _check("texture_camera" in aircraft, "缺少机体纹理相机参数")
            self.texture_camera = _TextureCamera(aircraft["texture_camera"], textures)
        self.faces = {}
        groups = {}
        for f in aircraft["surfaces"]:
            _check(f["name"] not in self.faces, "表面名称重复")
            face = _Face(f, self.texture_camera)
            self.faces[f["name"]] = face
            if face.texture is not None:
                if "group" in f:
                    _check(isinstance(f["group"], str) and f["group"], "无效的纹理面组名")
                group = ("group", f["group"]) if "group" in f else ("face", f["name"])
                groups.setdefault(group, []).append(face)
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
        for faces in groups.values():
            _spread_dots(faces)
        self.xyz = np.array([m["xyz_b_m"] for m in self.markers])


class Engine:
    """公开标定、私有点位和流式帧接口。调用方负责将真值与公开数据隔离。"""

    def __init__(self, cfg, backgrounds=None, textures=None):
        cfg = deepcopy(cfg)
        self.seed = _integer(cfg["seed"], 0)
        self.count = _integer(cfg["frame_count"], 1)
        for c in cfg["cameras"]:
            if "timestamps_ns" in c:
                times = c["timestamps_ns"]
                _check(type(times) is list and len(times) == self.count
                       and all(type(t) is int for t in times)
                       and all(a < b for a, b in zip(times, times[1:])),
                       "相机时间戳须为长度等于帧数的严格递增整数列表")
        if any("timestamps_ns" not in c for c in cfg["cameras"]):
            self.start = _integer(cfg["start_ns"])
            self.period = _integer(cfg["period_ns"], 1)
        self.motion = _Trajectory(cfg["trajectory"])
        fields = ("camera_id", "width", "height", "K", "dist", "R_cw", "t_cw_m", "exposure_ns")
        self.calibration = [{k: c[k] for k in fields} for c in cfg["cameras"]]
        ids = [c["camera_id"] for c in self.calibration]
        _check(len(set(ids)) == len(ids) >= 2 and all(isinstance(i, str) and i for i in ids),
               "至少需要两台相机且名称唯一")
        if backgrounds is not None:
            _check(set(backgrounds) == set(ids), "背景必须与全部相机编号一一对应")
            for c in cfg["cameras"]:
                bg = backgrounds[c["camera_id"]]
                _check(isinstance(bg, np.ndarray) and bg.dtype == np.uint8
                       and bg.shape == (c["height"], c["width"]), "背景须为同尺寸单通道 uint8")
        self.cameras = [_Camera(c, None if backgrounds is None else backgrounds[c["camera_id"]])
                        for c in cfg["cameras"]]
        aircraft = Aircraft(cfg["aircraft"], textures)
        self.texture_camera = aircraft.texture_camera
        self.faces = aircraft.faces
        self.markers = aircraft.markers
        self.xyz = aircraft.xyz

    def _truth(self, cam, t, center, dropped):
        R_wb, t_wb = center.R_wb, center.t_wb
        R, shift = center.R, center.shift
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
            x, y, _ = _inverse_brown(xd, yd, cam.dist)
            _check(np.max(np.abs(np.column_stack((x, y))-centers[in_view, :2])) < 1e-10,
                   "畸变投影存在多值，点中心与渲染射线不一致")
        owner, depth = center.trace(centers, center.faces)
        # 同一黑点可能跨过曲面的棱线。先碰到它的近侧边缘时，墨迹仍可见，圆心却在背后。
        # 对照圆心的相机深度和第一交点，几何精度沿用放置圆心时的 10⁻¹⁰ 米。
        on_surface = np.abs(depth - p[:, 2]) <= 1e-10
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
            elif owner[i] != i or not on_surface[i]:
                reason = "self_occluded"
            elif cam.blocked(u, v):
                reason = "occluded"
            else:
                reason = "visible"
            points.append(dict(point_id=self.markers[i]["point_id"], xyz_w_m=world[i].tolist(),
                               uv_px=uv[i].tolist() if ahead[i] else None,
                               visible=reason == "visible", reason=reason,
                               glare=bool(not dropped and inside and lit[i]),
                               support_runs=[]))
        return dict(t_mid_ns=t, R_wb=R_wb.tolist(), t_wb_m=t_wb.tolist(), points=points)

    def _render(self, cam, t, center, points, noise):
        # 全局快门。中点单独求真值，偶数次采样时中点不计入灰度积分。
        jobs = {}
        count = cam.samples
        center.schedule(cam, jobs, count if not cam.exposure else count % 2)
        if cam.exposure:
            for j in range(count):
                numerator = (2*j+1-count) * cam.exposure
                if numerator:
                    subtime = t + Fraction(numerator, 2*count)
                    _View(self, cam, subtime).schedule(cam, jobs, 1)

        image = np.empty((cam.h, cam.w), np.uint8)
        cols = (cam.w + _TILE - 1) // _TILE
        for top in range(0, cam.h, _TILE):
            bottom = min(top + _TILE, cam.h)
            if cam.background is None:
                strip = np.full((bottom-top, cam.w), 110.0)
            else:
                strip = cam.background[top:bottom].astype(np.float64, order="C", subok=False)
            for col in range(cols):
                i = top // _TILE * cols + col
                if i not in jobs:
                    continue
                left, _, right, _ = cam.tiles[i]
                block = strip[:, left:right]
                rays = cam.rays(i)
                integral = np.zeros(block.size)
                remaining = count
                for view, faces, weight in jobs[i]:
                    dn = block.flatten()
                    owner = view.trace(rays, faces, dn, support=view is center)[0]
                    if view is center:
                        support = owner.reshape(block.shape)
                        for l, a, r, b in cam.rects:
                            if l < right and a < bottom and r > left and b > top:
                                support[max(0, a-top):b-top, max(0, l-left):r-left] = -1
                        _record_runs(points, support, left, top)
                    integral += weight * dn
                    remaining -= weight
                # 未投影到该块的曝光采样只贡献背景。曝光积分和纹理均保持双精度。
                block[:] = (integral.reshape(block.shape) + remaining*block) / count
            for l, a, r, b in cam.rects:
                if a < bottom and b > top:
                    strip[max(0, a-top):b-top, l:r] = 130
            if cam.c["glare"]:
                u = np.arange(cam.w, dtype=float)[None, :]
                v = np.arange(top, bottom, dtype=float)[:, None]
                strip += cam.light(u, v)
            if cam.c["noise_dn"]:
                # 按整行顺序取样，同一随机流不因图块切分发生变化。
                strip += noise.normal(0, cam.c["noise_dn"], strip.shape)
            np.rint(strip, out=strip)
            np.clip(strip, 0, 255, out=strip)
            image[top:bottom] = strip
        _merge_runs(points)
        return image

    def _capture(self, cam, index, frame_id):
        c = cam.c
        nominal = (c["timestamps_ns"][frame_id] if "timestamps_ns" in c
                   else self.start + frame_id*self.period)

        # 时间抖动、丢帧和读出噪声各用独立随机流。
        def rng(stream):
            return np.random.default_rng([self.seed, index, frame_id, stream])

        t = nominal + c["offset_ns"] + round(rng(0).normal(0, c["jitter_ns"]))
        dropped = frame_id in c["drop_frames"] or rng(1).random() < c["drop_probability"]
        public = dict(camera_id=c["camera_id"], frame_id=frame_id, timestamp_ns=nominal,
                      dropped=bool(dropped))
        _check(2*t-cam.exposure >= 2*self.motion.times[0]
               and 2*t+cam.exposure <= 2*self.motion.times[-1], "曝光区间超出轨迹")
        center = _View(self, cam, t)
        truth = self._truth(cam, t, center, dropped)
        truth.update(camera_id=c["camera_id"], frame_id=frame_id)
        image = None if dropped else self._render(cam, t, center, truth["points"], rng(2))
        return public, truth, image

    def frames(self):
        """按帧号、相机配置顺序返回公开记录、私有真值和原始灰度图或 None。"""
        for frame_id in range(self.count):
            for index, cam in enumerate(self.cameras):
                yield self._capture(cam, index, frame_id)
