"""正向仿真场景。几何用米，时间用秒，四元数顺序为 xyzw。"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np

from .disturbance import Disturbance


SCHEMA = "flightlab.forward/1"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def scalar(x, name):
    need(type(x) in (float, int) and math.isfinite(x), f"{name} 必须是有限实数")
    return float(x)


def integer(x, name, low, high):
    need(type(x) is int and low <= x <= high, f"{name} 须为 {low} 至 {high} 的整数")
    return x


def array(values, size, name):
    a = np.asarray(values)
    need(a.shape == (size,) and a.dtype.kind in "iuf" and np.isfinite(a).all(), f"{name} 需有 {size} 个有限数值")
    return a.astype(np.float64)


def unit(v, name):
    n = np.linalg.norm(v)
    need(n > 0 and math.isfinite(n), name+" 长度无效")
    return v/n


def rotation(q):
    """机体向量到世界向量的主动旋转矩阵。"""
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def camera_axes(eye, target, up):
    z = unit(target-eye, "观察方向")
    x = unit(np.cross(z, up), "上方向与视线的叉积")
    y = unit(np.cross(z, x), "相机竖轴")
    return np.stack((x, y, z))


def unique_fields(items):
    d = {}
    for name, value in items:
        need(name not in d, "JSON 字段重复 "+name)
        d[name] = value
    return d


def asset(base, ref):
    need(isinstance(ref, str) and ref and not Path(ref).is_absolute(), "场景资源须为相对路径")
    file = (base/ref).resolve(strict=True)
    need(base in file.parents and file.is_file(), "资源路径越过场景所在目录")
    return file


def natural_controls(times, p, q):
    """非等间距自然三次样条。每段的四个控制点同时包含平移与已选向的四元数。"""
    y = np.column_stack((p, q))
    h = np.diff(times)
    d = np.zeros_like(y)
    upper = np.zeros(len(y))
    for i in range(1, len(y)-1):
        left, right = h[i-1], h[i]
        diag = 2*(left+right)-left*upper[i-1]
        upper[i] = right/diag
        slope = (y[i+1]-y[i])/right - (y[i]-y[i-1])/left
        d[i] = (6*slope-left*d[i-1])/diag
    for i in range(len(y)-2, 0, -1):
        d[i] -= upper[i]*d[i+1]
    a, b = y[:-1], y[1:]
    k = h[:, None]**2/18
    c = a+(b-a)/3-k*(2*d[:-1]+d[1:])
    e = b+(a-b)/3-k*(2*d[1:]+d[:-1])
    controls = np.stack((a, c, e, b), axis=1)
    # 同段控制点在同一开半空间内，整条曲线不可能碰到零四元数。
    axis = q[:-1]+q[1:]
    need(np.isfinite(controls).all() and (np.einsum('ntj,nj->nt', controls[:, :, 3:], axis) > 0).all(),
         "无法保证姿态连续，请调整关键帧间隔或增加中间姿态")
    return controls


class Trajectory:
    def __init__(self, keys, interpolation="linear", disturbance=None):
        need(interpolation in ("linear", "cubic"), "未知的轨迹插值方式")
        self.interpolation = interpolation
        self.disturbance = Disturbance(disturbance) if disturbance is not None else None
        need(isinstance(keys, list) and keys, "轨迹至少需要一个关键帧")
        self.times = [scalar(k["t"], "轨迹时间") for k in keys]
        need(all(x < y for x, y in zip(self.times, self.times[1:])), "关键帧时间必须严格递增")
        self.p = np.stack([array(k["p"], 3, "平移") for k in keys])
        self.q = np.stack([unit(array(k["q"], 4, "姿态"), "四元数") for k in keys])
        for j in range(1, len(self.q)):
            if np.dot(self.q[j-1], self.q[j]) < 0:
                self.q[j] *= -1
        if interpolation == "cubic":
            self.controls = natural_controls(self.times, self.p, self.q)

    def at(self, t):
        p, q = self.nominal(t)
        if self.disturbance is None:
            return p, q
        return self.disturbance.apply(t, p, q)

    def nominal(self, t):
        t = scalar(t, "曝光时间")
        if len(self.times) == 1:
            return self.p[0].copy(), self.q[0].copy()
        a, b = self.times[0], self.times[-1]
        if t < a and a-t <= 4*math.ulp(a):
            t = a
        if t > b and t-b <= 4*math.ulp(b):
            t = b
        need(a <= t <= b, f"轨迹没有覆盖曝光时间 {t:.12g} 秒，需覆盖首帧开曝光至末帧关曝光")
        j = min(len(self.times)-2, bisect_right(self.times, t)-1)
        alpha = (t-self.times[j])/(self.times[j+1]-self.times[j])
        if self.interpolation == "cubic":
            u, v = alpha, 1-alpha
            weights = np.array([v**3, 3*u*v*v, 3*u*u*v, u**3])
            value = weights @ self.controls[j]
            return value[:3], unit(value[3:], "插值姿态")
        p = (1-alpha)*self.p[j]+alpha*self.p[j+1]
        # 用 sinc 写球面插值，两个姿态相同时也取精确极限。
        r, s = self.q[j:j+2]
        theta = math.atan2(float(np.linalg.norm(s-np.dot(r,s)*r)), float(np.dot(r,s)))
        beta = theta/np.pi
        q = ((1-alpha)*np.sinc((1-alpha)*beta)*r+alpha*np.sinc(alpha*beta)*s)/np.sinc(beta)
        return p, unit(q, "插值姿态")


@dataclass(frozen=True)
class Camera:
    name: str
    width: int
    height: int
    lens: np.ndarray
    eye: np.ndarray
    R: np.ndarray
    fps: float
    offset: float
    exposure: float
    clock_offset: float
    clock_ppm: float
    drop: frozenset
    background: np.ndarray | None

    def opening(self, i):
        return i/self.fps+self.offset

    def clock(self, opening):
        return round(((opening+self.exposure/2)*(1+self.clock_ppm*1e-6)+self.clock_offset)*1e9)

    def geometry(self):
        fx, fy, cx, cy = self.lens[:4].tolist()
        return dict(width=self.width, height=self.height,
                    K=[[fx,0.,cx], [0.,fy,cy], [0.,0.,1.]], R=self.R.tolist(),
                    t=(-self.R@self.eye).tolist(), distortion_opencv=self.lens[4:].tolist())

    def project(self, world):
        xyz = (world-self.eye)@self.R.T
        z = xyz[:,2]
        uv = np.full((len(z),2), np.nan)
        front = z > 0
        fx, fy, cx, cy, k1, k2, p1, p2, k3 = self.lens
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            x, y = (xyz[front,:2]/z[front,None]).T
            s = x*x+y*y
            a = 1+s*(k1+s*(k2+k3*s))
            uv[front,0] = fx*(x*a+2*p1*x*y+p2*(s+2*x*x))+cx
            uv[front,1] = fy*(y*a+2*p2*x*y+p1*(s+2*y*y))+cy
        in_frame = front & (uv >= -.5).all(axis=1) & (uv < [self.width-.5, self.height-.5]).all(axis=1)
        return uv, z, in_frame


def read_camera(d, fps, frames, base):
    name = d["id"]
    need(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+",name), "机位名只用英文、数字、下划线或短横线")
    need(not re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", name, re.I), "机位名不能使用系统保留名")
    w = integer(d["width"], "图像宽度", 1, 65535)
    h = integer(d["height"], "图像高度", 1, 65535)
    k = np.r_[array(d["K"], 4, "K"),array(d.get("dist", [0]*5), 5, "dist")]
    need(min(k[0],k[1]) > 0, "焦距必须为正")
    eye = array(d["eye"], 3, "eye")
    axes = camera_axes(eye, array(d["target"], 3, "target"), array(d["up"], 3, "up"))
    rate = scalar(d.get("fps",fps), "机位帧率")
    offset = scalar(d.get("offset",0), "offset")
    expo = scalar(d.get("exposure",0), "exposure")
    clock = scalar(d.get("clock_offset",0), "clock_offset")
    ppm = scalar(d.get("clock_ppm",0), "clock_ppm")
    need(rate > 0 and expo >= 0 and ppm > -1e6, "帧率、曝光或时钟不合法")
    drop = [integer(i, "丢帧号", 0, frames-1) for i in d.get("drop", [])]
    need(len(drop) == len(set(drop)) < frames, "丢帧号重复或全部帧都被丢弃")
    bg = None
    if "background_image" in d:
        source = asset(base, d["background_image"])
        bg = cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_GRAYSCALE)
        need(bg is not None and bg.shape == (h,w) and bg.dtype == np.uint8, "背景图片尺寸须等于传感器")
        bg = np.ascontiguousarray(bg)
    return Camera(name,w,h,k,eye,axes,rate,offset,expo,clock,ppm,frozenset(drop),bg)


@dataclass(frozen=True)
class Lamp:
    enabled: bool
    target: np.ndarray
    distance: float
    radius: float
    strength: float
    roughness: float

    @property
    def fields(self):
        return dict(enabled=self.enabled,target=self.target.tolist(),distance=self.distance,
                    radius=self.radius,strength=self.strength,roughness=self.roughness)


def lamp_spec(d):
    need(isinstance(d,dict) and set(d)=={"enabled","target","distance","radius","strength","roughness"}
         and type(d["enabled"]) is bool, "真实光影参数不完整")
    center = array(d["target"],3,"灯光照向的世界坐标")
    distance = scalar(d["distance"],"灯距")
    radius = scalar(d["radius"],"灯面半径")
    strength = scalar(d["strength"],"灯光强度")
    roughness = scalar(d["roughness"],"表面粗糙度")
    need(0 < distance <= 1e6 and 0 <= radius <= distance and 0 <= strength <= 100
         and .05 <= roughness <= 1, "请检查灯距、灯面半径、亮度和粗糙度")
    return Lamp(d["enabled"],center,distance,radius,strength,roughness)


@dataclass(frozen=True)
class Imaging:
    body: float
    background: float
    ambient: float
    light: np.ndarray
    noise: float
    blur: float
    supersample: int
    motion_samples: int
    shot_noise: float = 0
    falloff: float = 0
    backdrop: bool = False
    lamp: Lamp | None = None


def imaging(d):
    numeric = {k:scalar(d.get(k,v),k) for k,v in (("body",210),("background",132),
               ("ambient",.65),("noise",0),("blur",0),("shot_noise",0),("falloff",0))}
    need(0 <= numeric["body"] <= 255 and 0 <= numeric["background"] <= 255,
         "灰度范围为 0 至 255")
    need(0 <= numeric["ambient"] <= 1 and numeric["noise"] >= 0 and numeric["blur"] >= 0,
         "环境光系数或噪声、模糊参数越界")
    need(numeric["shot_noise"] == 0 or .01 <= numeric["shot_noise"] <= 128,
         "灰度 128 处光子噪声须为 0 或 0.01 至 128")
    need(0 <= numeric["falloff"] <= .95 and type(d.get("backdrop", False)) is bool,
         "检查暗角衰减和实验布景开关")
    light = unit(array(d.get("light",[1,-1,2]),3,"light"),"光源方向")
    return Imaging(**numeric, light=light, backdrop=d.get("backdrop",False),
                   lamp=lamp_spec(d["lamp"]) if "lamp" in d else None,
                   supersample=integer(d.get("supersample",2), "supersample",1,8),
                   motion_samples=integer(d.get("motion_samples",5),"motion_samples",1,255))


def mesh_data(file):
    with np.load(file, allow_pickle=False) as data:
        v, f = data["vertices"], data["faces"]
    need(v.ndim == f.ndim == 2 and v.shape[1] == f.shape[1] == 3 and
         3 <= len(v) < 2**29 and 1 <= len(f) < 2**29, "网格需要非空三元顶点和三角形")
    need(v.dtype.kind in "iuf" and np.isfinite(v).all() and f.dtype.kind in "iu" and
         f.min() >= 0 and f.max() < len(v), "顶点数值或网格索引错误")
    return np.ascontiguousarray(v, np.float64), np.ascontiguousarray(f, np.int32)


def marker_data(records, vertices, faces):
    need(isinstance(records, list), "标记必须是数组")
    data = np.empty((len(records),6), np.float64)
    anchors = np.empty(len(records), np.int32)
    rows, used = [], set()
    for i,d in enumerate(records):
        name = str(d["id"])
        need(re.fullmatch(r"[\w][\w.-]*", name) and name not in used, "点号重复或格式错误 "+name)
        used.add(name)
        face = integer(d["face"], "附着面", 0, len(faces)-1)
        b = array(d["bary"], 3, "重心坐标")
        need((b >= 0).all() and abs(b.sum()-1) <= 1e-7, "重心坐标必须非负且和为一")
        b /= b.sum()
        p = b @ vertices[faces[face]]
        r = scalar(d["radius"], "标记半径")
        style = d["style"]
        need(style in ("black", "white_on_black") and r > 0, "标记样式或半径不合法")
        outer = r if style == "black" else scalar(d["outer_radius"],"外半径")
        need(style == "black" or outer > r, "黑底外径必须大于白色圆点直径")
        anchors[i] = face
        data[i] = [*p, r, outer, int(style == "white_on_black")]
        rows.append((name, style, face, *b.tolist(), *p.tolist(), r, outer))
    return anchors, data, rows


class Scene:
    def __init__(self, path):
        from .native import Geometry
        self.path = Path(path).resolve(strict=True)
        spec = json.loads(self.path.read_text("utf-8-sig"),object_pairs_hook=unique_fields)
        need(spec["schema"] == SCHEMA, "场景版本不匹配")
        self.seed = integer(spec["seed"],"随机种子",0,2**63-1)
        self.fps = scalar(spec["fps"],"帧率")
        need(self.fps > 0, "帧率必须是正数")
        self.frames = integer(spec["frames"],"帧数",1,2**31-1)
        need("disturbance" not in spec or type(spec["disturbance"]) is dict, "运动扰动参数须为对象")
        self.track = Trajectory(spec["trajectory"], spec.get("interpolation", "linear"), spec.get("disturbance"))
        self.light = imaging(spec.get("imaging",{}))
        self.format = spec.get("format","png")
        need(self.format in ("png","bmp"),"只支持无损 PNG 或灰度 BMP")
        self.cameras = {}
        self.shading = {}
        names = set()
        self.total = 0
        for item in spec["cameras"]:
            cam = read_camera(item,self.fps,self.frames,self.path.parent)
            need(cam.name.casefold() not in names,"机位名重复")
            if self.light.backdrop or self.light.falloff:
                from .sensor import prepare
                cam, self.shading[cam.name] = prepare(cam, self.light, self.seed)
            names.add(cam.name.casefold())
            self.cameras[cam.name] = cam
            remaining = self.frames-len(cam.drop)
            first, last = 0, self.frames-1
            while first in cam.drop:
                first += 1
            while last in cam.drop:
                last -= 1
            self.track.at(cam.opening(first))
            self.track.at(cam.opening(last)+cam.exposure)
            need(remaining == 1 or (1+cam.clock_ppm*1e-6)*1e9 >= cam.fps, "时间戳精度不足")
            need(cam.exposure == 0 or self.light.motion_samples >= 2, "非零曝光至少取两个时刻")
            self.total += remaining
        need(self.cameras,"至少需要一台相机")
        vertices, faces = mesh_data(asset(self.path.parent,spec["mesh"]))
        anchors, data, self.markers = marker_data(spec.get("markers",[]),vertices,faces)
        self.points = data[:,:3].copy()
        self.geometry = Geometry(vertices,faces,anchors,data)

    def camera(self, name):
        need(name in self.cameras, f"找不到机位 {name}")
        return self.cameras[name]

    def close(self):
        self.geometry.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def load_scene(path):
    return Scene(path)
