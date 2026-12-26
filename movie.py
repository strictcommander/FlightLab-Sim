"""带实拍纹理的多视图运动回放。视频只供观看，计量使用 generate 的无损原图。"""
import contextlib
import ctypes
import json
from copy import deepcopy
from fractions import Fraction
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

from engine import _triangle_uv
from integrity import require


@contextlib.contextmanager
def compiled(folder):
    """在本次输出目录编译射线求交函数。运行期只使用单线程。"""
    require(sys.platform.startswith("linux"), "视频预览需要 Linux 和 C++17 编译器")
    with tempfile.TemporaryDirectory(prefix="build_", dir=folder) as tmp:
        so = Path(tmp) / "rays.so"
        src = Path(__file__).resolve().with_name("ray_movie.cpp")
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                        str(src), "-o", str(so)], env=dict(os.environ, TMPDIR=tmp), check=True)
        cast = ctypes.CDLL(str(so)).flightlab_cast
        dbl = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        idx = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        cast.argtypes = [ctypes.c_int]*4 + [dbl]*6 + [idx]
        cast.restype = ctypes.c_int
        yield cast


def downsample(cfg, images, step, prepare):
    require(type(step) is int and step >= 1, "显示缩放倍数须为正整数")
    cfg = deepcopy(cfg)
    pics = {"textures": images["textures"], "backgrounds": {}}
    for c in cfg["cameras"]:
        require(not any(c[k] for k in ("drop_frames", "noise_dn", "glare", "occluders",
                                      "jitter_ns", "drop_probability", "exposure_ns")),
                "此回放只接受无扰动、瞬时曝光的相机")
        w, h = c["width"], c["height"]
        require(w % step == h % step == 0, "显示缩放倍数须整除各机画幅")
        c["width"], c["height"] = w//step, h//step
        # 原像素中心在整数处。每个显示像素对应整块传感器像素的几何中心。
        K = np.asarray(c["K"], dtype=np.float64)
        K[:2, :2] /= step
        K[:2, 2] = (K[:2, 2]+.5)/step-.5
        c["K"] = K.tolist()
        name = c["camera_id"]
        bg = images["backgrounds"][name]
        require(bg.shape == (h, w), "原背景与原画幅不符")
        pics["backgrounds"][name] = cv2.resize(bg, (w//step, h//step), interpolation=cv2.INTER_AREA)
    return prepare(cfg, pics)


class CameraGrid:
    """按原成像模型反求每条射线，并缓存每个图块的归一化范围。"""
    def __init__(self, cam):
        self.cam = cam
        self.tile = 32
        rays = np.empty((cam.h, cam.w, 3), dtype=np.float64)
        for i, (l, t, r, b) in enumerate(cam.tiles):
            rays[t:b, l:r] = cam.rays(i).reshape(b-t, r-l, 3)
        self.rays = rays.reshape(-1, 3)
        rows = np.arange(0, cam.h, self.tile)
        cols = np.arange(0, cam.w, self.tile)

        def reduce(fn):
            by_row = fn.reduceat(rays[:, :, :2], rows, axis=0)
            return fn.reduceat(by_row, cols, axis=1)
        self.boxes = np.ascontiguousarray(np.dstack((reduce(np.minimum), reduce(np.maximum))))
        self.depth = np.empty(cam.h*cam.w)
        self.owner = np.empty(cam.h*cam.w, dtype=np.int32)


class Movie:
    """适用于正深度的带纹理三角网格。和原图生成共用姿态、材质与镜头模型。"""
    def __init__(self, engine, cast):
        self.engine, self.cast = engine, cast
        self.tex = engine.texture_camera
        faces = list(engine.faces.values())
        require(self.tex is not None and faces and
                all(len(f.v) == 3 and (not f.dots or f.texture is not None) for f in faces),
                "视频需要带实拍黑点的三角面纹理")
        self.xyz = np.stack([f.v for f in faces])
        self.normal = np.stack([f.normal for f in faces])
        self.input = np.empty((len(faces), 20))
        self.input[:, 4:7] = self.normal
        self.input[:, 8:17] = np.stack([f.inward.ravel() for f in faces])
        self.input[:, 17:] = np.stack([f.border for f in faces])
        self.paint = np.array([{"both": 0, "positive": 1, "negative": -1}[f.paint] for f in faces])
        self.dn = np.array([f.dn for f in faces], float)
        self.index = np.array([-1 if f.texture is None else f.texture for f in faces])
        self.affine = np.array([f.uv is not None for f in faces])
        self.uv = np.zeros((len(faces), 3, 2))
        self.lengths = np.zeros((len(faces), 3))
        for i, face in enumerate(faces):
            if face.uv is not None:
                self.uv[i], self.lengths[i], _ = face.uv
        self.grids = [CameraGrid(c) for c in engine.cameras]

    def nominal(self, i, j):
        c = self.grids[i].cam.c
        if "timestamps_ns" in c:
            return c["timestamps_ns"][j]
        return self.engine.start+j*self.engine.period

    def capture(self, i, j):
        grid = self.grids[i]
        cam = grid.cam
        t = self.nominal(i, j)+cam.c["offset_ns"]
        rotation, center = self.engine.motion.at(t)
        R = np.ascontiguousarray(cam.R @ rotation)
        shift = cam.R @ center + cam.t
        origin = -R.T @ shift
        p = self.xyz @ R.T + shift
        require((p[:, :, 2] > 0).all(), "回放中有网格顶点落在相机后方")
        xy = p[:, :, :2]/p[:, :, 2:]
        self.input[:, :2] = xy.min(axis=1)
        self.input[:, 2:4] = xy.max(axis=1)
        d = np.sum((self.xyz[:, 0]-origin)*self.normal, axis=1)
        self.input[:, 7] = d
        status = self.cast(cam.h, cam.w, grid.tile, len(self.xyz), grid.rays, grid.boxes,
                           self.input, R, origin, grid.depth, grid.owner)
        require(not status, "视频求交失败")
        selected = np.flatnonzero(grid.owner >= 0)
        faces = grid.owner[selected]
        values = self.dn[faces].copy()
        valid = (self.paint == 0) | (self.paint*d < 0)
        hit = origin + grid.depth[selected, None]*(grid.rays[selected] @ R)
        for k in range(len(self.tex.images)):
            mask = (self.index[faces] == k) & valid[faces]
            photo = mask & ~self.affine[faces]
            uv = mask & self.affine[faces]
            if photo.any():
                values[photo] = self.tex.sample(k, hit[photo])
            if uv.any():
                ids = faces[uv]
                inward = self.input[ids, 8:17].reshape(-1, 3, 3)
                distance = np.einsum("ij,ikj->ik", hit[uv], inward)-self.input[ids, 17:]
                coords = _triangle_uv(self.uv[ids], self.lengths[ids], distance)
                values[uv] = self.tex.bilinear(k, *coords.T)
        image = cam.background.copy()
        image.flat[selected] = np.rint(values).astype(np.uint8)
        return image


def export(cfg, images, root, step, first, prepare):
    from imageio_ffmpeg import get_ffmpeg_exe
    require(first >= 0, "首帧编号应为非负整数")
    engine = downsample(cfg, images, step, prepare)
    n = len(engine.cameras)
    require(engine.count > 1 and len({(c.h, c.w) for c in engine.cameras}) == 1,
            "同屏回放要求各相机画幅相同，且至少拍摄两帧")
    cam = engine.cameras[0]
    cols = int(np.ceil(np.sqrt(n)))
    rows = (n+cols-1)//cols
    cell_h, cell_w = cam.h+40, cam.w
    h, w = cell_h*rows, cell_w*cols
    require(cell_w >= 460 and h % 2 == w % 2 == 0, "单机预览宽度至少 460，视频宽高必须为偶数")
    path = root / "motion.mp4"
    with compiled(root) as cast:
        movie = Movie(engine, cast)
        dt = movie.nominal(0, engine.count-1) - movie.nominal(0, 0)
        fps = Fraction((engine.count-1)*10**9, dt).limit_denominator(100000)
        executable = get_ffmpeg_exe()
        cmd = [executable, "-nostdin", "-v", "error", "-n", "-filter_threads", "1",
               "-threads", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-video_size", f"{w}x{h}",
               "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "1",
               "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        canvas = np.full((h, w), 23, np.uint8)
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            for j in range(engine.count):
                for i, c in enumerate(engine.cameras):
                    x, y = (i % cols)*cell_w, (i // cols)*cell_h
                    canvas[y:y+40, x:x+cell_w] = 23
                    label = c.c["camera_id"]
                    line = f"SIM   {first+j:06d}     {movie.nominal(i, j)*1e-6:.3f} ms"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    tw = cv2.getTextSize(line, font, .51, 1)[0][0]
                    require(cv2.getTextSize(label, font, .58, 1)[0][0]+tw+42 < cell_w, "相机名称过长")
                    cv2.putText(canvas, label, (x+13, y+26), font, .58, 240, 1, cv2.LINE_AA)
                    cv2.putText(canvas, line, (x+cell_w-tw-14, y+26), font, .51, 191, 1, cv2.LINE_AA)
                    canvas[y+40:y+cell_h, x:x+cell_w] = movie.capture(i, j)
                enc.stdin.write(memoryview(canvas).cast("B"))
        require(enc.returncode == 0 and path.stat().st_size > 0, "多机视频编码失败")
    # 回放页只带公开机位名称、时刻和画幅，禁止把私有模型或运动参数带入。
    info = dict(first=first, count=engine.count, width=w, height=h, cols=cols, rows=rows,
                raw=[cam.w*step, cam.h*step], small=[cam.w, cam.h], fps=float(fps),
                cameras=[dict(id=c.c["camera_id"], times=[movie.nominal(i, j) for j in range(engine.count)])
                         for i, c in enumerate(engine.cameras)])
    page = Path(__file__).with_name("movie.html").read_text(encoding="utf-8")
    require(page.count("__MOVIE_DATA__") == 1, "回放页模板错误")
    packed = json.dumps(info, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    with (root / "motion.html").open("x", encoding="utf-8") as stream:
        stream.write(page.replace("__MOVIE_DATA__", packed))
    return dict(first_frame=first, count=engine.count, views=n, width=w, height=h,
                fps=str(fps), step=step, filename=path.name)
