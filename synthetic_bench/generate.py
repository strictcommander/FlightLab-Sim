"""四路同步合成原片。生成端只写入全新的采集目录，求解器只能挂载其中的 raw。"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import secrets
import sys
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


BASE = Path(__file__).resolve().parents[2] / "work" / "simulation" / "synthetic_bench"
BJT = timezone(timedelta(hours=8))
PERIOD = 40_000_000


def check(valid, message):
    if not valid:
        raise ValueError(message)


def log(*args):
    print(datetime.now(BJT).isoformat(timespec="seconds"), *args, flush=True)


def save(path, data):
    with path.open("x", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def unit(v):
    return v / np.linalg.norm(v)


class Face:
    """凸面外法向由闭合棱柱内点确定，圆点半径和点间距均在真实三维平面度量。"""

    def __init__(self, vertices, inside, level):
        self.v = np.array(vertices, float)
        edges = np.roll(self.v, -1, axis=0) - self.v
        n = unit(np.cross(edges[0], edges[1]))
        inward = np.cross(n, edges)
        self.edges = inward / np.linalg.norm(inward, axis=1)[:, None]
        self.bias = np.sum(self.v*self.edges, axis=1)
        self.n = n if (self.v[0]-inside) @ n > 0 else -n
        self.level = level
        self.labels = []
        check(np.max(np.abs((self.v-self.v[0]) @ self.n)) < 1e-12, "非共面面片")
        check((self.v @ self.edges.T >= self.bias-1e-12).all(), "面片必须为凸面")

    def scatter(self, rng, count, points, radius, ymax):
        # 在该面的局部正交坐标中作等面积拒绝抽样。仅在完整圆盘位于面内时接受。
        a = unit(self.v[1]-self.v[0])
        axes = np.array([a, np.cross(self.n, a)])
        uv = (self.v-self.v[0]) @ axes.T
        low, high = uv.min(axis=0), uv.max(axis=0)
        for _ in range(100000):
            p = self.v[0] + rng.uniform(low, high) @ axes
            if p[1] > ymax or (self.edges @ p < self.bias + 1.35*radius).any():
                continue
            if any((p-q) @ (p-q) < (3.15*radius)**2 for q in points):
                continue
            self.labels.append(len(points))
            points.append(p)
            if len(self.labels) == count:
                return
        raise ValueError("指定面片无法容纳要求的点数")


class Body:
    def __init__(self, family, seed, layout):
        self.faces = []
        dots = []
        self.radius = 0.021
        rng = np.random.default_rng([seed, 100, ord(family), layout])

        def slab(xy, z, thickness, level, count=0, ymax=np.inf):
            top = np.array([(x, y, z(x, y)) for x, y in xy])
            base = top + [0., 0., thickness]
            middle = (top.mean(axis=0) + base.mean(axis=0))/2
            face = Face(top, middle, level)
            self.faces.extend([face, Face(base, middle, level-28)])
            for i in range(len(top)):
                self.faces.append(Face([top[i-1], top[i], base[i], base[i-1]], middle, level-40))
            if count:
                face.scatter(rng, count, dots, self.radius, ymax)

        if family == "A":
            # 后掠主翼、单体龙骨和高脊。主翼外段与机身不共面。
            slab([(-.12,-.54),(0,-.82),(.12,-.54),(.12,.69),(-.12,.69)],
                 lambda x,y: -.14+.04*y, .225, 223, 10, .12)
            for s in (-1, 1):
                slab([(.105*s,-.47),(1.12*s,-.08),(1.12*s,.18),(.105*s,.18)],
                     lambda x,y: -.024-.164*abs(x)+.052*y, .061, 210, 16)
                slab([(.103*s,.40),(.49*s,.54),(.49*s,.72),(.103*s,.67)],
                     lambda x,y: -.065-.087*abs(x), .039, 202, 5)
            slab([(-.014,.17),(.014,.17),(.014,.66),(-.014,.66)],
                 lambda x,y: -.20-.32*y, .31, 194)
        else:
            # 前掠翼与双尾梁，中央短舱、横向尾桥和左右双竖鳍。
            slab([(-.13,-.39),(0,-.64),(.13,-.39),(.13,.37),(-.13,.37)],
                 lambda x,y: -.175-.09*y, .26, 221, 9)
            for s in (-1, 1):
                slab([(.115*s,-.23),(1.09*s,-.73),(1.09*s,-.42),(.115*s,.31)],
                     lambda x,y: -.12+.178*abs(x)-.037*y, .062, 207, 15)
                slab([(.49*s,-.05),(.59*s,-.05),(.59*s,.82),(.49*s,.82)],
                     lambda x,y: -.04+.048*y, .118, 216)
                slab([(.53*s,.31),(.55*s,.31),(.55*s,.82),(.53*s,.82)],
                     lambda x,y: -.08-.38*y, .39, 199)
            slab([(-.51,.58),(.51,.58),(.51,.84),(-.51,.84)],
                 lambda x,y: -.076-.028*y, .05, 218, 12)
        self.points = np.array(dots)
        self.ids = [str(i) for i in rng.permutation(len(dots))]
        for face in self.faces:
            if face.labels:
                face.tree = cKDTree(self.points[face.labels])
        self.vertices = np.vstack([f.v for f in self.faces])
        # 真值以独立的三角面射线段求交，渲染使用凸面半空间法。
        self.tris = np.array([[f.v[0], f.v[i-1], f.v[i]]
                              for f in self.faces for i in range(2, len(f.v))])

    def sight(self, origin, targets):
        """从相机中心发射射线。返回各条射线上最先交到的三角面相对深度。"""
        rays = targets-origin
        a, b, c = self.tris.transpose(1, 0, 2)
        ab, ac = b-a, c-a
        h = np.cross(rays[:, None], ac)
        det = np.sum(h*ab, axis=2)
        valid = np.abs(det) > 1e-14
        inv = np.divide(1., det, out=np.zeros_like(det), where=valid)
        d = origin-a
        u = np.sum(h*d, axis=2)*inv
        q = np.cross(d, ab)
        v = (rays @ q.T)*inv
        t = np.sum(ac*q, axis=1)*inv
        hit = valid & (u >= -1e-11) & (v >= -1e-11) & (u+v <= 1+1e-11) & (t > 0)
        return np.where(hit, t, np.inf).min(axis=1)


def pose(index, count, take):
    # 在给定时长上运行连续的六自由度轨迹，重拍改变相位和速度。
    a = index/(count-1)
    phase = 2*np.pi*a + .73*(take-1)
    x, y, z = [.49*np.sin(phase), -.245*np.cos(phase*1.35), .165*np.sin(phase*1.45)]
    angles = [.42*np.cos(phase*.90), .54*np.sin(phase*1.18), .61*np.sin(phase*.82+.23)]
    R = Rotation.from_euler("xyz", angles).as_matrix()
    return R, np.array([x, y, z])


def room(seed):
    # 固定在世界坐标中的后墙、左右墙、地板、顶面和前后错开的两块展板。
    # 四个机位对同一物理位置采样同一张纹理，不向图像单独贴图。
    rng = np.random.default_rng([seed, 200])
    walls = [(2, 2.95, None), (0, -2.65, None), (0, 2.65, None),
             (1, -2.15, None), (1, 2.15, None),
             (2, 1.60, (-2.25,-1.75,-.86,.83)), (2, 2.08, (.90,-.77,2.44,1.64))]
    out = []
    side = 1536
    for axis, offset, limits in walls:
        atlas = np.full((side, side), 129, np.float32)
        for n, gain in [(12, 14), (56, 17), (172, 16), (390, 12)]:
            noise = rng.normal(0, gain, (n,n)).astype(np.float32)
            atlas += cv2.resize(noise, (side, side), interpolation=cv2.INTER_CUBIC)
        for i in range(1850):
            x, y = map(int, rng.integers(0, side, size=2))
            r = int(rng.integers(4, 29))
            dn = float(rng.choice([63, 86, 174, 188]))
            if i % 3 == 0:
                cv2.circle(atlas, (x,y), r, dn, 2)
            else:
                cv2.line(atlas, (x,y), (x+r,y+int(rng.integers(-29,30))), dn, 3)
        out.append((axis, offset, limits, np.clip(atlas, 46, 193).astype(np.uint8)))
    return out


def background(origin, directions, walls):
    depth = np.full(directions.shape[:2], np.inf)
    owner = np.full(depth.shape, -1, np.int8)
    for i, (ax, val, limits, _) in enumerate(walls):
        den = directions[:, :, ax]
        z = np.divide(val-origin[ax], den, out=np.zeros_like(den), where=den!=0)
        mask = (z > 0) & (z < depth)
        if limits is not None:
            x0, y0, x1, y1 = limits
            x = origin[0] + z*directions[:, :, 0]
            y = origin[1] + z*directions[:, :, 1]
            mask &= (x>=x0) & (x<=x1) & (y>=y0) & (y<=y1)
        owner[mask], depth[mask] = i, z[mask]
    check((owner >= 0).all() and len(np.unique(owner)) >= 3, "背景视场或景深不足")
    image = np.empty(owner.shape, np.uint8)
    for i, (ax, _, _, atlas) in enumerate(walls):
        mask = owner == i
        p = origin + depth[mask, None]*directions[mask]
        u, v = ((np.delete(p, ax, axis=1) + 5.) * ((len(atlas)-1)/10)).T
        check(((u>=0) & (u<len(atlas)-1) & (v>=0) & (v<len(atlas)-1)).all(), "纹理越界")
        x, y = u.astype(int), v.astype(int)
        du, dv = u-x, v-y
        value = ((1-dv)*((1-du)*atlas[y,x] + du*atlas[y,x+1])
                 + dv*((1-du)*atlas[y+1,x] + du*atlas[y+1,x+1]))
        image[mask] = np.rint(value).astype(np.uint8)
    return image, depth


class Camera:
    def __init__(self, i, width, walls):
        self.name = f"cam{i}"
        self.w, self.h = width, 3*width//4
        c = np.array([[-1.16,-.53,-3.58], [.98,-.60,-3.62],
                      [-.85,.78,-3.83], [1.18,.76,-3.54]])[i]
        forward = unit(-c)
        right = unit(np.cross([0.,1.,0.], forward))
        self.R = np.stack([right, np.cross(forward, right), forward])
        self.t = -self.R @ c
        self.k = [-.068, -.043, .022, -.055][i]
        fx = width*[1.035, 1.060, 1.025, 1.042][i]
        self.K = np.array([[fx, 0, self.w/2-.5+width*(i-1.5)*.003],
                           [0, fx*(1+.002*i), self.h/2-.5+width*(i%2-.5)*.007],
                           [0, 0, 1.]])
        self.f = self.K.diagonal()[:2]
        self.principal = self.K[:2, 2]
        # 反解 r_d = r (1+k1 r²)。所有可见射线必须位于正导数分支。
        v, u = np.mgrid[:self.h, :self.w]
        a = (u-self.principal[0])/self.f[0]
        b = (v-self.principal[1])/self.f[1]
        q = self.k*(a*a+b*b)
        s = np.ones_like(q)
        for _ in range(12):
            ds = 1+3*q*s*s
            check(ds.min() > 0, "畸变折叠")
            residual = s*(1+q*s*s)-1
            if np.max(np.abs(residual)) < 2e-15:
                break
            s -= residual/ds
        else:
            raise ArithmeticError("径向畸变未收敛")
        self.rays = np.stack([a*s,b*s,np.ones_like(s)], axis=2)
        self.image, self.depth = background(c, self.rays @ self.R, walls)
        self.calib = dict(width=self.w, height=self.h, K=self.K.tolist(), k1=self.k,
                          R=self.R.tolist(), t=self.t.tolist())

    def shade(self, face, body, R, shift, origin, depth, image, owner):
        d = (face.v[0]-origin) @ face.n
        if d >= 0:
            return
        cam = face.v @ R.T + shift
        xy = cam[:, :2]/cam[:, 2:]
        # 凸面归一化投影的最大半径取在顶点，使用完整径向因子范围外包弯曲轮廓。
        scale = 1+self.k*np.sum(xy*xy, axis=1).max()
        box = np.vstack((xy, xy*scale))*self.f + self.principal
        l, top = np.maximum(np.floor(box.min(axis=0)).astype(int), 0)
        r, bottom = np.minimum(np.ceil(box.max(axis=0)).astype(int)+1, [self.w, self.h])
        if r <= l or bottom <= top:
            return
        rays = self.rays[top:bottom,l:r] @ R
        den = rays @ face.n
        z = np.divide(d, den, out=np.full_like(den, np.inf), where=den<0)
        y, x = np.nonzero(z < depth[top:bottom,l:r])
        p = origin + z[y,x,None]*rays[y,x]
        inside = (p @ face.edges.T >= face.bias-1e-12).all(axis=1)
        U, V = x[inside]+l, y[inside]+top
        depth[V,U] = z[y[inside], x[inside]]
        image[V,U] = face.level
        owner[V,U] = -1
        if face.labels and len(U):
            distance, which = face.tree.query(p[inside])
            idx = distance <= body.radius
            image[V[idx],U[idx]] = 18
            owner[V[idx],U[idx]] = np.array(face.labels)[which[idx]]

    def expose(self, body, pose_R, pose_t, audit):
        R = self.R @ pose_R
        shift = self.R @ pose_t + self.t
        origin = -R.T @ shift
        corners = body.vertices @ R.T + shift
        check((corners[:,2] > 0).all(), "机体跨越光心")
        max_r2 = np.max(np.sum((corners[:, :2]/corners[:, 2:])**2, axis=1))
        check(1+3*self.k*max_r2 > 0, "机体投影超出单调标定域")
        image, depth = self.image.copy(), self.depth.copy()
        owner = np.full(image.shape, -1, np.int32)
        for face in body.faces:
            self.shade(face, body, R, shift, origin, depth, image, owner)

        # 逐点真值从机体坐标直接前投影。可见性以连续射线中心而非取整颜色定义。
        points = body.points @ R.T + shift
        norm = points[:, :2]/points[:, 2:]
        uv = norm*(1+self.k*np.sum(norm**2, axis=1, keepdims=True))*self.f+self.principal
        in_frame = ((uv >= -.5) & (uv < [self.w-.5, self.h-.5])).all(axis=1)
        first = body.sight(origin, body.points)
        check((first <= 1+1e-9).all(), "点中心脱离实体")
        visible = in_frame & (first >= 1-1e-9)

        # 与独立库前投影及三角面最近交点对照，覆盖取整像点和圆点内部像素。
        expected = cv2.projectPoints(body.points, cv2.Rodrigues(R)[0], shift, self.K,
                                     np.array([self.k,0.,0.,0.,0.]))[0].reshape(-1, 2)
        err = float(np.max(np.abs(expected-uv)))
        check(err < 1e-7, "独立投影不符")
        audit["max_uv_error_px"] = max(audit["max_uv_error_px"], err)
        check(np.array_equal(image == 18, owner >= 0), "点支持域与灰度不一致")
        pos = np.argwhere(owner >= 0)
        check(len(pos) > 0, "无可见涂点")
        v, u = pos[::max(1, len(pos)//128)].T
        xyz = origin + depth[v,u,None]*(self.rays[v,u] @ R)
        dist = np.linalg.norm(xyz-body.points[owner[v,u]], axis=1)
        check((dist <= body.radius+1e-11).all(), "圆点三维半径错误")
        uu, vv = np.floor(uv[in_frame]+.5).astype(int).T
        v, u = np.r_[v,vv], np.r_[u,uu]
        expected_depth = np.minimum(self.depth[v,u], body.sight(origin, origin+self.rays[v,u] @ R))
        diff = float(np.max(np.abs(depth[v,u]-expected_depth)))
        check(diff < 1e-8, f"独立深度复算不符 {diff}")
        audit["max_depth_error_m"] = max(audit["max_depth_error_m"], diff)
        audit["depth_samples"] += len(v)
        audit["visible"] += int(visible.sum())
        audit["self_occluded"] += int((in_frame & ~visible).sum())
        rows = [dict(id=body.ids[i], uv=uv[i].tolist(), depth=float(points[i,2]),
                     visible=bool(visible[i]), reason="visible" if visible[i] else
                     ("self_occluded" if in_frame[i] else "outside"))
                for i in range(len(uv))]
        return image, sorted(rows, key=lambda p: int(p["id"]))


def capture(args):
    start = datetime.now(BJT)
    tick = time.monotonic()
    root = BASE / ("train" if (args.family, args.layout, args.take) == ("A", 1, 1)
                   else "held") / start.strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    raw, truth = root/"raw", root/"truth"
    raw.mkdir(mode=0o700)
    truth.mkdir(mode=0o700)
    log("新采集", root, "进程", os.getpid())
    save(truth/"recipe.json", dict(parameters=vars(args), start_bjt=start.isoformat(),
                                   pid=os.getpid(), period_ns=PERIOD,
                                   command=["python3", "-B", "-u", *sys.argv],
                                   replay=["python3", "-B", "-u", sys.argv[0], "--family", args.family,
                                           "--layout", str(args.layout), "--take", str(args.take),
                                           "--frames", str(args.frames), "--width", str(args.width),
                                           "--seed", str(args.seed)],
                                   numpy=np.__version__, opencv=cv2.__version__))
    body = Body(args.family, args.seed, args.layout)
    walls = room(args.seed)
    cameras = [Camera(i, args.width, walls) for i in range(4)]
    save(truth/"cameras.json", {cam.name:cam.calib for cam in cameras})
    save(truth/"points.json", {body.ids[i]:p.tolist() for i,p in enumerate(body.points)})
    save(truth/"mesh.json", dict(radius_m=body.radius,
         faces=[dict(vertices=f.v.tolist(), ids=[body.ids[j] for j in f.labels], dn=f.level)
                for f in body.faces]))
    manifests = {cam.name:[] for cam in cameras}
    for cam in cameras:
        (raw/cam.name).mkdir(mode=0o700)
    audit = dict(max_uv_error_px=0., max_depth_error_m=0., depth_samples=0, images=0,
                 visible=0, self_occluded=0)
    with (truth/"frames.jsonl").open("x", encoding="utf-8") as fp:
        for i in range(args.frames):
            stamp = i*PERIOD
            R, t = pose(i, args.frames, args.take)
            check(np.max(np.abs(R.T @ R-np.eye(3))) < 1e-12 and np.linalg.det(R) > 0,
                  "机体变换非刚体")
            world = body.vertices @ R.T + t
            check((np.abs(world[:, :2]) < [2.65, 2.15]).all() and world[:,2].max() < 1.6,
                  "机体与背景空间交叠")
            row = dict(index=i, timestamp=stamp, R=R.tolist(), t=t.tolist(), cameras={})
            for cam in cameras:
                image, row["cameras"][cam.name] = cam.expose(body, R, t, audit)
                name = f"frame_{i:06d}.png"
                target = raw/cam.name/name
                ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                check(ok, "PNG 编码失败")
                with target.open("xb") as out:
                    out.write(data)
                check(np.array_equal(cv2.imread(str(target), -1), image), "原片回读不符")
                manifests[cam.name].append((i, name, stamp))
                audit["images"] += 1
            print(json.dumps(row, allow_nan=False, separators=(",",":")), file=fp)
            if (i+1) % 10 == 0 or i+1 == args.frames:
                log("已生成同步帧", i+1, "/", args.frames)
    for cam in cameras:
        folder = raw/cam.name
        with (folder/"frames.csv").open("x", newline="", encoding="utf-8") as fp:
            csv_out = csv.writer(fp)
            csv_out.writerow(["index","file","timestamp"])
            csv_out.writerows(manifests[cam.name])
        with (folder/"frames.csv").open(newline="", encoding="utf-8") as fp:
            rows = [(int(r["index"]), r["file"], int(r["timestamp"])) for r in csv.DictReader(fp)]
        check(rows == manifests[cam.name] and len(list(folder.iterdir())) == len(rows)+1,
              "采集清单与输出不符")
    check(audit["images"] == 4*args.frames, "缺少原片")
    audit.update(elapsed_s=time.monotonic()-tick, finished_bjt=datetime.now(BJT).isoformat(),
                 raw_bytes=sum(p.stat().st_size for p in raw.glob("*/*")))
    save(truth/"selfcheck.json", audit)
    log("完成自检", audit["images"], "张，原片字节数", audit["raw_bytes"],
        "运行秒数", round(audit["elapsed_s"], 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="20 帧，768×576")
    parser.add_argument("--frames", type=int, help="同步帧数，至少 16")
    parser.add_argument("--width", type=int, help="宽度，4 的倍数，画幅为 4:3")
    parser.add_argument("--family", choices=["A","B"], default="A")
    parser.add_argument("--layout", type=int, choices=[1,2], default=1)
    parser.add_argument("--take", type=int, choices=[1,2], default=1)
    parser.add_argument("--seed", type=int, help="私有种子。重拍及复现需使用同一种子")
    args = parser.parse_args()
    if args.frames is None:
        args.frames = 20 if args.quick else 64
    if args.width is None:
        args.width = 768 if args.quick else 1024
    if args.seed is None:
        args.seed = secrets.randbits(63)
    check(args.seed >= 0 and args.frames >= 16 and args.width >= 512 and args.width % 4 == 0,
          "种子、帧数或画幅无效")
    os.umask(0o077)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    capture(args)


if __name__ == "__main__":
    main()
