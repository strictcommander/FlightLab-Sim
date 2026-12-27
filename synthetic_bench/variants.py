"""独立四机配对条件。固定种子、布局、长度和分辨率，每次只改一个物理因素。"""
from collections import Counter
from datetime import datetime
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import generate as g


CASES = ("reference", "rig", "baseline", "shape", "motion")
CENTERS = np.array([[-1.02,-.58,-6.05], [1.16,-.54,-6.15],
                    [-.93,.67,-6.07], [1.06,.68,-6.00]])
FACTOR = .80
ANGLE = 22.0


class Wing(g.Body):
    """沿翼展依次连接凸截面，只有外壳，没有内部叠放的棱柱或封口。"""

    def __init__(self, seed, layout, shape):
        # 每个截面为 x、前缘 y、后缘 y、顶面 z、厚度。只允许改动无点末端。
        tip = (1.09, .16, .38, -.25, .035) if shape else (.99, -.01, .23, -.14, .035)
        sections = [(.14, -.72, .59, -.19, .245),
                    (.27, -.45, .36, -.048, .082),
                    (.83, -.04, .26, -.128, .053), tip]
        stations = [(-x, *row) for x, *row in reversed(sections)] + sections
        self.radius = .022
        self.faces = []
        rng = np.random.default_rng([seed, 303, layout])
        dots = []
        cross = []
        for x, a, b, z, h in stations:
            g.check(a < b and h > 0, "截面退化")
            cross.append(np.array([[x,a,z], [x,b,z], [x,b,z+h], [x,a,z+h]]))
        for i, (left, right) in enumerate(zip(cross, cross[1:])):
            g.check(right[0,0] > left[0,0], "截面交叠")
            inner = (left.mean(axis=0) + right.mean(axis=0)) / 2
            for edge, dn in enumerate((212, 165, 178, 152)):
                nxt = (edge+1) % 4
                face = g.Face([left[edge], right[edge], right[nxt], left[nxt]], inner, dn)
                self.faces.append(face)
                if edge == 0 and i in (1,3,5):
                    face.scatter(rng, 12 if i == 3 else 15, dots, self.radius, np.inf)
            if i == 0:
                self.faces.append(g.Face(left, inner, 151))
            if i == len(cross)-2:
                self.faces.append(g.Face(right, inner, 151))
        self.vertices = np.vstack([f.v for f in self.faces])
        self.tris = np.array([[f.v[0], f.v[j-1], f.v[j]]
                              for f in self.faces for j in range(2, len(f.v))])
        self.points = np.array(dots)
        self.ids = [str(i) for i in rng.permutation(len(dots))]
        edges, owned = Counter(), []
        for f in self.faces:
            for a, b in zip(f.v, np.roll(f.v, -1, axis=0)):
                edges[tuple(sorted((tuple(a), tuple(b))))] += 1
            if f.labels:
                points = self.points[f.labels]
                g.check(np.max(np.abs((points-f.v[0]) @ f.n)) < 1e-12
                        and (points @ f.edges.T - f.bias >= self.radius).all(),
                        "涂点未完整落在同一外表面")
                f.tree = cKDTree(points)
                owned.extend(f.labels)
        g.check(set(edges.values()) == {2} and len({tuple(p) for p in self.vertices})
                - len(edges) + len(self.faces) == 2, "网格未形成单一闭合外壳")
        g.check(sorted(owned) == list(range(len(dots))) and
                not cKDTree(self.points).query_pairs(2*self.radius), "点归属重复或圆盘交叠")
        # 各段严格按 x 分区，顶底面高度均在相邻截面间线性插值，故全段厚度为正。
        # 即使姿态任意，旋转半径加运动各轴的解析上界也与房间和最近展板分离。
        radius = np.linalg.norm(self.vertices, axis=1).max()
        g.check((radius + np.array([.39,.21,.13]) < [2.65,2.15,1.60]).all(),
                "无法保证连续运动全程与背景分离")


def attitude(i, count, motion):
    if not motion:
        R, t = g.pose(i, count, 1)
        return R, .75*t
    # 归一化时间 a 从 0 到 1。扫频 s 的瞬时频率由 0.65 递增到 2.05 周/全程。
    a = i/(count-1)
    p = 2*np.pi*a
    s = 2*np.pi*(.65*a+.70*a*a)
    t = np.array([.31*np.sin(p)+.08*np.sin(2.4*p), -.16*np.cos(1.6*p)+.05*np.sin(p),
                  .12*np.sin(s)])
    angles = [.32*np.cos(s)+.08*np.sin(2*p), .37*np.sin(1.3*p), .46*np.sin(s+.34)]
    return Rotation.from_euler("xyz", angles).as_matrix(), t


def extrinsics(case):
    centers = CENTERS.copy()
    # 保持世界坐标和物体不动，整套机架绕目标的世界 Z 轴正向转动。
    Q = Rotation.from_euler("z", ANGLE, degrees=True).as_matrix() if case == "rig" else np.eye(3)
    if case == "baseline":
        # 相机中心相对质心等比收缩，所有光轴和相机自身的坐标方向均保持不动。
        mean = centers.mean(axis=0)
        centers = mean + FACTOR*(centers-mean)
    result = []
    for old, c in zip(CENTERS, centers):
        axis = g.unit(-old)
        right = g.unit(np.cross([0.,1.,0.], axis))
        R = np.stack([right, np.cross(axis,right), axis]) @ Q.T
        result.append((R, -R @ (Q @ c)))
    return result


def compare(body, poses, case, args):
    ref = Wing(args.seed, args.layout, False)
    g.check(np.array_equal(body.points, ref.points) and body.ids == ref.ids
            and body.radius == ref.radius, "非目标点位、编号或半径发生变化")
    g.check(len(body.faces) == len(ref.faces), "外壳拓扑变化")
    for f, r in zip(body.faces, ref.faces):
        g.check(f.level == r.level and f.labels == r.labels, "材质或点绑定改变")
        if r.labels:
            g.check(np.array_equal(f.v, r.v) and np.array_equal(f.n, r.n),
                    "带点表面的形状或方向改变")
    g.check(np.array_equal(body.vertices, ref.vertices) == (case != "shape"), "外形对照不符")
    if case == "shape":
        changed = np.any(body.vertices != ref.vertices, axis=1)
        g.check((np.abs(ref.vertices[changed,0]) > .83).all()
                and (np.abs(body.vertices[changed,0]) > .83).all(), "改变了固定翼段")
    baseline = [attitude(i, args.frames, False) for i in range(args.frames)]
    same = all(np.array_equal(R,R0) and np.array_equal(t,t0)
               for (R,t),(R0,t0) in zip(poses, baseline))
    g.check(same == (case != "motion"), "轨迹对照不符")
    R, xyz = map(np.stack, zip(*poses))
    g.check(np.max(np.abs(R @ R.transpose(0,2,1)-np.eye(3))) < 1e-12
            and (np.linalg.det(R) > 0).all(), "轨迹含非刚性变换")
    g.check((np.abs(xyz) <= [.39,.21,.13]).all(), "运动超出解析界")
    spin = Rotation.from_matrix(R[1:] @ R[:-1].transpose(0,2,1)).as_rotvec()
    velocities = np.column_stack([np.diff(xyz,axis=0),spin]) / (g.PERIOD*1e-9)
    g.check(np.isfinite(velocities).all() and np.linalg.matrix_rank(velocities) == 6,
            "平动和转动激励不完整")
    if case == "motion":
        g.check(np.ptp(xyz[:,0]) > .4 and np.ptp(xyz[:,2]) > .18, "运动激励幅值不足")

    ext, reference = extrinsics(case), extrinsics("reference")
    centers = np.stack([-r.T @ t for r,t in ext])
    expected = CENTERS.copy()
    if case == "rig":
        theta = np.deg2rad(ANGLE)
        cs, sn = np.cos(theta), np.sin(theta)
        expected = CENTERS @ np.array([[cs,sn,0],[-sn,cs,0],[0,0,1]])
    if case == "baseline":
        expected = FACTOR*CENTERS+(1-FACTOR)*CENTERS.mean(axis=0)
    g.check(np.max(np.abs(centers-expected)) < 1e-12, "机位中心对照不符")
    g.check((np.abs(centers[:,:2]) < [2.65,2.15]).all() and (centers[:,2] < -4).all(),
            "相机中心不在规定的空闲空间内")
    for i, (r,t) in enumerate(ext):
        g.check(np.max(np.abs(r @ r.T-np.eye(3))) < 1e-12
                and np.linalg.det(r) > 0, "相机外参非正交旋转")
        if case != "rig":
            g.check(np.array_equal(r, reference[i][0]), "相机朝向发生额外变化")
        else:
            g.check(np.max(np.abs(t-reference[i][1])) < 1e-12, "转动机架改变目标相对位置")
        for j in range(i):
            target = np.linalg.norm(CENTERS[i]-CENTERS[j])*(FACTOR if case=="baseline" else 1.)
            g.check(abs(np.linalg.norm(centers[i]-centers[j])-target) < 1e-12
                    and np.max(np.abs(r @ ext[j][0].T-reference[i][0] @ reference[j][0].T)) < 1e-12,
                    "基线或相机间相对旋转错误")
    return ext


def prepare(args):
    body = Wing(args.seed, args.layout, args.case == "shape")
    poses = [attitude(i,args.frames,args.case == "motion") for i in range(args.frames)]
    ext = compare(body, poses, args.case, args)
    walls = g.room(args.seed)
    if args.check_only:
        replica = g.room(args.seed)
        g.check(len(walls) == len(replica) and
                all(a[:3] == b[:3] and np.array_equal(a[3],b[3]) for a,b in zip(walls,replica)),
                "同种子背景不一致")
        del replica
    cameras = []
    for i, (R,t) in enumerate(ext):
        # 使用原始成像类的内参和反畸变射线，仅在本次实例上设置外参并重新渲染房间。
        cam = g.Camera(i, args.width, walls)
        optical = {key: cam.calib[key] for key in ("K","k1","width","height")}
        cam.R, cam.t = R, t
        cam.calib.update(R=R.tolist(), t=t.tolist())
        cam.image, cam.depth = g.background(-R.T @ t, cam.rays @ R, walls)
        g.check(optical == dict(K=cam.K.tolist(), k1=cam.k, width=cam.w, height=cam.h)
                and np.isfinite(cam.depth).all() and (cam.depth > 0).all(), "光学参数或背景深度错误")
        cameras.append(cam)
    return body, poses, cameras


def visibility(body, R, t, cameras):
    # 先检查整个凸包的投影范围，再逐点求中心射线的首次交点。无需各机都看全所有点。
    visible = []
    for cam in cameras:
        M = cam.R @ R
        offset = cam.R @ t + cam.t
        xyz = body.vertices @ M.T + offset
        g.check((xyz[:,2] > 0).all(), "机体跨越相机平面")
        xy = xyz[:,:2]/xyz[:,2:]
        q = cam.k*np.sum(xy**2,axis=1).max()
        bound = np.vstack((xy,(1+q)*xy))*cam.f + cam.principal
        g.check(1+3*q > 0 and (bound >= -.5).all()
                and (bound < [cam.w-.5,cam.h-.5]).all(), "超出单调成像域或画幅")
        origin = R.T @ (-cam.R.T @ cam.t-t)
        surface = body.sight(origin, body.points)
        g.check((surface <= 1+1e-9).all(), "视线未命中涂点所在表面")
        visible.append(surface >= 1-1e-9)
    visible = np.stack(visible)
    shared = body.points[visible.sum(axis=0) >= 2]
    g.check(visible.any(axis=1).all() and len(shared) >= 4 and
            np.linalg.matrix_rank(shared-shared.mean(axis=0)) == 3,
            "缺少四个非共面的多机共同可见点")
    return visible


def open_run(args, body, cameras, start):
    root = g.BASE / "variants" / start.strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    raw, truth = root/"raw", root/"truth"
    raw.mkdir(mode=0o700)
    truth.mkdir(mode=0o700)
    for cam in cameras:
        (raw/cam.name).mkdir(mode=0o700)
    g.log("新采集", root, "进程", os.getpid())
    g.save(truth/"recipe.json", dict(parameters=vars(args), start_bjt=start.isoformat(),
           pid=os.getpid(), period_ns=g.PERIOD, numpy=np.__version__, opencv=cv2.__version__,
           replay=[sys.executable,"-B","-u",str(Path(__file__).resolve()),"--case",args.case,
                   "--layout",str(args.layout),"--frames",str(args.frames),"--width",str(args.width),
                   "--seed-stdin"]))
    g.save(truth/"cameras.json", {c.name:c.calib for c in cameras})
    g.save(truth/"points.json", {body.ids[i]:p.tolist() for i,p in enumerate(body.points)})
    g.save(truth/"mesh.json", dict(radius_m=body.radius, faces=[
           dict(vertices=f.v.tolist(), ids=[body.ids[j] for j in f.labels], dn=f.level)
           for f in body.faces]))
    return raw, truth


def emit(args):
    start = datetime.now(g.BJT)
    tick = time.monotonic()
    body, poses, cameras = prepare(args)
    audit = dict(max_uv_error_px=0., max_depth_error_m=0., depth_samples=0,
                 images=0, visible=0, self_occluded=0)
    # 两种模式均逐帧核查几何与可见性。内存检查只渲染首帧、中帧和末帧。
    sights = [visibility(body,R,t,cameras) for R,t in poses]
    rows = []
    if not args.check_only:
        raw, truth = open_run(args, body, cameras, start)
    for i, (R,t) in enumerate(poses):
        if args.check_only and i not in (0,args.frames//2,args.frames-1):
            continue
        name = f"frame_{i:06d}.png"
        row = dict(index=i, timestamp=i*g.PERIOD, R=R.tolist(), t=t.tolist(), cameras={})
        for j, cam in enumerate(cameras):
            image, pts = cam.expose(body,R,t,audit)
            expected = dict(zip(body.ids, sights[i][j]))
            g.check(len(pts) == len(expected) and
                    all(p["visible"] == expected[p["id"]] for p in pts),
                    "输出可见性与检查不符")
            row["cameras"][cam.name] = pts
            ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION,1])
            g.check(ok and np.array_equal(cv2.imdecode(data,-1), image), "PNG 编解码不符")
            if not args.check_only:
                path = raw/cam.name/name
                with path.open("xb") as fp:
                    fp.write(data)
                g.check(np.array_equal(cv2.imread(str(path),-1), image), "原片回读不符")
            audit["images"] += 1
        rows.append(row)
    g.check(audit["images"] == (12 if args.check_only else args.frames*4), "输出数量不符")
    if args.check_only:
        g.log("内存检查通过", audit["images"], "张，未写文件")
        return
    with (truth/"frames.jsonl").open("x", encoding="utf-8") as fp:
        for row in rows:
            print(json.dumps(row, allow_nan=False, separators=(",",":")), file=fp)
    manifest = [(i,f"frame_{i:06d}.png",i*g.PERIOD) for i in range(args.frames)]
    for cam in cameras:
        folder = raw/cam.name
        with (folder/"frames.csv").open("x", newline="", encoding="utf-8") as fp:
            wr = csv.writer(fp)
            wr.writerow(["index","file","timestamp"])
            wr.writerows(manifest)
        with (folder/"frames.csv").open(newline="", encoding="utf-8") as fp:
            restored = [(int(x["index"]),x["file"],int(x["timestamp"])) for x in csv.DictReader(fp)]
        g.check(restored == manifest and len(list(folder.iterdir())) == args.frames+1,
                "采集清单不一致")
    audit.update(elapsed_s=time.monotonic()-tick, finished_bjt=datetime.now(g.BJT).isoformat(),
                 raw_bytes=sum(p.stat().st_size for p in raw.glob("*/*")))
    g.save(truth/"selfcheck.json", audit)
    g.log("自检通过", audit["images"], "张，原片字节数", audit["raw_bytes"],
          "耗时秒数", round(audit["elapsed_s"],2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--layout", type=int, choices=(1,2), default=1)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--check-only", action="store_true", help="只做内存检查，不写文件")
    keys = parser.add_mutually_exclusive_group(required=True)
    keys.add_argument("--seed-stdin", action="store_true", help="从标准输入读取一行私有整数")
    keys.add_argument("--seed", type=int, help="只在私有进程内使用")
    args = parser.parse_args()
    if args.seed_stdin:
        secret = sys.stdin.readline().strip()
        g.check(secret.isascii() and secret.isdecimal(), "私有种子格式无效")
        args.seed = int(secret)
    g.check(args.seed >= 0 and args.frames >= 16 and args.width >= 512 and args.width%4 == 0,
            "种子、帧数或画幅无效")
    os.umask(0o077)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    emit(args)


if __name__ == "__main__":
    main()
