"""核验同步采集真值的时刻、位姿、标志中心、光学投影和可见性分母。"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from contracts import (Cameras, cameras, close, flag, read, require, rows,
                       take, unique_index, vector)


@dataclass
class Reference:
    cameras: Cameras
    names: list
    times: np.ndarray
    body: np.ndarray
    r: np.ndarray
    t: np.ndarray
    world: np.ndarray
    uv: np.ndarray
    visible: np.ndarray
    area: np.ndarray
    centroid: np.ndarray
    observable: np.ndarray


def independent(centers, world, visible):
    """同一时刻至少两条独立视线。秩判据与既有独立复核一致。"""
    rays = world[:, None, :, :] - centers[None, :, None, :]
    length = np.linalg.norm(rays, axis=-1)
    require((length[visible] > 0).all(), "可见点与机心重合")
    rays = np.divide(rays, length[..., None], out=np.zeros_like(rays), where=visible[..., None])
    return np.linalg.matrix_rank(rays.swapaxes(1, 2)) >= 2


def pose_table(path, cam, ticks):
    n, c = ticks.shape
    present = np.zeros((n, c), bool)
    values = np.zeros((n, c, 10))
    for row in rows(path):
        i, k = int(row["index"]), cam[row["camera"]]
        take(present, i, k)
        require(int(row["recorded_ns"]) == ticks[i, k], "真值与原始时钟错位")
        values[i, k] = vector(row, "open_s time_s close_s px py pz qx qy qz qw")
    require(present.all(), "真值位姿表缺帧或缺机位")
    close(values[:, :, :6], np.repeat(values[:, :1, :6], c, axis=1), "不同机位曝光或位置不同", 1e-12)
    a, mid, b = values[:, 0, :3].T
    require(np.all(a <= b) and np.all(np.diff(mid) > 0), "曝光时段顺序无效")
    close(mid, (a + b) / 2, "时间点并非曝光中点", 1e-12)
    q = values[:, :, 6:]
    close(np.linalg.norm(q, axis=-1), np.ones((n, c)), "真值四元数未归一化")
    r = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(n, c, 3, 3)
    close(r, np.repeat(r[:, :1], c, axis=1), "同一时刻各机真值姿态不一致")
    return mid, r[:, 0], values[:, 0, 3:6]


def check_projection(rig, world, uv, depth, in_frame):
    """独立用 OpenCV 从场地点计算像点。只检查真值输入，不用作测量成绩。"""
    for k, (w, h) in enumerate(rig.sizes):
        ext, par = rig.matrices[k], rig.params[k]
        xyz = world @ ext[:, :3].T + ext[:, 3]
        close(depth[:, k], xyz[:, :, 2], "真值光轴深度不符")
        front = xyz[:, :, 2] > 0
        if front.any():
            fx, fy, cx, cy = par[:4]
            matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
            projected = cv2.projectPoints(xyz[front], np.zeros(3), np.zeros(3), matrix, par[4:])[0]
            require(np.allclose(projected.reshape(-1, 2), uv[:, k][front], atol=1e-6, rtol=1e-11),
                    "真值中心和相机投影不符")
        inside = front & (uv[:, k] >= -.5).all(axis=-1) & (uv[:, k] < [w-.5, h-.5]).all(axis=-1)
        require(np.array_equal(inside, in_frame[:, k]), "真值画幅边界判定不符")


def reference(seal, cal, ticks):
    base = "capture/truth/"
    convention = read(seal.file(base + "convention.json"))
    expected = dict(schema="flightlab.forward/1", unit="m", time="s", world="right_handed_Z_up",
                    body="X_forward_Y_left_Z_up", quaternion="xyzw", camera="opencv_right_down_forward",
                    pose="Xworld=R(q)Xbody+p", instant="曝光中点")
    require(all(convention[k] == value for k, value in expected.items()), "真值坐标与时间约定不符")
    rig = cameras(read(seal.file(base + "cameras.json")), False, cal.names)
    require(np.array_equal(rig.sizes, cal.sizes), "真值与标定图像大小不一致")
    cam = unique_index(rig.names)
    markers = list(rows(seal.file(base + "markers.csv")))
    by_id = unique_index([r["id"] for r in markers])
    require(all(r["style"] in ("black", "white_on_black") for r in markers), "未知标记样式")
    selected = np.array([r["style"] == "black" for r in markers], bool)
    require(selected.any(), "本次没有纯黑点")
    names = [r["id"] for r in markers if r["style"] == "black"]
    body = np.array([vector(r, "x y z") for r in markers])
    time, r, t = pose_table(seal.file(base + "poses.csv"), cam, ticks)
    world = body @ r.transpose(0, 2, 1) + t[:, None, :]
    n, c = ticks.shape
    shape = (n, c, len(markers))
    present = np.zeros(shape, bool)
    uv = np.full((*shape, 2), np.nan)
    center = np.full_like(uv, np.nan)
    area, depth = np.zeros(shape), np.zeros(shape)
    scene = np.zeros((*shape, 3))
    inside, visible = np.zeros(shape, bool), np.zeros(shape, bool)
    for row in rows(seal.file(base + "observations.csv")):
        key = int(row["index"]), cam[row["camera"]], by_id[row["id"]]
        take(present, *key)
        scene[key] = vector(row, "world_x world_y world_z")
        depth[key], area[key] = vector(row, "depth area_px")
        front, in_frame, occluded, vis = [flag(row[name]) for name in
                                          ("front", "in_frame", "occluded", "visible")]
        require(area[key] >= 0 and front == (depth[key] > 0) and vis == (front and in_frame and not occluded),
                "可见性或面积与真值定义冲突")
        inside[key], visible[key] = in_frame, vis
        center[key] = vector(row, "centroid_u centroid_v", area[key] > 0)
        uv[key] = vector(row, "u v", depth[key] > 0)
    require(present.all(), "真值观测缺行，不能更改分母")
    close(scene, np.repeat(world[:, None], c, axis=1), "位姿、机体点和场地点不一致")
    check_projection(rig, world, uv, depth, inside)
    world, visible = world[:, selected], visible[:, :, selected]
    return Reference(rig, names, time, body[selected], r, t, world, uv[:, :, selected],
                     visible, area[:, :, selected], center[:, :, selected],
                     independent(rig.centers, world, visible))
