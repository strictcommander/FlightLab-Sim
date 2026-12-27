"""曝光积分、传感器采样与可见性真值。"""
import struct

import cv2
import numpy as np

from .model import rotation, scalar


def expose(scene, camera_id, t):
    """t 为曝光开启时刻。时间按等长区间中点采样，空间按像素内等面积网格积分。"""
    cam = scene.camera(camera_id)
    t = scalar(t, "曝光开启时刻")
    scene.track.at(t)
    scene.track.at(t+cam.exposure)
    params = scene.light
    if cam.background is None:
        view = np.full((cam.height,cam.width),params.background,np.float32)
    else:
        view = cam.background.astype(np.float32)
    stats = np.zeros((len(scene.markers),3),np.float64)
    count = params.motion_samples if cam.exposure > 0 else 1
    for j in range(count):
        p,q = scene.track.at(t+cam.exposure*((j+.5)/count))
        scene.geometry.trace(view,stats,cam,params,p,rotation(q),1./count)
    if params.blur > 0:
        cv2.GaussianBlur(view,(0,0),params.blur,dst=view,borderType=cv2.BORDER_REFLECT_101)
    if params.noise > 0:
        # 随机流只取决于场景、机位与时刻，预览、全片输出和丢帧不会改变别的画面。
        ticks = struct.unpack("<II",struct.pack("<d",t))
        key = [scene.seed,*ticks,*cam.name.encode("ascii")]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))
        view += params.noise*rng.standard_normal(view.shape,dtype=np.float32)
    np.clip(view,0.,255.,out=view)
    np.rint(view,out=view)
    return view.astype(np.uint8),stats


def render_frame(scene, camera_id, t):
    return expose(scene,camera_id,t)[0]


def truth_rows(scene, cam, index, t, stats):
    mid = t+cam.exposure/2
    p,q = scene.track.at(mid)
    R = rotation(q)
    world = scene.points@R.T+p
    uv,z,in_frame = cam.project(world)
    hidden = scene.geometry.occluded((cam.eye-p)@R)
    pose = [cam.name,index,cam.clock(t),t,mid,t+cam.exposure,*p,*q]
    observations = []
    for n,mark in enumerate(scene.markers):
        area,su,sv = stats[n]
        centroid = [su/area,sv/area] if area > 0 else ["",""]
        projection = uv[n].tolist() if z[n] > 0 else ["",""]
        blocked = in_frame[n] and hidden[n]
        observations.append([cam.name,index,mark[0],*world[n],*projection,z[n],
                             int(z[n]>0),int(in_frame[n]),int(blocked),
                             int(in_frame[n] and not blocked),area,*centroid])
    return pose, observations
