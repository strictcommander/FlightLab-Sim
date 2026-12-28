"""只把传感器原片和记录时钟写入 raw，每组真值另存。"""
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import struct

import cv2
import numpy as np

from .imaging import expose, truth_rows
from .model import SCHEMA, need


def write_image(path, image):
    """不通过彩色转换写灰度 BMP。头部为正高、底行优先，逐行四字节对齐。"""
    target = Path(path)
    need(image.dtype == np.uint8 and image.ndim == 2, "图像须为八位单通道")
    extension = target.suffix.lower()
    need(extension in (".bmp", ".png"), "输出扩展名应为 png 或 bmp")
    if extension == ".png":
        ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        need(ok, "PNG 编码失败")
        with target.open("xb") as f:
            f.write(data)
        return
    h, w = image.shape
    stride = (w+3) & ~3
    size = h*stride
    need(size+1078 <= 0xffffffff, "BMP 数据过大")
    header = struct.pack("<2sIHHI",b"BM",1078+size,0,0,1078)
    info = struct.pack("<IiiHHIIiiII",40,w,h,1,8,0,size,0,0,256,0)
    lut = np.zeros((256,4),np.uint8)
    lut[:,:3] = np.arange(256,dtype=np.uint8)[:,None]
    data = np.zeros((h,stride),np.uint8)
    data[:,:w] = image[::-1]
    with target.open("xb") as f:
        for chunk in (header, info, lut, data):
            f.write(chunk)
    need(target.stat().st_size == size+1078,"BMP 数据长度错误")


def json_file(path, data):
    with path.open("x", encoding="utf8") as fp:
        json.dump(data,fp,ensure_ascii=False,allow_nan=False,indent=2)


def writer(stack, path, names):
    obj = csv.writer(stack.enter_context(path.open("x",encoding="utf8",newline="")))
    obj.writerow(names.split())
    return obj


def render_dataset(scene, out, progress=None):
    """新建输出目录。只有全组写完后才生成 manifest.json。"""
    root = Path(out).resolve()
    root.mkdir(parents=True,exist_ok=False)
    raw, truth, calib = [root/k for k in ("raw","truth","calibration")]
    for folder in (raw,truth,calib):
        folder.mkdir()
    manifest = dict(schema=SCHEMA,format=scene.format,cameras=[],frame_count=scene.total,
                    capture="global_shutter",clock="ns",image_axes="right_down",
                    calibration="本采集的相机真值不作标定输入。独立场地标定须另行求解。")
    json_file(truth/"cameras.json",{name:c.geometry() for name,c in scene.cameras.items()})
    if scene.light.lamp is not None:
        light = scene.light
        json_file(truth/"lighting.json",dict(lamp=light.lamp.fields,axis_world=light.light.tolist(),
                  position_world=(light.lamp.target+light.light*light.lamp.distance).tolist(),
                  illumination="固定圆形面光源、逆平方衰减、余弦发光、直射遮挡、GGX 高光和均匀环境光",
                  noise_gray=light.noise,shot_sigma_gray128=light.shot_noise,blur_px=light.blur,
                  falloff=light.falloff,backdrop=light.backdrop))
    disturbance = scene.track.disturbance
    motion = disturbance is not None and disturbance.active
    if disturbance is not None:
        json_file(truth/"disturbance.json",dict(config=disturbance.spec,
                  instant="曝光中点，风速单位 m/s，平移单位 m，旋转向量单位 rad",
                  position="p = base_p + drift + shift，均为世界系",
                  rotation="R = exp(tilt) R_base exp(vibration)，倾转在世界系，微振在机体系",
                  definition="连续带限随机输入及等效二阶响应，强度为长时三轴合成均方根"))
    json_file(truth/"convention.json",dict(schema=SCHEMA,seed=scene.seed,unit="m",
              time="s",world="right_handed_Z_up",body="X_forward_Y_left_Z_up",
              quaternion="xyzw",camera="opencv_right_down_forward",pose="Xworld=R(q)Xbody+p",
              interpolation=scene.track.interpolation,
              instant="曝光中点",visible="点心在图像范围内、深度为正且无更近三角面遮挡",
              area_px="整个标记在曝光内的平均可见投影面积，单位为像素，含黑色外圈",
              centroid="按面积加权，未施加光学模糊和读出噪声。面积为零则留空。"))
    done = 0
    with ExitStack() as stack:
        markers = writer(stack,truth/"markers.csv","id style face b0 b1 b2 x y z radius outer_radius")
        markers.writerows(scene.markers)
        poses = writer(stack,truth/"poses.csv","camera index recorded_ns open_s time_s close_s px py pz qx qy qz qw")
        if motion:
            offsets = writer(stack,truth/"disturbances.csv",
                         "camera index time_s base_px base_py base_pz base_qx base_qy base_qz base_qw "
                         "wind_x wind_y wind_z drift_x drift_y drift_z tilt_x tilt_y tilt_z "
                         "vibration_x vibration_y vibration_z shift_x shift_y shift_z")
        labels = writer(stack,truth/"observations.csv",
                        "camera index id world_x world_y world_z u v depth front in_frame occluded visible area_px centroid_u centroid_v")
        for cam in scene.cameras.values():
            folder = raw/cam.name
            folder.mkdir()
            prior = None
            kept = 0
            with ExitStack() as files:
                index = writer(files,folder/"frames.csv","index timestamp file")
                for i in range(scene.frames):
                    if i in cam.drop:
                        continue
                    t = cam.opening(i)
                    ns = cam.clock(t)
                    need(prior is None or ns > prior, "时钟未严格递增")
                    image,stats = expose(scene,cam.name,t)
                    pose,points = truth_rows(scene,cam,i,t,stats)
                    name = f"frame_{i:06d}.{scene.format}"
                    write_image(folder/name,image)
                    index.writerow([i,ns,name])
                    prior = ns
                    poses.writerow(pose)
                    if motion:
                        mid = t + cam.exposure/2
                        p, q = scene.track.nominal(mid)
                        offsets.writerow([cam.name,i,mid,*p,*q,*disturbance.record(mid)])
                    labels.writerows(points)
                    done += 1
                    kept += 1
                    if progress is not None:
                        progress(dict(event="frame",camera=cam.name,index=i,done=done,total=scene.total))
            manifest["cameras"].append(dict(id=cam.name,width=cam.width,height=cam.height,frames=kept))
    need(done == scene.total, "相机输出计数不符")
    manifest["complete"] = True
    json_file(root/"manifest.json",manifest)
    return manifest
