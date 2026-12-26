"""生成端的离线三维预览，包含私有模型和相机位置，不得发给求解端。"""
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from engine import Aircraft, _inverse_brown, _Trajectory
from integrity import require


def _image(pixels, extension, options):
    ok, data = cv2.imencode(extension, pixels, options)
    require(ok, "预览图片编码失败")
    return base64.b64encode(data).decode("ascii")


def _cameras(calibration):
    cameras = []
    for c in calibration:
        R = np.asarray(c["R_cw"])
        center = -R.T @ np.asarray(c["t_cw_m"])
        w, h = c["width"], c["height"]
        # 按传感器边界反解四角。视锥线框连接四条角射线，仅辅助观察机位。
        xy = np.array([[0, 0], [w, 0], [w, h], [0, h]], float) - .5
        a = np.c_[xy, np.ones(4)] @ np.linalg.inv(c["K"]).T
        x, y, _ = _inverse_brown(a[:, 0], a[:, 1], np.array(c["dist"]))
        rays = np.c_[x, y, np.ones(4)] @ R
        cameras.append(dict(id=c["camera_id"], size=[w, h], center=center.tolist(),
                            rays=rays.tolist(), direction=R[2].tolist()))
    return cameras


def _model(aircraft, textures):
    require(not aircraft["symmetric"] and "texture_camera" in aircraft, "场景浏览需要逐点登记的实拍贴图模型")
    # 与原图共用同一批跨三角面覆盖范围。浏览器按机体坐标计算表面墨迹。
    body = Aircraft(aircraft, textures)
    batch, ranges, coverage, normals = {}, {}, [], {}
    for f in aircraft["surfaces"]:
        require(len(f["vertices_m"]) == 3, "场景浏览只支持三角网格")
        key = (f.get("texture"), "uv_px" in f)
        target = batch.setdefault(key, [])
        face = body.faces[f["name"]]
        side = {"both": 0, "positive": 1, "negative": -1}[face.paint]
        normals[f["name"]] = (side*face.normal).tolist() if side else None
        ranges.setdefault(key, []).extend([len(coverage), len(face.dots), side] * 3)
        coverage.extend([*center, radius] for _, center, radius in face.dots)
        for p, uv in zip(f["vertices_m"], f.get("uv_px", [[0, 0]]*3), strict=True):
            target.extend([*p, *uv, f["dn"]/255])
    points = np.array([m["xyz_b_m"] for m in aircraft["markers"]])
    bounds = np.vstack([s["vertices_m"] for s in aircraft["surfaces"]])
    return dict(batches=[dict(name=k[0], uv=k[1], coverage=ranges[k], data=np.round(v, 8).tolist())
                         for k, v in batch.items()], reference=aircraft["texture_camera"],
                textures={k: _image(a, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3]) for k, a in textures.items()},
                dots=points.tolist(), coating=[normals[m["surface"]] for m in aircraft["markers"]],
                ink=coverage, lo=bounds.min(0).tolist(), hi=bounds.max(0).tolist())

def _read_scene(root, first, schema, load, load_images):
    require(root.is_dir(), "找不到采集目录")
    ready = load(root / "READY.json")
    require(ready["schema"] == schema and ready["cases"] == ["capture"], "请选择已完成的单次采集")
    base = root / "capture"
    private = base / "private"
    public = base / "public"
    cfg = load(private / "config.json")
    calibration = load(public / "calibration.json")
    ids = [c["camera_id"] for c in calibration["cameras"]]
    require(ids == [c["camera_id"] for c in cfg["cameras"]], "机位编号不一致")
    images = load_images({"assets": {"textures": cfg["assets"]["textures"]}}, private)
    motion = _Trajectory(cfg["trajectory"])
    with (public / "frames.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    require(len(rows) == cfg["frame_count"]*len(ids), "采集行数不匹配")
    frames = []
    for index in range(cfg["frame_count"]):
        views = []
        for i, camera in enumerate(ids):
            row = rows[len(ids)*index+i]
            require((row["frame_id"], row["camera_id"]) == (index, camera), "图像清单顺序错误")
            shot = None
            if not row["dropped"]:
                expected = f"images/{camera}/{index:06d}.png"
                path = (public / expected).resolve(strict=True)
                require(row["image"] == expected and path.is_relative_to(public.resolve()), "图像路径错误")
                raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                cal = calibration["cameras"][i]
                require(raw is not None and raw.shape == (cal["height"], cal["width"])
                        and raw.dtype == np.uint8, "相机分辨率或位深错误")
                scale = min(1., 1120/raw.shape[1])
                small = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                shot = _image(small, ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 93])
            views.append(dict(time=row["timestamp_ns"], image=shot))
        # 三维场景统一取首机的计划时刻，其他机位的视图保留各自的采集时间。
        R, t = motion.at(views[0]["time"])
        frames.append(dict(index=first+index, views=views, R=R.tolist(), t=t.tolist()))
    return calibration["cameras"], cfg["aircraft"], images["textures"], frames



def _glb(model, target):
    """保存独立机体，不嵌入私有点表、相机位姿或试验背景。"""
    import struct
    from engine import _brown

    doc = {"asset": {"version": "2.0", "generator": "FlightLab-Sim"},
           "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "Aircraft"}],
           "meshes": [{"primitives": []}], "accessors": [], "bufferViews": [],
           "images": [], "textures": [], "materials": [], "extensionsUsed": ["KHR_materials_unlit"],
           "samplers": [{"wrapS": 33071, "wrapT": 33071, "magFilter": 9729, "minFilter": 9987}]}
    binary = bytearray()

    def view(raw, vertex=False):
        binary.extend(bytes(-len(binary) % 4))
        rec = dict(buffer=0, byteOffset=len(binary), byteLength=len(raw))
        if vertex:
            rec["target"] = 34962
        doc["bufferViews"].append(rec)
        binary.extend(raw)
        return len(doc["bufferViews"])-1

    def attribute(a, name):
        a = np.ascontiguousarray(a, dtype="<f4")
        require(a.ndim == 2 and np.isfinite(a).all(), "模型顶点格式错误")
        rec = dict(bufferView=view(a.tobytes(), True), componentType=5126, count=len(a),
                   type="VEC"+str(a.shape[1]))
        if name == "POSITION":
            rec.update(min=a.min(axis=0).tolist(), max=a.max(axis=0).tolist())
        doc["accessors"].append(rec)
        return len(doc["accessors"])-1

    texture_ids = {}
    for name, encoded in model["textures"].items():
        png = base64.b64decode(encoded, validate=True)
        width, height = struct.unpack(">II", png[16:24])
        texture_ids[name] = len(doc["textures"]), np.array([width, height])
        doc["images"].append(dict(bufferView=view(png), mimeType="image/png", name=name))
        doc["textures"].append(dict(sampler=0, source=len(doc["images"])-1))

    ref = model["reference"]
    for batch in model["batches"]:
        a = np.array(batch["data"]).reshape(-1, 6)
        xyz = a[:, :3]
        # 机体系前、右、下转换到 glTF 的右、上、负 Z 朝前。
        pos = xyz[:, [1, 2, 0]] * [1, -1, -1]
        attrs = {"POSITION": attribute(pos, "POSITION")}
        pbr = {"metallicFactor": 0., "roughnessFactor": 1.}
        if batch["name"] is None:
            # 灰度编码值转线性颜色。贴图颜色由阅读器按 sRGB 处理。
            v = a[:, 5]
            linear = np.where(v <= .04045, v/12.92, ((v+.055)/1.055)**2.4)
            attrs["COLOR_0"] = attribute(np.tile(linear[:, None], (1, 3)), "COLOR_0")
        else:
            idx, size = texture_ids[batch["name"]]
            if batch["uv"]:
                uv = a[:, 3:5]
            else:
                p = xyz @ np.asarray(ref["R_cb"]).T + ref["t_cb_m"]
                require((p[:, 2] > 0).all(), "顶点位于纹理相机后方")
                x, y = _brown(p[:, 0]/p[:, 2], p[:, 1]/p[:, 2], ref["dist"])
                k = np.asarray(ref["K"])
                uv = np.c_[x, y] @ k[:2, :2].T + k[:2, 2]
            require(((uv >= 0) & (uv <= size-1)).all(), "顶点超出图像")
            attrs["TEXCOORD_0"] = attribute((uv+.5)/size, "TEXCOORD_0")
            pbr["baseColorTexture"] = {"index": idx}
        doc["materials"].append(dict(doubleSided=True, extensions={"KHR_materials_unlit": {}},
                                     pbrMetallicRoughness=pbr))
        doc["meshes"][0]["primitives"].append(dict(attributes=attrs, material=len(doc["materials"])-1))

    binary.extend(bytes(-len(binary) % 4))
    doc["buffers"] = [{"byteLength": len(binary)}]
    header = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode("utf-8")
    header += b" "*(-len(header) % 4)
    with target.open("xb") as stream:
        stream.write(struct.pack("<4sII", b"glTF", 2, 28+len(header)+len(binary)))
        stream.write(struct.pack("<I4s", len(header), b"JSON"))
        stream.write(header)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\x00"))
        stream.write(binary)


def export(roots, starts, target, schema, load, load_images):
    require(len(roots) == len(starts) and min(starts) >= 0, "每段采集应指定一个非负起始帧号")
    scenes = []
    for i, (root, first) in enumerate(zip(roots, starts)):
        cams, body, photos, frames = _read_scene(root, first, schema, load, load_images)
        if i == 0:
            calibration, aircraft, textures = cams, body, photos
        else:
            require(calibration == cams and aircraft == body, "同页只能展示同一机体和相机布置")
            require(textures.keys() == photos.keys() and
                    all(np.array_equal(textures[k], photos[k]) for k in textures), "机体纹理不一致")
        scenes.append(frames)
    data = dict(cameras=_cameras(calibration), model=_model(aircraft, textures), scenes=scenes)
    _glb(data["model"], target.with_name("aircraft.glb"))
    # 嵌入纯数据，禁用页面外部连接，文件只留在独立生成目录。
    text = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    page = Path(__file__).with_name("field_view.html").read_text(encoding="utf-8")
    require(page.count("__PRIVATE_SCENE__") == 1, "场景页面模板异常")
    with target.open("x", encoding="utf-8") as stream:
        stream.write(page.replace("__PRIVATE_SCENE__", text))
    # 只导出各机图像、计划时刻、显示帧号和画幅，给只看仿真图的读者。
    gallery = dict(cameras=[dict(id=c["id"], size=c["size"]) for c in data["cameras"]],
                   scenes=[[dict(index=f["index"], views=f["views"]) for f in s] for s in scenes])
    packed = json.dumps(gallery, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    with target.with_name("cameras.html").open("x", encoding="utf-8") as stream:
        stream.write(page.replace("__PRIVATE_SCENE__", packed))
