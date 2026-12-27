"""把界面冻结的米制快照转换为 forward/1 目录，并同步转发引擎进度。"""
import argparse
import base64
import tempfile
import json
import math
from pathlib import Path
import re
import struct
import sys

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def valid_camera(name):
    return (isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,100}", name)
            and not re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", name, re.I))


def read_capture(path):
    data = sys.stdin.buffer.read() if str(path) == "-" else path.read_bytes()
    require(len(data) >= 32, "工程快照不完整")
    magic, n, offset, reserved = struct.unpack_from("<4sIII", data)
    require(magic == b"FLS1" and reserved == 0 and n > 0
            and offset == 16 + (n+7)//8*8 and offset+16 <= len(data), "工程头无效")
    document = json.loads(data[16:16+n].decode("utf-8"))
    require(document["schema"] == "flightlab.capture/1", "请输入已转换机体坐标的拍摄快照")
    scene = document["scene"]
    require(scene["schema"] == "flightlab.forward/1" and scene["mesh"] == "model.npz",
            "仅允许工程目录内的米制网格")
    names = [c["id"] for c in scene["cameras"]]
    require(names and all(valid_camera(s) for s in names)
            and len(set(s.casefold() for s in names)) == len(names), "相机名称不合法")
    magic, nv, nf, reserved = struct.unpack_from("<4sIII", data, offset)
    require(magic == b"FLM1" and reserved == 0 and nv >= 3 and nf >= 1
            and offset+16+24*nv+12*nf == len(data), "三角面或坐标数量不符")
    vertices = np.frombuffer(data, "<f8", 3*nv, offset+16).reshape(-1, 3)
    faces = np.frombuffer(data, "<i4", 3*nf, offset+16+24*nv).reshape(-1, 3)
    require(np.isfinite(vertices).all() and faces.min() >= 0 and faces.max() < nv,
            "模型包含无效坐标或越界面片")
    return scene, vertices, faces, document.get('plate')


def materialize(path, dest):
    scene, vertices, faces, plate = read_capture(path)
    text = json.dumps(scene, ensure_ascii=False, indent=2, allow_nan=False)
    dest.mkdir(exist_ok=False)
    with (dest/"model.npz").open("xb") as file:
        np.savez(file, vertices=vertices, faces=faces)
    with (dest/"scene.json").open("x", encoding="utf-8") as file:
        file.write(text+"\n")
    if plate is not None:
        require(set(plate) == {"square","center"} and 0 < plate["square"] < math.inf
                and len(plate["center"]) == 3 and all(math.isfinite(v) for v in plate["center"]),
                "标定板尺寸或摆位无效")
        with (dest/"plate.json").open("x", encoding="utf-8") as file:
            json.dump(plate,file,ensure_ascii=False,allow_nan=False)
    return dest/"scene.json"


def main():
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "render", "preview", "fit"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--inline", action="store_true")
    parser.add_argument("--camera", type=str)
    parser.add_argument("--time", type=float)
    opts = parser.parse_args()
    if opts.task == "fit":
        require(opts.input.is_dir() and opts.out is None and not opts.inline,
                "标定只接受独立拍板目录")
        from calibrate import main as fit
        fit(opts.input)
        return
    require((opts.inline and opts.task == "preview" and opts.out is None) or
            (not opts.inline and opts.out is not None), "仅预览允许通过内存返回图片")
    if opts.task == "preview":
        require(valid_camera(opts.camera)
                and opts.time is not None and math.isfinite(opts.time), "缺少相机或开曝光时刻")
    if opts.inline:
        # 预览只通过进程管道返回，临时目录只用于加载当前快照的场景和网格。
        with tempfile.TemporaryDirectory(prefix="flight-preview-") as work:
            image = render_once(opts, Path(work)).read_bytes()
        print(json.dumps(dict(event="image", data=base64.b64encode(image).decode("ascii"))))
        return
    dest = opts.out.resolve()
    require(not dest.exists(), "结果位置已存在，请使用新目录")
    dest.mkdir(exist_ok=False)
    render_once(opts, dest)


def render_once(opts, dest):
    scene = materialize(opts.input, dest/"input")
    print(json.dumps(dict(event="prepared")), flush=True)
    if opts.task == "prepare":
        return
    argv = [opts.task, str(scene)]
    if opts.task == "preview":
        argv += ["--camera", opts.camera, "--time", str(opts.time),
                 "--out", str(dest/"preview.png")]
    else:
        argv += ["--out", str(dest/"dataset")]
    # 与命令行使用完全相同的正向成像入口，任何失败都返回非零状态。
    from forward.__main__ import main as render
    render(argv)
    if opts.task == "preview":
        return dest/"preview.png"
    plan = scene.parent/"plate.json"
    if plan.is_file():
        import cv2
        from plates import acquire
        from forward import load_scene
        cv2.setNumThreads(1)
        def notify(stage, camera, done, total):
            print(json.dumps(dict(event="plate",stage=stage,camera=camera,done=done,total=total)),flush=True)
        acquire(load_scene(scene),dest/"dataset"/"calibration",
                json.loads(plan.read_text(encoding="utf-8")),notify)
        print(json.dumps(dict(event="plate_ready")),flush=True)


if __name__ == "__main__":
    main()
