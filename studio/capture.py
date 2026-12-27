"""把界面冻结的米制快照转换为 forward/1 目录，并同步转发引擎进度。"""
import argparse
import json
import math
from pathlib import Path
import re
import runpy
import struct
import sys

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_capture(path):
    data = path.read_bytes()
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
    require(names and len(set(names)) == len(names)
            and all(re.fullmatch(r"cam[0-9]+", s) for s in names), "相机名称不合法")
    magic, nv, nf, reserved = struct.unpack_from("<4sIII", data, offset)
    require(magic == b"FLM1" and reserved == 0 and nv >= 3 and nf >= 1
            and offset+16+24*nv+12*nf == len(data), "三角面或坐标数量不符")
    vertices = np.frombuffer(data, "<f8", 3*nv, offset+16).reshape(-1, 3)
    faces = np.frombuffer(data, "<i4", 3*nf, offset+16+24*nv).reshape(-1, 3)
    require(np.isfinite(vertices).all() and faces.min() >= 0 and faces.max() < nv,
            "模型包含无效坐标或越界面片")
    return scene, vertices, faces


def materialize(path, dest):
    scene, vertices, faces = read_capture(path)
    text = json.dumps(scene, ensure_ascii=False, indent=2, allow_nan=False)
    dest.mkdir(exist_ok=False)
    with (dest/"model.npz").open("xb") as file:
        np.savez(file, vertices=vertices, faces=faces)
    with (dest/"scene.json").open("x", encoding="utf-8") as file:
        file.write(text+"\n")
    return dest/"scene.json"


def main():
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "render", "preview"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--camera", type=str)
    parser.add_argument("--time", type=float)
    opts = parser.parse_args()
    dest = opts.out.resolve()
    require(not dest.exists(), "结果位置已存在，请使用新目录")
    if opts.task == "preview":
        require(opts.camera and re.fullmatch(r"cam[0-9]+", opts.camera)
                and opts.time is not None and math.isfinite(opts.time), "缺少相机或开曝光时刻")
    dest.mkdir(exist_ok=False)
    scene = materialize(opts.input, dest/"input")
    print(json.dumps(dict(event="prepared")), flush=True)
    if opts.task == "prepare":
        return
    argv = ["forward", opts.task, str(scene)]
    if opts.task == "preview":
        argv += ["--camera", opts.camera, "--time", str(opts.time),
                 "--out", str(dest/"preview.png")]
    else:
        argv += ["--out", str(dest/"dataset")]
    # 与命令行使用完全相同的正向成像入口，任何失败都返回非零状态。
    sys.argv = argv
    runpy.run_module("forward", run_name="__main__")


if __name__ == "__main__":
    main()
