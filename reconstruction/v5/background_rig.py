"""从四机各自的静态背景联合求内外参与场地相对尺度，禁止使用留机运动观测。"""
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from clips import manifest, workers, write_json
from rig import calibrate


def apply_order(source, dest, orientation):
    """按运动求解所用的流序返回相机和背景观测，不改变规范世界系。"""
    order = np.asarray(orientation, int)
    if not np.array_equal(np.sort(order), np.arange(len(order))):
        raise ValueError("相机序号不是排列")
    with np.load(source / "rig.npz", allow_pickle=False) as f:
        data = dict(f)
    if len(data["R"]) != len(order):
        raise ValueError("输入机位数量不匹配")
    inverse = np.argsort(order)
    for name in ("K", "R", "t", "dist", "image_shapes"):
        data[name] = data[name][inverse]
    for name in ("baseline_pair", "camera_id"):
        data[name] = order[data[name]]
    with (dest / "rig.npz").open("xb") as fp:
        np.savez(fp, **data)


def main(bgdir):
    out = Path(os.environ.get("OUTPUT", "/out"))
    cv2.setNumThreads(workers())
    # 机位命名序固定。轮换留出机只改变动态分区，不能重抽静态对应与测试分区。
    ids = [s["id"] for s in manifest()["streams"]]
    if len(set(ids)) != len(ids):
        raise ValueError("相机名重复")
    order = sorted(range(len(ids)), key=ids.__getitem__)
    images = [cv2.imread(str(Path(bgdir) / f"bg{i}.png"), cv2.IMREAD_GRAYSCALE) for i in order]
    if any(frame is None for frame in images):
        raise ValueError("静态背景不完整")
    target = out / "rig"
    root = target / "canonical"
    report = calibrate(images, root, mode="affine", reserve_last=False)
    print(report["status"], report.get("reason"), report["elapsed_seconds"], flush=True)
    if report["status"] != "ok":
        raise RuntimeError("缺乏可辨识的静态几何")
    write_json(target / "order.json", dict(ids=ids, canonical_to_local=order, canonical=sorted(ids)))
    apply_order(root, target, order)


if __name__ == "__main__":
    main(*sys.argv[1:])
