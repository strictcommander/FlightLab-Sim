"""从四机各自的静态背景联合求内外参与场地相对尺度，禁止使用留机运动观测。"""
import os
from pathlib import Path
import sys

import cv2

from clips import manifest, workers
from rig import calibrate


def main(bgdir):
    out = Path(os.environ.get("OUTPUT", "/out"))
    cv2.setNumThreads(workers())
    images = [cv2.imread(str(Path(bgdir) / f"bg{i}.png"), cv2.IMREAD_GRAYSCALE)
              for i in range(len(manifest()["streams"]))]
    if any(frame is None for frame in images):
        raise ValueError("静态背景不完整")
    report = calibrate(images, out / "rig", mode="affine", reserve_last=False)
    print(report["status"], report.get("reason"), report["elapsed_seconds"], flush=True)
    if report["status"] != "ok":
        raise RuntimeError("缺乏可辨识的静态几何")


if __name__ == "__main__":
    main(*sys.argv[1:])
