"""在独立背景上求相机，再只用静态特征重定位被留出的相机。"""
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from clips import manifest, workers
from rig import calibrate
from update_rig import update


def main(bgdir, *other):
    out = Path(os.environ.get("OUTPUT", "/out"))
    cv2.setNumThreads(workers())
    images = [cv2.imread(str(Path(bgdir) / f"bg{i}.png"), cv2.IMREAD_GRAYSCALE)
              for i in range(len(manifest()["streams"]))]
    if any(frame is None for frame in images):
        raise ValueError("静态背景不完整")
    if not other:
        report = calibrate(images, out / "rig", mode="affine", reserve_last=True)
    else:
        fixed, base = other
        report = update(Path(fixed), Path(base), out, images=images)
    print(report["status"], report.get("reason"), report["elapsed_seconds"], flush=True)
    if report["status"] != "ok":
        raise RuntimeError("缺乏可辨识的静态几何")
    if other:
        with np.load(out / "rig.npz", allow_pickle=False) as new, np.load(fixed, allow_pickle=False) as old:
            for key in ("K", "dist", "R", "t"):
                if not np.array_equal(new[key][:-1], old[key][:-1]):
                    raise ValueError("背景重定位改变了建图相机")
        print("静态留出", report["held"]["all_reprojection_px"])


if __name__ == "__main__":
    main(*sys.argv[1:])
