"""将四路视频无损导出为灰度帧序列，保存每帧解码器读到的呈现时间。"""
import csv
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2

from clips import workers, write_json


def convert(source, destination):
    destination.mkdir()
    stream = cv2.VideoCapture(str(source))
    try:
        if not stream.isOpened():
            raise OSError("无法打开视频 " + source.name)
        backend = stream.getBackendName()
        count = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        last = None
        first = None
        shape = None
        with (destination / "frames.csv").open("x", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["index", "timestamp", "file"])
            index = 0
            while True:
                ok, frame = stream.read()
                if not ok:
                    break
                pts = stream.get(cv2.CAP_PROP_POS_MSEC)
                if not math.isfinite(pts):
                    raise ValueError("缺少可读视频时钟")
                ns = round(pts * 1e6)
                if last is not None and ns <= last:
                    raise ValueError("视频没有单调递增的呈现时间")
                if frame.ndim == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if index == 0:
                    shape = frame.shape
                    first = ns
                if frame.ndim != 2 or frame.dtype.name != "uint8" or frame.shape != shape:
                    raise ValueError("视频须解码为固定分辨率的八位图像")
                name = f"f{index:09d}.png"
                if not cv2.imwrite(str(destination / name), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError("写入帧失败")
                writer.writerow([index, ns, name])
                last = ns
                index += 1
        if index < 16 or (count > 0 and count != index):
            raise ValueError(f"解码帧数不足或与容器清单不一致，预告 {count}，实得 {index}")
        return dict(id=destination.name, video=source.name, backend=backend, height=shape[0],
                    width=shape[1], frames=index, first_ns=first, last_ns=last)
    finally:
        stream.release()


def decode(root, out):
    files = sorted(root.iterdir())
    if len(files) != 4 or not all(p.is_file() and not p.is_symlink() for p in files):
        raise ValueError("视频目录内须仅有四个常规文件")
    dest = out / "frames"
    dest.mkdir()
    with ThreadPoolExecutor(max_workers=min(4, workers())) as pool:
        reports = list(pool.map(convert, files, [dest / f"cam{i}" for i in range(4)]))
    write_json(out / "video_sources.json", dict(streams=reports, unit="ns", timing="decoder presentation time"))
    print("四路解码帧数", [r["frames"] for r in reports])


if __name__ == "__main__":
    decode(Path(sys.argv[1]), Path(os.environ.get("OUTPUT", "/out")))
