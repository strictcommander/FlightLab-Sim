"""只从四路视频的图像与自带时钟建立索引、冻结分区和静态背景。"""
import csv
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def workers():
    return min(len(os.sched_getaffinity(0)), int(os.environ.get("THREAD_LIMIT", "1")))


def write_json(path, payload):
    with Path(path).open("x", encoding="utf-8") as fp:
        json.dump(payload, fp, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def manifest():
    return json.loads(Path(os.environ.get("SPLIT", "/split/manifest.json")).read_text())


def image(c, i, meta=None):
    d = manifest() if meta is None else meta
    # 直接运行命令时也按冻结分区拒绝交叉读取图像。
    phase = os.environ["PHASE"]
    if phase == "bg" and i not in d["background"]:
        raise PermissionError("背景阶段不能读取此帧")
    if phase == "train" and (c >= d["blind"] or i not in d["train"]):
        raise PermissionError("禁止建图时读取留出图像")
    if phase == "reserved" and c != d["blind"] and i in d["train"]:
        raise PermissionError("留出提取阶段不能读取训练图")
    if phase not in ("train", "bg", "full", "reserved", "eval", "test"):
        raise PermissionError("不接受未声明的数据分区")
    entry = d["streams"][c]
    path = Path(os.environ.get("RAW", "/raw"))/entry["id"]/entry["files"][i]
    g = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if g is None:
        raise IOError(f"原片未挂载或无法解码 {path}")
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    if g.ndim != 2 or g.dtype != np.uint8:
        raise ValueError("只接受灰度或彩色 8 位原片")
    return g


def index(root, out, hold_camera=3):
    items = sorted(root.iterdir())
    if len(items) != 4 or not all(p.is_dir() and not p.is_symlink() for p in items):
        raise ValueError("需要四个独立视频帧目录")
    if hold_camera not in range(4):
        raise ValueError("留机序号须在 0 到 3 之间")
    # 将指定的原始流放在留机位。其余三路保持排序，文件名和像素均不改变。
    items.append(items.pop(hold_camera))
    maps = []
    missing = []
    for p in items:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", p.name):
            raise ValueError("相机目录名不合法")
        if (p/"frames.csv").is_symlink():
            raise ValueError("采集清单不能指向外部")
        absent = []
        seen = set()
        names = set()
        with (p/"frames.csv").open(encoding="utf-8-sig") as fp:
            files = {}
            for row in csv.DictReader(fp):
                name = row["file"]
                if not re.fullmatch(r"[A-Za-z0-9_-]+\.(?:bmp|png|jpe?g)", name, re.I):
                    raise ValueError("帧路径不合法")
                j = int(row["index"])
                if (p/name).is_symlink() or j in seen or name in names:
                    raise ValueError("存在外部文件、重复帧号或重复文件")
                seen.add(j)
                names.add(name)
                if not (p/name).is_file():
                    absent.append(j)
                    continue
                files[j] = (name, int(row["timestamp"]))
        if not files:
            raise ValueError("找不到原始帧")
        maps.append(files)
        missing.append(absent)
    ids = sorted(set.intersection(*(set(m) for m in maps)))
    if len(ids) < 16:
        raise ValueError("公共时序太短")
    # 划分只依赖时间顺序，不读取任何画面。留机只允许在独立的背景时段提供场景标定。
    n = len(ids)
    # 按全段长度等分，每段独立保留居中的连续十分之一，整个窗口完全不参与运动建图。
    hold = []
    windows = []
    for part in np.array_split(np.arange(n), min(10, n // 10)):
        width = max(1, len(part) // 10)
        start = (len(part) - width) // 2
        block = part[start:start + width].tolist()
        windows.append(block)
        hold.extend(block)
    allowed = np.setdiff1d(np.arange(n), hold)
    bg = allowed[np.linspace(0, len(allowed)-1, min(41, max(len(allowed)//8, 3)), dtype=int)].tolist()
    train = sorted(set(range(n))-set(hold)-set(bg))
    streams = []
    for p,m,absent in zip(items, maps, missing, strict=True):
        times = [m[i][1] for i in ids]
        if min(np.diff(times)) <= 0:
            raise ValueError("采集时间非递增")
        streams.append(dict(id=p.name, files=[m[i][0] for i in ids], ticks=times,
                            missing_from_disk=absent, unmatched=sorted(set(m)-set(ids))))
    meta = dict(frames=ids, streams=streams, background=bg, train=train, test=hold,
                windows=windows, blind=3, time_unit="ns", input="decoded_frames")
    out.mkdir(exist_ok=False)
    write_json(out/"manifest.json",meta)
    with (out/"bg.list").open("x") as b,(out/"train.list").open("x") as t:
        for c,m in enumerate(streams):
            for i in bg:
                print(m["id"],"show",m["files"][i],file=b)
            if c == meta["blind"]:
                continue
            print(m["id"],"dir","_",file=t)
            for i in bg+hold:
                print(m["id"],"block",m["files"][i],file=t)
    print("四路原片公共时刻", n, "训练",len(train),"独立背景",len(bg),"留帧",len(hold),"留机",streams[-1]["id"])
    print("时钟中位间隔", [float(np.median(np.diff(c["ticks"]))) for c in streams])


def background(c,meta,out):
    seq = meta["background"]
    imgs = np.stack([image(c,i,meta) for i in seq])
    h,w = imgs.shape[1:]
    bg = np.empty((h,w),np.uint8)
    noise = np.empty_like(bg)
    # 逐带求时间中位数与中位绝对偏差，不将高反差运动目标当成固定模板。
    for start in range(0,h,64):
        q = imgs[:,start:start+64]
        mid = np.median(q,axis=0).astype(np.uint8)
        mad = np.median(np.abs(q.astype(np.int16)-mid),axis=0)
        bg[start:start+64] = mid
        noise[start:start+64] = np.rint(1.4826*mad).astype(np.uint8)
    for key,a in (("bg",bg),("sigma",noise)):
        if not cv2.imwrite(str(out/f"{key}{c}.png"),a,[cv2.IMWRITE_PNG_COMPRESSION,1]):
            raise IOError("背景写入失败")
    print("静态背景",c,h,w,"时间噪声分位数",np.percentile(noise,[25,50,90,99]).tolist(),flush=True)


if __name__ == "__main__":
    from datetime import datetime
    print(datetime.now().isoformat(),os.getpid(),workers(),flush=True)
    out = Path(os.environ.get("OUTPUT","/out"))
    if sys.argv[1]=="init":
        if len(sys.argv) not in (2,3):
            raise ValueError("采集入口只接受一个留机序号")
        index(Path(os.environ.get("RAW","/raw")),out/"split",int(sys.argv[2]) if len(sys.argv)==3 else 3)
    elif sys.argv[1]=="bg":
        m=manifest()
        with ThreadPoolExecutor(max_workers=min(4,workers())) as ex:
            list(ex.map(lambda c:background(c,m,out), range(4)))
    else:
        raise ValueError("未知任务")
