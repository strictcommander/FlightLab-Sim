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
    # 先排除负索引和布尔索引，否则 -1 会指向本应留出的最后一路或最后一帧。
    for index, size in ((c, len(d["streams"])), (i, len(d["frames"]))):
        if (isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
                or not 0 <= index < size):
            raise ValueError("相机和时刻必须是采集范围内的非负整数")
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


def schedule(n, windows, bg, lag=2, min_queries=8):
    """仅按时序分配样本。所有候选时差使用同一批中心帧。"""
    tokens = sorted([(block[0], len(block), "test") for block in windows]
                    + [(i, 1, "background") for i in bg])
    if n < sum(w for _,w,_ in tokens)+2*lag+min_queries:
        raise ValueError("采集总长度不足以同时保留背景、连续留帧和整帧同步证据")

    def count(places):
        blocked = {i for start,(_,width,_) in zip(places,tokens,strict=True)
                   for i in range(start,start+width)}
        return sum(all(i not in blocked for i in range(c-lag,c+lag+1))
                   for c in range(lag,n-lag))
    # 目标为各保留帧相对等时间隔分区的索引位移平方和。
    # 若等间隔方案本身可行，零代价已达到全局下界。
    base = tuple(t[0] for t in tokens)
    raw_windows = count(base)
    if raw_windows >= min_queries:
        best_cost, places = 0, base
    else:
        # 状态是已放的块数、末尾连续训练帧数和已满足查询数。
        # 末尾超过 2*lag 和证据数超过下界后，后续代价与确切个数无关。
        prefix = [0]
        for _,width,_ in tokens:
            prefix.append(prefix[-1]+width)
        at = [dict() for _ in range(n+1)]
        at[0][(0,0,0)] = (0,())
        def push(idx,key,pair):
            old = at[idx].get(key)
            if old is None or pair < old:
                at[idx][key] = pair
        for i in range(n):
            for (j,run,hits),(cost,taken) in at[i].items():
                remaining = prefix[-1]-prefix[j]
                if i+remaining<n:
                    hit = int(run==2*lag)
                    key = (j,min(2*lag,run+1),min(min_queries,hits+hit))
                    push(i+1,key,(cost,taken))
                if j<len(tokens) and i+remaining<=n:
                    center,width,_ = tokens[j]
                    push(i+width,(j+1,0,hits),(cost+width*(i-center)**2,taken+(i,)))
            at[i].clear()
        feasible = [p for (j,run,hits),p in at[n].items() if j==len(tokens) and hits==min_queries]
        if not feasible:
            raise ValueError("时间隔离与同步观测的约束不可同时满足")
        best_cost, places = min(feasible)
    tests,back=[],[]
    for pos,(_,width,kind) in zip(places,tokens,strict=True):
        if kind=="test":
            tests.append(list(range(pos,pos+width)))
        else:
            back.append(pos)
    if len(back)!=len(bg) or [len(x) for x in tests]!=[len(x) for x in windows] or count(places)<min_queries:
        raise RuntimeError("分区约束复验失败")
    return tests, back, dict(lag=lag, minimum_centers=min_queries, original_centers=raw_windows,
                             actual_centers=count(places), shift_cost=best_cost,
                             method="minimum squared frame-index displacement")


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
    windows,bg,spec=schedule(n,windows,bg)
    hold=[i for block in windows for i in block]
    train = sorted(set(range(n))-set(hold)-set(bg))
    streams = []
    for p,m,absent in zip(items, maps, missing, strict=True):
        times = [m[i][1] for i in ids]
        if min(np.diff(times)) <= 0:
            raise ValueError("采集时间非递增")
        streams.append(dict(id=p.name, files=[m[i][0] for i in ids], ticks=times,
                            missing_from_disk=absent, unmatched=sorted(set(m)-set(ids))))
    meta = dict(frames=ids, streams=streams, background=bg, train=train, test=hold,
                windows=windows, schedule=spec, blind=3, time_unit="ns", input="decoded_frames")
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


def background_support(images, bg):
    """仅在多数预留采样时刻与同一背景亮度相容时允许背景排斥。"""
    from statistics import NormalDist
    from observations import _photometry, _Q

    if (len(images) < 3 or bg.ndim != 2 or bg.dtype != np.uint8 or not bg.size
            or any(g.shape != bg.shape or g.dtype != np.uint8 for g in images)):
        raise ValueError("背景检验需要至少三个同尺寸的灰度时刻")
    n = len(images)
    # 各时刻先独立补偿整幅亮度。用全图差值的稳健尺度，不能用待判像素
    # 自己随时间的散布作为噪声，否则运动越大，越容易被判为静止。
    normal = NormalDist()
    limit = normal.inv_cdf(1 - .01/(2*n))
    hits = np.zeros_like(bg, dtype=np.int32)
    scales = []
    step = max(1, int(np.sqrt(bg.size / 65536)))
    for g in images:
        lut = _photometry(g, bg, _Q)
        residual = cv2.LUT(bg, lut)
        np.subtract(g, residual, out=residual)
        sample = residual[::step, ::step]
        scale = max(_Q, float(np.median(np.abs(sample))) / normal.inv_cdf(.75))
        scales.append(scale)
        np.abs(residual, out=residual)
        hits += residual <= limit * scale
    # 不能根据静止的统计相容性推断物理身份。遮挡物长期静止时仍不可区分。
    support = hits > n//2
    report = dict(samples=n, required=n//2+1, threshold=limit, noise=scales,
                  supported=int(support.sum()), total=int(bg.size),
                  counts=np.bincount(hits.ravel(), minlength=n+1).tolist())
    return support, report


def read_support(root, c, shape):
    """读取同一背景分区的静止支持，不把缺失视为静止。"""
    raw = cv2.imread(str(Path(root)/f"support{c}.png"), cv2.IMREAD_UNCHANGED)
    if (raw is None or raw.shape != shape or raw.dtype != np.uint8
            or np.any((raw != 0) & (raw != 255))):
        raise ValueError("缺失或错误的静止背景支持图")
    return raw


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
    stable, report = background_support(imgs, bg)
    write_json(out/f"support{c}.json", report)
    print("背景一致像素", c, report["supported"], "/", report["total"], flush=True)
    for key,a in (("bg",bg),("sigma",noise),("support",stable.astype(np.uint8)*255)):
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
