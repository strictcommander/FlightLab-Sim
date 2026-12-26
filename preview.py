"""离线原图对照，仅从两份公开采集包提取相机和图像。"""
import base64
import json
from pathlib import Path
import re


def read_public(folder, schema):
    if folder.name != "public" or folder.is_symlink():
        raise ValueError("请选择场景下独立的 public 目录")

    def checked(name):
        path = folder / name
        if not path.is_file() or path.resolve() != folder.resolve() / name:
            raise ValueError("公开包有链接或缺少文件")
        return path

    info = json.loads(checked("calibration.json").read_text(encoding="utf-8"))
    if info["schema"] != schema:
        raise ValueError("采集包版本不一致")
    shots = {}
    for c in info["cameras"]:
        cid = c["camera_id"]
        if cid in shots or not re.fullmatch(r"[A-Za-z0-9_-]+", cid):
            raise ValueError("相机编号无效")
        shots[cid] = dict(id=cid, width=c["width"], height=c["height"],
                          exposure=[c["exposure_ns"]], frames=[])
    with checked("frames.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            cid, fid = row["camera_id"], row["frame_id"]
            frames = shots[cid]["frames"]
            name = None if row["dropped"] else f"images/{cid}/{fid:06d}.png"
            if fid != len(frames) or row["image"] != name:
                raise ValueError("采集顺序或路径异常")
            png = None if name is None else base64.b64encode(checked(name).read_bytes()).decode("ascii")
            frames.append(dict(ns=str(row["timestamp_ns"]), png=[png]))
    sizes = {len(c["frames"]) for c in shots.values()}
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError("采集包缺少时刻")
    return shots


def compare(clean, perturbed, target, schema):
    first, second = (read_public(p, schema) for p in (clean, perturbed))
    if first.keys() != second.keys():
        raise ValueError("机位不同")
    for cid, a in first.items():
        b = second[cid]
        if (a["width"], a["height"]) != (b["width"], b["height"]):
            raise ValueError("分辨率不同")
        a["exposure"] += b["exposure"]
        for l, r in zip(a["frames"], b["frames"], strict=True):
            if l["ns"] != r["ns"]:
                raise ValueError("名义曝光时刻不同")
            l["png"] += r["png"]
    text = json.dumps(list(first.values()), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    source = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    with target.open("x", encoding="utf-8") as out:
        out.write(source.replace("__PUBLIC_FRAMES__", text))
