"""仅用四机的训练时刻重建，用从未进入拟合的同时刻四路影像检验。"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from clips import manifest, write_json
from grow import load_map
from validation import (dictionary, held_detections, locate_hold, score, quality,
                        one_outline, contour_report)


def validate_indices(m):
    n = len(m["frames"])
    parts = [m[key] for key in ("train", "test", "background")]
    if (len(m["streams"]) != 4 or m["blind"] != 3 or
            any(not p or p != sorted(set(p)) for p in parts) or
            sorted(sum(parts, [])) != list(range(n))):
        raise ValueError("原始分区有重复、遗漏或次序错误")
    if any(len(s["ticks"]) != n or len(s["files"]) != n for s in m["streams"]):
        raise ValueError("原片与时间元数据不同步")


def reduce_manifest(m):
    validate_indices(m)
    keep = m["train"]
    sub = dict(m, frames=[m["frames"][i] for i in keep],
               train=list(range(len(keep))), source_indices=keep, test=[], background=[],
               scope="four_camera_training_times", windows=[])
    sub["streams"] = [dict(s, **{k: [s[k][i] for i in keep] for k in ("files", "ticks")})
                      for s in m["streams"]]
    return sub


def allowed(out):
    # 供受控运行器逐文件只读挂载。排除留时原图及其匿名特征。
    m = manifest()
    validate_indices(m)
    with (out / "allowed.list").open("x", encoding="utf-8") as f:
        for c, stream in enumerate(m["streams"]):
            for i in m["train"]:
                name = stream["files"][i]
                if (Path(name).name != name or Path(stream["id"]).name != stream["id"]
                        or any(ch.isspace() for ch in name + stream["id"])):
                    raise ValueError("输入路径含歧义")
                print(c, i, stream["id"], name, file=f)
    print("可挂载的原片", len(m["train"]) * len(m["streams"]))


def prepare(texture, dark, isolated, out):
    # 只改变连续的内部下标，原始帧号和采集时钟逐行保留。
    m = manifest()
    sub = reduce_manifest(m)
    for kind, src in (("texture", texture), ("dark", dark)):
        dest = out / kind
        dest.mkdir()
        for k, i in enumerate(sub["source_indices"]):
            for c in range(len(sub["streams"])):
                root = Path(src) if c != m["blind"] else Path(isolated) / kind
                file = root / f"{c}_{i}.npz"
                if not file.is_file() or file.is_symlink() or file.stat().st_size == 0:
                    raise FileNotFoundError(file)
                (dest / f"{c}_{k}.npz").symlink_to(file.absolute())
    write_json(out / "manifest.json", sub)
    print("四机留时训练", len(sub["frames"]), "独立留时", len(m["test"]))


def check(path, identity, mesh, bank, isolated, background, out):
    started = time.monotonic()
    m = manifest()
    folder = Path(bank)
    sub = json.loads((folder / "manifest.json").read_text())
    if sub != reduce_manifest(m):
        raise ValueError("训练时序与封存分区不符")
    rig, xyz, poses, q, _, _ = load_map(path)
    valid = set(range(len(sub["frames"])))
    cams = list(range(len(m["streams"])))
    if not set(poses) <= valid or not set(q[:, 0]) <= set(poses) or set(q[:, 1]) != set(cams):
        raise ValueError("四机时间隔离或覆盖不成立")
    with np.load(identity, allow_pickle=False) as data:
        supported = data["confirmed"]
    with np.load(mesh, allow_pickle=False) as data:
        vertices, faces = data["vertices"], data["faces"]
    if len(xyz) != len(supported):
        raise ValueError("身份表与点云不对应")
    index = dictionary(q, folder / "texture", folder / "dark")
    times = m["test"]
    keys = [(c, i) for i in times for c in cams]
    det, match = held_detections(index, isolated, keys, out)
    # 第一组严格分开定位用编号与打分用编号。第二组连待测相机当帧影像也不参与定位。
    time_rows, held_rows, masks, solved, predicted = [], [], [], [], []
    independent_poses = {}
    for i in times:
        pose, seeds = locate_hold(rig, xyz, det, match, cams, i)
        if pose is not None:
            solved.append(i)
            time_rows.append(score(rig, xyz, pose, det, match, cams, i, "time", supported, set()))
        for c in cams:
            if pose is None:
                masks.append(dict(c=c, i=i, status="missing_pose"))
            else:
                masks.append(one_outline(m, background, c, i, det[c, i], seeds[c],
                                         rig, vertices, faces, pose))
            others = [k for k in cams if k != c]
            independent, _ = locate_hold(rig, xyz, det, match, others, i)
            if independent is None:
                continue
            predicted.append((i, c))
            independent_poses[c, i] = independent
            ids = {j for k in others for j, _ in match[k, i]}
            repeated = {(i, k) for j, k in match[c, i] if j in ids}
            held_rows.append(score(rig, xyz, independent, det, match, [c], i,
                                   "camera", supported, repeated))
        if len(masks) % 40 == 0:
            print("已检查留帧图像", len(masks), "/", len(keys), "成功定位", len(solved))
    rows = np.vstack(time_rows) if time_rows else np.empty((0, 14))
    extra = np.vstack(held_rows) if held_rows else np.empty((0, 14))
    columns = ("index camera id raw_detection projection_x projection_y measured_x "
               "measured_y radius distance inside supported repeated front").split()
    np.savez(out / "fourfold.npz", time=rows, excluded_view=extra, columns=columns,
             solved=np.asarray(solved, int), predicted=np.asarray(predicted, int).reshape(-1, 2))
    report = dict(training_times=len(valid), training_located=len(poses), input_images=len(keys),
                  held_times=len(times), located=len(solved), time=quality(rows),
                  contour=contour_report(masks), predictions=len(predicted), excluded_view=quality(extra),
                  per_camera=[dict(c=c, predicted=sum(cc == c for _, cc in predicted),
                                   time=quality(rows[rows[:, 1] == c]),
                                   excluded_view=quality(extra[extra[:, 1] == c])) for c in cams],
                  interpretation="留时用另外三分之二的编号定位。单机外推还排除待测机当帧。重复只表示多路同号。外观错配计入误差。",
                  seconds=time.monotonic() - started)
    from geometry_support import inspect
    inspect(rig, xyz, supported, independent_poses, det, times, cams, background, out)
    write_json(out / "fourfold.json", report)
    write_json(out / "contours.json", masks)
    print("留时定位", len(solved), "/", len(times), "单机外推", len(predicted), "/", len(keys))
    print("留时全部指认", report["time"]["appearance_all"])
    print("单机全部指认", report["excluded_view"]["appearance_all"])


if __name__ == "__main__":
    target = Path(os.environ.get("OUTPUT", "/out"))
    mode = (os.environ["PHASE"], sys.argv[1])
    if mode == ("train", "allow"):
        allowed(target)
    elif mode == ("full", "prepare"):
        prepare(*sys.argv[2:], target)
    elif mode == ("eval", "check"):
        check(*sys.argv[2:], target)
    else:
        raise PermissionError("四机留时阶段错误")
