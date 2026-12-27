"""核对单次四机运行的分区、实际命令和队列记录，并分别汇总用时和资源。"""
from argparse import ArgumentParser
import csv
from datetime import datetime
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import re


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(file):
    if not file.is_file() or file.is_symlink():
        raise ValueError(f"缺记录或路径被重定向 {file.name}")
    return json.loads(file.read_text("utf-8-sig"))


def natural(x):
    return type(x) is int and x >= 0


def number(x):
    return type(x) in (float, int) and isfinite(x) and x >= 0


def partition(meta, manifest, evidence):
    """用完整清单的索引重建每路允许读取的文件集合，逐项核对。"""
    m = manifest
    ids = m["frames"]
    n = len(ids)
    require(n and all(type(i) is int for i in ids) and sorted(set(ids)) == ids, "帧编号不严格递增")
    bg, train, test = [m[k] for k in ("background", "train", "test")]
    require(all(g and all(natural(i) for i in g) and g == sorted(g) for g in (bg, train, test))
            and sorted(bg + train + test) == list(range(n)), "背景、建图及留段未严格分开")
    require([i for window in m["windows"] for i in window] == test, "留段范围不符")
    require(m["time_unit"] == "ns" and m["blind"] == 3 and m["input"] == "decoded_frames", "帧解释不同")
    streams = m["streams"]
    cams = [s["id"] for s in streams]
    blind = meta["hold_camera"]
    require(len(set(cams)) == len(cams) == 4 and natural(blind) and blind < 4, "摄像机数量或留机编号")
    order = sorted(cams)
    order.append(order.pop(blind))
    require(order == cams, "留出机位与原序号不符")
    background, blocked, allowed = [], [], []
    for c, s in enumerate(streams):
        files, ticks, name = s["files"], s["ticks"], s["id"]
        require(re.fullmatch("[A-Za-z0-9_-]+", name) and len(files) == len(set(files)) == n
                and all(PurePosixPath(v).name == v and "\\" not in v for v in files), "帧文件歧义")
        require(len(ticks) == n and all(type(x) is int for x in ticks)
                and all(a < b for a, b in zip(ticks, ticks[1:])), "时间戳缺失或次序错误")
        background.extend([[name, "show", files[i]] for i in bg])
        if c != m["blind"]:
            blocked.append([name, "dir", "_"])
            blocked.extend([[name, "block", files[i]] for i in bg + test])
        allowed.extend([[str(c), str(i), name, files[i]] for i in train])
    require(background == evidence["bg"], "静态背景许可不符")
    require(blocked == evidence["train"], "三机建图的机位或遮蔽帧不符")
    run_fold = meta["through"] is None
    if run_fold:
        require(allowed == evidence["allowed"], "四机留段的原片许可不符")
        sub = evidence["fold"]
        require(sub["scope"] == "four_camera_training_times" and sub["source_indices"] == train
                and sub["frames"] == [ids[i] for i in train] and sub["train"] == list(range(len(train)))
                and all(sub[k] == [] for k in ("test", "background", "windows")), "留段索引串入其他帧")
        require(len(sub["streams"]) == 4, "留段机位不全")
        for a, b in zip(sub["streams"], streams):
            require(a["id"] == b["id"] and all(a[k] == [b[k][i] for i in train]
                    for k in ("files", "ticks")), "留段文件或时钟不同")
    else:
        require(meta["through"] == "crossview" and not {"allowed", "fold"}.intersection(evidence),
                "轮换留机中出现四机留段记录")
    return dict(held=cams[-1], ordered=cams, frames=n, background=len(bg), training=len(train),
                held_times=len(test), windows=len(m["windows"]), background_files=len(background),
                train_files=len(train)*3, fold_files=len(allowed) if run_fold else None,
                missing_files=[len(s["missing_from_disk"]) for s in streams],
                unmatched=[len(s["unmatched"]) for s in streams])


def protocol(meta, plan, run):
    """封存命令是默认留出第四机的完整流程。轮换只改变首步的参数和结束位置。"""
    experiment = meta["experiment"]
    cam = meta["hold_camera"]
    rules = plan["protocol"]
    require(plan["formal"] is True and plan["batch"] == meta["batch"] and plan["version"] == meta["version"]
            and plan["batch"]+"_solve_"+experiment == meta["label"], "封存编号或版本不同")
    if experiment == f"real_cam{cam}":
        require(cam in rules["real_camera"], "未登记的实拍机位")
        until = None if cam == rules["real_full_and_time"] else rules["other_real_through"]
    else:
        require(experiment in rules["synthetic_held"] and cam == rules["synthetic_camera"], "未登记的合成试验")
        until = None
    require(meta["through"] == until, "结束步骤不同")
    commands, steps = plan["commands"], plan["steps"]
    require(len(set(steps)) == len(steps) and [x["name"] for x in commands] == steps, "命令目录与流程不一致")
    size = steps.index(until)+1 if until else len(steps)
    require(len(run) == size, "运行步骤数不同")
    for j, (row, ref) in enumerate(zip(run, commands)):
        args = list(ref["args"])
        if j == 0 and cam != 3:
            require(args == ["clips.py", "init"], "首个命令无法绑定留机编号")
            args.append(str(cam))
        require((row["name"], row["phase"], row["cpu_limit"], row["memory_mib"], row["command"])
                == (ref["name"], ref["phase"], ref["cpu"], ref["memory"], args),
                f"封存命令或资源请求不同 {j+1} {ref['name']}")
    return size


def schedule(tag, events, moves, use, begin, wall):
    """排队、让核和换核都是实际调度事件。换核前后的核号可以不同。"""
    require([x["event"] for x in events] == ["queue", "start", "exit"], "入队、启动或退出缺失 "+tag)
    queue, start, end = events
    seq = sorted(events + moves, key=lambda x:x["elapsed"])
    require(seq[0] == queue and seq[-1] == end and moves == [v for v in seq if v in moves],
            "队列外的调度事件 "+tag)
    require(all(number(x["elapsed"]) and x["gpu"] == 0 for x in seq), "调度计时有误或使用了显卡 "+tag)
    timestamps = [datetime.fromisoformat(v["clock"]) for v in seq]
    require(begin <= timestamps[0] and all(a <= b for a, b in zip(timestamps, timestamps[1:])),
            "调度事件次序异常 "+tag)
    require(not queue["core"] and queue["elapsed"] <= start["elapsed"] < end["elapsed"] <= wall,
            "队列时间范围错误 "+tag)
    require(0 < use["seconds"] <= end["elapsed"]-start["elapsed"], "进程时长超出调度时段 "+tag)
    current = None
    pause_start = None
    allocated, paused = [], []
    seen_start = False
    for event in seq[1:-1]:
        kind, mask = event["event"], event["core"]
        if kind == "wait":
            require(not seen_start and not mask, "排队时已有任务 "+tag)
            continue
        if kind == "yield":
            require(current is not None and not mask, "无核心可让出 "+tag)
            pause_start = event["elapsed"]
            current = None
            continue
        require(len(mask) == 1 and natural(mask[0]), "分配核心数不同 "+tag)
        if kind == "start":
            require(not seen_start, "重复启动 "+tag)
            seen_start = True
        elif kind == "resume":
            require(pause_start is not None and current is None, "未暂停却恢复 "+tag)
            paused.append(event["elapsed"]-pause_start)
            pause_start = None
        elif kind == "relocate":
            require(current is not None and current != mask[0], "换核状态不符 "+tag)
        else:
            raise ValueError("未知调度事件 "+tag)
        current = mask[0]
        allocated.append(current)
    require(seen_start and pause_start is None and end["core"] == [current], "退出时核号与最后分配不符 "+tag)
    require(len(use["allowed_cores"]) == 1 and use["allowed_cores"][0] in allocated,
            "进程记录的核不在分配历史内 "+tag)
    delayed = sum(paused)
    net = end["elapsed"]-start["elapsed"]-delayed
    require(net > 0, "没有有效占核时段 "+tag)
    return dict(cores=">".join(str(c) for c in allocated), pauses=len(paused),
                relocations=sum(x["event"] == "relocate" for x in moves),
                queue_s=start["elapsed"]-queue["elapsed"], pause_s=delayed, assigned_s=net), timestamps[-1]


def resources(meta, run, stages, changes):
    tags = [r["phase"]+"/"+r["name"] for r in run]
    require(tags and len(tags) == len(set(tags)) and list(stages) == list(changes) == tags, "执行顺序或阶段数不同")
    require(meta["limit"] == 1, "该批应逐步使用单核")
    rows = []
    last_exit = None
    for r, tag in zip(run, tags):
        e = stages[tag]
        use = e["usage"]
        events = e["events"]
        require(e["args"] == r["command"] and len(e["args"]) > 0
                and use["stage"] == e["args"][0] and r["output"] == "/"+tag+"/out", "实际命令或输出位置不同 "+tag)
        # 留段使用独立目录和缩短后的输入，求解程序在该子集内使用全机位模式。
        phase = "full" if r["phase"] == "fold" else r["phase"]
        require(use["phase"] == phase, "进程模式不同 "+tag)
        require(e["cpu"] == 1 and e["cpu"] <= r["cpu_limit"] and natural(e["memory"]) and e["memory"] > 0,
                "调度申请有误 "+tag)
        begin = datetime.fromisoformat(r["started"])
        require(last_exit is None or last_exit <= begin, "两个阶段重叠 "+tag)
        wall, active = r["seconds"], use["seconds"]
        require(number(wall) and number(active), "阶段用时错误 "+tag)
        time_row, last_exit = schedule(tag, events, changes[tag], use, begin, wall)
        parent, child = use["main"], use["children"]
        require(all(natural(p["peak_rss_kib"]) and number(p["user_s"]) and number(p["system_s"])
                    for p in (parent, child)), "资源字段无效 "+tag)
        cpu_time = sum(p["user_s"] + p["system_s"] for p in (parent, child))
        rows.append(dict(order=len(rows)+1, phase=r["phase"], name=r["name"], job=r["command"][0],
                         start=r["started"], **time_row, wall_s=wall, process_s=active, cpu_s=cpu_time,
                         memory_request_mib=e["memory"], main_peak_kib=parent["peak_rss_kib"],
                         largest_child_kib=child["peak_rss_kib"]))
    keys = ("wall_s", "queue_s", "pause_s", "assigned_s", "process_s", "cpu_s", "pauses", "relocations")
    total = {k: sum(r[k] for r in rows) for k in keys}
    total["other_s"] = total["wall_s"]-total["queue_s"]-total["pause_s"]-total["assigned_s"]
    for k in ("main_peak_kib", "largest_child_kib", "memory_request_mib"):
        total[k] = max(r[k] for r in rows)
    total["longest_process"] = max(rows, key=lambda r:r["process_s"])["name"]
    return total, rows


def inspect(root, plan=None):
    p = root/"运行"
    meta, manifest, run, ev = [read(p/(s+".json")) for s in ("input", "manifest", "run", "执行记录")]
    batch = read(root/"服务器清单.json")
    require(ev["schema"] == "stage-record-1" and ev["stamp"] == batch["stamp"] and ev["job"] == meta["label"],
            "执行记录不属于该运行")
    require(("batch" in meta) == (plan is not None), "正式运行必须与本批封存规则一起核验，开发运行不适用")
    schedules = partition(meta, manifest, ev)
    stages = run["stages"]
    if plan is not None:
        protocol(meta, plan, stages)
    shifts = read(p/"调度增量.json")
    require(shifts["schema"] == "guard-transitions-1" and
            (shifts["stamp"], shifts["job"]) == (ev["stamp"], ev["job"]), "调度记录属于其他运行")
    total, rows = resources(meta, stages, ev["stages"], shifts["changes"])
    return dict(job=meta["label"], stage_count=len(rows), sealed=plan is not None, batch=meta.get("batch"),
                split=schedules, times=total,
                scope="比对输入清单和允许挂载的帧、实际命令、单核分配与计时记录。未逐条跟踪系统调用。",
                timing="阶段总时长按各步相加。初次排队、暂停让核、实际占核及其余开销分列，直接换核只计次数。"
                       "进程经过时间含暂停。CPU 秒为主进程及其已等待子进程用量，单列统计。",
                memory="各阶段主进程和已等待子进程的常驻内存峰值分别取最大值，不能相加。预留内存单列。"), rows


def export(root, plan_file=None):
    summary, rows = inspect(root, read(plan_file) if plan_file is not None else None)
    p = root/"运行"
    out = [p/"分步资源.csv", p/"流程复核.json"]
    require(not any(x.is_symlink() or x.exists() for x in out), "有旧报告，禁止覆盖")
    payload = json.dumps(summary, allow_nan=False, ensure_ascii=False, indent=2)
    with out[0].open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with out[1].open("x", encoding="utf8") as fp:
        fp.write(payload)
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    print(export(args.root, args.plan)["stage_count"])
