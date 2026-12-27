"""汇总相机整段留出与时段留出的冻结残差，保留无解时刻和各个分母。"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np


COLUMNS = ("index camera id raw_detection projection_x projection_y measured_x measured_y "
           "radius distance inside supported repeated front").split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_csv(path, records, keys=None):
    with path.open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=keys or list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def values(e):
    if not len(e):
        return {k: None for k in ("mean", "p50", "p90", "p95", "p99", "maximum", "rms")}
    a = np.asarray(e, dtype=np.float64)
    qs = np.percentile(a, [50, 90, 95, 99, 100])
    return dict(mean=float(a.mean()), p50=float(qs[0]), p90=float(qs[1]), p95=float(qs[2]),
                p99=float(qs[3]), maximum=float(qs[4]), rms=float(np.sqrt(np.mean(a**2))))


def verified(table, times, views):
    require(table.ndim == 2 and table.shape[1] == len(COLUMNS), "行宽不符")
    require(np.all(np.isfinite(table)), "含非有限残差，不能静默丢弃")
    require(np.all(np.isin(table[:, 0], times)) and np.all(np.isin(table[:, 1], views)), "交叉验证分区有泄漏")
    require(np.all(table[:, :4] == np.floor(table[:, :4])) and np.all(table[:, :4] >= 0), "点号或索引错误")
    require(np.all(np.isin(table[:, 10:], (0, 1))) and np.all(table[:, 8] > 0), "无效检验标志或半径")
    require(len(np.unique(table[:, [0, 1, 2]], axis=0)) == len(table), "同帧同机点号重复")
    require(len(np.unique(table[:, [0, 1, 3]], axis=0)) == len(table), "同帧同机检测重复")
    error = np.linalg.norm(table[:, 4:6] - table[:, 6:8], axis=1)
    require(np.allclose(error, table[:, 9], rtol=2e-12, atol=1e-11), "像素偏差复算不同")
    require(np.array_equal((table[:, 9] <= table[:, 8]) & (table[:, 13] == 1), table[:, 10]),
            "半径判定与原记录不符")


def info(rows):
    errors = rows[:, 9]
    usable = rows[:, 13] == 1
    return dict(observations=len(rows), unique_ids=len(np.unique(rows[:, 2])),
                unique_times=len(np.unique(rows[:, 0])), behind=int((~usable).sum()),
                inside=int(rows[:, 10].sum()), within_2px=int(np.sum(usable & (errors <= 2))),
                within_5px=int(np.sum(usable & (errors <= 5))), **values(errors))


def frames_and_points(rows, frame_labels, schedule, solved, count_points):
    by_frame, by_point = defaultdict(list), defaultdict(list)
    for index, row in enumerate(rows):
        by_frame[int(row[0])].append(index)
        by_point[int(row[2])].append(index)
    require(set(by_frame) <= solved and solved <= set(schedule), "姿态与核验的时刻不一致")
    require(all(0 <= j < count_points for j in by_point), "点号超出冻结表")
    frames = [dict(index=i, frame=frame_labels[i], pose=int(i in solved), **info(rows[by_frame[i]]))
              for i in schedule]
    points = [dict(id=j, **info(rows[by_point[j]])) for j in range(count_points)]
    for result in (frames, points):
        require(sum(r["observations"] for r in result) == len(rows), "分组行数改变")
    return frames, points


def failure_ranges(frames):
    result = []
    for row in frames:
        if row["observations"]:
            continue
        label = "no_assignment" if row["pose"] else "no_pose"
        if result and result[-1]["end_index"] + 1 == row["index"] and result[-1]["state"] == label:
            result[-1].update(end_index=row["index"], end_frame=row["frame"], n=result[-1]["n"]+1)
        else:
            result.append(dict(state=label, start_index=row["index"], end_index=row["index"],
                               start_frame=row["frame"], end_frame=row["frame"], n=1))
    return result

def summarize(manifest, release, checks, dest):
    m = json.loads(manifest.read_text("utf8"))
    source = json.loads((checks / "validation.json").read_text("utf8"))
    streams = [s["id"] for s in m["streams"]]
    blind = int(m["blind"])
    require(0 <= blind < len(streams) and len(streams) == len(set(streams)), "机位重复或编号越界")
    labels = m["frames"]
    require(len(labels) == len(set(labels)), "采集组号重复")
    partition = m["train"] + m["background"] + m["test"]
    require(sorted(partition) == list(range(len(labels))), "训练、背景及留时段未分离")
    with (release / "trajectory.csv").open(encoding="utf-8-sig") as fp:
        poses = list(csv.DictReader(fp))
    require([int(r["index"]) for r in poses] == list(range(len(labels))), "姿态表时间索引不一致")
    require([int(r["frame"]) for r in poses] == labels, "原始帧号未对齐")
    train_solved = {int(r["index"]) for r in poses if r["state"] == "solved"}
    with (release / "points_3d.csv").open(encoding="utf-8-sig") as fp:
        point_ids = [int(r["id"]) for r in csv.DictReader(fp)]
    require(sorted(point_ids) == list(range(len(point_ids))), "模型点表不完整")
    with np.load(checks / "validation.npz", allow_pickle=False) as d:
        require(d["columns"].tolist() == COLUMNS, "验证格式变化")
        camera, time = d["camera"], d["time"]
        time_solved = set(map(int, d["solved"]))
    require(np.all(time[:, 2].astype(int) % 3 == 0), "时段验证点混入了定位点")
    dest.mkdir()
    out = dict(held_camera=streams[blind], number=blind, cameras=streams, total_frames=len(labels),
               background=len(m["background"]), units="px", independent_scale=False,
               note="外观配对与投影的差。保留背向点和极端误差。等权值只在可核验组计算；缺测、无解另列。")
    for name, rows, schedule, solved, views, original in [
            ("camera", camera, m["train"], train_solved, [blind], "predicted"),
            ("time", time, m["test"], time_solved, sorted(set(range(len(streams))) - {blind}), "located")]:
        verified(rows, schedule, views)
        expected = source[name]
        require(len(schedule) == expected["total_times"] and len(solved) == expected[original], "分区与有解数不一致")
        frames, points = frames_and_points(rows, labels, schedule, solved, len(point_ids))
        write_csv(dest/(name+"_frames.csv"), frames)
        write_csv(dest/(name+"_points.csv"), points)
        missing = failure_ranges(frames)
        write_csv(dest/(name+"_missing.csv"), missing, ["state", "start_index", "end_index", "start_frame", "end_frame", "n"])
        groups = {}
        for k, subset in [("frame", frames), ("point", points)]:
            chosen = [r for r in subset if r["observations"]]
            groups[k] = dict(total=len(subset), observed=len(chosen), absent=len(subset)-len(chosen),
                             means=values([r["mean"] for r in chosen]), medians=values([r["p50"] for r in chosen]))
        raw = info(rows)
        require(raw["observations"] == expected["appearance_all"]["assigned"] and
                raw["inside"] == expected["appearance_all"]["within_radius"], "命中或分母不一致")
        out[name] = dict(raw=raw, equal=groups, scheduled=len(schedule), solved=len(solved),
                         unsolved=len(schedule)-len(solved), no_pairs=len(solved)-raw["unique_times"],
                         missing_runs=len(missing), outline=expected["contour"],
                         repeated=info(rows[rows[:, 12] == 1]),
                         supported_and_repeated=info(rows[np.all(rows[:, 11:13] == 1, axis=1)]))
    with (dest / "summary.json").open("x", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, allow_nan=False, indent=2)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "train_release", "validation", "dest"):
        cli.add_argument(arg, type=Path)
    opt = cli.parse_args()
    report = summarize(opt.manifest, opt.train_release, opt.validation, opt.dest)
    print(report["held_camera"], report["camera"]["raw"]["observations"], report["camera"]["raw"]["p50"])
