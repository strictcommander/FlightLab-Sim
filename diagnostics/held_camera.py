"""对独立冻结的多轮留机记录做回顾性核查。只读测量与元数据，不载入图像。

每轮用自己的相机、点号和姿态，跨轮仅对齐物理机位和原帧。
不修改求解结果，不输出可用于替换相机、姿态或点号的参数。
"""
from collections import Counter
from datetime import datetime, timedelta, timezone
import csv
import json
import os
from pathlib import Path
import resource
import sys
from time import monotonic

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


BEIJING = timezone(timedelta(hours=8))
FIELDS = "index camera id raw_detection projection_x projection_y measured_x measured_y radius distance inside supported repeated front".split()
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def check(condition, text):
    if not condition:
        raise ValueError(text)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)


def table(out, name, rows):
    if not rows:
        return
    with (out/(name+".csv")).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rate(a, b):
    return float(a/b) if b else None


def stats(v, prefix="error_px"):
    a = np.asarray(v, float)
    check(np.isfinite(a).all(), "统计含不可用数值，请显式记入失败项")
    names = ("median", "mean", "p95", "max")
    vals = (np.median(a), np.mean(a), np.percentile(a, 95), np.max(a)) if len(a) else (None,)*4
    return {prefix+"_"+name: (None if x is None else float(x)) for name, x in zip(names, vals)}


def absolute_stage(root, name):
    p = Path(name)
    check(p.is_absolute() and ".." not in p.parts, "不允许跨目录访问阶段")
    target = (root/p.relative_to("/")).resolve(strict=True)
    check(target.is_relative_to(root), "阶段路径越出此轮")
    return target


def rounds(delivery):
    # 重放轮的末机编号为局部编号；必须用清单里的原始流名称回指物理机位。
    provenance = delivery/"provenance"
    original = read(provenance/"manifest.json")
    names = [s["id"] for s in original["streams"]]
    check(names == sorted(set(names)), "主轮原始机位次序异常")
    seen = set()
    for spec in read(provenance/"rounds.json"):
        c = int(spec["original_camera"])
        strip = Path(spec["trial"])
        check(len(strip.parts) == 3 and strip.parts[:2] == ("/", "replay"), "重放轮路径有歧义")
        trial = absolute_stage(delivery.parent.parent, spec["trial"])
        folder = (delivery/spec["output"]).resolve(strict=True)
        check(folder.is_relative_to(delivery/"validation") and c not in seen, "重复或越界的验证轮")
        manifest = read(folder/"manifest.json")
        run = read(folder/"run.json")
        job, = [s for s in run["stages"] if s["name"] == "held_validation"]
        model = absolute_stage(trial, job["command"][1])
        tracks = absolute_stage(trial, job["output"])/"camera_tracks.npy"
        check(model.name == "model.npz" and job["command"][0] == "validation.py", "无法定位冻结模型")
        check(manifest["streams"][manifest["blind"]] == original["streams"][c], "物理机位或时间戳不对应")
        for key in ("frames", "background", "train", "test", "time_unit"):
            check(manifest[key] == original[key], "留机原始时间索引不一致")
        seen.add(c)
        yield c, manifest, folder, model, tracks, folder/"identity.npz", folder/"report.json"
    c = int(original["blind"])
    check(seen == set(range(len(names)))-{c}, "缺失或重复留机轮次")
    folder = delivery/"validation"
    yield (c, original, folder, delivery/"training/model.npz", folder/"camera_tracks.npy",
           delivery/"training/identity.npz", folder/"held_background.json")


def cardinality(edge):
    if not edge.any():
        return 0
    return int((maximum_bipartite_matching(csr_matrix(edge), perm_type="column") >= 0).sum())


def ceiling(a, projected, front):
    # 每个投影及检测都留在图中。画幅边缘不剪裁，负深度顶点不连边。
    n = len(a)
    d = np.linalg.norm(projected[:, None, :]-a[None, :, 6:8], axis=2)
    allowed = (d <= a[None, :, 8]) & front[:, None]
    hit = int(allowed.diagonal().sum())
    original = int(a[:, 10].sum())
    maximum = cardinality(allowed)
    # 重复行的原样上界与按同帧点号、检测号折叠后的物理容量分列。
    id_list, u = np.unique(a[:, 2].astype(int), return_inverse=True)
    det_list, v = np.unique(a[:, 3].astype(int), return_inverse=True)
    left, right = len(id_list), len(det_list)
    physical, assigned = maximum, hit
    if min(left, right) < n:
        graph = np.zeros((left, right), bool)
        i, j = np.nonzero(allowed)
        graph[u[i], v[j]] = True
        physical = cardinality(graph)
        positive = np.flatnonzero(allowed.diagonal())
        graph.fill(False)
        graph[u[positive], v[positive]] = True
        assigned = cardinality(graph)
    check(0 <= hit <= maximum <= n and assigned <= physical <= min(left, right), "匹配容量矛盾")
    return dict(denominator=n, frozen_hits=original, hits=hit, max_relabel=maximum,
                relabel_gain_ceiling=maximum-hit, not_fixable_by_relabel=n-maximum,
                distinct_ids=left, distinct_detections=right, duplicate_id_rows=n-left,
                duplicate_detection_rows=n-right, distinct_capacity=min(left, right),
                distinct_hits=assigned, distinct_max_relabel=physical,
                no_admissible_detection=int((~allowed.any(axis=1)).sum()),
                competing_projection_loss=int(allowed.any(axis=1).sum())-maximum)


def summatch(rows):
    result = {k: int(sum(r[k] for r in rows)) for k in rows[0]}
    for key in ("hits", "max_relabel", "not_fixable_by_relabel"):
        result[key+"_rate"] = rate(result[key], result["denominator"])
    return result


def sensor(uv, front, size):
    return front & np.all((uv >= -.5) & (uv < size-.5), axis=1)


def frozen_projection(x, q, t, R, b, K, distortion):
    z = (x@q.T+t)@R.T+b
    check(np.all(z[:, 2] != 0), "存在恰好位于针孔平面的点")
    u = z[:, :2]/z[:, 2:]
    r2 = (u*u).sum(axis=1, keepdims=True)
    uv = K[0, 0]*(1+distortion[0]*r2+distortion[1]*r2*r2)*u+K[:2, 2]
    return uv, z[:, 2]


def flow_flags(tracks, a):
    # 不重新联点，仅核对原始检测编号是否有直接双向光流边、异号反例和未分配端。
    t, s, d, k, i, j = tracks.T
    stride = int(max(d.max(initial=0), k.max(initial=0), a[:, 3].max(initial=0)))+1
    observed = a[:, 0].astype(np.int64)*stride+a[:, 3].astype(np.int64)
    order = np.argsort(observed)
    keys = observed[order]
    state = np.zeros((len(keys), 3), np.int64)
    for h, f, l, m in ((t, d, i, j), (s, k, j, i)):
        target = h*stride+f
        ix = np.searchsorted(keys, target)
        ok = (ix < len(keys)) & (l >= 0)
        exact = np.flatnonzero(ok)
        exact = exact[keys[ix[exact]] == target[exact]]
        row = order[ix[exact]]
        check(np.all(a[row, 2] == l[exact]), "光流端点编号与冻结外观不符")
        flag = np.where(m[exact] < 0, 2, (l[exact] != m[exact]).astype(int))
        np.add.at(state, (row, flag), 1)
    if len(np.unique(keys)) == len(keys):
        check(np.array_equal((state[:, 0] > 0) & (state[:, 1] == 0), a[:, 12].astype(bool)), "原始光流重复标志未复现")
    return state

def groupstats(a):
    n = len(a)
    h = int(a[:, 10].sum())
    return dict(pairs=n, within_radius=h, misses=n-h, hit_rate=rate(h,n),
                behind=int((a[:, 13] == 0).sum()), **stats(a[:, 9]))


def summary_equal(rows, count):
    values = [row["within_radius"]/row["pairs"] for row in rows if row["pairs"]]
    return dict(total=count, with_pairs=len(values), no_pairs=count-len(values),
                equal_hit_given_pairs=float(np.mean(values)) if values else None,
                equal_hit_missing_as_zero=rate(sum(values),count),
                **stats([r["error_px_median"] for r in rows if r["pairs"]], "group_median_px"),
                **stats([r["error_px_mean"] for r in rows if r["pairs"]], "group_mean_px"))


def failures(rows, key):
    result = []
    # 相邻验证行不保证原始帧相邻。非连续帧及非本次留机分区均断开。
    for label, condition in (
            ("no_pose", lambda r: not r["located"]),
            ("pose_no_assignment", lambda r: r["located"] and not r["pairs"]),
            ("assigned_no_hit", lambda r: r["pairs"] and not r["within_radius"]),
            ("no_hit_any_cause", lambda r: not r["within_radius"]),
            ("some_miss", lambda r: r["misses"] > 0)):
        run = []
        for row in rows+[None]:
            if run and (row is None or not condition(row) or row["frame"] != run[-1]["frame"]+1):
                result.append(dict(**key, reason=label, start_frame=run[0]["frame"], stop_frame=run[-1]["frame"],
                                   count=len(run), start_ns=run[0]["tick_ns"], stop_ns=run[-1]["tick_ns"],
                                   pairs=sum(z["pairs"] for z in run), hits=sum(z["within_radius"] for z in run),
                                   misses=sum(z["misses"] for z in run)))
                run=[]
            if row is not None and condition(row):
                run.append(row)
    return result


def load_round(spec):
    number, m, root, model, tracks, identity, calibration = spec
    c = m["blind"]
    stream = m["streams"][c]
    key = dict(physical_camera=number, stream=stream["id"])
    with np.load(model, allow_pickle=False) as src:
        data = {s:src[s] for s in ("K","R","dist","t","xyz","times","rot","pos","rows","residual","reference")}
    with np.load(root/"validation.npz", allow_pickle=False) as z:
        check(z["columns"].tolist()==FIELDS, "验证列与本版定义不符")
        a = z["camera"].astype(float)
    with np.load(identity, allow_pickle=False) as src:
        ids = src["confirmed"]
    size = 2*data["K"][c, :2, 2]+1
    check(np.array_equal(size, np.rint(size)) and np.all(np.asarray(size)>0), "无法从中央主点确定画幅")
    train = np.asarray(m["train"])
    ti, pi = a[:, 0].astype(int), a[:, 2].astype(int)
    check(np.isfinite(a).all() and len(a) and (a[:, 1]==c).all() and (a[:, 8]>0).all()
          and (a[:, :4] == a[:, :4].astype(int)).all() and (pi >= 0).all(), "留机观测格式或编号无效")
    check(np.all(np.diff(data["times"])>0) and np.isin(data["times"],train).all()
          and np.isin(ti,data["times"]).all() and not np.any(data["rows"][:,1]==c), "原留机分区不匹配")
    check(len(ids)==len(data["xyz"]) and np.array_equal(ids[pi],a[:,11]), "身份支持表不一致")
    err = np.linalg.norm(a[:,4:6]-a[:,6:8],axis=1)
    check(np.allclose(err, a[:,9],rtol=1e-12,atol=1e-10)
          and np.array_equal((err<=a[:,8])&(a[:,13]>0),a[:,10]), "原命中判据与实际行不一致")
    expected = read(root/"validation.json")["camera"]
    check(expected["total_times"]==len(train) and expected["predicted"]==len(data["times"])
          and expected["appearance_all"]["assigned"]==len(a)
          and expected["appearance_all"]["within_radius"]==int(a[:,10].sum()), "统计与原报告不符")
    with (root/"geometry_support.csv").open(encoding="utf-8-sig") as f:
        geometry = {(int(r["index"]),r["category"],r["pairing"]): r for r in csv.DictReader(f)}
    flow = flow_flags(np.load(tracks,allow_pickle=False),a)
    report = read(calibration)
    check(report["updated_camera"]==c and report["status"]=="ok", "主机位校准信息不对应")
    return dict(m=m, key=key, model=data, a=a, ids=ids, geometry=geometry, flow=flow,
                size=size, calibration=report, root=root, camera=c, stream=stream)


def frame_geometry(geometry, i):
    row = {}
    for group,label in (("all","field"),("supported","supported_field")):
        for control,prefix in (("same",label),("shifted",label+"_shifted")):
            x = geometry[i,group,control]
            for name in ("on_sensor","detected","one_to_one","unique_pair"):
                row[prefix+"_"+name] = int(x[name])
            row[prefix+"_fraction"] = rate(int(x["one_to_one"]),int(x["on_sensor"]))
    return row


def frozen(d):
    m, key, model, a, ids, size, geometry, c = (d[k] for k in
                      ("m","key","model","a","ids","size","geometry","camera"))
    stream, flow = d["stream"], d["flow"]
    all_t = m["train"]
    raw = np.asarray(m["frames"])
    stamp = np.asarray(stream["ticks"], np.int64)
    check(m["time_unit"]=="ns", "未识别时钟单位")
    X, times = model["xyz"],model["times"]
    poses = {int(t): k for k,t in enumerate(times)}
    R,b,K,coeff = [model[s][c] for s in ("R","t","K","dist")]
    check(K[0,0]==K[1,1] and not np.any(coeff[2:]), "冻结投影模型与声明不同")
    n = len(X)
    ns = np.zeros(n,np.int64)
    frames, points, matches = [], [], []
    ti, pid = a[:,0].astype(int), a[:,2].astype(int)
    measured_on = sensor(a[:,4:6],a[:,13]>0,size)
    z = np.full(len(a), np.nan)
    world = np.full((len(a),3),np.nan)
    reference = model["rot"][poses[int(model["reference"])]]
    for i in all_t:
        ix = np.flatnonzero(ti==i)
        rec = a[ix]
        s = frame_geometry(geometry,i)
        angle, depth, pose_count, pose_med = None, None, 0, None
        if i in poses:
            j = poses[i]
            q,t = model["rot"][j],model["pos"][j]
            pred,depths = frozen_projection(X,q,t,R,b,K,coeff)
            on = sensor(pred,depths>0,size)
            ns += on
            check(s["field_on_sensor"]==int(on.sum()) and s["supported_field_on_sensor"]==int((on&ids).sum()),
                  "复算画幅内候选数与冻结表不符")
            check(np.allclose(pred[pid[ix]],rec[:,4:6],atol=1e-7,rtol=1e-12)
                  and np.array_equal(depths[pid[ix]]>0, rec[:,13]), "冻结投影无法复现")
            world[ix] = X[pid[ix]]@q.T+t
            z[ix] = depths[pid[ix]]
            angle = float(np.degrees(np.arccos(np.clip((np.trace(q@reference.T)-1)/2,-1.,1.))))
            depth = float(np.median(depths))
            used = model["rows"][:,0] == i
            pose_count = int(used.sum())
            if pose_count:
                pose_med = float(np.median(np.linalg.norm(model["residual"][used],axis=1)))
        ceiling_data = ceiling(rec, rec[:,4:6], rec[:,13]>0)
        check(ceiling_data["hits"]==ceiling_data["frozen_hits"], "原命中未复现")
        matches.append(ceiling_data)
        frames.append(dict(**key,index=i,frame=int(raw[i]),tick_ns=int(stamp[i]),located=int(i in poses),
                           points=n, predicted_on_sensor_pairs=int(measured_on[ix].sum()),
                           assigned_off_sensor=int(np.sum(~measured_on[ix] & (rec[:,13]>0))),
                           **groupstats(rec), **ceiling_data,
                           median_model_depth_rel=depth, attitude_from_reference_deg=angle,
                           training_pose_measurements=pose_count, training_median_px=pose_med,
                           **s))
    check(np.isfinite(world).all() and np.isfinite(z).all(), "有观测未保留")
    groups = np.split(np.argsort(pid,kind="stable"), np.cumsum(np.bincount(pid,minlength=n))[:-1])
    train_n = np.bincount(model["rows"][:,2],minlength=n)
    for p,ix in enumerate(groups):
        paired = np.unique(ti[ix])
        on = measured_on[ix]
        matched = np.unique(ti[ix][on])
        good_t = np.unique(ti[ix][on & (a[ix,10]>0)])
        points.append(dict(**key,id=p,supported=int(ids[p]),training_rows=int(train_n[p]),
                           all_frames=len(all_t),posed=len(times),on_sensor=int(ns[p]),
                           paired_frames=len(paired),unpaired_frames=len(all_t)-len(paired),
                           paired_on_sensor=len(matched),hit_frames_on_sensor=len(good_t),
                           on_sensor_assignment_rate=rate(len(matched),ns[p]),
                           on_sensor_hit_rate=rate(len(good_t),ns[p]),
                           first_frame=int(raw[paired[0]]) if len(paired) else None,
                           last_frame=int(raw[paired[-1]]) if len(paired) else None,
                           **groupstats(a[ix])))
    cohort = []
    for label,ok in (("all",np.ones(len(a),bool)),("supported",a[:,11]>0),("flow_repeat",a[:,12]>0),
                     ("supported_and_repeat",(a[:,11]>0)&(a[:,12]>0)),("flow_conflict",flow[:,1]>0),
                     ("in_frame",measured_on),("outside",~measured_on)):
        cohort.append(dict(**key,group=label,full_denominator=len(a),**groupstats(a[ok])))
    totals = dict(**key,train_frames=len(all_t),posed=len(times),missing_pose=len(all_t)-len(times),
                  frames_with_pairs=len(np.unique(ti)),posed_without_assignment=len(times)-len(np.unique(ti)),
                  frames_with_hit=int(sum(f["within_radius"]>0 for f in frames)),
                  assigned_zero_hits=int(sum(f["pairs"]>0 and not f["within_radius"] for f in frames)),
                  total_ids=n,paired_ids=len(np.unique(pid)),fixed_offsensor=int(np.sum(~measured_on&(a[:,13]>0))),
                  **groupstats(a), **summatch(matches))
    for level, group in (("frame",frames),("point",points)):
        totals.update({level+"_"+k:v for k,v in summary_equal(group,len(group)).items()})
    for p in ("field","field_shifted","supported_field","supported_field_shifted"):
        for k in ("on_sensor","detected","one_to_one","unique_pair"):
            name = p+"_"+k
            totals[name] = sum(f[name] for f in frames)
        totals[p+"_rate"] = rate(totals[p+"_one_to_one"],totals[p+"_on_sensor"])
        valid = [f[p+"_fraction"] for f in frames if f[p+"_fraction"] is not None]
        totals[p+"_frame_denominator"] = len(valid)
        totals[p+"_frame_equal"] = float(np.mean(valid)) if valid else None
    totals["on_sensor_assigned"] = int(measured_on.sum())
    totals["on_sensor_hit"] = int((measured_on & (a[:,10]>0)).sum())
    for kind in ("assignment","hit"):
        values = [p["on_sensor_"+kind+"_rate"] for p in points if p["on_sensor"]]
        totals[kind+"_point_equal_on_sensor"] = float(np.mean(values)) if values else None
        totals[kind+"_point_denominator"] = len(values)
    d.update(world=world,z=z,measured_on=measured_on, frames=frames)
    return totals, frames, points, cohort, failures(frames,key)

def dump_appearance(d, writer):
    m, a, model, flow = d["m"],d["a"],d["model"],d["flow"]
    frame = {z["index"]:z for z in d["frames"]}
    for j,row in enumerate(a):
        f = frame[int(row[0])]
        writer.writerow([d["key"]["physical_camera"], d["key"]["stream"], j,
                         f["frame"],f["tick_ns"], *map(int,row[:4]), *row[4:10], *map(int,row[10:14]),
                         int(d["measured_on"][j]), float(row[4]-row[6]), float(row[5]-row[7]), float(row[9]/row[8]),
                         *flow[j], d["z"][j], f["attitude_from_reference_deg"],
                         f["training_pose_measurements"], f["training_median_px"]])


def setup(delivery, workspace, stage):
    root = Path(delivery).resolve(strict=True)
    workspace = Path(workspace).resolve(strict=True)
    now = datetime.now(BEIJING)
    out = workspace/(now.strftime("%Y%m%d_%H%M%S_%f")+"_"+stage)
    out.mkdir()
    print("北京时间",now.isoformat(),"进程",os.getpid(),"目录",out,flush=True)
    check(not out.is_relative_to(root), "独立诊断必须与原产物隔离")
    return root, out


def metadata(roots, out, start, note):
    write(out/"audit.json", dict(completed_beijing=datetime.now(BEIJING).isoformat(), pid=os.getpid(),
          sources=roots, command=sys.argv, seconds=monotonic()-start,
          max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, definitions=note))


def audit(delivery, workspace):
    tic = monotonic()
    root, out = setup(delivery,workspace,"frozen_camera")
    sources = []
    sums, frames, points, cohorts, bad = [], [], [], [], []
    with (out/"observations.csv").open("x",encoding="utf-8-sig",newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["physical_camera","stream","source_row","frame","tick_ns",*FIELDS,
                    "on_sensor","dx_px","dy_px","error_radius","same_flow","different_flow",
                    "unassigned_flow","depth_rel","attitude_from_reference_deg",
                    "training_pose_measurements","training_median_px"])
        for spec in rounds(root):
            d = load_round(spec)
            sources.append(dict(**d["key"],files=list(map(str,spec[2:]))))
            total, f, pts, cs, fail = frozen(d)
            print(d["key"],"帧",total["train_frames"],"有配对",total["frames_with_pairs"],
                  "冻结命中",total["hits"],"上界",total["max_relabel"],"分母",total["pairs"],
                  "中位均值P95最大",*(round(total["error_px_"+s],3) for s in ("median","mean","p95","max")),
                  "重复",total["duplicate_id_rows"],total["duplicate_detection_rows"],flush=True)
            dump_appearance(d,w)
            sums.append(total)
            frames.extend(f)
            points.extend(pts)
            cohorts.extend(cs)
            bad.extend(fail)
    for name, rows in (("camera_summary",sums),("frames",frames),("points",points),
                       ("diagnostic_subsets",cohorts),("failure_runs",bad)):
        table(out,name,rows)
    metadata(sources,out,tic,dict(
        scope="只读每轮 validation.npz 的 camera 全部行。time 留时、四机拟合、真实图像均未纳入。编号仅在所属轮内有效。时间为原片纳秒。",
        original="按 frame 对应原始帧号。index 为序列下标，camera 为局部留机号。误差为投影减检测的像素长度。正深度且误差不超过该检测半径为命中。所有画外、大残差均保留。",
        maximum="max_relabel 保持全部外观投影与检测集合，每帧按正深度和检测侧原半径建立二部图。最大基数只是身份任意重排的上限。distinct 项对同幅点号、检测号分别折叠，一条允许边即可连通。",
        field="field 将画幅内所有前向投影与全量暗点做最大匹配，含遮挡和背面。shifted 为按训练序列循环错开半段。与外观赋号的分母不同，不能视为实际可见率或准确率。",
        evaluation="帧和点等权误差统计使用各自有测量的组，未测单列。equal_hit_missing_as_zero 把无配对组的命中比例记零，仅是全列保守覆盖。无配对时不虚构误差。点的画幅内分母为自身进入画幅的帧数。",
        pose="相对单位为本轮基线。角度相对本轮参考姿态。训练像素残差属于拟合内部检验，不能作为独立精度。",
        failures="失败段按原始帧号连续划分，按原因分别列出。缺姿态、已定位无外观、已有配对零命中三项互斥，其余项可重叠。分区间隔一律断开。"))


if __name__ == "__main__":
    if len(sys.argv)!=3:
        raise SystemExit("held_camera.py <冻结交付目录> <独立输出父目录>")
    audit(*sys.argv[1:])
