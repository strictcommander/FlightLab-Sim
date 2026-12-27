"""冻结观测图的身份一致性审计。按原检测编号联接，不按距离重新匹配。

双向光流与同帧描述子参与过建图，均是内部证据。分时几何也复用相机和
位姿。所有比率都不是独立真值下的身份准确率。运行入口显式指定分区。
"""
import csv
import json
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components



def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _ratio(n, d):
    return float(n/d) if d else None


def _stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0, median=None, p95=None, rms=None, maximum=None)
    return dict(n=len(x), median=float(np.median(x)), p95=float(np.percentile(x, 95)),
                rms=float(np.sqrt(np.mean(x*x))), maximum=float(x.max()))


def _csv(path, rows):
    iterator = iter(rows)
    first = next(iterator)
    with path.open("x", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(iterator)


def _index(keys, queries):
    order = np.argsort(keys)
    sorted_keys = keys[order]
    _check(np.all(np.diff(sorted_keys) > 0), "同视图的检测被多次分配")
    where = np.minimum(np.searchsorted(sorted_keys, queries), len(order)-1)
    return np.where(sorted_keys[where] == queries, order[where], -1)


def _read_edges(path, kind, rank, cameras):
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    temporal = kind == "flow"
    _check(raw.ndim == 2 and raw.shape[1] == (10 if temporal else 9), "关联文件结构不符")
    z = raw[:, :5].astype(np.int64)
    _check(np.array_equal(raw[:, :5], z), "关联索引不是整数")
    cams = z[:, :1] if temporal else z[:, :2]
    times = z[:, 1:3] if temporal else z[:, 2:3]
    _check(np.all((cams >= 0) & (cams < cameras)), "存在非本阶段相机")
    _check(np.all((times >= 0) & (times < len(rank))) and np.all(rank[times] >= 0),
           "关联条目不在本阶段时间范围")
    if temporal:
        _check(np.all(rank[z[:, 2]] == rank[z[:, 1]] + 1), "光流端点不在相邻本阶段时刻")
        _check(np.all(z[:, 3:] >= 0) and np.all(raw[:, 5:7] < raw[:, 9:10]),
               "输入不符合冻结的双向光流条件")
    else:
        _check(np.all(z[:, 0] < z[:, 1]) and np.all(z[:, 3:] >= -1), "相机次序或检测编号异常")
    dark = np.sum(z[:, 3:] >= 0, axis=1)
    valid = np.flatnonzero(dark == 2)
    # 同一对暗点可以有多个不同方向、不同位置的描述子。保留原始重数。
    edge, first, multiplicity = np.unique(z[valid], axis=0, return_index=True, return_counts=True)
    meta = dict(raw=len(raw), no_dark=int((dark==0).sum()), one_dark=int((dark==1).sum()),
                dark_pairs=len(valid), distinct_pairs=len(edge), excess_pairs=len(valid)-len(edge))
    if temporal:
        meta.update(forward_distance_px=_stats(raw[:, 5]), reverse_distance_px=_stats(raw[:, 6]))
    return edge, valid[first], multiplicity, meta


def _events(rows, rank, train, cameras, nids):
    """每条实测记录向前后相邻本阶段时刻、同帧其它相机分别建立一次机会。"""
    t, c, pid, _ = rows.T
    n = len(t)
    width = cameras + 2
    dest_c = np.broadcast_to(np.arange(width)-2, (n, width)).copy()
    dest_c[:, :2] = c[:, None]
    dest_t = np.broadcast_to(t[:, None], (n, width)).copy()
    k = rank[t]
    dest_t[:, 0] = train[np.maximum(0, k-1)]
    dest_t[:, 1] = train[np.minimum(len(train)-1, k+1)]
    valid = dest_c != c[:, None]
    valid[:, :2] = dest_t[:, :2] != t[:, None]
    view = t*cameras + c
    target = dest_t*cameras + dest_c
    orig_key = view*nids + pid
    _check(len(np.unique(orig_key)) == n, "同视图的同一身份存在多条观测")
    co = np.isin(target*nids+pid[:, None], orig_key) & valid
    present = np.isin(target, np.unique(view))
    return dict(valid=valid, co=co, absent=valid & ~present,
                same=np.zeros_like(target, np.int32), diff=np.zeros_like(target, np.int32),
                unassigned=np.zeros_like(target, np.int32), unconfirmed=np.zeros_like(target, np.int32))


def _associate(kind, edges, rows, cameras, confirmed, events, writer):
    z, first, mult, info = edges
    t, c, pid, det = rows.T
    stride = max(int(det.max()), int(z[:, 3:].max(initial=0))) + 1
    index = (t*cameras+c)*stride+det
    if kind == "flow":
        a, i, j, u, v = z.T
        b = a
    else:
        a, b, i, u, v = z.T
        j = i
    source = _index(index, (i*cameras+a)*stride+u)
    target = _index(index, (j*cameras+b)*stride+v)
    both = (source >= 0) & (target >= 0)
    same = both & (pid[source] == pid[target])
    different = both & ~same
    ca = (source >= 0) & confirmed[pid[source]]
    cb = (target >= 0) & confirmed[pid[target]]
    info.update(neither_mapped=int(((source<0)&(target<0)).sum()),
                one_mapped=int(((source>=0)^(target>=0)).sum()))
    # 原始边、唯一暗点对分开计数；确认组另列两端均确认和至少一端确认。
    for name, keep in (("all", np.ones(len(z), bool)), ("either_confirmed", ca | cb),
                       ("both_confirmed", ca & cb)):
        yes, no = same & keep, different & keep
        sc, dc = int(yes.sum()), int(no.sum())
        sr, dr = int(mult[yes].sum()), int(mult[no].sum())
        info[name] = dict(distinct=int(keep.sum()), same=sc, conflict=dc,
                          unassigned=int((keep & ~both).sum()), fraction=_ratio(sc, sc+dc),
                          raw_same=sr, raw_conflict=dr, raw_fraction=_ratio(sr, sr+dr))
    for k in np.flatnonzero(different):
        writer.writerow((kind, first[k], mult[k], i[k], a[k], u[k], pid[source[k]], int(ca[k]),
                         j[k], b[k], v[k], pid[target[k]], int(cb[k])))
    for src, dst, slot in ((source, target, 1 if kind=="flow" else 2+b),
                           (target, source, 0 if kind=="flow" else 2+a)):
        for name, chosen in (("same", same), ("diff", different),
                             ("unassigned", (src>=0)&(dst<0)),
                             ("unconfirmed", different & ~confirmed[pid[dst]])):
            slots = slot[chosen] if isinstance(slot, np.ndarray) else slot
            np.add.at(events[name], (src[chosen], slots), 1)
    return info, source[same], target[same]


def _event_counts(events):
    valid = events["valid"]
    same, diff, unmapped = (events[k] for k in ("same", "diff", "unassigned"))
    hit, bad = same > 0, diff > 0
    _check(not np.any((hit | bad | (unmapped>0)) & ~valid), "关联落到不存在的机会")
    _check(not np.any(hit & ~events["co"]), "同编号边没有对应的实测观测")
    record = dict(opportunities=valid, target_view_empty=events["absent"],
                  co_observed=events["co"], hit=hit, agree=hit & ~bad, conflict=bad,
                  mixed=hit & bad, no_direct=valid & ~hit & ~bad & (unmapped==0),
                  unmapped_only=~hit & ~bad & (unmapped>0), edges_same=same,
                  edges_conflict=diff, edges_unmapped=unmapped,
                  edges_conflict_to_unconfirmed=events["unconfirmed"])
    summary = {}
    for label, sl in (("flow", slice(0, 2)), ("stereo", slice(2, None))):
        for name, data in record.items():
            summary[label+"_"+name] = data[:, sl].sum(axis=1)
    return summary


def _runs(rows, frames, rank, ticks, events, path):
    t, c, pid, det = rows.T
    n = len(t)
    order = np.lexsort((t, c, pid))
    left, right = order[:-1], order[1:]
    same = (c[left]==c[right]) & (pid[left]==pid[right])
    a, b = left[same], right[same]
    train_gap = rank[t[b]]-rank[t[a]]-1
    raw_gap = frames[t[b]]-frames[t[a]]-1
    skipped = t[b]-t[a]-1-train_gap
    delta_ns = ticks[c[b], t[b]]-ticks[c[a], t[a]]
    linked = events["same"][b, 0] > 0
    _check(np.all(delta_ns > 0) and np.all(raw_gap >= train_gap), "帧或时钟次序异常")
    _check(not np.any(linked & (train_gap>0)), "光流跨过了缺失的本阶段观测")
    data = {name:np.zeros(n, np.int64) for name in
            ("returns", "missing_phase", "raw_gaps", "no_flow_between_adjacent")}
    data["returns"][b] = train_gap > 0
    data["missing_phase"][b] = train_gap
    data["raw_gaps"][b] = raw_gap > 0
    data["no_flow_between_adjacent"][b] = (train_gap==0)&~linked
    for name, connected in (("track_starts", np.ones_like(linked)),
                            ("phase_run_starts", train_gap==0), ("direct_run_starts", linked)):
        starts = np.ones(n, np.int64)
        starts[b[connected]] = 0
        data[name] = starts
    elapsed = np.full(n, np.nan)
    elapsed[b[train_gap>0]] = delta_ns[train_gap>0]*1e-6
    with path.open("x", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(("id","camera","from_i","to_i","from_frame","to_frame","from_det","to_det",
                     "missing_phase","excluded_common","missing_frame_numbers","elapsed_ns","same_flow",
                     "conflict_to_current","unassigned_to_current"))
        for z in np.flatnonzero(~linked | (raw_gap>0)):
            x, y = a[z], b[z]
            wr.writerow((pid[y],c[y],t[x],t[y],frames[t[x]],frames[t[y]],det[x],det[y],
                         train_gap[z],skipped[z],raw_gap[z],delta_ns[z],int(linked[z]),
                         events["diff"][y,0],events["unassigned"][y,0]))
    return data, elapsed

def _geometry(data, rows, nids):
    """固定本阶段内外参与各帧姿态，把同一身份按其时间中位数分成两组。

    各组独立从原观测射线求最小二乘交会点。相机及姿态共享，不是独立真值。
    """
    t, c, pid, _ = rows.T
    view = np.searchsorted(data["times"], t)
    _check(np.array_equal(data["times"][view], t), "观测时刻没有本阶段位姿")
    A = data["R"][c]
    R = A @ data["rot"][view]
    offset = (A @ data["pos"][view, :, None])[:, :, 0] + data["t"][c]
    center = -(R.transpose(0, 2, 1) @ offset[:, :, None])[:, :, 0]
    rays = np.ones((len(t), 3))
    for cam in np.unique(c):
        s = c==cam
        rays[s, :2] = cv2.undistortPoints(data["xy"][s].astype(float).reshape(-1, 1, 2),
                                          data["K"][cam], data["dist"][cam]).reshape(-1, 2)
    rays = (R.transpose(0, 2, 1) @ rays[:, :, None])[:, :, 0]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    normal = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    rhs = (normal @ center[:, :, None])[:, :, 0]
    separation = np.full(nids, np.nan)
    for j, idx in _groups(pid, nids):
        times = np.unique(t[idx])
        if len(times) < 4:
            continue
        early = t[idx] < times[len(times)//2]
        pts = []
        for s in (idx[early], idx[~early]):
            H = normal[s].sum(axis=0)
            if np.linalg.matrix_rank(H) < 3:
                break
            pts.append(np.linalg.solve(H, rhs[s].sum(axis=0)))
        if len(pts) == 2:
            separation[j] = np.linalg.norm(pts[0]-pts[1])
    return separation


def _groups(labels, count):
    order = np.argsort(labels, kind="stable")
    return enumerate(np.split(order, np.cumsum(np.bincount(labels, minlength=count))[:-1]))


def _counts(values):
    for kind in ("flow", "stereo"):
        def get(name):
            return values[kind+"_"+name]
        compared = get("agree")+get("conflict")
        missing = get("no_direct")+get("unmapped_only")
        _check(compared+missing==get("opportunities"), "有向机会计数不守恒")
        values.update({kind+"_compared":compared, kind+"_unassociated":missing,
                       kind+"_agreement":_ratio(get("agree"), compared),
                       kind+"_coverage":_ratio(compared, get("opportunities")),
                       kind+"_same_given_co_observed":_ratio(get("hit"), get("co_observed")),
                       kind+"_edge_agreement":_ratio(get("edges_same"),
                                                      get("edges_same")+get("edges_conflict"))})
    return values


def _nullable(x):
    return float(x) if np.isfinite(x) else None


def audit(map_file, identity_file, link_dir, out, meta, phase):
    _check(phase in ("train","full"), "必须显式指定阶段")
    frames = np.asarray(meta["frames"], np.int64)
    train = np.asarray(meta["train"], np.int64) if phase=="train" else np.arange(len(frames))
    cameras = int(meta["blind"]) if phase=="train" else len(meta["streams"])
    ticks = np.asarray([s["ticks"] for s in meta["streams"][:cameras]], np.int64)
    _check(len(train)>0 and np.all(np.diff(train)>0) and cameras>1, "本阶段分区不完整")
    rank = np.full(len(frames), -1, np.int64)
    rank[train] = np.arange(len(train))
    with np.load(map_file, allow_pickle=False) as pack:
        fields = ("times","rot","pos","K","dist","R","t","xy","residual","rows","xyz")
        data = {key:pack[key] for key in fields}
    with np.load(identity_file, allow_pickle=False) as pack:
        confirmed = pack["confirmed"]
        repeated = pack["repeatable"]
        split = pack["split_ratio"]
        radius = pack["apparent_radius"]
    nids = len(data["xyz"])
    _check(all(x.shape==(nids,) for x in (confirmed, repeated, split, radius))
           and confirmed.dtype==bool and repeated.dtype==bool, "身份表与地图不匹配")
    rows = data["rows"].astype(np.int64)
    _check(rows.ndim==2 and rows.shape[1]==4 and len(rows)>0 and np.array_equal(rows, data["rows"]),
           "观测表必须为非空整数四列")
    t, c, pid, det = rows.T
    n = len(t)
    _check(np.all(rows>=0) and c.max()<cameras and pid.max()<nids and
           np.isin(t, train).all() and np.isin(data["times"], train).all(), "观测超出本阶段范围")
    _check(data["xy"].shape == data["residual"].shape == (n,2)
           and np.isfinite(data["xy"]).all() and np.isfinite(data["residual"]).all(),
           "原始观测或残差不完整")
    errors = np.linalg.norm(data["residual"], axis=1)
    events = _events(rows, rank, train, cameras, nids)
    raw = {}
    pairs = []
    with (out/"conflicts.csv").open("x", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(("source","first_link_row","multiplicity","i1","c1","det1","id1","confirmed1",
                     "i2","c2","det2","id2","confirmed2"))
        for kind, file in (("flow","temporal.npy"), ("stereo","stereo.npy")):
            edge = _read_edges(link_dir/file, kind, rank, cameras)
            raw[kind], a, b = _associate(kind, edge, rows, cameras, confirmed, events, wr)
            pairs.append((a,b))
            del edge
    # 只统计已有同编号直接边形成的连通分量，不经过未分配观测，也不跨编号合并。
    a, b = (np.concatenate(z) for z in zip(*pairs))
    graph = coo_matrix((np.ones(len(a), np.uint8), (a,b)), shape=(n,n))
    nc, components = connected_components(graph, directed=False)
    sizes = np.bincount(components, minlength=nc)
    first_rows = np.unique(components, return_index=True)[1]
    pieces = np.bincount(pid[first_rows], minlength=nids)
    segment, elapsed = _runs(rows, frames, rank, ticks, events, out/"interruptions.csv")
    fields = {**_event_counts(events), **segment}
    counts = np.column_stack(tuple(fields.values()))
    names = list(fields)
    del fields
    with (out/"direct_evidence.npz").open("xb") as fp:
        np.savez_compressed(fp, component=components, **events)
    del events
    separation = _geometry(data, rows, nids)
    normalized = np.divide(separation, radius, out=np.full(nids, np.nan), where=radius>0)
    solved = set(map(int, data["times"]))
    valid_source = confirmed[pid]
    scopes = ("all", "confirmed")
    def row_stats(idx):
        ids = np.unique(pid[idx])
        e = errors[idx]
        gaps = elapsed[idx]
        gaps = gaps[np.isfinite(gaps)]
        z = split[ids]
        z = z[np.isfinite(z)]
        base = dict(observations=len(idx), ids=len(ids),
                    repeatable_ids=int(repeated[ids].sum()), split_measurable_ids=len(z),
                    global_id_split_ratio_median=float(np.median(z)) if len(z) else None,
                    reprojection_rms_px=float(np.sqrt(np.mean(e*e))) if len(e) else None,
                    reprojection_max_px=float(e.max()) if len(e) else None,
                    return_median_ms=float(np.median(gaps)) if len(gaps) else None,
                    return_max_ms=float(gaps.max()) if len(gaps) else None)
        base.update(zip(names, map(int, counts[idx].sum(axis=0))))
        return _counts(base)

    def grouped(dim):
        by_id = dim in ("id", "id_camera")
        by_frame = dim in ("frame", "frame_camera")
        by_camera = dim in ("camera","frame_camera","id_camera")
        labels, length = ((pid,nids) if by_id else (rank[t],len(train)) if by_frame
                          else (np.zeros(n,np.int64),1))
        if by_camera:
            labels, length = labels*cameras + c, length*cameras
        for key, all_rows in _groups(labels, length):
            main, cam = divmod(key,cameras) if by_camera else (key, None)
            prefix = {}
            if by_camera:
                prefix["camera"] = cam
            if by_frame:
                index = int(train[main])
                prefix.update(i=index, frame=int(frames[index]), pose_solved=int(index in solved))
                if by_camera:
                    prefix["tick_ns"] = int(ticks[cam,index])
            if by_id:
                prefix.update(id=main, confirmed=int(confirmed[main]), repeatable=int(repeated[main]),
                              split_ratio=_nullable(split[main]), split_xyz_distance_rel=_nullable(separation[main]),
                              split_xyz_in_radii=_nullable(normalized[main]))
                if not by_camera:
                    parts = np.unique(components[all_rows])
                    times = np.unique(rank[t[all_rows]])
                    prefix.update(direct_components=len(parts), largest_component=int(sizes[parts].max(initial=0)),
                                  singleton_components=int((sizes[parts]==1).sum()), times=len(times),
                                  all_camera_runs=int(bool(len(times)))+int((np.diff(times)>1).sum()),
                                  all_camera_missing_phase=int(np.maximum(0,np.diff(times)-1).sum()))
            for scope in scopes:
                if by_id and scope=="confirmed" and not confirmed[main]:
                    continue
                idx = all_rows if scope=="all" else all_rows[valid_source[all_rows]]
                yield dict(scope=scope, **prefix, **row_stats(idx))

    for key in ("camera","frame","id","frame_camera","id_camera"):
        _csv(out/("by_"+key+".csv"), grouped(key))
    report = dict(created_beijing=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  maps=str(map_file), identity=str(identity_file), links=str(link_dir),
                  phase=phase, cameras=cameras, phase_times=len(train), solved_times=len(solved), map_ids=nids,
                  raw_links=raw, independent_identity_truth=False, definitions=DEFINITIONS)
    for scope in scopes:
        ix = np.arange(n) if scope=="all" else np.flatnonzero(valid_source)
        ids = np.arange(nids) if scope=="all" else np.flatnonzero(confirmed)
        stats = row_stats(ix)
        parts = np.unique(components[ix])
        stats.update(ids_in_file=len(ids), observed_times=len(np.unique(t[ix])),
                     fragmented_ids=int((pieces[ids]>1).sum()),
                     direct_components=len(parts), singleton_components=int((sizes[parts]==1).sum()),
                     reprojection_px=_stats(errors[ix]), global_id_split_ratio=_stats(split[ids]),
                     split_xyz_distance_rel=_stats(separation[ids]), split_xyz_in_radii=_stats(normalized[ids]),
                     return_ms=_stats(elapsed[ix]))
        for source in ("flow","stereo"):
            edges = raw[source]["all" if scope=="all" else "either_confirmed"]
            both = raw[source]["both_confirmed" if scope=="confirmed" else "all"]
            _check(stats[source+"_edges_same"]==edges["same"]+both["same"]
                   and stats[source+"_edges_conflict"]==edges["conflict"]+both["conflict"],
                   "双端计数与无向边不一致")
        report[scope] = stats
    with (out/"track_audit.json").open("x", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, allow_nan=False, indent=2)
    return report


DEFINITIONS = {
    "scope":"all 为全部地图观测，confirmed 沿用 identity.npz 的源点 confirmed。目标未核实但编号不同时仍算冲突。",
    "limits":"输入关联参与了建图与相机估计，无法由最终地图倒推出具体边是否进入优化。所有指标均为内部一致性。没有独立身份真值，只使用本阶段冻结输入及分区索引，不读取图像。",
    "flow":"temporal.npy 已通过原生成端的正反光流、相互最近邻和斑点半径条件。本审计不重算光流。相邻是本阶段序列相邻，实际原帧间隔另计。",
    "stereo":"stereo.npy 同时刻的描述子对应。只用双端都落在暗点的直接边统计身份；原始行、双端暗点次数和去重后的暗点对分别列出。",
    "raw_links":"每条唯一暗点对计一次，either_confirmed 至少一端已核实，both_confirmed 两端均已核实。双端无身份的边不能证明一致或冲突。",
    "opportunities":"每个地图观测分别查看前后本阶段时刻及同帧每台其它本阶段相机。每个方向算一次，序列端点不虚设相邻时刻。相机、帧、编号均按起点归属。",
    "agreement":"agree/compared。至少一个同编号且没有异编号为一致，存在异编号即冲突，mixed 是同时出现同编号和异编号的冲突子集。空分母留空。",
    "coverage":"compared/opportunities。未关联等于无直接暗点边加只有未分配目标的机会，空目标视图另列。它们不进入一致率分母。",
    "edge_agreement":"按有向、去重暗点对计算，目标有编号时，同编号数除以同编号加冲突数。与每个方向最多一次的 agreement 分开。",
    "same_given_co_observed":"同编号在目标视图中也有记录时，存在直接同编号边的比例，包含 mixed。",
    "runs":"同机同编号按本阶段时序排列。track_starts 为首次出现，phase_run_starts 同时计缺失本阶段时刻后的重现。direct_run_starts 再计无直接同编号光流的断开。跨机合并后的出现次数另列。",
    "interruptions":"逐同机编号记录断开或原始帧号不连续。missing_phase 为两次观测间缺失的本阶段时刻，excluded_common 为两者间不参与本阶段的公共时刻，missing_frame_numbers 为原始帧号差减一。重现时间只统计缺失本阶段时刻后的再次出现。",
    "geometry":"重投影残差取地图原值。split_ratio 沿用固定相机和位姿下前后段互验误差与斑点半径比。split_xyz_distance_rel 为至少四个时刻时，按独立时段分组从实测射线重新交会的位置差，尺度为相对单位。分组共享位姿与内参，几何不可辨留空。按相机或帧汇总的编号分时指标沿用全局编号。",
    "direct_evidence":"数组行号对应 map.npz 的 rows。第 0、1 列为前后本阶段时刻，第 2+c 列为同帧相机 c。valid 表示有效机会，co 表示同编号另有观测，absent 表示目标视图没有地图观测，same、diff、unassigned 为直接暗点对数量，unconfirmed 是异编号中未核实目标数量。component 是按同编号直接边的连通分量。",
    "unavailable":"未进入地图且没有任何输入边的原始检测在这三个输入中不可见，不能把地图未关联率当成全部检测的漏检率。"
}



def _locations(args):
    """沙箱限相应挂载。直接命令行只允许从输出所在阶段目录读结果。"""
    phase = os.environ.get("PHASE")
    _check(phase in ("train","full"), "PHASE 必须显式为 train 或 full")
    supplied = Path(os.environ.get("OUTPUT","/out"))
    _check(supplied.is_absolute(), "OUTPUT 必须为绝对路径")
    out = supplied.resolve()
    if out == Path("/out"):
        root = Path("/"+phase).resolve(strict=True)
        index = Path("/split/manifest.json")
    else:
        stages = [p for p in out.parents if p.name in ("train","full","eval","reserved")]
        _check(stages and stages[0].name==phase, "输出所在阶段与 PHASE 不符")
        root = stages[0].resolve(strict=True)
        index = root.parent/"split"/"manifest.json"
    # 除阶段结果外，仅允许同一项目的分区清单。显式 SPLIT 也可位于本阶段内。
    source = Path(os.environ.get("SPLIT",str(index))).resolve()
    cli_index = root.parent / "init" / "split" / "split" / "manifest.json"
    _check(source == index or (out != Path("/out") and source == cli_index)
           or source.is_relative_to(root), "分区清单路径超出项目范围")
    paths = [Path(z).resolve() for z in args]
    files = [paths[0], paths[1], *(paths[2]/s for s in ("temporal.npy","stereo.npy"))]
    _check(all(p.is_relative_to(root) for p in paths) and
           all(p.resolve().is_relative_to(root) for p in files), "输入文件跨越阶段目录")
    _check(all(p.is_file() for p in files), "输入文件不完整")
    with source.open(encoding="utf-8") as fp:
        meta = json.load(fp)
    out.mkdir(exist_ok=True,parents=True)
    return paths, out, meta, phase


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("track_audit.py <map.npz> <identity.npz> <links目录>")
    paths, out, meta, phase = _locations(sys.argv[1:])
    report = audit(*paths, out, meta, phase)
    for scope in ("all", "confirmed"):
        stat = report[scope]
        print(scope, "编号", stat["ids"], "观测", stat["observations"],
              "直接分量", stat["direct_components"], "断开编号", stat["fragmented_ids"])
        for kind in ("flow","stereo"):
            print(scope, kind, {k:stat[kind+"_"+k] for k in
                               ("opportunities","agree","conflict","unassociated","agreement","coverage")})
        print(scope, "重现次数", stat["returns"], "重现毫秒", stat["return_ms"],
              "几何重复性", stat["global_id_split_ratio"])
    for kind, direct in report["raw_links"].items():
        print(kind, "全部直接边", direct["all"], "双端核实直接边", direct["both_confirmed"])
