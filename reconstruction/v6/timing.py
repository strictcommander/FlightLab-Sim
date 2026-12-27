"""仅用同一分区、原帧连续的直接观测诊断时差。所有结果均不回写建图。"""
import itertools
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from clips import manifest, write_json
from correspond import fundamental, rectify, signed_dist


def _integers(values, name):
    x = np.asarray(values)
    if x.ndim != 1 or (x.size and x.dtype.kind not in "iu"):
        raise ValueError(f"{name}须为整数序列")
    x = x.astype(np.int64, copy=False)
    if np.any(x[1:] <= x[:-1]):
        raise ValueError(f"{name}须严格递增")
    return x


def _axis(meta, seq):
    # 下标只用于取数。原始帧号和压缩前清单下标中任一断开都不能跨越。
    frames = _integers(meta["frames"], "原始帧号")
    src = _integers(meta.get("source_indices", range(len(frames))), "来源下标")
    idx = _integers(list(seq), "分区下标")
    if len(src) != len(frames) or (len(src) and src[0] < 0):
        raise ValueError("来源下标与原始帧号不对应")
    if len(idx) and (idx[0] < 0 or idx[-1] >= len(frames)):
        raise ValueError("分区下标越界")
    connected = ((np.diff(idx) == 1) & (np.diff(src[idx]) == 1)
                 & (np.diff(frames[idx]) == 1))
    return idx, connected


def continuous_centers(meta, seq, lag):
    """返回清单下标列表。中心前后各 lag 个原始时刻必须全部在同一分区。"""
    if not isinstance(lag, (int, np.integer)) or lag < 0:
        raise ValueError("窗口半径须为非负整数")
    idx, connected = _axis(meta, seq)
    if lag == 0:
        return idx.tolist()
    if len(idx) <= 2*lag:
        return []
    # 断点的累计数在左右端点相等，等价于中间所有相邻帧都连续。
    cut = np.r_[0, np.cumsum(~connected)]
    return idx[lag:-lag][cut[2*lag:] == cut[:-2*lag]].tolist()


def _clocks(meta, seq, count):
    # 只读取本分区的时间戳。先对整数纳秒作差，以免大时钟原点损失精度。
    if meta["time_unit"] != "ns":
        raise ValueError("时间戳单位须为纳秒")
    idx, connected = _axis(meta, seq)
    if not len(idx) or not 1 <= count <= len(meta["streams"]):
        raise ValueError("没有可用的时钟分区")
    ticks = []
    for s in meta["streams"][:count]:
        if len(s["ticks"]) != len(meta["frames"]):
            raise ValueError("时钟和原始帧号长度不符")
        ticks.append(_integers([s["ticks"][i] for i in idx], "分区时间戳"))
    ticks = np.stack(ticks)
    rel = (ticks - ticks[0]).astype(float)*1e-9
    offset = np.median(rel, axis=1)
    jitter = np.abs(rel-offset[:, None]).max(axis=1)
    dt = np.diff(ticks, axis=1)[:, connected].astype(float)*1e-9
    n = len(meta["frames"])
    # 未选时刻没有时钟值，绝不以相邻索引或平均周期补时。
    periods = np.full((count, n), np.nan)
    periods[:, idx[:-1][connected]] = dt
    typical = np.median(dt, axis=1).tolist() if dt.shape[1] else [None]*count
    summary = dict(stamp_cameras=list(range(count)), stamp_times=len(idx),
                   consecutive_intervals=int(connected.sum()), discontinuities=int((~connected).sum()),
                   interval_s=typical, offset_s=offset.tolist(), residual_stamp_max_s=jitter.tolist(),
                   stamp_note="同号帧相对第 0 机的时间戳差。周期只统计原帧连续的间隔。"
                              "视频呈现时钟不等同曝光时钟，非等间隔本身不能证明丢帧。")
    return periods, summary


def _window(rows, a, b, meta, seq, lag):
    # 主分母为 A 机全部观测。时间窗缺口和 B 机同号观测缺失分别计数。
    tt, cc, jj, _ = rows.T
    centers = continuous_centers(meta, seq, lag)
    inside = np.zeros(len(meta["frames"]), bool)
    inside[seq[lag:-lag]] = True
    valid = np.zeros_like(inside)
    valid[centers] = True
    query = np.flatnonzero(cc == a)
    m = query[valid[tt[query]]]
    source = np.flatnonzero(cc == b)
    # 稀疏查表，避免按最大帧号与最大点号的乘积开辟矩阵。
    stride = int(jj.max())+1 if len(rows) else 1
    key = tt.astype(np.int64)*stride + jj
    source = source[np.argsort(key[source])]
    actual = key[source]
    offsets = np.arange(-lag, lag+1)
    wanted = key[m, None] + offsets*stride
    pos = np.searchsorted(actual, wanted)
    ok = (np.r_[actual, -1][pos] == wanted).all(axis=1)
    peer = source[pos[ok]]
    within = int(inside[tt[query]].sum())
    doc = dict(cameras=[int(a), int(b)], radius_frames=lag,
               partition_times=len(seq), edge_times=len(seq)-int(inside.sum()),
               gap_times=int(inside.sum())-len(centers), continuous_times=len(centers),
               query_observations=len(query), peer_observations=len(source),
               edge_observations=len(query)-within, gap_observations=within-len(m),
               missing_peer_observations=int((~ok).sum()),
               common=int(ok.sum()), times=len(np.unique(tt[m[ok]])))
    if not len(centers):
        doc["reason"] = "no_continuous_window"
    elif not len(m):
        doc["reason"] = "no_query_in_continuous_window"
    elif not ok.any():
        doc["reason"] = "no_complete_peer_track"
    return m[ok], peer, doc


def window_extremes(frames, delta, lag):
    """在所有数量最多的不重叠时窗中，计算符号检验的上下界。

    只保留最大基数前缀。相同非平局数时，胜数越多，单侧尾概率越小。
    因此逐前缀保存每个非平局数的最小和最大胜数即可，无需枚举组合。
    """
    frames = np.asarray(frames, np.int64)
    delta = np.asarray(delta, float)
    if (not len(frames) or frames.ndim != 1 or frames.shape != delta.shape or
            not np.all(np.isfinite(delta)) or np.any(np.diff(frames) <= 0) or lag < 1):
        raise ValueError("选窗输入非法")
    lengths, counts, tables = [0], [1], [{0: (0, 0)}]
    compatible = np.searchsorted(frames, frames-2*lag, side="left")
    for i, diff in enumerate(delta):
        back = int(compatible[i])
        skip, take = lengths[i], lengths[back]+1
        record = tables[i].copy() if skip >= take else {}
        if take >= skip:
            gain, valid = int(diff > 0), int(diff != 0)
            for seen, (minimum, maximum) in tables[back].items():
                n = seen+valid
                lower, upper = minimum+gain, maximum+gain
                if n in record:
                    lo, hi = record[n]
                    lower, upper = min(lo, lower), max(hi, upper)
                record[n] = lower, upper
        lengths.append(max(skip, take))
        counts.append((counts[i] if skip >= take else 0)+(counts[back] if take >= skip else 0))
        tables.append(record)
    choices = []
    for n, pair in tables[-1].items():
        for won in sorted(set(pair)):
            p = float(binomtest(won, n, .5, alternative="greater").pvalue) if n else 1.
            choices.append((p, n, won))
    low, high = min(choices), max(choices)
    return dict(nonoverlap=lengths[-1], maximum_sets=str(counts[-1]), one_sided=high[0],
                non_ties=high[1], wins=high[2], lowest_one_sided=low[0],
                best_non_ties=low[1], best_wins=low[2])


def lag_scan(rows, xy, r, a, b, meta, seq, lag=2):
    if lag < 1:
        raise ValueError("整帧扫描至少需要左右各一帧")
    m, peer, doc = _window(rows, a, b, meta, seq, lag)
    offsets = np.arange(-lag, lag+1)
    doc.update(lags=offsets.tolist(), status="no_common_observations",
               nonoverlapping_windows=0)
    if not len(m):
        return doc
    f = fundamental(r, a, b)
    if not np.any(f):
        return dict(doc, status="unresolved", reason="zero_baseline")
    x = rectify(xy[m], r, a)
    y = rectify(xy[peer].reshape(-1, 2), r, b).reshape(len(m), -1, 2)
    err = np.abs(np.column_stack([signed_dist(f, x, v) for v in y.transpose(1, 0, 2)]))
    if not np.isfinite(err).all():
        return dict(doc, status="unresolved", reason="invalid_epipolar_distance")
    scores = np.median(err, axis=0)
    # 帧内像点相关，按时刻汇总，平局单列，不能由数组下标决定胜负。
    t = rows[m, 0]
    ts, size = np.unique(t, return_counts=True)
    pertime = np.array([np.median(e, axis=0)
                        for e in np.split(err[np.argsort(t)], np.cumsum(size)[:-1])])
    wins = pertime == pertime.min(axis=1, keepdims=True)
    unique = wins.sum(axis=1) == 1
    frames = np.asarray(meta["frames"])[ts]
    samples = []
    for i, frame in enumerate(frames):
        if not samples or frame-frames[samples[-1]] > 2*lag:
            samples.append(i)
    best = np.flatnonzero(scores == scores.min())
    doc.update(status="unresolved", median_px=scores.tolist(), best_lag=None,
               per_time_best_counts=wins[unique].sum(axis=0).tolist(),
               per_time_ties=int((~unique).sum()), nonoverlapping_windows=len(samples))
    if len(best) != 1:
        return dict(doc, reason="tied_lags")
    k = int(best[0])
    delta = pertime - pertime[:, k, None]
    trials = []
    for other in range(len(offsets)):
        if other == k:
            continue
        test = window_extremes(frames, delta[:, other], lag)
        if test["nonoverlap"] != len(samples):
            raise ValueError("动态规划与等长窗口的最早结束策略基数不符")
        trials.append(dict(against=int(offsets[other]), **test))
    # 从同一组候选选出的最小值，计入全部有向成对比较。
    family = len(offsets)*(len(offsets)-1)
    for row in trials:
        row["adjusted_upper"] = min(1., row["one_sided"]*family)
        row["adjusted_lower"] = min(1., row["lowest_one_sided"]*family)
    doc.update(best_lag=int(offsets[k]), comparisons=trials,
               rule="固定相机对，所有最大基数非重叠选窗的最差单侧概率乘以候选有向对数。",
               correction=family,
               assumption="互不重叠的时窗方向可交换，相关运动仍可能导致偏差")
    if all(row["one_sided"]*family < .05 for row in trials):
        doc["status"] = "identified" if k == lag else "shifted"
    else:
        doc["reason"] = "insufficient_nonoverlap_evidence"
    return doc


def _velocity(y3, left, right):
    """真实相邻三点的不等步长中心差分，不构造任何缺失时刻的坐标。"""
    if (not np.isfinite(left).all() or not np.isfinite(right).all()
            or np.any(left <= 0) or np.any(right <= 0)):
        raise ValueError("亚帧时间窗内缺少正的相邻时间间隔")
    l, r = left[:, None], right[:, None]
    return (r*(y3[:, 1]-y3[:, 0])/l + l*(y3[:, 2]-y3[:, 1])/r)/(l+r)


def estimate_delay(rows, xy, r, a, b, meta, seq, periods, *, symmetric=False):
    m, peer, doc = _window(rows, a, b, meta, seq, 1)
    doc.update(status="unobservable", minimum_common=20, minimum_times=5,
               assumption="以同号帧为中心，在第二机的实际时间轴上局部线性化")
    if symmetric:
        # 仅按中心时刻和点号的共同支持取交集。绝不按残差决定入选样本。
        other, own, backward = _window(rows, b, a, meta, seq, 1)
        _, left_id, right_id = np.intersect1d(m, own[:, 1], assume_unique=True, return_indices=True)
        m, peer, own = m[left_id], peer[left_id], own[right_id]
        if not np.array_equal(peer[:, 1], other[right_id]):
            raise ValueError("双向窗口与中心匹配不一致")
        doc.update(assumption="两台相机各有三帧直接观测，围绕共同中间时刻对称线性化",
                   forward_common=doc["common"], reverse_common=backward["common"],
                   missing_own_track=doc["common"]-len(m), common=len(m),
                   times=len(np.unique(rows[m, 0])))
        if not len(m):
            # 若时间轴或单向轨迹本身已经断开，保留最先阻断计算的原因。
            if "reason" not in doc:
                doc["reason"] = "no_complete_symmetric_tracks"
            return doc
    if not len(m):
        return doc
    times, groups = np.unique(rows[m, 0], return_inverse=True)
    used_intervals = np.union1d(times-1, times)
    intervals = periods[np.ix_([a, b] if symmetric else [b], used_intervals)].ravel()
    doc.update(interval_count=len(intervals), min_interval_s=float(intervals.min()),
               median_interval_s=float(np.median(intervals)), max_interval_s=float(intervals.max()))
    if len(m) < 20 or len(times) < 5:
        return dict(doc, reason="insufficient_observations_or_times")
    x = rectify(xy[m], r, a)
    y3 = rectify(xy[peer].reshape(-1, 2), r, b).reshape(len(m), 3, 2)
    y = y3[:, 1]
    f = fundamental(r, a, b)
    l = x@f[:, :2].T+f[:, 2]
    h = y@f[:2, :]+f[2]
    norm = np.sqrt((l[:, :2]**2+h[:, :2]**2).sum(axis=1))
    if not np.isfinite(norm).all() or np.any(norm <= 0):
        return dict(doc, reason="undefined_epipolar_direction")
    error = signed_dist(f, x, y)
    t = rows[m, 0]
    rate = _velocity(y3, periods[b, t-1], periods[b, t])
    deriv = np.sum(rate*l[:, :2], axis=1)/norm
    if symmetric:
        x3 = rectify(xy[own].reshape(-1, 2), r, a).reshape(len(m), 3, 2)
        rate_a = _velocity(x3, periods[a, t-1], periods[a, t])
        # 正时差表示相机 B 较晚，A 和 B 分别偏移相对时差的一半。
        deriv = .5*(deriv - np.sum(rate_a*h[:, :2], axis=1)/norm)
    # 几何偏差可能被误认作时差，先扣除基础矩阵的一阶干扰空间。
    u = np.column_stack(((x-r["K"][a, :2, 2])/r["K"][a, 0, 0], np.ones(len(x))))
    v = np.column_stack(((y-r["K"][b, :2, 2])/r["K"][b, 0, 0], np.ones(len(x))))
    H = (u[:, :, None]*v[:, None, :]).reshape(-1, 9)/norm[:, None]
    A, sg, _ = np.linalg.svd(H, full_matrices=False)
    if sg[7] <= 1e-10*sg[0]:
        return dict(doc, reason="geometry_rank_deficient")
    span = A[:, :8]
    left = deriv-span@(span.T@deriv)
    doc["rate_rms_px_s"] = float(np.sqrt(np.mean(left**2)))
    if np.linalg.norm(left) < 1e-8:
        return dict(doc, reason="time_indistinguishable_from_geometry")
    design = np.column_stack([span, deriv])
    w = np.ones(len(m))
    for step in range(12):
        M = design*w[:, None]
        coef, _, rank, _ = np.linalg.lstsq(M, error*w, rcond=None)
        if rank < 9:
            return dict(doc, reason="weighted_design_rank_deficient")
        e = error-design@coef
        if step < 11:
            scale = max(.25, float(np.median(np.abs(e))/.67449))
            w = (1+(e/(2.385*scale))**2)**-.5
    # 影响量与最后一次拟合使用相同权重。按时刻聚类，区间仅作局部诊断。
    Q, R = np.linalg.qr(M, mode="reduced")
    influence = (Q@np.linalg.solve(R.T, np.eye(9)[-1]))*e*w
    # 固定最后一轮权重，逐条删除时差系数的解析变化仅用于敏感性诊断。
    # 不稳定项单独计数，不用异常点筛除或新权重修饰任何结果。
    leverage = np.einsum("ij,ij->i", Q, Q)
    stable = 1-leverage > np.sqrt(np.finfo(float).eps)
    shift = -influence[stable]/(1-leverage[stable])
    doc["fixed_weight_deletions"] = dict(
        total=len(m), ill_conditioned=int((~stable).sum()), max_leverage=float(leverage.max()),
        maximum_change_s=float(np.max(np.abs(shift))) if len(shift) else None,
        sign_reversals=int(np.sum((coef[-1]+shift)*coef[-1] < 0)),
        interpretation="每次仅去掉一个中心观测方程，保留末轮权重、干扰空间及其他方程。")
    sums = np.bincount(groups, weights=influence)
    se = np.linalg.norm(sums)*np.sqrt(len(times)/(len(times)-1))
    bound = 1.96*se
    # 一阶近似须在每个实际使用的相邻间隔内成立，不能以跨空档的长周期放宽范围。
    limit = doc["min_interval_s"]/2
    doc.update(delay_s=float(coef[-1]), cluster_se_s=float(se), local_limit_s=limit,
               interval95_s=[float(coef[-1]-bound), float(coef[-1]+bound)],
               median_abs_raw_px=float(np.median(abs(error))),
               rate_model="nonuniform_centered_direct_differences",
               fitted_bias_median_px=float(np.median(abs(e))))
    if abs(coef[-1])+bound >= limit:
        return dict(doc, status="uncertain", reason="outside_local_interval")
    return dict(doc, status="observable")


def graph(gaps,delays):
    # 求解各相机相对最早编号相机的曝光延迟，保留全部边及其闭环冲突。
    labels=sorted({c for row in gaps for c in row['cameras']})
    index={k:i for i,k in enumerate(labels)}
    cols=max(0,len(labels)-1)
    B=[]
    observations=[]
    uncertainty=[]
    edges=[]
    for gap,delay in zip(gaps,delays,strict=True):
        if gap.get('status')!='identified' or delay.get('status')!='observable':
            continue
        a,b=gap['cameras']
        v=np.zeros(len(labels))
        v[index[a]]=-1
        v[index[b]]=1
        B.append(v[1:])
        observations.append(delay['delay_s'])
        uncertainty.append(delay['cluster_se_s'])
        edges.append([a,b])
    result=dict(cameras=labels,edges=edges,unknowns=cols,independent_edges_assumed=False)
    if not B:
        return dict(result,rank=0,status='unobservable')
    B=np.asarray(B)
    rank=int(np.linalg.matrix_rank(B))
    if rank<cols:
        return dict(result,rank=rank,status='disconnected')
    y=np.asarray(observations)
    shifts=np.linalg.lstsq(B,y,rcond=None)[0]
    residual=y-B@shifts
    # 不假设边独立。把所有边的边际区间上界按绝对系数相加。
    sensitivity=np.linalg.solve(B.T@B,B.T)
    width=1.96*np.abs(sensitivity)@np.asarray(uncertainty)
    tolerance=1.96*np.asarray(uncertainty)+np.abs(B)@width
    inconsistent=bool((np.abs(residual)>tolerance+np.finfo(float).eps).any())
    return dict(result,rank=rank,status='inconsistent' if inconsistent else 'conditional',
                excess_equations=len(y)-rank,offset_s=[0.,*shifts.tolist()],
                residual_s=residual.tolist(),sensitivity_s=[0.,*width.tolist()])


def report(q, xy, r, meta):
    """保留交付入口的四参数接口。训练阶段不纳入留机及留时的时钟统计。"""
    phase = os.environ["PHASE"]
    if phase not in ("train", "full", "fold", "test"):
        raise ValueError("同步诊断只接受建图分区或独立测试")
    train = phase == "train"
    count = int(meta["blind"]) if train else len(meta["streams"])
    seq = list(meta["train"]) if train else list(range(len(meta["frames"])))
    if (phase == "fold" or meta.get("scope") == "four_camera_training_times") and (
            "source_indices" not in meta or list(meta["train"]) != seq):
        raise ValueError("四机留时分区缺少完整的原清单下标")
    q, xy = np.asarray(q), np.asarray(xy)
    if (q.ndim != 2 or q.shape[1] != 4 or q.dtype.kind not in "iu"
            or xy.shape != (len(q), 2) or not np.isfinite(xy).all()):
        raise ValueError("观测表或像点格式错误")
    q = q.astype(np.int64, copy=False)
    if np.any(q < 0) or np.any(q[:, 1] >= count) or not np.isin(q[:, 0], seq).all():
        raise ValueError("观测超出同步诊断分区")
    if any(len(np.unique(q[:, [0, 1, col]], axis=0)) != len(q) for col in (2, 3)):
        raise ValueError("同帧同机编号或检测不唯一，无法构造直接观测窗")
    periods, stamps = _clocks(meta, seq, count)
    pairs = list(itertools.combinations(range(count), 2))
    gaps = [lag_scan(q, xy, r, a, b, meta, seq) for a, b in pairs]
    delays = [estimate_delay(q, xy, r, a, b, meta, seq, periods) for a, b in pairs]
    reverse_gaps = [lag_scan(q, xy, r, b, a, meta, seq) for a, b in pairs]
    reverse = [estimate_delay(q, xy, r, b, a, meta, seq, periods) for a, b in pairs]
    joint = [estimate_delay(q, xy, r, a, b, meta, seq, periods, symmetric=True) for a, b in pairs]
    consensus = []
    for g, h in zip(gaps, reverse_gaps, strict=True):
        paired = g["status"] == h["status"] == "identified"
        consensus.append(dict(cameras=g["cameras"], status="identified" if paired else "unresolved",
                              forward=g["status"], reverse=h["status"]))
    for gap, delay in zip(gaps+reverse_gaps+consensus, delays+reverse+joint, strict=True):
        delay["integer_status"] = gap["status"]
        if gap["status"] != "identified" and delay["status"] == "observable":
            delay.update(status="uncertain", reason="zero_integer_lag_not_identified")
    return dict(**stamps, relative_clock=graph(consensus, joint), integer=gaps, fractional=joint,
                consensus_integer=consensus, reverse_integer=reverse_gaps,
                forward_only=dict(fractional=delays, relative_clock=graph(gaps, delays)),
                reverse_only=dict(fractional=reverse, relative_clock=graph(reverse_gaps, reverse)),
                clock_basis="双向整帧均支持同号，亚帧用两机各自连续三帧共同观测。单向仅作诊断。",
                unit="s", lag_unit="source_frame", applied_to_model=False,
                scope=meta.get("scope", phase), input_observations=len(q),
                sign="正秒差表示同号帧中第二机较晚。正整帧 k 比较第一机 f 和第二机 f+k。",
                denominator="第一机全部直接观测 = 边界 + 时间断窗 + 第二机同号观测不全 + 共同观测。"
                            "双向亚帧还须扣除第一机自身三帧不全。时刻分母取本分区清单，未列入公共清单的画面不在分母中。",
                note="原始帧号只定义顺序和整帧窗，时间戳只定义秒差及速度。"
                     "时差受建图身份和几何约束，仅作内部诊断，不对缺帧插值，不移动测量。")


if __name__ == "__main__":
    from grow import load_map
    path = sys.argv[1]
    r, _, _, q, _, _ = load_map(path)
    with np.load(path, allow_pickle=False) as z:
        a = report(q, z["xy"], r, manifest())
    for gap, dt in zip(a["integer"], a["fractional"], strict=True):
        print(gap["cameras"], gap["common"], gap["times"], gap["status"], dt["status"],
              dt["common"], dt.get("delay_s"), dt.get("cluster_se_s"))
    write_json(Path(os.environ.get("OUTPUT", "/out"))/"timing.json", a)
