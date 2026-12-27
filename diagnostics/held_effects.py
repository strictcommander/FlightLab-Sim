"""对冻结留机的逐行误差作分层与双留出外参敏感性分析，不向求解器提供参数。"""
import csv
from time import monotonic
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from held_camera import (check, read, rounds, load_round, table, rate, stats, ceiling, summatch,
                         setup, metadata, sensor)


def counts(a, post, front, chosen):
    original, radius = a[:,9],a[:,8]
    before = a[:,10].astype(bool)
    valid = chosen & np.isfinite(post)
    after = valid & front & (post <= radius)
    n, k = int(chosen.sum()), int(valid.sum())
    return dict(total=n,checked=k,not_estimable=n-k,
                original_hits=int(before[chosen].sum()),original_rate=rate(before[chosen].sum(),n),
                post_hits=int(after.sum()),post_observed_rate=rate(after.sum(),k),
                post_rate_lower=rate(after.sum(),n),post_rate_upper=rate(after.sum()+n-k,n),
                retained=int((before&after).sum()),new_hits=int((~before&after).sum()),
                lost=int((before&valid&~after).sum()),still_miss=int((~before&valid&~after).sum()),
                post_behind=int((valid&~front).sum()), improved=int((post[valid]<original[valid]).sum()),
                worsened=int((post[valid]>original[valid]).sum()),
                **stats(original[chosen],"original_px"),**stats(original[valid],"paired_original_px"),
                **stats(post[valid],"post_px"), **stats(original[valid]-post[valid],"reduction_px"))


def cv(d):
    # 与冻结诊断相同的时间半段、局部点号奇偶和 PnP 设置。只留变化幅度与测试误差。
    a, m, model, cam = d["a"], d["m"], d["model"], d["camera"]
    t, ids = a[:,0].astype(int),a[:,2].astype(int)
    K, dist, R, b = [model[s][cam] for s in ("K","dist","R","t")]
    fi = np.searchsorted(model["times"],t)
    X = model["xyz"]
    world = np.vstack([model["rot"][k]@X[p]+model["pos"][k] for k,p in zip(fi,ids)])
    base = world@R.T+b
    uv = np.ascontiguousarray(a[:,6:8])
    half = (t >= len(m["frames"])/2).astype(int)
    part = ids%2
    valid = np.zeros(len(a),int)
    predicted = np.full((len(a),2),np.nan)
    front = np.zeros(len(a),bool)
    folds = []
    for h in (0,1):
        for g in (0,1):
            train = (half!=h)&(part!=g)
            test = (half==h)&(part==g)
            valid[test] += 1
            tr_t, te_t = np.unique(t[train]), np.unique(t[test])
            tr_p, te_p = np.unique(ids[train]), np.unique(ids[test])
            check(not len(np.intersect1d(tr_p,te_p)) and not len(np.intersect1d(tr_t,te_t)),
                  "后验训练与核验的点号或时刻重叠")
            record = dict(**d["key"],test_half=h, test_id_parity=g, train_rows=int(train.sum()),
                          train_frames=len(tr_t),test_frames=len(te_t),train_ids=len(tr_p),test_ids=len(te_p),
                          common_ids=0,common_frames=0,consensus=None,gate_px=None,
                          angle_difference_deg=None,center_difference_rel=None,status="insufficient")
            folds.append(record)
            if train.sum()<6 or not test.any():
                continue
            record["gate_px"] = float(np.median(a[train,8]))
            cv2.setRNGSeed(0)
            ok,rvec,offset,hit = cv2.solvePnPRansac(world[train],uv[train],K,dist,flags=cv2.SOLVEPNP_AP3P,
                                         iterationsCount=5000,reprojectionError=record["gate_px"],confidence=.999)
            if not ok or hit is None or len(hit)<6:
                record["status"] = "no_consensus"
                continue
            A = cv2.Rodrigues(rvec)[0]
            delta = Rotation.from_matrix(A@R.T).magnitude()
            pred = cv2.projectPoints(world[test],rvec,offset,K,dist)[0].reshape(-1,2)
            if not np.isfinite(pred).all():
                record["status"] = "invalid_test_projection"
                continue
            predicted[test] = pred
            front[test] = (world[test]@A.T+offset.ravel())[:,2]>0
            record.update(status="posthoc_only",consensus=len(hit),
                          angle_difference_deg=float(np.degrees(delta)),
                          center_difference_rel=float(np.linalg.norm(R.T@b-A.T@offset.ravel())))
    check(np.all(valid==1), "测试网格未逐行覆盖")
    post = np.linalg.norm(predicted-uv,axis=1)
    for r in folds:
        test = (half==r["test_half"])&(part==r["test_id_parity"])
        r.update(counts(a,post,front,test))
    return dict(predicted=predicted,front=front,post=post,half=half,part=part,z=base[:,2],folds=folds)


def permutation(d, p):
    # 整帧混合上界使用两个不同的留点模型。另列严格分组上界，
    # 后者禁止把投影分配给另一组身份的检测，避免跨组的信息交叉。
    a,m = d["a"],d["m"]
    hits = a[:,13].astype(bool)
    projected = p["predicted"]
    frame_rows = []
    all_old, all_post, group_old, group_post = [], [], [], []
    for i in m["train"]:
        ix = np.flatnonzero(a[:,0]==i)
        checked = ix[np.isfinite(p["post"][ix])]
        original = ceiling(a[ix],a[ix,4:6],hits[ix])
        out = ceiling(a[checked],projected[checked],p["front"][checked])
        all_old.append(original)
        all_post.append(out)
        by_a, by_b = [], []
        for group in (0,1):
            j = checked[p["part"][checked]==group]
            by_a.append(ceiling(a[j],a[j,4:6],hits[j]))
            by_b.append(ceiling(a[j],projected[j],p["front"][j]))
        group_old.extend(by_a)
        group_post.extend(by_b)
        frame_rows.append(dict(**d["key"], index=i, frame=m["frames"][i], tick_ns=d["stream"]["ticks"][i],
                          frozen_ceiling=original["max_relabel"],post_mixed_ceiling_checked=out["max_relabel"],
                          frozen_strict_ceiling_checked=sum(r["max_relabel"] for r in by_a),
                          post_strict_ceiling_checked=sum(r["max_relabel"] for r in by_b),
                          **counts(a[ix],p["post"][ix],p["front"][ix],np.ones(len(ix),bool))))
    return frame_rows, {key+"_"+name:value
                        for key,bb in (("frozen",all_old),("post_mixed",all_post),
                                       ("frozen_strict",group_old),("post_strict",group_post))
                        for name,value in summatch(bb).items()}


def characteristics(d, spec, p):
    m, a, model = d["m"], d["a"], d["model"]
    ids, ti = a[:,2].astype(int), a[:,0].astype(int)
    with np.load(spec[5],allow_pickle=False) as data:
        footprint = data["apparent_radius"][ids]
    fi = np.searchsorted(model["times"],ti)
    ref = int(np.searchsorted(model["times"],model["reference"]))
    orientation = Rotation.from_matrix(model["rot"]@model["rot"][ref].T)
    angle = np.degrees(orientation.magnitude())
    train_err = np.linalg.norm(model["residual"],axis=1)
    groups = np.split(np.argsort(model["rows"][:,0],kind="stable"),
                      np.cumsum(np.unique(model["rows"][:,0],return_counts=True)[1])[:-1])
    check(len(groups)==len(model["times"]), "姿态没有对应训练记录")
    fit = np.asarray([np.median(train_err[g]) for g in groups])
    count = np.asarray([len(g) for g in groups])
    depth = p["z"]
    focal = model["K"][d["camera"],0,0]
    expected = np.divide(footprint*focal,depth,out=np.full(len(depth),np.nan),where=depth>0)
    ratio = np.divide(a[:,8],expected,out=np.full(len(depth),np.nan),where=expected>0)
    return dict(radius_px=a[:,8], marker_depth_rel=depth, expected_radius_px=expected, radius_ratio=ratio,
                rotation_deg=angle[fi], training_median_px=fit[fi], training_rows=count[fi],
                distance_to_center_px=np.linalg.norm(a[:,6:8]-model["K"][d["camera"],:2,2],axis=1))


def layers(d,p,metrics):
    a, key = d["a"],d["key"]
    rows = []
    def one(name, tag, idx, lo=None, hi=None):
        rows.append(dict(**key,axis=name,group=tag,minimum=lo,maximum=hi,
                         times=len(np.unique(a[idx,0])),ids=len(np.unique(a[idx,2])),
                         **counts(a,p["post"],p["front"],idx)))
    for name, x in metrics.items():
        ok = np.isfinite(x)
        if np.any(ok):
            limits = np.percentile(x[ok],[25,50,75])
            which = np.searchsorted(limits,x,side="left")
            for group in range(4):
                idx = ok&(which==group)
                one(name,"Q"+str(group+1),idx,float(x[idx].min()) if idx.any() else None,
                    float(x[idx].max()) if idx.any() else None)
        one(name,"undefined",~ok)
    for j in range(10):
        raw = np.asarray(d["m"]["frames"])
        indices = np.array_split(np.arange(len(raw)),10)[j]
        one("time","T"+str(j+1),np.isin(a[:,0],indices),int(raw[indices[0]]),int(raw[indices[-1]]))
    for label, idx in (("supported",a[:,11]>0),("flow_repeat",a[:,12]>0),
                       ("supported_and_repeated",(a[:,11]>0)&(a[:,12]>0)),
                       ("flow_conflict",d["flow"][:,1]>0),("other",a[:,12]==0)):
        one("overlapping_subsets",label,idx)
    return rows

def detail(d, p, fields, writer):
    a = d["a"]
    raw = d["m"]["frames"]
    for j, row in enumerate(a):
        i = int(row[0])
        ok = bool(np.isfinite(p["post"][j]))
        writer.writerow([d["key"]["physical_camera"],d["key"]["stream"],j,i,raw[i],int(row[2]),int(row[3]),
                         p["half"][j],p["part"][j],row[9],int(row[10]),int(ok),
                         float(p["post"][j]) if ok else None,
                         int(p["front"][j]) if ok else None,
                         int(p["front"][j] and p["post"][j]<=row[8]) if ok else None,
                         *[float(x[j]) if np.isfinite(x[j]) else None for x in fields.values()]])


def audit(delivery, workspace):
    start = monotonic()
    root,out = setup(delivery,workspace,"posterior_cv")
    sources, summaries, folds, groups, frames = [], [], [], [], []
    orig_all, after_all, masks = [], [], []
    with (out/"posterior_rows.csv").open("x",encoding="utf-8-sig",newline="") as fp:
        writer = csv.writer(fp)
        for number,spec in enumerate(rounds(root)):
            d = load_round(spec)
            sources.append(dict(**d["key"],files=list(map(str,spec[2:]))))
            p = cv(d)
            f, limits = permutation(d,p)
            layers_data = characteristics(d,spec,p)
            if not number:
                writer.writerow(["physical_camera","stream","source_row","index","frame","id","raw_detection",
                    "half","id_parity","original_error_px","original_hit","checked","post_error_px",
                    "post_front","post_hit",*layers_data.keys()])
            detail(d,p,layers_data,writer)
            layers_rows = layers(d,p,layers_data)
            a = d["a"]
            fits = d["calibration"]
            within = counts(a,p["post"],p["front"],np.ones(len(a),bool))
            row = dict(**d["key"], **within, **limits,
                       original_static_fit_median_px=fits["source_training_px"]["median"],
                       original_static_fit_p90_px=fits["source_training_px"]["p90"],
                       original_static_fit_n=fits["source_training_px"]["n"],
                       original_static_ray_angle_median_deg=fits["ray_angle_deg"]["median"])
            check(row["post_hits"]==row["post_strict_hits"]==row["post_mixed_hits"] and
                  row["post_strict_max_relabel"]<=row["post_mixed_max_relabel"],"分组上界不守恒")
            check(sum(r["checked"] for r in p["folds"])==row["checked"] and
                  sum(r["total"] for r in f)==len(a), "分组漏报")
            if d["root"] == root/"validation":
                frozen = read(d["root"]/"diagnosis.json")["all_rows"]
                check(row["checked"]==frozen["checked"] and row["post_hits"]==frozen["within_after"]
                      and np.isclose(row["post_px_median"],frozen["alternate"]["median"],rtol=1e-9),
                      "主轮分时分号诊断未复现")
            summaries.append(row)
            groups.extend(layers_rows)
            frames.extend(f)
            folds.extend(p["folds"])
            orig_all.append(a)
            after_all.append(p["post"])
            masks.append(p["front"])
            print(row["stream"],"原始与后验命中",row["original_hits"],row["post_hits"],
                  "严格分组上界",row["frozen_strict_max_relabel"],row["post_strict_max_relabel"],
                  "全帧上界",row["frozen_max_relabel"],row["post_mixed_max_relabel"],
                  "已核对",row["checked"],"/",row["total"],
                  "前后中位",row["original_px_median"],row["post_px_median"],flush=True)
    for name,rows in (("posterior_camera",summaries), ("posterior_folds",folds),
                      ("posterior_groups",groups), ("posterior_frames",frames)):
        table(out,name,rows)
    all_a = np.vstack(orig_all)
    summary = counts(all_a,np.concatenate(after_all),np.concatenate(masks),np.ones(len(all_a),bool))
    for name in ("frozen_max_relabel","frozen_strict_max_relabel","post_mixed_max_relabel",
                 "post_strict_max_relabel","frozen_not_fixable_by_relabel","post_mixed_not_fixable_by_relabel"):
        summary[name] = int(sum(r[name] for r in summaries))
    print("合计",summary)
    metadata(sources,out,start,dict(
        all_observations=summary,
        interpretation="诊断使用了留出相机的实测配对，不能当作盲测精度。每轮控制相机内参、姿态、点和观测不变。不同轮的机体系及相对尺度不共享。",
        crossfit="沿用冻结 diagnose.py。按全序列前后半段和本轮编号奇偶分四组，每次仅以时间与编号都相反的一组求相机外参，另外两组不用，逐行核验剩余一组。门限为训练组检测半径中位数。失败保留分母，数值误差仅由可算行统计。",
        effects="post_strict 为在同一测试组内重排的上限。post_mixed 混合了同一帧两种留点外参，允许跨组调换，只是更宽松的计数上界，不能由一台相机一次实际实现。",
        calibration="只报告外参偏移量，不能排除姿态、时间、点图、内参、遮挡及对应误差相互补偿。静态拟合误差为原冻结校准内部检验。编号留出不保证未识别的多个编号不对应同一实物。",
        scale="预测等效半径为本轮训练图估计的相对半径乘原焦距除原相机深度。比例为检测半径除该估计。忽略表面倾角和局部畸变，不作实物尺寸。角度为相对本轮参考帧的转角。",
        strata="每轮按全外观配对行的各变量四分位分层，同值不拆分；时间按原始序列十等段分组。分层仅描述共变，非因果效应。缺项单列。overlapping_subsets 各组可能重叠，不能相加。",
        boundary="未回写任何求解或匹配值。不导出替代外参、纠正后像点或新配对。"))


if __name__ == "__main__":
    if len(sys.argv)!=3:
        raise SystemExit("held_effects.py <冻结交付目录> <独立输出父目录>")
    audit(*sys.argv[1:])
