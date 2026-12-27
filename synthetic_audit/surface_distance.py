"""仅隔离评估器使用。冻结网格按已有变换对齐，不重新配准，不依据置信度裁面。"""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
from scipy.spatial import cKDTree

from surface_metrics import Surface, check, exterior


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


def read(path):
    with Path(path).open(encoding="utf-8") as fp:
        return json.load(fp)


def native(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x).__name__)


def frac(n, d):
    return float(n/d) if d else None


def stats(x):
    x = np.asarray(x)
    finite = x[np.isfinite(x)]
    report = dict(n=len(x), finite=len(finite), invalid=len(x)-len(finite))
    if len(finite):
        report.update(mean=finite.mean(), median=np.median(finite), p90=np.percentile(finite,90),
                      p95=np.percentile(finite,95), p99=np.percentile(finite,99),
                      rms=np.sqrt(np.mean(finite**2)), maximum=finite.max())
    return report


def cdf_error(n):
    return min(1.,np.sqrt(np.log(40.)/(2*n))) if n else None


def rotation(value):
    q = np.asarray(value,float)
    check(q.shape == (3,3) and np.linalg.det(q)>0 and np.allclose(q @ q.T,np.eye(3),atol=1e-8,rtol=0),
          "输入不满足保向刚性旋转条件")
    return q


def load_prediction(path, report, audit):
    check(audit["status"] in ("ok","partial"), "上游评估未确定有效规范")
    gauge = audit["gauge"]
    w, b = gauge["world"], gauge["body"]
    check(w["solved"] and b["solved"], "世界或机体系未完成对齐")
    scale = float(b["scale"])
    shift = np.asarray(b["translation_m"],float)
    Q = rotation(b["rotation"])
    check(scale > 0. and scale == w["scale"] and shift.shape == (3,) and np.isfinite(shift).all(),
          "机体系与世界尺度不一致或变换非法")
    report["alignment"] = dict(scale=scale, scale_observable=False,
         note="复用冻结评估报告的唯一机体系变换 X真 = s Q X模型 + d。米制数值是对齐后误差，绝对尺度未从影像独立确定。")
    with np.load(path,allow_pickle=False) as raw:
        vertices = np.asarray(raw["vertices"],float)
        faces = raw["faces"]
    check(vertices.ndim == 2 and vertices.shape[1] == 3 and np.isfinite(vertices).all(), "网格顶点非法")
    check(faces.ndim == 2 and faces.shape[1] == 3 and faces.dtype.kind in "iu" and np.all(faces>=0)
          and np.all(faces<len(vertices)), "三角面索引越界")
    surface = Surface((scale*(vertices @ Q.T)+shift)[faces])
    report["prediction"] = dict(vertices=len(vertices), submitted_faces=len(faces), positive_area_faces=surface.n,
          zero_area_faces=surface.zero, area_m2=surface.total,
          note="所有正面积面双面参与。零面积退化面另计。开边不补面，重叠的预测三角片按提交的面积计重。")
    return surface


def read_views(root, meta, audit):
    names = [s["id"] for s in meta["streams"]]
    frames = meta["frames"]
    n = len(frames)
    census = audit["census"]
    cams = read(root/"cameras.json")
    check(census["streams"] == names and census["blind_index"] == meta["blind"]
          and census["common_times"] == n and len(set(frames)) == n and set(names) == set(cams)
          and len(names) == len(cams), "冻结报告、清单和真值机位或帧数不一致")
    train, test, bg = sorted(meta["train"]), sorted(meta["test"]), sorted(meta["background"])
    check(sorted(train+test+bg)==list(range(n)) and meta["time_unit"]=="ns"
          and train[::2]==census["association_times"] and train[1::2]==census["other_train_times"]
          and test==census["test_times"] and bg==census["background_times"], "分区或时钟不一致")
    mode = audit["scope"]["mode"]
    check(mode in ("train","fold","full"), "评估模式未明确")
    poses = {}
    with (root/"frames.jsonl").open(encoding="utf-8") as fp:
        for line in fp:
            item = json.loads(line)
            fi = item["index"]
            check(fi not in poses,"真值帧编号重复")
            poses[fi] = rotation(item["R"]), np.asarray(item["t"],float), item["timestamp"]
    result = []
    for i, fi in enumerate(frames):
        q, p, stamp = poses[fi]
        for c, name in enumerate(names):
            check(stamp == meta["streams"][c]["ticks"][i], "原始时钟不匹配")
            cam = cams[name]
            r, t = rotation(cam["R"]), np.asarray(cam["t"],float)
            R, T = r @ q, r @ p+t
            check(T.shape==(3,) and np.isfinite(T).all(), "真值位姿非法")
            center = -R.T @ T
            k = np.asarray(cam["K"],float)
            check(k.shape==(3,3) and k[0,0]>0 and k[1,1]>0 and k[0,1]==k[1,0]==0,
                  "真值需要无斜切内参")
            is_blind = c == meta["blind"]
            allowed = mode == "full" or i in train and (mode == "fold" or not is_blind)
            split = ("background" if i in bg else
                     ("test_blind" if is_blind else "test_seen_camera") if i in test else
                     "blind_train" if is_blind else "other_train" if i in train[1::2] else "association")
            result.append(dict(time=i, frame=fi, camera=c, physical=name, group=split,
                               available=allowed, R=R, center=center, K=k, k1=cam["k1"],
                               w=int(cam["width"]), h=int(cam["height"]), stream_number=sorted(names).index(name)))
    return result


def image_rays(view, count, seed):
    # 按物理机位和原始帧号独立播种，改变求解器的相机次序不会改动采样像素。
    w, h, K = view["w"], view["h"], view["K"]
    total = w*h
    check(w > 0 and h > 0, "图像尺寸非法")
    rng = np.random.default_rng([seed,4,view["stream_number"],view["frame"]])
    selected = np.arange(total) if count >= total else rng.choice(total,count,replace=False)
    uv = np.column_stack((selected%w, selected//w))
    xy = (uv-K[:2,2])/K.diagonal()[:2]
    k = view["k1"]
    if k:
        r = np.linalg.norm(xy,axis=1)
        a = np.sqrt(3.*abs(k))
        v = 1.5*a*r
        if k > 0.:
            root = 2.*np.sinh(np.arcsinh(v)/3.)/a
        else:
            check(np.all(v<1.),"真值光线不在径向可逆域")
            root = 2.*np.sin(np.arcsin(v)/3.)/a
        xy *= np.divide(root,r,out=np.ones_like(r),where=r>0)[:,None]
    return selected, np.column_stack((xy,np.ones(len(xy)))) @ view["R"]


def visible_samples(view, surface, x, known):
    # 真值相机发往连续表面样本。只要更近处存在任意一片表面，该样本就不算首交。
    ids = np.flatnonzero(~known)
    if not len(ids):
        return
    d = x[ids]-view["center"]
    local = d @ view["R"].T
    pos = local[:,2] > 0
    xy = local[pos,:2] / local[pos,2:]
    K = view["K"]
    q = view["k1"]*np.sum(xy*xy,axis=1)
    uv = K[:2,2]+xy*((1.+q)[:,None]*K.diagonal()[:2])
    inside = (1.+3.*q > 0.) & np.all((uv >= -.5) & (uv < [view["w"]-.5,view["h"]-.5]),axis=1)
    use = np.flatnonzero(pos)[inside]
    first = surface.cast(view["center"],d[use])
    known[ids[use[np.isclose(first,1.,rtol=0.,atol=1e-9)]]] = True


def paired_visible(directions, first, second):
    # 只在同一幅图的两个首交点集之间求最近邻。缺少对侧首交时显式记为无匹配。
    a, b = np.isfinite(first), np.isfinite(second)
    result = np.full(len(first),np.nan)
    if a.any() and b.any():
        p = directions[a]*first[a,None]
        q = directions[b]*second[b,None]
        result[a] = cKDTree(q).query(p)[0]
    return result


def cast_view(view, j, truth, prediction, count, seed):
    selected, d = image_rays(view,count,seed)
    t = truth.cast(view["center"],d)
    p = prediction.cast(view["center"],d)
    keep = np.isfinite(t) | np.isfinite(p)
    t, p, d = t[keep], p[keep], d[keep]
    obs = dict(view=np.full(len(t),j,np.int32), pixel=selected[keep].astype(np.int32),
               truth_z_m=t, predicted_z_m=p, ray_length=np.linalg.norm(d,axis=1),
               truth_first_to_predicted_first_m=paired_visible(d,t,p),
               predicted_first_to_truth_first_m=paired_visible(d,p,t))
    record = {k:view[k] for k in ("time","frame","camera","physical","group","available","w","h")}
    record.update(pixels=view["w"]*view["h"], rays=len(selected), union=int(keep.sum()),
                  truth=int(np.isfinite(t).sum()), predicted=int(np.isfinite(p).sum()))
    record["common"] = record["truth"]+record["predicted"]-record["union"]
    record["iou"] = frac(record["common"],record["union"])
    return record, obs


def ray_group(views, data, ids):
    record = [views[i] for i in ids]
    n = sum(row["rays"] for row in record)
    population = sum(row["pixels"] for row in record)
    sel = np.isin(data["view"],ids)
    z = data["truth_z_m"][sel]
    p = data["predicted_z_m"][sel]
    left, right = np.isfinite(z), np.isfinite(p)
    both = left & right
    a, b, common = int(left.sum()), int(right.sum()), int(both.sum())
    delta = p[both]-z[both]
    absolute = np.abs(delta)
    interval = None
    if n:
        # 各幅独立不放回抽样。交集率与并集率分别取 Hoeffding 界，再用并集界给比值区间。
        eps = 0. if n == population else np.sqrt(np.log(80.)/(2*n))
        lo, hi = common/n, len(z)/n
        if len(z) or eps:
            interval = [max(0.,lo-eps)/(hi+eps), min(1.,(lo+eps)/(hi-eps)) if hi>eps else 1.]
    return dict(views=len(record), image_pixels=population, sampled_rays=n, truth_hits=a, predicted_hits=b,
        union=len(z), common=common, neither=n-len(z), missed=a-common, leakage=b-common,
        iou=frac(common,len(z)), iou_sampling_bound_95=interval, missed_fraction=frac(a-common,a),
        leakage_fraction=frac(b-common,b), depth_coverage=frac(common,a),
        signed_z_m=stats(delta), absolute_z_m=stats(absolute),
        common_ray_distance_m=stats(absolute*data["ray_length"][sel][both]),
        visible_truth_to_prediction_m=stats(data["truth_first_to_predicted_first_m"][sel][left]),
        visible_prediction_to_truth_m=stats(data["predicted_first_to_truth_first_m"][sel][right]))


def area_metrics(surface, samples, measured, seen, train_seen):
    n = len(samples)
    def subset(mask):
        stats_m = stats(measured[mask])
        return dict(count=int(mask.sum()), fraction=frac(mask.sum(),n),
                    estimated_area_m2=frac(mask.sum()*surface.total,n), to_opposite_surface_m=stats_m,
                    distance_cdf_halfwidth_95=cdf_error(stats_m["finite"]))
    return dict(area_m2=surface.total, fraction_halfwidth_95=cdf_error(n),
                all=subset(np.ones(n,bool)), observed=subset(seen),
                solver_view_set=subset(train_seen), unobserved=subset(~seen))


NOTES = dict(
    geometry="使用真值相机、镜头与位姿投射同一机体系；只衡量已对齐形状，不把估计姿态或内参误差混入。",
    boundary="真值为闭凸实体并集边界。扣除相交体内部面、重复外壁和反向密合接缝；背面及不可见的边界仍参与全部表面。",
    visibility="首交按双面三角形求最近正深度。每个连续面积样本投向所有真实视图；在画内且首次交点参数与一相差不超过 1e-9 才算该视图可见。",
    distances="面积距离按三角片面积正比、片内均匀抽样，计算到对面整张网格连续三角片的最短距离。分组只限制源表面，双向分别报告。",
    view_set="observed 包含所有真实时刻和机位。solver_view_set 限此模式可用的动态视图，并不声称求解器真的使用了这些像素。",
    first_hits="可见双向距离限同一图中的两组首交样点，取对侧最近首交点。受像素采样间距影响，对侧无首交记无效。不可用背面替代。",
    samples="每幅从整数像素中心独立等概率不放回抽样，按所抽射线汇总。轮廓 IoU 分母为至少一方命中。漏失率分母是真值命中，漏出率分母是预测命中。",
    depth="Z 深度以预测减真值，只有共同命中才有深度误差；沿射线欧氏距离另列。无命中不计零，空并集的 IoU 未定义。",
    uncertainty="95% 界只量化固定场景的随机抽样。IoU 用交并集两率的保守界；面积比例及距离分布用 DKW 单项界。分位数为样本值，最大值并非连续表面上界。",
    evidence="证据按视图顺序存储并集射线。pixel 为行优先线性像素号，inf 表示未命中，NaN 表示不可计算；未入并集的背景仍在各视图分母内。")


def evaluate(truth, mesh, audit, manifest, out, rays=4096, samples=4096, seed=12673):
    root, out = Path(truth), Path(out)
    out.mkdir(parents=True,exist_ok=True)
    summary, file = out/"surface_distance.json", out/"surface_distance.npz"
    if any(x.exists() or x.is_symlink() for x in (file,summary)):
        raise FileExistsError("评估文件已存在，不能覆盖")
    start = time.monotonic()
    report = dict(status="failed",stage="truth",started_bjt=now(),pid=os.getpid(),notes=NOTES,
                  settings=dict(seed=seed, rays_per_view=rays, area_samples_per_side=samples))
    try:
        check(rays>0 and samples>0 and seed>=0,"抽样数必须为正，种子必须非负")
        triangles, report["truth"] = exterior(read(root/"mesh.json"))
        reference = Surface(triangles)
        info = read(audit)
        views = read_views(root,read(manifest),info)
        report["mode"] = info["scope"]["mode"]
        report["expected_views"] = len(views)
        report["expected_rays"] = sum(min(rays,v["w"]*v["h"]) for v in views)
        report["stage"] = "alignment"
        prediction = load_prediction(mesh,report,info)
        report["stage"] = "area"
        area_report = report["area"] = {}
        evidence = {}
        for k,(label,source,target) in enumerate([("truth",reference,prediction),
                                                  ("prediction",prediction,reference)]):
            x = source.sample(samples,np.random.default_rng([seed,k]))
            distances = target.shortest(x)
            seen = np.zeros(len(x),bool)
            for v in views:
                if v["available"]:
                    visible_samples(v,source,x,seen)
            train_seen = seen.copy()
            for v in views:
                if not v["available"]:
                    visible_samples(v,source,x,seen)
            area_report[label] = area_metrics(source,x,distances,seen,train_seen)
            evidence[label+"_samples"] = x
            evidence[label+"_to_opposite_m"] = distances
            evidence[label+"_visible"] = seen
            evidence[label+"_solver_view_set"] = train_seen
        report["stage"] = "rays"
        records, parts = [], []
        for j,view in enumerate(views):
            record, obs = cast_view(view,j,reference,prediction,rays,seed)
            records.append(record)
            parts.append(obs)
        data = {k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
        report["views"] = records
        sets = dict(all=np.arange(len(views)),solver_view_set=[i for i,v in enumerate(views) if v["available"]])
        for label in sorted(set(r["group"] for r in records)):
            sets[label] = [i for i,r in enumerate(records) if r["group"]==label]
        report["rays"] = {k:ray_group(records,data,ids) for k,ids in sets.items()}
        with file.open("xb") as fp:
            np.savez(fp,**evidence,**data)
        report["evidence_bytes"] = file.stat().st_size
        report["stage"] = "complete"
        if not prediction.n:
            report["reason"] = "预测网格无正面积面，保留漏失和真值抽样分母"
        elif not report["rays"]["all"]["common"]:
            report.update(status="partial",reason="没有共同首交射线，深度误差未定义")
        else:
            report["status"] = "ok"
    except (ArithmeticError,ValueError,KeyError,IndexError,TypeError,OSError) as exc:
        report["reason"] = f"{type(exc).__name__} {exc}"
    report.update(finished_bjt=now(),elapsed_seconds=time.monotonic()-start,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with summary.open("x",encoding="utf-8") as fp:
        json.dump(report,fp,ensure_ascii=False,indent=2,allow_nan=False,default=native)
    return report


def main():
    opt = argparse.ArgumentParser(description=__doc__)
    for name in ("truth","mesh","audit","manifest","out"):
        opt.add_argument(name,type=Path)
    opt.add_argument("--rays",type=int,default=4096)
    opt.add_argument("--samples",type=int,default=4096)
    opt.add_argument("--seed",type=int,default=12673)
    os.umask(0o077)
    report = evaluate(**vars(opt.parse_args()))
    print(report["finished_bjt"],report["status"],report["stage"],report.get("reason",""),
          "耗时秒",round(report["elapsed_seconds"],3),"峰值 KiB",report["peak_rss_kib"],flush=True)
    if report["status"]=="failed":
        raise SystemExit(2)


if __name__=="__main__":
    main()
