"""两次冻结留机结果的事后对照。只认可同一机位、时刻、检测号、像素和半径。

所有非交集记录仍计入全集，分别导出独占与共同部分。点号只在各模型内部有效。
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time

import numpy as np


def check(condition, problem):
    if not condition:
        raise ValueError(problem)


def extract(path, manifest):
    m = json.loads(manifest.read_text(encoding="utf8"))
    with np.load(path, allow_pickle=False) as z:
        columns = "index camera id raw_detection projection_x projection_y measured_x measured_y radius distance inside supported repeated front"
        check(z["columns"].tolist()==columns.split(), "留机表字段不符")
        a = z["camera"].astype(float)
    check(a.shape[1:]==(14,) and np.all(np.isfinite(a)), "留机表含非有限数或维度错误")
    check(np.all(a[:,:4]==np.floor(a[:,:4])) and np.all(a[:,:4]>=0), "索引不合法")
    check(np.all(a[:,1]==m["blind"]) and np.all(np.isin(a[:,0],m["train"])), "留机记录跨分区")
    check(np.all(a[:,8]>0) and np.all(np.isin(a[:,10:],[0,1])), "半径或标志位不合法")
    check(np.allclose(np.linalg.norm(a[:,4:6]-a[:,6:8],axis=1),a[:,9],atol=1e-8,rtol=1e-10),
          "原投影距离与复算不符")
    check(np.array_equal((a[:,9]<=a[:,8])&(a[:,13]==1),a[:,10]), "原检测半径判定不符")
    idx = {(int(f),int(k)):n for n,(f,k) in enumerate(a[:,[0,3]])}
    check(len(idx)==len(a)==len(np.unique(a[:,[0,2]],axis=0)), "帧内重复编号或重复测点")
    return m,a,idx


def describe(values):
    if not len(values):
        return dict(n=0)
    q=np.percentile(values,[5,50,95,99]).tolist()
    return dict(n=len(values), mean=float(np.mean(values)), min=float(np.min(values)),
                p05=q[0],median=q[1],p95=q[2],p99=q[3],maximum=float(np.max(values)))


def median_groups(a, col):
    groups = np.unique(a[:,col])
    if not len(groups):
        return {}
    order = np.argsort(a[:,col])
    cuts = np.flatnonzero(np.diff(a[order,col]))+1
    return {int(i):float(np.median(a[g,9])) for i,g in zip(groups,np.split(order,cuts),strict=True)}


def summary(a):
    return dict(distance_px=describe(a[:,9]), times=len(np.unique(a[:,0])), ids=len(np.unique(a[:,2])),
                front=int(a[:,13].sum()), in_radius=int(a[:,10].sum()),
                in_two_px=int(np.sum((a[:,9]<=2)&(a[:,13]==1))),
                frame_median_px=describe(list(median_groups(a,0).values())),
                point_median_px=describe(list(median_groups(a,2).values())))


def pair(m0,x0,m1,x1,out):
    start=time.monotonic()
    a,u,i=extract(x0,m0)
    b,v,j=extract(x1,m1)
    for name in ("train","background","frames","time_unit","test","blind"):
        check(a[name]==b[name],"两轮原始清单不同 "+name)
    for c,d in zip(a["streams"],b["streams"],strict=True):
        for key in ("id","files","ticks"):
            check(c[key]==d[key],"机位、原文件或时间戳不一致 "+key)
    common=sorted(i.keys()&j.keys())
    def take(data, idx, keys):
        return data[[idx[z] for z in keys]]
    s,t = take(u,i,common),take(v,j,common)
    check(np.array_equal(s[:,6:9],t[:,6:9]),"同一原始检测的测量值或半径不同")
    check(len({tuple(o) for o in u[:,[0,6,7,8]]}&{tuple(o) for o in v[:,[0,6,7,8]]})==len(common),
          "按原始像素和半径独立复算的交集不一致")
    def partition(full,idx,other,same):
        unique=take(full,idx,sorted(idx.keys()-other.keys()))
        check(len(unique)+len(same)==len(full),"分母不闭合")
        return dict(all=summary(full),shared=summary(same),only_this=summary(unique))
    def contrasts(e):
        return dict(change_px=describe(e),improved=int(np.sum(e<0)),worse=int(np.sum(e>0)),tied=int(np.sum(e==0)))
    delta=t[:,9]-s[:,9]
    old=median_groups(s,0)
    new=median_groups(t,0)
    check(old.keys()==new.keys(),"配对时刻有差异")
    diff=np.array([new[f]-old[f] for f in old])
    counts=np.zeros((2,2),np.int64)
    np.add.at(counts,(s[:,10].astype(int),t[:,10].astype(int)),1)
    report=dict(camera=a["streams"][a["blind"]]["id"],scheduled=len(a["train"]),shared_rows=len(common),
                shared_times=len(old),earlier=partition(u,i,j,s),later=partition(v,j,i,t),
                observation_comparison=contrasts(delta),frame_median_comparison=contrasts(diff),
                within_radius_transition=counts.tolist(),
                definition="行对应前次未命中、命中，列对应后次未命中、命中。差值为后次减前次。负值表示偏差减小。",
                limitation="共同观测按同机同原片同检测号和完全相同的中心、半径确定。各次三维编号和配对可以不同。两轮共用原片，不能充当独立真值。")
    out.mkdir(parents=True,exist_ok=False)
    with (out/"observations.csv").open("x",encoding="utf-8-sig",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow("frame detection previous_id current_id previous_px current_px change_px previous_inside current_inside".split())
        for p,q,change in zip(s,t,delta,strict=True):
            writer.writerow((a["frames"][int(p[0])],int(p[3]),int(p[2]),int(q[2]),p[9],q[9],change,int(p[10]),int(q[10])))
    with (out/"frames.csv").open("x",encoding="utf-8-sig",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow("frame earlier_n later_n common_n previous_median_px current_median_px change_px".split())
        for f in a["train"]:
            writer.writerow((a["frames"][f],int(np.sum(u[:,0]==f)),int(np.sum(v[:,0]==f)),int(np.sum(s[:,0]==f)),
                             old.get(f),new.get(f),new[f]-old[f] if f in old else None))
    report.update(seconds=time.monotonic()-start,pid=os.getpid(),
                  finished_beijing=datetime.now(timezone(timedelta(hours=8))).isoformat())
    with (out/"summary.json").open("x",encoding="utf8") as fp:
        json.dump(report,fp,allow_nan=False,ensure_ascii=False,indent=1)
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("old_manifest","old_validation","new_manifest","new_validation","dest"):
        cli.add_argument(field,type=Path)
    opts=cli.parse_args()
    print(json.dumps(pair(opts.old_manifest,opts.old_validation,opts.new_manifest,opts.new_validation,opts.dest),
                     allow_nan=False,ensure_ascii=False))
