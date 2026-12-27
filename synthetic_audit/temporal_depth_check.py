"""使用独立合成答案，核对同机多时刻测得的三维位置。只输出分组统计。"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from surface_distance import load_prediction, native, now, read, read_views, rotation, stats
from surface_metrics import Surface, check, exterior


def directions(v, uv):
    """在真值相机的单项径向模型可逆区，精确恢复像素中心对应的光线。"""
    k = v["K"]
    xy = (uv-k[:2,2])/k.diagonal()[:2]
    coeff = v["k1"]
    if coeff:
        radius = np.linalg.norm(xy,axis=1)
        a = np.sqrt(3.*abs(coeff))
        s = 1.5*a*radius
        if coeff>0:
            undistorted = 2.*np.sinh(np.arcsinh(s)/3.)/a
        else:
            check(np.all(s<1.),"光线不在径向模型的可逆区间")
            undistorted = 2.*np.sin(np.arcsin(s)/3.)/a
        xy *= np.divide(undistorted,radius,out=np.ones_like(radius),where=radius>0)[:,None]
    check(np.allclose(xy*(1.+coeff*np.sum(xy*xy,axis=1,keepdims=True))*k.diagonal()[:2]+k[:2,2],
                      uv,rtol=1.e-11,atol=1.e-9),"像素往返投影不一致")
    return np.column_stack((xy,np.ones(len(xy))))@v["R"]


def align(x, audit):
    """沿用本次独立评分的机体系规范，禁止在待核对三维点上重新拟合。"""
    check(audit["status"] in ("ok","partial"),"上游评分无可用规范")
    world,body = (audit["gauge"][k] for k in ("world","body"))
    check(world["solved"] and body["solved"],"未得到唯一坐标对齐")
    scale = float(body["scale"])
    shift = np.asarray(body["translation_m"],float)
    check(scale==world["scale"] and np.isfinite(scale) and scale>0 and shift.shape==(3,)
          and np.isfinite(shift).all(),"坐标变换或尺度无效")
    return scale*(x @ rotation(body["rotation"]).T)+shift


def verify_input(data,views):
    x,uv,cam,frame = (data[k] for k in ("xyz","xy","camera","frame"))
    older = data["neighbors"]
    n=len(x)
    check(x.shape==(n,3) and uv.shape==(n,2) and frame.shape==cam.shape==(n,)
          and older.shape==(n,4) and np.isfinite(x).all() and np.isfinite(uv).all(),"坐标或索引异常")
    check(all(a.dtype.kind in "iu" for a in (frame,cam,older)) and
          np.array_equal(uv,np.rint(uv)),"中心必须在原图像素中心")
    checked,visible,verified=(data[k] for k in ("checked","visible","verified"))
    check(all(a.shape==(n,) and a.dtype==np.bool_ for a in (checked,visible,verified)) and
          not ((verified & ~visible) | (visible & ~checked)).any(),"复核状态矛盾")
    keys = np.column_stack((cam,frame,uv))
    check(len(np.unique(keys,axis=0))==n,"单帧重复计入同一像素")
    view_map={(v["camera"],v["frame"]):v for v in views if v["available"]}
    check(all((c,f) in view_map for c,f in zip(cam,frame)),"点位来自保留分区")
    check(all((c,f) in view_map for c,neighbors in zip(cam,older) for f in neighbors),
          "复核帧来自保留分区")
    a,b,j,k = older.T
    check(((j<a)&(a<frame)&(frame<b)&(b<k)).all(),"近邻与复核时刻未分离")
    return view_map


def accuracy(data, views, reference, audit, prediction):
    table=verify_input(data,views)
    x=align(data["xyz"],audit)
    uv=data["xy"]
    n=len(x)
    hit=np.zeros(n,bool)
    distance=np.full(n,np.nan)
    hull_hit=np.zeros(n,bool)
    hull_error=np.full(n,np.nan)
    for (cam,f),v in table.items():
        ids=np.flatnonzero((data["frame"]==f)&(data["camera"]==cam))
        if not len(ids):
            continue
        pixels=uv[ids]
        check(np.all((pixels>=0)&(pixels<np.array([v["w"],v["h"]]))),"像素中心越界")
        d=directions(v,pixels)
        z=reference.cast(v["center"],d)
        good=np.isfinite(z)
        check((z[good]>0).all(),"相机后方命中")
        # 同一条真值像素光线分别求首交点，不用所得交点反推任何模型量。
        pred=prediction.cast(v["center"],d)
        found=np.isfinite(pred)
        check((pred[found]>0).all(),"外包络在相机后方命中")
        hull_hit[ids]=found
        both=good & found
        delta=(pred[both]-z[both])[:,None]*d[both]
        hull_error[ids[both]]=np.linalg.norm(delta,axis=1)
        m=ids[good]
        hit[m]=True
        truth=v["center"]+z[good,None]*d[good]
        distance[m]=np.linalg.norm(x[m]-truth,axis=1)
    closest=reference.shortest(x) if len(x) else np.empty(0)
    check(np.isfinite(closest).all() and np.all(closest[hit]<=distance[hit]+1.e-8),
          "最近表面距离超过同一条光线的首交点距离")
    check(np.array_equal(np.isfinite(hull_error),hit & hull_hit),"包络交点计数有误")
    def describe(mask):
        pair=mask & hit & hull_hit
        a,b=distance[pair]*1000,hull_error[pair]*1000
        paired=dict(common=len(a),truth_only=int((mask&hit&~hull_hit).sum()),
                    envelope_only=int((mask&~hit&hull_hit).sum()),neither=int((mask&~hit&~hull_hit).sum()),
                    measured_mm=stats(a),envelope_mm=stats(b),difference_mm=stats(a-b),
                    smaller=int((a<b).sum()),equal=int((a==b).sum()),larger=int((a>b).sum()))
        check(sum(paired[k] for k in ("common","truth_only","envelope_only","neither"))==mask.sum()
              and len(a)==paired["smaller"]+paired["equal"]+paired["larger"],"配对表分母有误")
        return dict(count=int(mask.sum()),views=len(set(zip(data["camera"][mask],data["frame"][mask]))),
                    hit=int(hit[mask].sum()),miss=int((~hit[mask]).sum()),
                    first_intersection_mm=stats(1000*distance[mask]),
                    nearest_surface_mm=stats(1000*closest[mask]),paired=paired)
    groups=dict(all=describe(np.ones(n,bool)),verified=describe(data["verified"]),
                contradicted=describe(data["checked"]&~data["verified"]),
                unresolved=describe(~data["checked"]))
    for k in ("count","hit","miss"):
        check(sum(groups[g][k] for g in ("verified","contradicted","unresolved"))==groups["all"][k],
              "复核组与总计不一致")
    return groups


def evaluate(truth, data, envelope, audit, manifest, out):
    out=Path(out)
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    root=Path(truth)
    info=read(audit)
    views=read_views(root,read(manifest),info)
    mesh,_=exterior(read(root/"mesh.json"))
    with np.load(data,allow_pickle=False) as ar:
        arrays={k:ar[k] for k in ("frame","camera","xy","xyz","neighbors","checked","visible","verified")}
    prediction=load_prediction(envelope,{},info)
    stats_by_group=accuracy(arrays,views,Surface(mesh),info,prediction)
    report=dict(time=now(),mode=info["scope"]["mode"],groups=stats_by_group,
                note=["沿用独立评估的相似对齐，数值只描述合成采集。",
                      "按原片像素的真值射线找第一处交点。光线未交到机体的次数另列，不填补该项偏差。",
                      "配对比较仅含真值和包络都命中的同一像素，两种空间偏差都以真值第一交点为参照。差为测深偏差减去包络偏差。",
                      "纹理和运动约束已筛选像素，结果不能代表整个机体。包络沿真值光线取交，实测点保留其全部空间偏差。",
                      "到任意外表面的最近距离不要求对应同一材料点，可能低估定位偏差。",
                      "相同材料可能在多个时刻再次出现，计数单位为一次像素测量。"],
                seconds=time.monotonic()-start)
    with (out/"temporal_depth.json").open("x",encoding="utf8") as fp:
        json.dump(report,fp,ensure_ascii=False,default=native,indent=2,allow_nan=False)
    print("已评分",stats_by_group["all"]["count"],"核对通过",stats_by_group["verified"]["count"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("truth","data","envelope","audit","manifest","out"):
        parser.add_argument(key,type=Path)
    opt=parser.parse_args()
    evaluate(**vars(opt))
