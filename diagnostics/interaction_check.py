"""独立复核冻结的互换诊断。由发布轨迹四元数和相机表合成变换，用 OpenCV 直接投影。

不依赖主诊断的投影、位姿索引、内外参读取、分层及汇总函数。
"""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import resource
import sys
from time import monotonic

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


TZ=timezone(timedelta(hours=8))
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def check(ok, text):
    if not ok:
        raise ValueError(text)


def rows(file):
    with file.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def trajectory(folder):
    catalog=read(folder/"cameras.json")
    poses={}
    for row in rows(folder/"trajectory.csv"):
        if row["state"]!="solved":
            continue
        k=int(row["frame"])
        check(k not in poses,"发布轨迹有重复原帧")
        q=Rotation.from_quat([float(row[name]) for name in ("qx","qy","qz","qw")])
        t=np.array([float(row[name]) for name in ("tx_rel","ty_rel","tz_rel")])
        poses[k]=(q.as_matrix(),t)
    return catalog,poses


def self_check(report,arr,name):
    keys=("median","mean","p95","rms","max")
    if not len(arr):
        check(all(not report[name+"_"+k] for k in keys),"空组不应含统计")
        return
    a=np.asarray(arr)
    expected=np.array([np.quantile(a,.5),sum(a)/len(a),np.quantile(a,.95),
                       np.sqrt((a@a)/len(a)),max(a)])
    found=np.array([float(report[name+"_"+key]) for key in keys])
    check(np.allclose(found,expected,atol=1e-6,rtol=0),"独立投影统计不一致")


def verify(root,workspace,measurement):
    tic=monotonic()
    root=Path(root).resolve(strict=True)
    measurement=Path(measurement).resolve(strict=True)
    workspace=Path(workspace).resolve(strict=True)
    check(measurement.parent==workspace and not workspace.is_relative_to(root),"输出隔离失败")
    meta=read(root/"provenance/manifest.json")
    camera,poses=zip(*(trajectory(root/q) for q in ("training","timefit")))
    ref=camera[0]["origin_frame"]
    names=[s["id"] for s in meta["streams"]]
    for cal in camera:
        check([c["id"] for c in cal["cameras"]]==names and cal["origin_frame"]==ref,
              "两次发布的参考时刻或机位不同")
        a,b=cal["baseline_pair"]
        centers=[np.array(x["center"]) for x in cal["cameras"]]
        check((a,b)==(0,1) and np.linalg.norm(centers[a])<1e-12 and
              abs(np.linalg.norm(centers[a]-centers[b])-1.)<1e-10,"基线比较失败")
    check(all(np.allclose(x,y,atol=1e-10,rtol=0) for x,y in zip(poses[0][ref],poses[1][ref])),
          "两个机体原点或参考方向不同")
    with np.load(root/"training/model.npz",allow_pickle=False) as z:
        fixed=z["xyz"]
        counter=Counter((int(t),int(c)) for t,c in z["rows"][:,:2])
    with np.load(root/"validation/validation.npz",allow_pickle=False) as z:
        raw=z["camera"]
    frames=np.asarray(meta["frames"])[raw[:,0].astype(int)]
    expected=np.array([f in poses[0] and f in poses[1] for f in frames])
    active=raw[expected]
    times=frames[expected]
    by_frame=defaultdict(list)
    for j,t in enumerate(times):
        by_frame[int(t)].append(j)
    def label(t):
        first=counter[t,0]+counter[t,1]
        last=counter[t,2]
        return "tie" if first==last else ("01_more" if first>last else "2_more")
    group=np.array([label(t) for t in active[:,0].astype(int)])
    modes=("frozen","intrinsics","extrinsics","camera","pose","camera_pose")
    predictions={mode:np.empty((len(active),2)) for mode in modes}
    ahead={mode:np.zeros(len(active),bool) for mode in modes}
    # 所有组合均直接把原三机点投影到相机。使用单个等效旋转向量和平移。
    for mode in modes:
        im=int(mode in ("camera","intrinsics","camera_pose"))
        ex=int(mode in ("camera","extrinsics","camera_pose"))
        po=int(mode in ("pose","camera_pose"))
        lens=camera[im]["cameras"][3]
        rig=camera[ex]["cameras"][3]
        K,D=np.asarray(lens["K"]),np.asarray(lens["dist"])
        M,C=np.asarray(rig["R"]),np.asarray(rig["center"])
        for t,ix in by_frame.items():
            Q,b=poses[po][t]
            R=M@Q
            shift=M@(b-C)
            w=Rotation.from_matrix(R).as_rotvec()
            X=fixed[active[ix,2].astype(int)]
            predictions[mode][ix]=cv2.projectPoints(X,w,shift,K,D)[0].reshape(-1,2)
            ahead[mode][ix]=(X@R[2]+shift[2])>0
    orig_difference=float(np.max(np.abs(predictions["frozen"]-active[:,4:6])))
    check(orig_difference<1e-6,"冻结像点无法复核")
    errors={mode:np.hypot(*(predictions[mode]-active[:,6:8]).T) for mode in modes}
    hit={mode:(errors[mode]<=active[:,8])&ahead[mode] for mode in modes}
    source=list(rows(measurement/"observations.csv"))
    check(len(source)==len(raw),"丢失原观测")
    diffs={mode:0. for mode in modes}
    missing=[]
    j=0
    for k,row in enumerate(source):
        t=int(raw[k,0])
        check((int(row["source_row"]),int(row["frame"]),int(row["index"]),int(row["id"]),
               int(row["detection"]),row["dominant"],int(row["paired"]))==
              (k,frames[k],t,int(raw[k,2]),int(raw[k,3]),label(t),int(expected[k]))
              and float(row["radius_px"])==raw[k,8] and float(row["original_error_px"])==raw[k,9],
              "原帧、点号、检测或半径发生变化")
        if not expected[k]:
            check(all(row[mode+"_px"]=="" for mode in modes),"缺失姿态不能补写测量")
            missing.append(dict(source_row=k,frame=int(frames[k]),id=int(raw[k,2]),detection=int(raw[k,3])))
            continue
        for mode in modes:
            delta=abs(errors[mode][j]-float(row[mode+"_px"]))
            diffs[mode]=max(diffs[mode],float(delta))
            check(delta<1e-6 and hit[mode][j]==int(row[mode+"_hit"])
                  and ahead[mode][j]==int(row[mode+"_front"]),"独立投影误差或命中不一致")
        j+=1
    frame_table=list(rows(measurement/"frames.csv"))
    check([int(f["index"]) for f in frame_table]==meta["train"],"原训练时段有漏报")
    for row in frame_table:
        t,k=int(row["frame"]),int(row["index"])
        check(row["dominant"]==label(k) and int(row["paired_rows"])==len(by_frame.get(t,[]))
              and int(row["original_rows"])==int((frames==t).sum()),"帧序或分层冲突")
        for mode in modes:
            ix=by_frame.get(t,[])
            check(int(row[mode+"_hits"])==int(hit[mode][ix].sum()),"逐帧命中不一致")
            if ix:
                check(abs(float(row[mode+"_median_px"])-np.median(errors[mode][ix]))<1e-6,
                      "逐帧中位误差不一致")
    samples={"all":np.ones(len(active),bool),"supported":active[:,11]>0,"repeated":active[:,12]>0,
             "supported_repeated":(active[:,11]>0)&(active[:,12]>0)}
    table=list(rows(measurement/"comparison.csv"))
    check(len(table)==len(samples)*4*len(modes),"缺少对照组合")
    for row in table:
        mode=row["mode"]
        use=samples[row["sample"]].copy()
        if row["dominant"]!="all":
            use &= group==row["dominant"]
        err=errors[mode][use]
        bins=defaultdict(list)
        for time,value in zip(times[use],err,strict=True):
            bins[time].append(value)
        medians=np.array([np.median(a) for a in bins.values()])
        check((len(err),len(medians),int(hit[mode][use].sum()),int((~ahead[mode][use]).sum()))==
              tuple(int(row[key]) for key in ("rows","frames","hits","behind")),"计数未复现")
        self_check(row,err,"px")
        self_check(row,medians,"frame_median_px")
    result=dict(beijing=datetime.now(TZ).isoformat(),pid=os.getpid(),command=sys.argv,
                independent_formula="发布四元数构造机体旋转，使用发布相机中心，合成为单个刚体变换后由 OpenCV 直接投影。",
                all_rows=len(raw), paired=len(active),excluded=missing, projections=len(active)*len(modes),
                raw_max_difference_px=orig_difference,mode_max_error_difference_px=diffs,
                summaries=len(table), seconds=monotonic()-tic,
                max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    folder=workspace/datetime.now(TZ).strftime("%Y%m%d_%H%M%S_%f_interaction_check")
    folder.mkdir()
    with (folder/"verification.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
    print(folder,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("workspace")
    parser.add_argument("measurement")
    verify(**vars(parser.parse_args()))
