"""留机的同一时刻外观匹配。投影不参与选点、编号或互相确认。"""
import os
from pathlib import Path
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from clips import manifest, workers, write_json
from detect_all import read
from grow import load_map, rig_project
from identity import summary
from keypoints import load
from links import crosspair


def check(frozen, identity, texture, dark, held, validation, out):
    if os.environ["PHASE"] != "eval":
        raise PermissionError("独立检验专用")
    start=time.monotonic()
    m=manifest()
    blind=m["blind"]
    rig,x,poses,q,_,_=load_map(frozen)
    if (q[:,1]>=blind).any() or not set(poses).issubset(m["train"]):
        raise ValueError("输入模型未隔离")
    with np.load(identity,allow_pickle=False) as file:
        supported=file["confirmed"]
    by_frame=defaultdict(dict)
    for i,c,j,k in q:
        by_frame[c,i][k]=j
    def match_time(i):
        obs=read(Path(held)/"dark",blind,i)
        tex=load(Path(held)/"texture",blind,i)
        records=[]
        for c in range(blind):
            a=read(dark,c,i)
            z=crosspair(a,obs,*load(texture,c,i),*tex)
            for ka,kb in np.unique(z[:,:2].astype(int),axis=0):
                if ka<0 or kb<0:
                    continue
                j=by_frame[c,i].get(ka,-1)
                records.append((i,c,j,ka,kb))
        return obs,records

    # 同帧不同机的直接投票在比对坐标前一次性生成。不同机投同一身份才算交叉支持。
    used=[]
    missing=[]
    raw_rows=[]
    quality=[]
    with ThreadPoolExecutor(max_workers=workers()) as pool:
        for i,(obs,rows) in zip(m["train"],pool.map(match_time,m["train"]),strict=True):
            raw_rows.extend(rows)
            known=[e for e in rows if e[2]>=0]
            if i not in poses:
                missing.append(i)
                continue
            labels=defaultdict(set)
            detections=defaultdict(set)
            for _,c,j,k,l in known:
                labels[l].add(j)
                detections[j].add(l)
            matrix=defaultdict(set)
            for _,c,j,k,l in known:
                matrix[j,l].add(c)
            votes=[]
            for (j,l),support in matrix.items():
                unique=(len(labels[l])==1 and len(detections[j])==1)
                votes.append([i,j,l,len(support),int(unique),int(supported[j])])
            if not votes:
                continue
            keys=np.asarray(votes,dtype=int)
            j,l=keys[:,1:3].T
            points=x[j]@poses[i][0].T+poses[i][1]
            uv,z=rig_project(rig,points,blind)
            d=np.linalg.norm(uv-obs[l,:2],axis=1)
            quality.append(np.column_stack([keys,d,obs[l,2],z]))
            used.append(i)

    a=np.vstack(quality) if quality else np.empty((0,9))
    # 检查直接匹配能否在另一时刻的原片上维持，同号与冲突均保留。
    qids=defaultdict(set)
    for i,j,k in a[:,:3].astype(int):
        qids[i,k].add(j)
    tracks=np.load(Path(validation)/"camera_tracks.npy",allow_pickle=False)
    same=set()
    different=set()
    for i,h,k,l in tracks[:,:4]:
        if not qids.get((i,k)) or not qids.get((h,l)):
            continue
        target=same if qids[i,k]==qids[h,l] and len(qids[i,k])==1 else different
        target.update(((i,k),(h,l)))
    stable=np.array([(i,k) in same and (i,k) not in different for i,j,k in a[:,:3]],bool)
    unique=a[:,4]==1
    multi=(a[:,3]>=2) & unique
    confirmed=(a[:,5]==1)
    def metrics(group):
        v=a[group]
        return dict(count=len(v),times=len(np.unique(v[:,0])),ids=len(np.unique(v[:,1])),
                    radius_hits=int(np.sum((v[:,6]<=v[:,7])&(v[:,8]>0))),
                    behind=int(np.sum(v[:,8]<=0)),error_px=summary(v[:,6]))
    raw=np.asarray(raw_rows,int).reshape(-1,5)
    report=dict(total_times=len(m["train"]),no_pose=len(missing),direct_raw=len(raw),
                unmapped=int((raw[:,2]<0).sum()),direct=metrics(np.ones(len(a),bool)),
                unique=metrics(unique),conflicting=metrics(~unique),multi=metrics(multi),
                time_repeat=metrics(stable&unique),supported_time_repeat=metrics(stable&unique&confirmed),
                independent_votes=metrics((stable|multi)&unique&confirmed),
                elapsed_s=time.monotonic()-start,
                method="训练相机中的原始检测与留机同帧外观双向匹配。多机投票与留机光流在评分前固定，未按残差删点。")
    write_json(out/"crossview.json",report)
    np.savez(out/"crossview.npz",pairs=raw,observations=a,repeat=stable,
             columns="index id new_detection camera_votes unique supported error_px radius_px depth_rel".split(),
             pair_columns="index camera id source_detection new_detection".split())
    for k in ("direct","multi","supported_time_repeat"):
        print(k,report[k])


if __name__=="__main__":
    check(*sys.argv[1:],Path(os.environ.get("OUTPUT","/out")))
