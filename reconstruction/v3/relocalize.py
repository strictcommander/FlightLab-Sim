"""从自动建立的观测库重新定位离开视场后再次出现的点，不使用先验模板。"""
import os
import sys
import time
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
from grow import load_map, save, solve_pose, rig_project
from links import detector_sift
from movrig import observations, tracks
from expand import label_map
from keypoints import root, load
from clips import workers, manifest, write_json


def feature_set(tex,c,t,det):
    k,d=load(tex,c,t)
    i=detector_sift(det,k)
    good=i>=0
    return i[good],root(d[good])


def descriptor_index(q,tex,obs):
    groups=defaultdict(list)
    for t,c,j,k in q:
        groups[c,t].append((j,k))
    bank=[]
    index=[]
    for (c,t),rows in sorted(groups.items()):
        det=obs[c,t]
        table=np.full(len(det),-1,int)
        j,k=np.array(rows).T
        table[k]=j
        ids,d=feature_set(tex,c,t,det)
        labels=table[ids]
        keep=labels>=0
        index.append(labels[keep])
        bank.append(d[keep])
    index=np.concatenate(index)
    bank=np.vstack(bank)
    print('描述子索引',len(bank),'覆盖身份',len(np.unique(index)),flush=True)
    if len(bank)<8:
        raise ValueError('外观材料不足')
    cv2.setRNGSeed(0)
    tree=cv2.flann_Index(bank,dict(algorithm=1,trees=4))
    return index,bank,tree


def appearance(lookup,xy,desc):
    labels,bank,tree=lookup
    if not len(xy):
        return np.empty((0,2),int)
    ix,dist=tree.knnSearch(np.ascontiguousarray(desc),8,params={'checks':80})
    ids=labels[ix]
    target=ids[:,0]
    other=np.where(ids!=target[:,None],dist,np.inf).min(axis=1)
    # 同一身份的不同视角不能互当负例。至少两个方向的证据需指向同一图像极值。
    ratio=dist[:,0]/np.maximum(1e-12,other)
    valid=(ratio<.84**2)&(dist[:,0]<.38)
    a=np.flatnonzero(valid)
    a=a[np.argsort(ratio[a],kind='stable')]
    used_p=set()
    used_q=set()
    rows=[]
    for i in a:
        if target[i] in used_p or xy[i] in used_q:
            continue
        used_p.add(target[i])
        used_q.add(xy[i])
        rows.append((target[i],xy[i]))
    return np.asarray(rows,int).reshape(-1,2)


def verify_pose(r,x,pose,cams,dets,gate,exclude=None):
    jlist=[]
    U,t=pose
    y=x@U.T+t
    for c in cams:
        det=dets[c]
        if len(det)<2:
            continue
        proj,z=rig_project(r,y,c)
        d,k=cKDTree(det[:,:2]).query(proj,k=2)
        e,h=cKDTree(proj).query(det[:,:2],k=2)
        idx=k[:,0]
        ok=(z>0)&(d[:,0]<gate)&(d[:,0]<.7*d[:,1])
        ok&=(h[idx,0]==np.arange(len(proj)))&(e[idx,0]<.7*e[idx,1])
        for j in np.flatnonzero(ok):
            key=(c,j,idx[j])
            if exclude is None or key not in exclude:
                jlist.append(key)
    return np.array(jlist,int).reshape(-1,3)


def relocalize_frame(r,x,cams,dets,matches,minimum=7,gate=7.):
    rows=[]
    for c in cams:
        rows.extend((c,j,k,*dets[c][k,:2]) for j,k in matches[c])
    if not rows:
        return None
    data=np.asarray(rows)
    cs,pt,idx=data[:,:3].astype(int).T
    sol=solve_pose(r,x,cs,pt,data[:,3:],gate=gate,minimum=minimum)
    if sol is None:
        return None
    pose,ok=sol
    direct=data[ok,:3].astype(int)
    novel=verify_pose(r,x,pose,cams,dets,gate*.7,set(map(tuple,direct)))
    if len(novel)<minimum:
        return None
    return pose,direct,novel


def relocalize(path,link,dark,tex,out,phase):
    start=time.monotonic()
    r,x,p,q,ref,anchor=load_map(path)
    tr=np.load(Path(link)/'temporal.npy')
    mapping,chains=tracks(tr)
    times=np.unique(tr[:,1:3]).astype(int)
    cams=np.unique(tr[:,0]).astype(int).tolist()
    if phase=='train' and max(cams)>=manifest()['blind']:
        raise ValueError('检测到留机观测')
    obs=observations(dark,cams,times)
    used,seen=label_map(q,mapping)
    lookup=descriptor_index(q,tex,obs)
    pending=sorted(set(times)-set(p))
    def one(i):
        dets={c:obs[c,i] for c in cams}
        matched={c:appearance(lookup,*feature_set(tex,c,i,dets[c])) for c in cams}
        sol=relocalize_frame(r,x,cams,dets,matched)
        return i,sol,[len(matched[c]) for c in cams]
    candidates=[]
    votes=defaultdict(list)
    with ThreadPoolExecutor(max_workers=workers()) as ex:
        for n,(i,sol,cnt) in enumerate(ex.map(one,pending)):
            if sol is not None:
                pose,direct,novel=sol
                for c,j,k in direct:
                    if (c,i,k) in mapping:
                        votes[mapping[c,i,k]].append((j,i,c,k))
                candidates.append((i,cnt,len(direct),len(novel),pose))
            if (n+1)%100==0:
                print('全局重新定位',n+1,len(candidates),round(time.monotonic()-start,2),flush=True)
    extra=defaultdict(list)
    for ch,group in votes.items():
        label=set(int(j) for j,i,c,k in group)
        if len(label)>1 or (ch in used and used[ch] not in label):
            continue
        for j,i,c,k in group:
            extra[i].append([i,c,j,k])
    newrows=[]
    for i,cnt,n,nn,pose in candidates:
        if len(extra[i])>=6:
            p[i]=pose
            newrows+=extra[i]
    if newrows:
        q=np.vstack((q,np.asarray(newrows,int)))
    label_map(q,mapping)
    save(out/'recovered.npz',r,x,p,q,obs,ref,anchor)
    records=[[int(i),cnt,n,nn,len(extra[i])] for i,cnt,n,nn,pose in candidates]
    write_json(out/'recovered.json',dict(pending=len(pending),candidates=records,observations=len(newrows)))
    print('重新定位',len(candidates),'总解算',len(p),'观测增量',len(newrows),'耗时',round(time.monotonic()-start,2))


if __name__=='__main__':
    relocalize(*sys.argv[1:],Path(os.environ.get('OUTPUT','/out')),os.environ['PHASE'])
