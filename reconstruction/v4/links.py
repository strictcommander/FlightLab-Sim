"""时间和视角间的无标签对应。每一条边都保留原始检测编号和证据来源。"""
import sys
import time
import itertools
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from scipy.spatial import cKDTree
from clips import manifest,image,workers,write_json
from detect_all import read
from keypoints import match,load


def lookup(query,rows):
    if not len(rows):
        return np.full(len(query),-1),np.full(len(query),np.inf)
    dd,ids=cKDTree(rows[:,:2]).query(query)
    return ids,dd


def flow(a,b,src,scale):
    # 反向独立估计，不把逆向初值设成正向的起始点。
    p=((src[:,:2]+.5)*scale-.5).astype(np.float32)
    opts=dict(winSize=(21,21),maxLevel=4,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
    q,s,e=cv2.calcOpticalFlowPyrLK(a,b,p,None,**opts)
    return (q.reshape(-1,2)+.5)/scale-.5,s.ravel().astype(bool),e.ravel()


def temporal(a,b,x,y,scale):
    if not min(len(x),len(y)):
        return np.empty((0,7))
    u,ok,err=flow(a,b,x,scale)
    v,ok1,err1=flow(b,a,y,scale)
    j,b_f=lookup(u,y)
    i,b_r=lookup(v,x)
    # 双向最邻近，正反均需落在实测墨点半径与采样误差确定的区域内。
    gate=np.sqrt(1+(x[:,2]**2+y[j,2]**2)/2)
    keep=ok&ok1[j]&(i[j]==np.arange(len(x)))&(b_f<gate)&(b_r[j]<gate)
    k=np.flatnonzero(keep)
    return np.column_stack((k,j[k],b_f[k],b_r[j[k]],err[k],err1[j[k]],gate[k]))


def temporal_block(m,c,times,dark):
    def view(i):
        g=image(c,i,m)
        h,w=g.shape
        wh=(w//2,h//2)
        return cv2.resize(g,wh,interpolation=cv2.INTER_AREA),read(dark,c,i),np.divide(wh,[w,h])
    first=times[0]
    a,x,s=view(first)
    ret=[]
    for i in times[1:]:
        b,y,ss=view(i)
        if a.shape!=b.shape or np.any(s!=ss):
            raise ValueError('分辨率发生变化')
        q=temporal(a,b,x,y,s)
        ret.append(np.column_stack((np.tile([c,first,i],(len(q),1)),q)))
        a,x,first=b,y,i
    return np.vstack(ret)


def detector_sift(x,k):
    # 单个极值可以有多个方向，原照上的几何位置只计一次。
    if not len(x) or not len(k):
        return np.full(len(k),-1,np.int32)
    idx,dist=lookup(k[:,:2],x)
    return np.where(dist<=x[idx,2],idx,-1)


def crosspair(x,y,k1,d1,k2,d2):
    u=match(d1,d2,.83)
    if len(u)==0:
        return np.empty((0,6))
    a,b=u.T
    p=detector_sift(x,k1[a])
    q=detector_sift(y,k2[b])
    z=np.column_stack((p,q,k1[a,:2],k2[b,:2]))
    _,order=np.unique(z[:,2:],axis=0,return_index=True)
    return z[order]


def stereo_frame(cams,i,root,dark):
    obs=[read(dark,c,i) for c in cams]
    tex=[load(root,c,i) for c in cams]
    result=[]
    for a,b in itertools.combinations(range(len(cams)),2):
        q=crosspair(obs[a],obs[b],*tex[a],*tex[b])
        result.append(np.column_stack((np.tile([cams[a],cams[b],i],(len(q),1)),q)))
    return np.vstack(result)


def collect(root,dark,out,phase,limit=None):
    start=time.monotonic()
    m=manifest()
    if phase not in ('train','full'):
        raise ValueError('无此阶段')
    seq=m['train'] if phase=='train' else list(range(len(m['frames'])))
    cams=list(range(m['blind'] if phase=='train' else len(m['streams'])))
    if limit is not None:
        seq=seq[:limit]
    # 相邻区间共享端点，不跨越留出的画面取光流或中间位置。
    chunks=[(c,seq[j:j+13]) for j in range(0,len(seq)-1,12) for c in cams]
    def section(job):
        return temporal_block(m,*job,dark)
    with ThreadPoolExecutor(max_workers=workers()) as pool:
        z=[]
        for i,arr in enumerate(pool.map(lambda i:stereo_frame(cams,i,root,dark),seq)):
            z.append(arr)
            if (i+1)%100==0:
                print('同帧描述子',i+1,round(time.monotonic()-start,1),flush=True)
        stereo=np.vstack(z)
        np.save(out/'stereo.npy',stereo)
        rows=[]
        for j,block in enumerate(pool.map(section,chunks)):
            rows.append(block)
            if (j+1)%12==0:
                print('时间区间',j+1,len(chunks),round(time.monotonic()-start,1),flush=True)
        temporal_edges=np.vstack(rows)
        np.save(out/'temporal.npy',temporal_edges)
    print('同帧匹配',len(stereo),'双侧暗点',int((stereo[:,3:5]>=0).all(axis=1).sum()),'时序匹配',len(temporal_edges))
    write_json(out/'links.json',dict(stereo=len(stereo),temporal=len(temporal_edges),
               phase=phase,elapsed_s=time.monotonic()-start))


if __name__=='__main__':
    collect(sys.argv[1],sys.argv[2],Path(os.environ.get('OUTPUT','/out')),os.environ['PHASE'],*map(int,sys.argv[3:]))
