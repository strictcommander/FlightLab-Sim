"""点对约束与时间观测。相机硬件时钟允许不同起点，帧号只给出时间的初始对齐。"""
import sys
import os
import itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
from clips import manifest, workers, write_json
from keypoints import load, match


def skew(v):
    x,y,z=np.asarray(v).ravel()
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])


def intrinsic_xy(xy,rig,c):
    u=cv2.undistortPoints(np.ascontiguousarray(xy,np.float64).reshape(-1,1,2),rig['K'][c],rig['dist'][c])
    return u.reshape(-1,2)


def rectify(xy,rig,c):
    k=rig['K'][c]
    return intrinsic_xy(xy,rig,c)@k[:2,:2].T+k[:2,2]


def relative(rig,a,b):
    r=rig['R'][b]@rig['R'][a].T
    t=rig['t'][b].reshape(3)-r@rig['t'][a].reshape(3)
    return r,t


def fundamental(rig,a,b):
    r,t=relative(rig,a,b)
    return np.linalg.inv(rig['K'][b]).T@skew(t)@r@np.linalg.inv(rig['K'][a])


def signed_dist(f,x,y):
    l=x@f[:,:2].T+f[:,2]
    r=y@f[:2,:]+f[2,:]
    d=(l[:,:2]*y).sum(axis=1)+l[:,2]
    return d/np.maximum(1e-15, np.sqrt((l[:,:2]**2+r[:,:2]**2).sum(axis=1)))


def stamps(m):
    times=np.array([k['ticks'] for k in m['streams']],np.int64)
    t=(times-times[0,0]).astype(np.float64)*1e-9
    offset=np.median(t-t[0],axis=1)
    dt=(t-offset[:,None])-t[0]
    return t,offset,dt


def pair_matches(root,c,d,i,j):
    x,a=load(root,c,i)
    y,b=load(root,d,j)
    inds=match(a,b,.84)
    if not len(inds):
        return np.empty((0,8))
    l,r=inds.T
    # 不把同一尺度极值的多个描述方向当成独立证据。
    _,uniq=np.unique(x[l,:2],axis=0,return_index=True)
    l,r=l[uniq],r[uniq]
    _,uniq=np.unique(y[r,:2],axis=0,return_index=True)
    l,r=l[uniq],r[uniq]
    return np.column_stack((np.full(len(l),i),np.full(len(l),j),l,r,x[l,:2],y[r,:2]))


def compare(root,rig,out,seq,cams,steps,stride,*,meta):
    # 局部索引连续不能证明原片连续，压缩分区内尤其如此。
    from timing import continuous_centers
    steps=list(steps)
    if not steps or stride < 1 or steps != list(range(-max(steps), max(steps)+1)):
        raise ValueError("要求以零为中心的连续滞后范围和正步长")
    lag=max(steps)
    avail=set(seq)
    candidates=[i for i in seq if all(i+j in avail for j in steps)]
    centers=list(continuous_centers(meta, seq, lag))
    if not set(centers) <= set(candidates) or sorted(set(centers)) != centers:
        raise ValueError("时刻窗越出分区或重复")
    ii=centers[::stride]
    window=dict(eligible=len(seq), interval_frames=2*lag+1, structural=len(candidates),
                incomplete=len(seq)-len(candidates), dropped_gaps=len(candidates)-len(centers),
                valid=len(centers), stride=stride, used=len(ii), indices=ii)
    write_json(out/'windows.json', window)
    if len(ii)<8:
        raise ValueError("原片连续且在同一分区的窗口不足八个，无法进行多时刻诊断")
    rec=[]
    for a,b in itertools.combinations(cams,2):
        with ThreadPoolExecutor(max_workers=workers()) as pool:
            for lag in steps:
                obs=np.vstack(list(pool.map(lambda i:pair_matches(root,a,b,i,i+lag),ii)))
                if len(obs)<8:
                    rec.append(dict(a=a,b=b,lag=lag,matches=len(obs),usable=False))
                    continue
                x=rectify(obs[:,4:6],rig,a)
                y=rectify(obs[:,6:],rig,b)
                err=signed_dist(fundamental(rig,a,b),x,y)
                f,us=cv2.findFundamentalMat(x,y,cv2.USAC_MAGSAC,3.,.9999,40000)
                if f is None:
                    rec.append(dict(a=a,b=b,lag=lag,matches=len(obs),usable=False))
                    continue
                dyn=signed_dist(f,x,y)
                sample=np.isfinite(err)&(np.abs(dyn)<3.)
                if not np.any(sample):
                    rec.append(dict(a=a,b=b,lag=lag,matches=len(obs),usable=False,
                                    groups=len(ii),consensus=0,supported_frames=0))
                    continue
                # 重复纹理和静止区域分别报告，不能据此宣称已经同步。
                r=dict(a=a,b=b,lag=lag,matches=len(obs),usable=True,groups=len(ii),
                       static_hits=int((np.abs(err)<3).sum()),consensus=int(sample.sum()),
                       supported_frames=int(len(np.unique(obs[sample,0]))),
                       static_quantiles=np.percentile(np.abs(err[sample]),[25,50,75,90]).tolist(),
                       residual=np.percentile(np.abs(dyn[sample]),[25,50,75,90]).tolist())
                np.savez(out/f'p{a}_{b}_{lag}.npz',obs=obs,static=err,f=f,dyn=dyn)
                print(a,b,lag,len(ii),len(obs),r['static_hits'],r['consensus'],r['supported_frames'],
                      np.round(r['static_quantiles'],2),np.round(r['residual'],2),flush=True)
                rec.append(r)
    return rec


if __name__=='__main__':
    m=manifest()
    out=Path(os.environ.get('OUTPUT','/out'))
    with np.load(Path(sys.argv[2])/'rig.npz') as d:
        rig=dict(d)
    seq=m['train'] if os.environ['PHASE']=='train' else list(range(len(m['frames'])))
    nc=m['blind'] if os.environ['PHASE']=='train' else len(m['streams'])
    steps=range(-int(sys.argv[3]),int(sys.argv[3])+1)
    scope={"streams":[{"ticks":[v["ticks"][i] for i in seq]} for v in m["streams"][:nc]]}
    _,offset,jitter=stamps(scope)
    rec=compare(sys.argv[1],rig,out,seq,range(nc),steps,int(sys.argv[4]),meta=m)
    write_json(out/'time.json',dict(clock_offset_s=offset.tolist(),centered_peak_s=np.abs(jitter).max(axis=1).tolist(),
                                   unit='s',pairs=rec,times=len(seq),streams=nc,
                                   scope="只统计当前分区各实测时刻的时钟，不回写身份或位姿"))
