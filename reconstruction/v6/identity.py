"""逐身份保留原始检测、可辨识性和独立时间段的重复性。没有绝对长度输入。"""
import csv
import os
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import chi2
from grow import load_map
from bundle import camera_rows,project_rows
from detect_all import read
from clips import manifest,write_json


def summary(a):
    a=np.asarray(a,float)
    if not len(a):
        return dict(count=0)
    return dict(count=len(a),median=float(np.median(a)),p90=float(np.percentile(a,90)),p95=float(np.percentile(a,95)),
                rms=float(np.sqrt(np.mean(a**2))),maximum=float(np.max(a)))


def observation_arrays(path,dark):
    r,x,poses,q,ref,base=load_map(path)
    with np.load(path) as d:
        ts=d['times']
        rot,pos=d['rot'],d['pos']
        uv=d['xy']
    ti,ci,pi,kk=q.T
    fi=np.searchsorted(ts,ti)
    _,_,v=camera_rows(r,x,rot,pos,fi,ci,pi)
    pred,j,_=project_rows(v,r['K'][ci],r['dist'][ci],True)
    J=j@r['R'][ci]@rot[fi]
    error=pred-uv
    index={}
    for n,(i,c,idx,k) in enumerate(q):
        index.setdefault((c,i),[]).append(n)
    det=np.empty((len(q),11))
    for (c,i),ids in index.items():
        det[ids]=read(dark,c,i)[kk[ids]]
    if not np.allclose(uv,det[:,:2],atol=1e-5,rtol=0):
        raise ValueError('图像观测与检测表编号不一致')
    return r,x,poses,q,uv,v,J,error,det


def fit_local(J,e):
    # 固定本轮估计的相机与位姿，在当前三维位置重线性化。独立分组不插值。
    m=J.reshape(-1,3)
    d=e.ravel()
    h=m.T@m
    if np.linalg.matrix_rank(h)<3:
        return None
    return -np.linalg.solve(h,m.T@d)


def identify(path,dark,geometry,out):
    r,x,poses,q,uv,v,J,e,d=observation_arrays(path,dark)
    ts,cs,js,ks=q.T
    norm=np.linalg.norm(e,axis=1)
    n=len(x)
    radius=d[:,2]*v[:,2]/r['K'][cs,0,0]
    table=[]
    footprints=np.zeros(n)
    cov=np.full((n,3,3),np.nan)
    ssplit=np.full(n,np.nan)
    count=np.zeros(n,int)
    nt=np.zeros(n,int)
    support=np.zeros(n,int)
    unique=np.zeros(n,bool)
    track_consistent=np.zeros(n,bool)
    measured=np.zeros(n,bool)
    with (Path(geometry)/'surface_points.csv').open() as fp:
        geo=list(csv.DictReader(fp))
    if len(geo)!=n:
        raise ValueError('表面核验与点集不匹配')
    order=np.argsort(js,kind='stable')
    g=np.split(order,np.cumsum(np.bincount(js,minlength=n))[:-1])
    for j,t in enumerate(g):
        times=np.unique(ts[t])
        nt[j]=len(times)
        count[j]=len(t)
        support[j]=np.count_nonzero(np.bincount(cs[t])>=2)
        footprints[j]=np.median(radius[t])
        # 位置协方差是固定相机和姿态的局部分量，不含全局尺度和标定系统误差。
        a=J[t].reshape(-1,3)
        h=a.T@a
        if np.linalg.matrix_rank(h)==3:
            inv=np.linalg.inv(h)
            variance=max(1/12,float(e[t].ravel()@e[t].ravel())/max(len(a)-3,1))
            cov[j]=variance*inv
        if len(times)>=4:
            early=ts[t]<times[len(times)//2]
            delta=[fit_local(J[u],e[u]) for u in (t[early],t[~early])]
            if all(y is not None for y in delta):
                # 用前段重建核对后段，反之亦然。相机和姿态是共享的，不称独立真值。
                ratios=[]
                for u,dp in zip((t[~early],t[early]),delta):
                    residual=e[u]+J[u]@dp
                    ratios.append(np.median(np.linalg.norm(residual,axis=1)/d[u,2]))
                ssplit[j]=max(ratios)
        measured[j]=bool(support[j]>=2 and np.isfinite(ssplit[j]) and ssplit[j]<=1)
    # 两个不同时间片出现的同一斑点可能被分成两条轨迹。
    # 有同时刻同相机的独立检测可排除同一身份；否则报告空间分辨率与不确定性重叠。
    tree=cKDTree(x)
    linear=np.sqrt(np.maximum(0,np.trace(cov,axis1=1,axis2=2)))
    ties=[[] for _ in range(n)]
    bound=np.sqrt(chi2.ppf(.95,3))
    potential=tree.query_pairs(2*float(np.nanmax(footprints+bound*linear)),output_type='ndarray')
    keys=[set(zip(ts[y],cs[y])) for y in g]
    for a,b in potential:
        if not (measured[a] and measured[b]) or (keys[a]&keys[b]):
            continue
        dist=np.linalg.norm(x[a]-x[b])
        axis=(x[a]-x[b])/(dist if dist else 1)
        sigma=np.sqrt(max(0,float(axis@(cov[a]+cov[b])@axis)))
        if dist<=max(footprints[a],footprints[b])+bound*sigma:
            ties[a].append(int(b))
            ties[b].append(int(a))
    for j,t in enumerate(g):
        reasons=[]
        if support[j]<2:
            reasons.append('single_camera')
        if not np.isfinite(ssplit[j]):
            reasons.append('not_repeatable')
        elif ssplit[j]>1:
            reasons.append('split_disagreement')
        if ties[j]:
            reasons.append('ambiguous_id')
        if int(geo[j]['index'])!=j:
            raise ValueError('点号不连续')
        # 同一编号的几何可复测性和邻近外壳是不同命题，始终保留两列。
        track_consistent[j]=not reasons
        state=geo[j]['status']
        if state not in ('near_envelope','near_stereo_face'):
            reasons.append(state)
        unique[j]=not reasons
        table.append([j,*x[j],int(count[j]),int(nt[j]),int(support[j]),float(np.median(d[t,3])),
                      float(np.median(d[t,4])),float(np.median(norm[t])),float(np.sqrt(np.mean(norm[t]**2))),
                      float(np.max(norm[t])),linear[j],footprints[j],ssplit[j],state,geo[j]['distance'],
                      '|'.join(str(k) for k in sorted(ties[j])),'|'.join(reasons) or 'supported',int(track_consistent[j]),int(unique[j])])
    with (out/'points_3d.csv').open('x',newline='',encoding='utf-8') as fp:
        writer=csv.writer(fp)
        writer.writerow(['id','x_rel','y_rel','z_rel','obs','times','repeat_cameras','quality_median','contrast_median',
                         'err_median_px','err_rms_px','err_max_px','sigma_local_rel','radius_apparent_rel',
                         'split_ratio','surface','distance_rel','possible_same_id','status',
                         'track_consistent','track_and_envelope'])
        writer.writerows(table)
    np.savez(out/'identity.npz',confirmed=unique,track_consistent=track_consistent,repeatable=measured,covariance=cov,split_ratio=ssplit,apparent_radius=footprints)
    stats=dict(total_candidates=n,all_observations=len(ts),all_reprojection_px=summary(norm),
               one_camera_only=int((support<2).sum()),repeated=int(measured.sum()),
               ambiguous=int(sum(bool(k) for k in ties)),supported=int(unique.sum()),
               track_consistent=int(track_consistent.sum()),track_and_envelope=int(unique.sum()),
               track_reprojection_px=summary(norm[track_consistent[js]]),
               supported_reprojection_px=summary(norm[unique[js]]),split_radius_ratio=summary(ssplit[np.isfinite(ssplit)]),
               posed_times=len(poses),per_camera={int(i):summary(norm[cs==i]) for i in np.unique(cs)})
    print(stats['total_candidates'],stats['repeated'],stats['ambiguous'],stats['supported'],stats['all_reprojection_px'])
    write_json(out/'identity.json',stats)


if __name__=='__main__':
    identify(*sys.argv[1:],Path(os.environ.get('OUTPUT','/out')))
