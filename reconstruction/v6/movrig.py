"""用同帧动态视差检验静态初值。所有相机对按实际观测的几何支持排序。"""
import os
import itertools
import sys
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from correspond import rectify, signed_dist, fundamental, skew, relative, intrinsic_xy
from clips import write_json, manifest
from detect_all import read


def cameras(path):
    with np.load(Path(path)/'rig.npz') as a:
        return {k:np.asarray(a[k],float) for k in ('K','dist','R','t')}


def pixel(x,r,c):
    # 用同一畸变模型输出原片像素中心，三维坐标为相机系。
    x=np.asarray(x,dtype=float).reshape(-1,3)
    return cv2.projectPoints(x,np.zeros(3),np.zeros(3),r['K'][c],r['dist'][c])[0].reshape(-1,2)


def triangulate(x,y,r,a,b):
    u=intrinsic_xy(x,r,a)
    v=intrinsic_xy(y,r,b)
    p=np.c_[r['R'][a],r['t'][a]]
    q=np.c_[r['R'][b],r['t'][b]]
    z=cv2.triangulatePoints(p,q,u.T,v.T).T
    front=(np.abs(z[:,3])>np.finfo(float).eps)
    w=np.full_like(z[:,:3],np.nan)
    w[front]=z[front,:3]/z[front,3,None]
    for mat in (p,q):
        front&=(w@mat[2,:3]+mat[2,3]>0)
    return w,front


def calibrate_pair(r,a,b,x,y,seed):
    # 固定背景确定的基线长度。旋转、平移方向在流形切平面优化。
    R,t=relative(r,a,b)
    _,_,v=np.linalg.svd(t[None])
    basis=v[1:].T
    ln=np.linalg.norm(t)
    if ln<=0:
        raise ValueError('基线不可观测')
    def rt(z):
        u=t/ln+basis@z[3:]
        return Rotation.from_rotvec(z[:3]).as_matrix()@R,u*(ln/np.linalg.norm(u))
    l=np.linalg.inv(r['K'][b]).T
    k=np.linalg.inv(r['K'][a])
    m=x[seed]
    n=y[seed]
    def cost(z):
        rot,pos=rt(z)
        return signed_dist(l@skew(pos)@rot@k,m,n)
    fit=least_squares(cost,np.zeros(5),loss='cauchy',f_scale=1.25,max_nfev=100,x_scale='jac')
    if not fit.success:
        raise RuntimeError(fit.message)
    ro,tt=rt(fit.x)
    target={key:val.copy() for key,val in r.items()}
    target['R'][b]=ro@r['R'][a]
    target['t'][b]=tt+ro@r['t'][a]
    sv=np.linalg.svd(fit.jac,compute_uv=False)
    return target,sv


def select(stereo,r):
    result=[]
    for a,b in sorted(set(map(tuple,stereo[:,:2].astype(int)))):
        z=stereo[(stereo[:,0]==a)&(stereo[:,1]==b)]
        x=rectify(z[:,5:7],r,a)
        y=rectify(z[:,7:],r,b)
        if len(x)<8:
            continue
        h,g=cv2.findFundamentalMat(x,y,cv2.USAC_MAGSAC,2.5,.9999,30000)
        if h is None:
            continue
        s=g.ravel()!=0
        # 同一个静态点反复出现不能代替足够的动态视差。
        old=signed_dist(fundamental(r,a,b),x,y)
        support=s&(z[:,3]>=0)&(z[:,4]>=0)
        if not support.any():
            continue
        score=int(np.unique(z[support,2:5],axis=0).shape[0])
        diag=dict(first=int(a),second=int(b),links=len(z),support=score,consensus=int(s.sum()),
                  time_steps=len(np.unique(z[support,2])),initial_median_px=float(np.median(abs(old[s]))))
        result.append((score,diag,(int(a),int(b),x,y,s)))
    if not result:
        raise ValueError('无可以独立验证的动态匹配')
    _,report,data=zip(*sorted(result,key=lambda t:-t[0]))
    return report,data


def estimate(base,dark,stereo,output):
    reports,pairs=select(stereo,base)
    a,b,x,y,s=pairs[0]
    if reports[0]['time_steps']<3 or reports[0]['support']<8:
        raise ValueError('有效视差不足')
    r,sv=calibrate_pair(base,a,b,x,y,s)
    d=signed_dist(fundamental(r,a,b),x,y)
    ep=float(np.median(np.abs(d[s])))
    if sv[-1]<np.finfo(float).eps*sv[0]*len(x):
        raise ValueError('相机对方向秩亏')
    report=dict(pairs=reports,epipolar_median_px=ep,jacobian_singular_values=sv.tolist())
    print('主视差对',a,b,'几何中位残差',round(ep,4),'有效暗点关联',reports[0]['support'])
    write_json(output/'pair.json',report)
    np.savez(output/'rig.npz',**r)
    return r,a,b


def tracks(tr):
    seq=defaultdict(list)
    index={}
    for c,i,j,p,q in tr[:,:5].astype(int):
        z=(c,i,p)
        y=(c,j,q)
        if z not in index:
            index[z]=len(seq)
            seq[index[z]].append(z)
        if y in index:
            raise ValueError('时序轨迹有重复目标')
        index[y]=index[z]
        seq[index[y]].append(y)
    return index,seq


def observations(dark,cams,seq):
    return {(c,i):read(dark,c,i) for c in cams for i in seq}


def cycles(stereo,tr,obs,r,a,b):
    # 用不同时刻的匹配核验同一对轨迹。匹配不唯一时保留冲突记录。
    mapping,chains=tracks(tr)
    z=stereo[(stereo[:,0]==a)&(stereo[:,1]==b)&(stereo[:,3]>=0)&(stereo[:,4]>=0)]
    z=np.unique(z[:,2:5].astype(int),axis=0)
    xy=np.array([np.r_[obs[a,i][u,:2],obs[b,i][v,:2]] for i,u,v in z])
    f=fundamental(r,a,b)
    e=signed_dist(f,rectify(xy[:,:2],r,a),rectify(xy[:,2:],r,b))
    matched=defaultdict(list)
    for (i,u,v),err in zip(z,e):
        key1=(a,i,u)
        key2=(b,i,v)
        if key1 not in mapping or key2 not in mapping or abs(err)>3:
            continue
        matched[mapping[key1],mapping[key2]].append((i,u,v))
    cached={}
    def values(k):
        if k not in cached:
            cached[k]={i:p for c,i,p in chains[k]}
        return cached[k]
    rows=[]
    for (l,k),votes in matched.items():
        x,y=values(l),values(k)
        # 光流进行独立预测，立体几何逐次核对；检查三边同时存在的时序闭环。
        shared=sorted(x.keys()&y.keys())
        rows.extend([[i,x[i],y[i],l,k,len(votes)] for i in shared])
    if not rows:
        raise ValueError('无双向验证轨迹')
    rows=np.asarray(rows,int)
    xy=np.array([np.r_[obs[a,i][u,:2],obs[b,i][v,:2]] for i,u,v in rows[:,:3]])
    d=signed_dist(f,rectify(xy[:,:2],r,a),rectify(xy[:,2:],r,b))
    xyz,ok=triangulate(xy[:,:2],xy[:,2:],r,a,b)
    ok&=np.abs(d)<3
    # 同一图像观测只能有一个身份。有竞争的边需另一时刻再独立验证。
    feasible=ok.copy()
    for j in (1,2):
        _,idx=np.unique(rows[:,[0,j]],axis=0,return_inverse=True)
        count=np.bincount(idx,weights=feasible)
        ok&=count[idx]==1
    return rows,xyz,d,ok


def prepare(root,dark,rigdir,out):
    st=np.load(Path(root)/'stereo.npy')
    tr=np.load(Path(root)/'temporal.npy')
    r,a,b=estimate(cameras(rigdir),dark,st,out)
    times=np.unique(tr[:,1:3]).astype(int)
    obs=observations(dark,[a,b],times)
    edges,xyz,error,ok=cycles(st,tr,obs,r,a,b)
    np.savez(out/'cycles.npz',edges=edges,xyz=xyz,error=error,ok=ok,cameras=[a,b],times=times)
    n=np.bincount(edges[ok,0],minlength=max(times)+1)[times]
    print('双视角轨迹边',len(edges),'通过',int(ok.sum()),'单时刻支持',np.percentile(n,[0,25,50,75,90,100]).tolist())
    print('闭环量',int((ok&(edges[:,5]>=2)).sum()))


if __name__=='__main__':
    prepare(*sys.argv[1:],Path(os.environ.get('OUTPUT','/out')))
