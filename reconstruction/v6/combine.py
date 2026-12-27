"""从互斥相机的子图恢复同一运动物体。只选择初值，不删除冲突观测。"""
import os
from pathlib import Path
import sys

import numpy as np

from bundle import project_rows
from clips import manifest, write_json
from grow import load_map, save, optimize
from movrig import observations, tracks
from expand import label_map
from static_constraints import load as static_load


def plain(value):
    if isinstance(value, dict):
        return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple,np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def candidates(A, B, fit):
    ra,xa,pa,qa,reference,base=A
    rb,xb,pb,qb,_,_=B
    if set(qa[:,1]) & set(qb[:,1]):
        raise ValueError('只有不同机位的子图能做独立运动对齐')
    u,v=fit['U'],fit['V']
    s=float(fit['s'])
    a,b=np.asarray(fit['a']).reshape(3),np.asarray(fit['b']).reshape(3)
    if s<=0 or not np.isfinite(s):
        raise ValueError('相对尺度未定')
    # 两套世界系和两套机体系同时变换。相机变换保持原始像素投影不变。
    x=np.vstack([xa, (xb-b)@v/s])
    rig={k:z.copy() for k,z in ra.items()}
    for c in np.unique(qb[:,1]):
        rig['K'][c]=rb['K'][c]
        rig['dist'][c]=rb['dist'][c]
        rig['R'][c]=rb['R'][c]@u
        rig['t'][c]=(rb['R'][c]@a+rb['t'][c])/s
    p2={t:(u.T@h@v, u.T@(k-a+h@b)/s) for t,(h,k) in pb.items()}
    q2=qb.copy()
    q2[:,2]+=len(xa)
    rows=np.vstack((qa,q2))
    return rig,x,pa,p2,rows,reference,base


def cost(rig,x,pose,gathered,observed):
    _,c,j,k=gathered.T
    world=x[j]@pose[0].T + pose[1]
    y=np.einsum('nij,nj->ni',rig['R'][c],world)+rig['t'][c]
    if np.any(y[:,2]<=0):
        return np.inf
    uv=project_rows(y,rig['K'][c],rig['dist'][c])
    return float(np.log1p(np.sum((uv-observed)**2,axis=1)/1.5**2).sum())


def initialize(rig,x,pa,pb,rows,obs,reference):
    poses={}
    source=[]
    for i in sorted(set(pa)|set(pb)):
        choices=[(j,part[i]) for j,part in enumerate([pa,pb]) if i in part]
        ids=rows[rows[:,0]==i]
        xy=np.array([obs[c,i][k,:2] for i,c,j,k in ids])
        loss=[cost(rig,x,item,ids,xy) for _,item in choices]
        # 固定一个机体系规范。其余时刻只在两套真实观测的初始姿态间比较。
        chosen=0 if i==reference else int(np.argmin(loss))
        if not np.isfinite(loss[chosen]):
            raise ValueError(f'合并后时刻 {i} 出现非正深度')
        poses[i]=choices[chosen][1]
        source.append(dict(time=int(i),source=choices[chosen][0],observations=len(ids),
                           losses=[z if np.isfinite(z) else None for z in loss]))
    return poses,source


def connect(rig_root,links,dark,first,*others):
    out=Path(os.environ.get('OUTPUT','/out'))
    m=manifest()
    phase=os.environ['PHASE']
    temporal=np.load(Path(links)/'temporal.npy',allow_pickle=False)
    cams=np.unique(temporal[:,0]).astype(int)
    times=np.unique(temporal[:,1:3]).astype(int)
    obs=observations(dark,cams,times)
    A=load_map(first)
    if phase=='train':
        if len(others) or np.any(cams>=m['blind']) or set(times)-set(m['train']):
            raise ValueError('训练输入不符合冻结分区')
        # 缺少第二对机位时，本阶段不估计不存在的第二个机体系。
        # 由多时刻暗点轨迹和静态三角点提供第三机位约束。
        rig,x,poses,rows,ref,base=A
        if set(np.unique(rows[:,1]))-set(cams) or set(poses)-set(times):
            raise ValueError('子图含有隔离外的观测')
        # 接入其余动态机位前，先把双机子图和同次拍摄的全部静态约束放入同一尺度。
        static=static_load(rig_root,len(rig['R']))
        rig,x,poses=optimize(rig,x,poses,rows,obs,ref,base,True,1.5,20,static=static)
        save(out/'joint.npz',rig,x,poses,rows,obs,ref,base)
        print('三机建图初值',len(poses),len(x),len(rows))
        return
    if phase!='full' or len(others)!=1 or len(cams)!=4:
        raise ValueError('整机重建必须有两组独立双机子图')
    from rigid_alignment import align, AlignmentError
    B=load_map(others[0])
    try:
        fit=align(A,B)
    except AlignmentError as exc:
        write_json(out/'alignment_failure.json',plain(exc.diagnostics))
        raise
    write_json(out/'alignment.json',plain(fit))
    rig,x,pa,pb,rows,ref,base=candidates(A,B,fit)
    if set(np.unique(rows[:,1])) != set(cams):
        raise ValueError('四机未充分参与')
    mapping,_=tracks(temporal)
    label_map(rows,mapping)
    poses,details=initialize(rig,x,pa,pb,rows,obs,ref)
    write_json(out/'pose_sources.json',details)
    overlap=len(set(pa)&set(pb))
    print('两组姿态数',len(pa),len(pb),'共同观测',overlap,'总时刻',len(poses),
          '相对尺度比',float(fit['s']),'两组初值点',len(x),flush=True)
    save(out/'input.npz',rig,x,poses,rows,obs,ref,base)
    static=static_load(rig_root,cams)
    rig,x,poses=optimize(rig,x,poses,rows,obs,ref,base,True,1.5,20,static=static)
    save(out/'joint.npz',rig,x,poses,rows,obs,ref,base)


if __name__=='__main__':
    connect(*sys.argv[1:])
