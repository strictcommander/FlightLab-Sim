"""无需点数和形状的刚性初始化、逐时刻定位以及联合优化。"""
from collections import defaultdict
import os
import sys
from pathlib import Path
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from bundle import project_rows, refine, reprojection
from movrig import tracks, cameras, observations
from clips import write_json, manifest


def rig_project(rig,world,c):
    y=world@rig['R'][c].T+rig['t'][c]
    return project_rows(y,rig['K'][c:c+1],rig['dist'][c:c+1]),y[:,2]


def from_camera(rig,k,R,t):
    r=rig['R'][k].T
    return r@R,r@(t.reshape(3)-rig['t'][k])


def pose_error(pose,rig,x,c,uv,deriv=False):
    R,t=pose
    a=x@R.T
    w=a+t
    b=np.einsum('nij,nj->ni',rig['R'][c],w)+rig['t'][c]
    if not deriv:
        error=np.linalg.norm(project_rows(b,rig['K'][c],rig['dist'][c])-uv,axis=1)
        error[b[:,2]<=0]=np.inf
        return error
    pred,j,_=project_rows(b,rig['K'][c],rig['dist'][c],True)
    jt=j@rig['R'][c]
    return pred-uv,np.concatenate((np.cross(a[:,None,:],jt),jt),axis=2)


def polish(pose,rig,x,c,uv,scale,steps=10):
    for _ in range(steps):
        e,d=pose_error(pose,rig,x,c,uv,True)
        w=1/np.sqrt(1+np.sum(e**2,axis=1)/scale**2)
        u=(d*w[:,None,None]).reshape(-1,6)
        g=(e*w[:,None]).ravel()
        delta,_,rank,_=np.linalg.lstsq(u,-g,rcond=None)
        if rank<6:
            raise ValueError('姿态观测秩亏')
        pose=Rotation.from_rotvec(delta[:3]).as_matrix()@pose[0],pose[1]+delta[3:]
        if np.linalg.norm(delta)<1e-9:
            break
    return pose


def solve_pose(rig,xyz,cs,ids,uv,gate=6.,minimum=6):
    if len(np.unique(ids))<minimum:
        return None
    cv2.setRNGSeed(0)
    x=xyz[ids]
    candidates=[]
    for c in np.unique(cs):
        use=cs==c
        if np.sum(use)<minimum:
            continue
        ok,r,t,inl=cv2.solvePnPRansac(np.ascontiguousarray(x[use],float),np.ascontiguousarray(uv[use],float),
                rig['K'][c],rig['dist'][c],iterationsCount=800,reprojectionError=gate,confidence=.999,
                flags=cv2.SOLVEPNP_AP3P)
        if not ok:
            continue
        pose=from_camera(rig,c,cv2.Rodrigues(r)[0],t)
        old=pose_error(pose,rig,x,cs,uv)
        if (old<=gate).sum()<minimum:
            continue
        use=old<gate*2
        pose=polish(pose,rig,x[use],cs[use],uv[use],gate/3)
        err=pose_error(pose,rig,x,cs,uv)
        keep=err<gate
        if len(np.unique(ids[keep]))>=minimum:
            candidates.append((float(np.minimum(1,(err/gate)**2).sum()),pose,keep))
    if not candidates:
        return None
    _,pose,keep=min(candidates,key=lambda q:q[0])
    return pose,keep


def track_votes(indices,chains,obs):
    bytime=defaultdict(list)
    for ch,pt in indices.items():
        for c,i,k in chains[ch]:
            bytime[i].append([c,pt,k,*obs[c,i][k,:2]])
    return bytime


def seed(motion,link,dark,cam_count):
    g=np.load(Path(motion)/'cycles.npz')
    r=cameras(motion)
    a,b=map(int,g['cameras'])
    times=g['times']
    tr=np.load(Path(link)/'temporal.npy')
    mapping,chains=tracks(tr)
    obs=observations(dark,range(cam_count),times)
    z=g['edges']
    good=g['ok']
    # 仅有几何一致仍可能是场地静止点。独立检查图中是否出现可测的位移。
    moved=np.zeros(len(chains),bool)
    for ch,keys in chains.items():
        q=np.stack([obs[c,i][p,:3] for c,i,p in keys])
        moved[ch]=np.linalg.norm(np.ptp(q[:,:2],axis=0))>2*np.median(q[:,2])
    support=good&(z[:,5]>=2)&moved[z[:,3]]&moved[z[:,4]]
    counts=np.bincount(z[support,0],minlength=times.max()+1)
    ref=int(np.argmax(counts))
    k=support&(z[:,0]==ref)
    if k.sum()<8:
        raise ValueError('无法初始化有时间闭环支持的刚体')
    pts=g['xyz'][k].copy()
    org=np.median(pts,axis=0)
    xyz=pts-org
    track_ids={int(ch):j for j,row in enumerate(z[k]) for ch in row[3:5]}
    print('自动初始时刻',ref,'候选',len(pts),flush=True)
    votes=track_votes(track_ids,chains,obs)
    poses={ref:(np.eye(3),org)}
    rows=[]
    for i in sorted(votes):
        data=np.array(votes[i])
        cs,ids,p=data[:,:3].astype(int).T
        uv=data[:,3:]
        if i==ref:
            keep=np.ones(len(cs),bool)
        else:
            sol=solve_pose(r,xyz,cs,ids,uv,gate=8)
            if sol is None:
                continue
            poses[i],keep=sol
        for c,j,k,l in zip(cs,ids,p,keep):
            rows.append([i,c,j,k,int(l)])
    rows=np.asarray(rows,int)
    # 多时刻、正深度及两侧独立轨迹是初始化的可观测性条件。
    evidence=rows[(rows[:,0]!=ref)&(rows[:,4]>0)]
    stable=np.bincount(evidence[:,2],minlength=len(xyz))>=4
    q=rows[(rows[:,4]>0)&stable[rows[:,2]]]
    goodtime=np.bincount(q[:,0],minlength=times.max()+1)>=6
    q=q[goodtime[q[:,0]],:4]
    pts,pi=np.unique(q[:,2],return_inverse=True)
    q[:,2]=pi
    keep_pose={i:p for i,p in poses.items() if goodtime[i]}
    print('刚性初值',len(keep_pose),'有效初始三维点',len(pts),'测量',len(q))
    return r,xyz[pts],keep_pose,q,obs,times,mapping,chains,(a,b),ref,rows


def join_state(r,xyz,poses,q,obs):
    indices,fi=np.unique(q[:,0],return_inverse=True)
    R=np.stack([poses[i][0] for i in indices])
    T=np.stack([poses[i][1] for i in indices])
    xy=np.stack([obs[c,i][k,:2] for i,c,j,k in q]).astype(float)
    return (r,xyz,R,T),(fi,q[:,1],q[:,2],xy),indices


def diagnostic(state,data):
    err,z=reprojection(*state,*data)
    norm=np.linalg.norm(err,axis=1)
    return np.array([*np.percentile(norm,[25,50,75,90,95,99,100]),np.sqrt(np.mean(norm**2))])


def optimize(r,xyz,poses,q,obs,ref,anchor=None,intrinsics=False,scale=1.5,steps=18):
    state,data,ts=join_state(r,xyz,poses,q,obs)
    if ref not in ts:
        raise ValueError('基准时刻无对应')
    print('优化前',diagnostic(state,data).round(3))
    state,history=refine(state,data,int(np.where(ts==ref)[0][0]),anchor=anchor,
                         intrinsics=intrinsics,scale=scale,steps=steps)
    print('优化后',diagnostic(state,data).round(3),'步数',len(history)-1,flush=True)
    r,xyz,R,T=state
    return r,xyz,dict(zip(ts,zip(R,T)))


def save(out,r,xyz,poses,q,obs,ref,anchor,**extra):
    state,data,ts=join_state(r,xyz,poses,q,obs)
    err,z=reprojection(*state,*data)
    np.savez(out,**r,xyz=xyz,rot=state[2],pos=state[3],times=ts,rows=q,xy=data[3],residual=err,
             reference=ref,base=np.asarray(anchor),**extra)


def load_map(path):
    with np.load(path,allow_pickle=False) as d:
        r={k:d[k] for k in ('K','dist','R','t')}
        return r,d['xyz'],dict(zip(d['times'],zip(d['rot'],d['pos']))),d['rows'],int(d['reference']),tuple(d['base'])


def initialize(motion,link,dark,out,phase):
    tic=time.monotonic()
    n=manifest()['blind'] if phase=='train' else len(manifest()['streams'])
    r,x,p,q,obs,times,_,_,anchor,ref,candidates=seed(motion,link,dark,n)
    np.save(out/'seed_candidates.npy',candidates)
    save(out/'start.npz',r,x,p,q,obs,ref,anchor)
    r,x,p=optimize(r,x,p,q,obs,ref,anchor,False,2.0,15)
    save(out/'seed.npz',r,x,p,q,obs,ref,anchor)
    print('用时',round(time.monotonic()-tic,2))


if __name__=='__main__':
    initialize(*sys.argv[1:],Path(os.environ.get('OUTPUT','/out')),os.environ['PHASE'])
