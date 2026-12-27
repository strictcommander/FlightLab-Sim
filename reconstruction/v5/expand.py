"""以实测重投影和双向轨迹扩展刚体。保留所有不通过的候选及拒绝依据。"""
from collections import defaultdict,Counter
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree
from grow import optimize, solve_pose, rig_project, save, load_map
from bundle import project_rows
from clips import manifest, write_json
from movrig import tracks, observations, intrinsic_xy


def directed_rays(r,poses,c,i,xy):
    R,t=poses[i]
    m=r['R'][c]@R
    h=r['R'][c]@t+r['t'][c]
    p=intrinsic_xy(xy,r,c)
    d=np.column_stack((p,np.ones(len(p))))@m
    return -h@m,d/np.linalg.norm(d,axis=1)[:,None]


def gather_rays(r,poses,obs,keys):
    rays={}
    for i in poses:
        for c in keys:
            v=obs[c,i]
            if not len(v):
                continue
            rays[c,i]=directed_rays(r,poses,c,i,v[:,:2])
    return rays


def candidate(keys,obs,rays,r,poses,gate):
    # 由不同机体观察方向求最近射线交点；角度太小的轨迹不具备可靠深度。
    n=len(keys)
    xyz0=np.stack([rays[c,i][0] for c,i,k in keys])
    d=np.stack([rays[c,i][1][k] for c,i,k in keys])
    eye=np.eye(3)
    a=eye-d[:,:,None]*d[:,None,:]
    h=np.sum(a,axis=0)
    spectrum=np.linalg.eigvalsh(h)
    if spectrum[0]/n<.001:
        return None,'parallax'
    point=np.linalg.solve(h,np.einsum('nij,nj->i',a,xyz0))
    c=np.array([c for c,i,k in keys])
    m=np.stack([poses[i][0] for _,i,_ in keys])
    t=np.stack([poses[i][1] for _,i,_ in keys])
    uv=np.stack([obs[c,i][k,:2] for c,i,k in keys])
    y=r['R'][c]@m
    p=np.einsum('nij,nj->ni',r['R'][c],t)+r['t'][c]
    for _ in range(4):
        z=y@point+p
        if z[:,2].min()<=0:
            return None,'depth'
        pred,j,_=project_rows(z,r['K'][c],r['dist'][c],True)
        e=pred-uv
        u=(j@y).reshape(-1,3)
        delta=np.linalg.solve(u.T@u,-u.T@e.ravel())
        point+=delta
        if np.linalg.norm(delta)<1e-9:
            break
    e=np.linalg.norm(project_rows(y@point+p,r['K'][c],r['dist'][c])-uv,axis=1)
    if np.sqrt(np.mean(e**2))>=gate or np.max(e)>=gate*2:
        return None,'nonrigid'
    return (point,e,np.linalg.inv(u.T@u)),'ok'


def correspondences(obs,r,xyz,poses,cams,mapping,gate):
    # 候选来自实际检测。双向最近邻且与第二名可分才产生一次身份投票。
    votes=defaultdict(list)
    for i,(U,t) in poses.items():
        w=xyz@U.T+t
        for c in cams:
            det=obs[c,i]
            if len(det)<2:
                continue
            xy,z=rig_project(r,w,c)
            d,k=cKDTree(det[:,:2]).query(xy,k=2)
            a,b=cKDTree(xy).query(det[:,:2],k=2)
            idx=k[:,0]
            radius=np.minimum(gate,np.maximum(2.,det[idx,2]))
            ok=(z>0)&(d[:,0]<radius)&(d[:,0]<.65*d[:,1])
            ok&=(b[idx,0]==np.arange(len(xy)))&(a[idx,0]<.65*a[idx,1])
            for j in np.flatnonzero(ok):
                key=(c,i,idx[j])
                ch=mapping.get(key)
                if ch is not None:
                    votes[ch].append((int(j),key,float(d[j,0])))
    return votes


def assign(used,still,obs,r,xyz,poses,cams,mapping,chains,gate):
    votes=correspondences(obs,r,xyz,poses,cams,mapping,gate)
    labels=used.copy()
    # 单幅图同一身份只有一次真实观测，已有观测的身份位置不得被邻近候选抢占。
    assigned={(i,c,used[mapping[c,i,k]]):k for c,i,k in still if (c,i,k) in mapping}
    extra=[]
    conflict=0
    for ch,group in votes.items():
        counts=Counter(a[0] for a in group)
        if len(counts)>1:
            conflict+=1
            continue
        pt,n=counts.most_common(1)[0]
        if any((i,c,pt) in assigned and assigned[i,c,pt]!=k for _,(c,i,k),_ in group):
            conflict+=1
            continue
        if n<2 or (ch in labels and labels[ch]!=pt):
            continue
        labels[ch]=pt
        for _,(c,i,k),error in group:
            if (c,i,k) not in still:
                extra.append((i,c,pt,k))
    return labels,extra,conflict


def add_points(used,mapping,chains,obs,r,xyz,poses,cams,gate):
    rays=gather_rays(r,poses,obs,cams)
    summary=Counter()
    bank=[]
    for ch,path in chains.items():
        if ch in used:
            continue
        keys=[(c,i,k) for c,i,k in path if (c,i) in rays]
        if len(keys)<5:
            summary['short']+=1
            continue
        meas=np.stack([obs[c,i][k,:] for c,i,k in keys])
        if np.linalg.norm(np.ptp(meas[:,:2],axis=0))<=2*np.median(meas[:,2]):
            summary['static']+=1
            continue
        answer,label=candidate(keys,obs,rays,r,poses,gate)
        summary[label]+=1
        if answer is not None:
            xyznew,err,cov=answer
            bank.append((ch,keys,xyznew,cov,float(np.mean(err))))
    # 同一观测射线上有已建身份时，不允许仅因轨迹断开再建一个身份。
    extra=[]
    points=list(xyz)
    labels=used.copy()
    live={}
    for i,(rot,t) in poses.items():
        for c in cams:
            live[c,i]=rig_project(r,xyz@rot.T+t,c)[0]
    created=defaultdict(list)
    for ch,keys,y,cov,err in sorted(bank,key=lambda row:(-len(row[1]),row[4],row[0])):
        overlap=0
        for c,i,k in keys:
            x=obs[c,i][k]
            tol=max(float(x[2]),gate)
            close=((live[c,i]-x[:2])**2).sum(axis=1)<tol**2
            if np.any(close) or any(float(np.sum((d-x[:2])**2))<tol**2 for d in created[c,i]):
                overlap+=1
        if overlap*2>=len(keys):
            summary['ambiguous']+=1
            continue
        idx=len(points)
        labels[ch]=idx
        for c,i,k in keys:
            extra.append((i,c,idx,k))
        for i,(rot,t) in poses.items():
            for c in cams:
                created[c,i].append(rig_project(r,(rot@y+t)[None],c)[0][0])
        points.append(y)
    print('轨迹',dict(summary),'已建立新身份',len(points)-len(xyz),flush=True)
    return np.array(points),labels,extra


def localize(labels,chains,obs,r,xyz,poses,gate):
    candidates=defaultdict(list)
    for ch,pt in labels.items():
        for key in chains[ch]:
            c,i,k=key
            if i not in poses:
                candidates[i].append((c,pt,k,*obs[c,i][k,:2]))
    new={}
    rows=[]
    for i,vals in candidates.items():
        if len(vals)<6:
            continue
        data=np.asarray(vals)
        _,counts=np.unique(data[:,:2],axis=0,return_inverse=True)
        one=np.bincount(counts)[counts]==1
        data=data[one]
        cs,pt,idx=data[:,:3].astype(int).T
        sol=solve_pose(r,xyz,cs,pt,data[:,3:],gate=gate)
        if sol is not None:
            pose,keep=sol
            new[i]=pose
            rows.extend((i,c,j,k) for c,j,k in zip(cs[keep],pt[keep],idx[keep]))
    return new,rows


def label_map(q,mapping):
    used={}
    seen=set()
    for i,c,j,k in q:
        key=c,i,k
        ch=mapping.get(key)
        if ch is not None:
            if ch in used and used[ch]!=j:
                raise ValueError('轨迹与身份冲突')
            used[ch]=j
        if key in seen:
            raise ValueError('同一图像位置重复使用')
        seen.add(key)
    if len(np.unique(q[:,:3],axis=0))<len(q):
        raise ValueError('同一身份存在重复观测')
    return used,seen


def extend(path,link,dark,out,phase,iters=4,free=True,background=None):
    start=time.monotonic()
    r,x,p,q,ref,anchor=load_map(path)
    tr=np.load(Path(link)/'temporal.npy')
    mapping,chains=tracks(tr)
    times=np.unique(tr[:,1:3]).astype(int)
    cams=np.unique(tr[:,0]).astype(int).tolist()
    if phase=='train' and max(cams)>=manifest()['blind']:
        raise ValueError('检测到留机观测')
    static=None
    if background is not None:
        import static_constraints
        static=static_constraints.load(background,len(r['R']))
    obs=observations(dark,cams,times)
    for step in range(iters):
        used,seen=label_map(q,mapping)
        labels,extra,conflict=assign(used,seen,obs,r,x,p,cams,mapping,chains,6.)
        x,labels,newobs=add_points(labels,mapping,chains,obs,r,x,p,cams,3.5)
        new,rows=localize(labels,chains,obs,r,x,p,8.)
        print('轮次',step,'时刻',len(p),'+',len(new),'观测增量',len(extra),len(newobs),len(rows),'歧义',conflict)
        if len(extra)+len(newobs)+len(rows)==0:
            # 前一阶段可能已加入观测，本轮即使没有新点也要把相机与背景共同收敛。
            if step==0 and static is not None:
                r,x,p=optimize(r,x,p,q,obs,ref,anchor,free,1.5,12,static=static)
            break
        p.update(new)
        q=np.vstack((q,np.array(extra+newobs+rows,int)))
        label_map(q,mapping)
        r,x,p=optimize(r,x,p,q,obs,ref,anchor,free,1.5,12 if step==0 else 7,static=static)
        save(out/f'round{step}.npz',r,x,p,q,obs,ref,anchor)
        print('总耗时',round(time.monotonic()-start,2),flush=True)
    save(out/'map.npz',r,x,p,q,obs,ref,anchor)
    print('解算',len(p),'/',len(times),'三维候选',len(x),'观测',len(q),'焦距',r['K'][:,0,0].round(2),'径向',r['dist'][:,0].round(4))


if __name__=='__main__':
    extend(*sys.argv[1:4],Path(os.environ.get('OUTPUT','/out')),os.environ['PHASE'],*map(int,sys.argv[4:6]),*sys.argv[6:])
