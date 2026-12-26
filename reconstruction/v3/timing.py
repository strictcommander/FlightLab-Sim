"""只用共同观测的真实时刻，估计整帧同步与一阶曝光时间差、可辨识性。"""
import itertools
import os
import sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from clips import manifest, write_json
from correspond import stamps, fundamental, rectify, signed_dist
from grow import load_map


def lag_scan(rows,xy,r,a,b,lag=2):
    # 同一身份在两个探测器上直接观测到。所有延迟共用一个交集，缺项不能计作 0。
    tt,cc,jj,_=rows.T
    z=cc==b
    n=int(jj.max())+1
    paired=np.full((int(tt.max())+1,n),-1,np.int32)
    paired[tt[z],jj[z]]=np.flatnonzero(z)
    m=np.flatnonzero((cc==a)&(tt>=lag)&(tt<len(paired)-lag))
    offsets=np.arange(-lag,lag+1)
    all_b=paired[tt[m,None]+offsets,jj[m,None]]
    good=(all_b>=0).all(axis=1)
    m=m[good]
    all_b=all_b[good]
    count=len(np.unique(tt[m]))
    doc=dict(cameras=[int(a),int(b)],lags=offsets.tolist(),common=len(m),times=count)
    if not len(m):
        doc['status']='no_common_observations'
        return doc
    f=fundamental(r,a,b)
    x=rectify(xy[m],r,a)
    y=rectify(xy[all_b].reshape(-1,2),r,b).reshape(len(m),-1,2)
    E=np.column_stack([signed_dist(f,x,v) for v in y.transpose(1,0,2)])
    scores=np.median(abs(E),axis=0)
    doc['median_px']=scores.tolist()
    doc['best_lag']=int(offsets[np.argmin(scores)])
    # 按拍摄时刻分组，避免把同一帧数百个同向像点看成独立重复实验。
    pertime=np.array([np.median(np.abs(E[tt[m]==t]),axis=0) for t in np.unique(tt[m])])
    doc['per_time_best_counts']=np.bincount(np.argmin(pertime,axis=1),minlength=len(offsets)).tolist()
    # 每个比较窗口共用同一组时刻。取互不重叠窗口检验时移的方向，平局不算胜。
    samples=[]
    for row,t in enumerate(np.unique(tt[m])):
        if not samples or t-last>2*lag:
            samples.append(row)
            last=t
    k=int(np.argmin(scores))
    delta=pertime[samples]-pertime[samples,k,None]
    trials=[]
    for other in range(len(offsets)):
        if k==other:
            continue
        u=delta[:,other]
        wins=int((u>0).sum())
        n=int((u!=0).sum())
        p=float(binomtest(wins,n,.5,alternative='greater').pvalue) if n else 1.
        trials.append(dict(against=int(offsets[other]),wins=wins,non_ties=n,one_sided=p))
    # 候选是从同一组中选出的，计入所有有方向的成对比较。
    family=len(offsets)*(len(offsets)-1)
    resolved=all(row['one_sided']*family<.05 for row in trials)
    doc.update(nonoverlapping_windows=len(samples),comparisons=trials,
               assumption='互不重叠的时窗方向可交换，相关运动仍可能导致偏差')
    doc['status']='unresolved'
    if resolved and np.count_nonzero(scores==scores[k])==1:
        doc['status']='identified' if k==lag else 'shifted'
    return doc


def estimate_delay(rows,xy,r,a,b,ts):
    tt,cc,jj,_=rows.T
    paired=np.full((tt.max()+1,jj.max()+1),-1,int)
    z=cc==b
    paired[tt[z],jj[z]]=np.flatnonzero(z)
    m=np.flatnonzero((cc==a)&(tt>=1)&(tt<len(paired)-1))
    bset=paired[tt[m,None]+[-1,0,1],jj[m,None]]
    ok=(bset>=0).all(axis=1)
    m=m[ok];bset=bset[ok]
    times,groups=np.unique(tt[m],return_inverse=True)
    doc=dict(cameras=[int(a),int(b)],common=len(m),times=len(times),status='unobservable')
    if len(m)<20 or len(times)<5:
        return doc
    x=rectify(xy[m],r,a)
    y3=rectify(xy[bset].reshape(-1,2),r,b).reshape(len(m),3,2)
    y=y3[:,1]
    f=fundamental(r,a,b)
    error=signed_dist(f,x,y)
    l=x@f[:,:2].T+f[:,2]
    h=y@f[:2,:]+f[2]
    norm=np.sqrt((l[:,:2]**2+h[:,:2]**2).sum(axis=1))
    rate=(y3[:,2]-y3[:,0])/(ts[b,tt[m]+1]-ts[b,tt[m]-1])[:,None]
    deriv=np.sum(rate*l[:,:2],axis=1)/norm
    # 基础矩阵存在固定偏差。用一阶切空间将其作为干扰量，单独检验时间列。
    u=np.column_stack(((x-r['K'][a,:2,2])/r['K'][a,0,0],np.ones(len(x))))
    v=np.column_stack(((y-r['K'][b,:2,2])/r['K'][b,0,0],np.ones(len(x))))
    H=(u[:,:,None]*v[:,None,:]).reshape(-1,9)/norm[:,None]
    A,sg,_=np.linalg.svd(H,full_matrices=False)
    span=A[:,:8]
    left=deriv-span@(span.T@deriv)
    doc['rate_rms_px_s']=float(np.sqrt(np.mean(left**2)))
    if sg[7]<=1e-10*sg[0] or np.linalg.norm(left)<1e-8:
        return doc
    design=np.column_stack([span,deriv])
    w=np.ones(len(m))
    for _ in range(12):
        M=design*w[:,None]
        coef,_,rank,_=np.linalg.lstsq(M,error*w,rcond=None)
        if rank<9:
            return doc
        e=error-design@coef
        scale=max(.25,float(np.median(np.abs(e))/.67449))
        w=(1+(e/(2.385*scale))**2)**-.5
    info=design.T@(design*w[:,None]**2)
    influence=((design@np.linalg.inv(info)[:,-1])*e*w**2)
    sums=np.bincount(groups,weights=influence)
    se=np.linalg.norm(sums)*np.sqrt(len(times)/(len(times)-1))
    bound=1.96*se
    dt=np.median(np.diff(ts[b]))
    # 只估计小延迟；一阶速度超出适用区不得拿来移动图像或修正点位。
    status='observable' if abs(coef[-1])+bound<dt/2 else 'uncertain'
    doc.update(status=status,delay_s=float(coef[-1]),cluster_se_s=float(se),interval95_s=[float(coef[-1]-bound),float(coef[-1]+bound)],
               median_abs_raw_px=float(np.median(abs(error))),rate_model='centered_direct_differences',fitted_bias_median_px=float(np.median(abs(e))))
    return doc


def graph(gaps,delays):
    # 求解各相机相对最早编号相机的曝光延迟，保留全部边及其闭环冲突。
    labels=sorted({c for row in gaps for c in row['cameras']})
    index={k:i for i,k in enumerate(labels)}
    cols=len(labels)-1
    B=[]
    observations=[]
    uncertainty=[]
    edges=[]
    for gap,delay in zip(gaps,delays,strict=True):
        if gap.get('status')!='identified' or delay.get('status')!='observable':
            continue
        a,b=gap['cameras']
        v=np.zeros(len(labels))
        v[index[a]]=-1
        v[index[b]]=1
        B.append(v[1:])
        observations.append(delay['delay_s'])
        uncertainty.append(delay['cluster_se_s'])
        edges.append([a,b])
    result=dict(cameras=labels,edges=edges,unknowns=cols,independent_edges_assumed=False)
    if not B:
        return dict(result,rank=0,status='unobservable')
    B=np.asarray(B)
    rank=int(np.linalg.matrix_rank(B))
    if rank<cols:
        return dict(result,rank=rank,status='disconnected')
    y=np.asarray(observations)
    shifts=np.linalg.lstsq(B,y,rcond=None)[0]
    residual=y-B@shifts
    # 不假设边独立。把所有边的边际区间上界按绝对系数相加。
    sensitivity=np.linalg.solve(B.T@B,B.T)
    width=1.96*np.abs(sensitivity)@np.asarray(uncertainty)
    tolerance=1.96*np.asarray(uncertainty)+np.abs(B)@width
    inconsistent=bool((np.abs(residual)>tolerance+np.finfo(float).eps).any())
    return dict(result,rank=rank,status='inconsistent' if inconsistent else 'conditional',
                excess_equations=len(y)-rank,offset_s=[0.,*shifts.tolist()],
                residual_s=residual.tolist(),sensitivity_s=[0.,*width.tolist()])


def report(q,xy,r,meta):
    ts,offset,jitter=stamps(meta)
    pairs=list(itertools.combinations(np.unique(q[:,1]).tolist(),2))
    gaps=[lag_scan(q,xy,r,a,b) for a,b in pairs]
    delays=[estimate_delay(q,xy,r,a,b,ts) for a,b in pairs]
    return dict(relative_clock=graph(gaps,delays),offset_s=offset.tolist(),residual_stamp_max_s=np.abs(jitter).max(axis=1).tolist(),
                interval_s=np.median(np.diff(ts,axis=1),axis=1).tolist(),integer=gaps,
                fractional=delays,unit='s',sign='positive means second captured later than first',
                note='帧号为同步候选。时间偏差来自直接轨迹，不对缺帧插值；小数帧只作诊断，不修改测量。')


if __name__=='__main__':
    path=sys.argv[1]
    r,x,p,q,ref,anchor=load_map(path)
    with np.load(path) as z:
        a=report(q,z['xy'],r,manifest())
    for gap,dt in zip(a['integer'],a['fractional']):
        print(gap['cameras'],gap['common'],gap['times'],np.round(gap.get('median_px',[]),3),dt['status'],dt['common'],dt.get('delay_s'),dt.get('cluster_se_s'))
    write_json(Path(os.environ.get('OUTPUT','/out'))/'timing.json',a)
