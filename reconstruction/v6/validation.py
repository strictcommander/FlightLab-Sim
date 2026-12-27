"""冻结后的留时与留机核验。真实录像没有人工真值，指标按证据来源分列。"""
import os
import sys
import time
import json
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from scipy.spatial import cKDTree
from clips import manifest,image,workers,write_json,read_support
from identity import summary
from detect_all import read
from grow import load_map,rig_project,solve_pose
from relocalize import descriptor_index,appearance,feature_set
from movrig import observations
from links import temporal_block
from fusion import transform,segment


def dictionary(q,tex,dark):
    rows={(c,i) for i,c,_,_ in q}
    obs={(c,i):read(dark,c,i) for c,i in sorted(rows)}
    return descriptor_index(q,tex,obs)


def held_detections(lookup,root,keys,out):
    # 先记录全部观测机会和外观配对，之后才读入位姿。无解时刻也保留。
    import csv
    tex=Path(root)/'texture'
    dark=Path(root)/'dark'
    def one(job):
        c,i=job
        d=read(dark,c,i)
        audit=dict(index=int(i),camera=int(c),raw_detections=len(d))
        z=appearance(lookup,*feature_set(tex,c,i,d),diagnostics=audit)
        audit['without_feature']=len(d)-audit['with_feature']
        if audit['without_feature']<0:
            raise ValueError('描述子指向无效检测')
        return (c,i),d,z,audit
    index={}
    pairs={}
    logs=[]
    table=[]
    with ThreadPoolExecutor(max_workers=workers()) as pool:
        for k,d,z,doc in pool.map(one,keys):
            if k in index:
                raise ValueError('重复的原片任务')
            index[k]=d
            pairs[k]=z
            logs.append(doc)
            c,i=k
            frame=np.tile(np.array([i,c],np.int64),(len(z),1))
            table.append(np.column_stack((frame,z)))
    if not logs:
        raise ValueError('缺少事先分配的核验原片')
    with (out/'appearance.csv').open('x',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(logs[0]))
        writer.writeheader()
        writer.writerows(logs)
    with (out/'appearance.npz').open('xb') as f:
        np.savez(f,rows=np.concatenate(table),columns='index camera id raw_detection'.split())
    return index,pairs


def independent_tracks(m,dark,c,seq,pairs):
    # 同一台留出相机分别以光流和特征外观寻点。身份变化不作修复。
    blocks=[seq[j:j+13] for j in range(0,len(seq)-1,12)]
    lookup={(i,k):j for i in seq for j,k in pairs[c,i]}
    agree=set()
    conflict=set()
    rows=[]
    def one(t):
        return temporal_block(m,c,t,dark)
    with ThreadPoolExecutor(max_workers=workers()) as pool:
        for links in pool.map(one,blocks):
            for _,i,h,k,l in links[:,:5].astype(int):
                j=lookup.get((i,k),-1)
                b=lookup.get((h,l),-1)
                rows.append((i,h,k,l,j,b))
                if j>=0 and b>=0:
                    target=agree if j==b else conflict
                    target.add((i,k))
                    target.add((h,l))
    arr=np.asarray(rows,int).reshape(-1,6)
    test=(arr[:,4]>=0)&(arr[:,5]>=0)
    good=(arr[:,4]==arr[:,5])&test
    return arr,agree-conflict,dict(flow_links=len(arr),both_assigned=int(test.sum()),unchanged=int(good.sum()),
                                different=int((test&~good).sum()),unassigned=int((~test).sum()))


def locate_hold(r,x,det,pairs,cams,i):
    # 编号按 3 分组，预留一组不进入定位。没有足够定位点时明确记为未解。
    rows=[]
    for c in cams:
        for j,k in pairs[c,i]:
            if j%3!=0:
                rows.append([c,j,k,*det[c,i][k,:2]])
    if len(rows)<6:
        return None,{}
    d=np.array(rows)
    cs,js,ks=d[:,:3].astype(int).T
    ans=solve_pose(r,x,cs,js,d[:,3:],gate=7.,minimum=6)
    if ans is None:
        return None,{}
    pose,ok=ans
    return pose,{c:ks[ok&(cs==c)] for c in cams}


def score(r,x,pose,det,pairs,cams,i,kind,supported,agreement):
    # 外观编号直接与冻结投影比较；不按到预测位置的距离重新指定身份。
    by_id=defaultdict(set)
    for c in cams:
        for j,k in pairs[c,i]:
            by_id[j].add(c)
    rows=[]
    for c in cams:
        raw=det[c,i]
        q=pairs[c,i]
        if kind=='time':
            q=q[q[:,0]%3==0]
        if not len(q):
            continue
        proj,depth=rig_project(r,x@pose[0].T+pose[1],c)
        j,k=q.T
        diff=proj[j]-raw[k,:2]
        err=np.linalg.norm(diff,axis=1)
        if not np.isfinite(diff).all():
            raise ValueError('投影非有限')
        infront=depth[j]>0
        inside=infront&(err<=raw[k,2])
        both=np.array([(i,y) in agreement if kind=='camera' else len(by_id[a])>=2 for a,y in q],bool)
        tmp=np.column_stack([np.full(len(q),i),np.full(len(q),c),j,k,proj[j],raw[k,:2],raw[k,2],
                             err,inside,supported[j],both,infront])
        rows.append(tmp)
    return np.vstack(rows) if rows else np.empty((0,14))


def quality(rows):
    def group(x):
        return dict(assigned=len(x),times=int(len(np.unique(x[:,0]))),within_radius=int(x[:,10].sum()),
                    behind=int((x[:,13]==0).sum()),error_px=summary(x[:,9]))
    return dict(appearance_all=group(rows),supported_ids=group(rows[rows[:,11]==1]),
                independent_repeat=group(rows[rows[:,12]==1]),
                supported_and_repeated=group(rows[(rows[:,11]==1)&(rows[:,12]==1)]))


def union_triangles(u, faces, shape):
    """按整数像素取各三角面并集。共享顶点只舍入一次，按块限制内存。"""
    rounded=np.rint(u)
    if (not np.all(np.isfinite(rounded)) or np.any(rounded<np.iinfo(np.int32).min)
            or np.any(rounded>np.iinfo(np.int32).max)):
        raise ValueError("投影超出可绘制整数坐标范围")
    pixels=rounded.astype(np.int32)
    mask=np.zeros(shape,np.uint8)
    h,w=shape
    for start in range(0,len(faces),131072):
        tri=pixels[faces[start:start+131072]]
        a,b,c=tri[:,0],tri[:,1],tri[:,2]
        lo=np.minimum(np.minimum(a,b),c)
        hi=np.maximum(np.maximum(a,b),c)
        inside=(lo[:,0]>=0)&(lo[:,1]>=0)&(hi[:,0]<w)&(hi[:,1]<h)
        # 两轴跨度均至多 1 且三点在画面内时，不存在不在顶点集里的边界或内部像素。
        tiny=inside & (hi[:,0]-lo[:,0].astype(np.int64)<=1) & (hi[:,1]-lo[:,1].astype(np.int64)<=1)
        xy=tri[tiny].reshape(-1,2)
        mask[xy[:,1],xy[:,0]]=1
        for poly in tri[~tiny]:
            cv2.fillConvexPoly(mask,poly,1)
    return mask


def projected_area(r,x,f,pose,c,shape):
    u,z=rig_project(r,x@pose[0].T+pose[1],c)
    if np.any(z<=0):
        raise ValueError('网格跨越针孔')
    # 逐三角形在原片像素上取并集，内部未观测的开口不填补。
    return union_triangles(u,f,shape)


def silhouette_error(mask,pred):
    fg=mask==255
    bg=mask==0
    yes=pred.astype(bool)
    hit=int(np.count_nonzero(yes&fg))
    wrong=int(np.count_nonzero(yes&bg))
    missed=int(np.count_nonzero(~yes&fg))
    unknown=int(np.count_nonzero(yes&~(fg|bg)))
    # 轮廓落在未知带时，只能给出观测矛盾距离的下界。
    edge=cv2.subtract(pred,cv2.erode(pred,None)).astype(bool)
    conflict=edge&(fg|bg)
    dist=[]
    for side in (fg,bg):
        idx=side&edge
        if idx.any():
            dist.append(cv2.distanceTransform(side.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[idx])
    e=np.concatenate(dist) if dist else np.empty(0)
    return dict(intersection=hit,false_foreground=wrong,missed=missed,unknown=unknown,
                boundary_px=int(edge.sum()),boundary_known=int(conflict.sum()),
                known_iou=hit/(hit+wrong+missed) if hit+wrong+missed else None,
                known_boundary_lower_px=summary(e))


def one_outline(m,bgdir,c,i,det,indices,r,v,f,pose):
    if len(indices)<6:
        return dict(c=c,i=i,status='too_few_independent_seeds',seed_count=len(indices))
    g=image(c,i,m)
    bg,sigma=[cv2.imread(str(Path(bgdir)/f'{k}{c}.png'),0) for k in ('bg','sigma')]
    mask=segment(g,bg,sigma,det,det[indices,:2],background_ok=read_support(bgdir,c,g.shape))
    pred=projected_area(r,v,f,pose,c,g.shape)
    return dict(c=c,i=i,status='ok',seed_count=len(indices),**silhouette_error(mask,pred))


def contour_report(items):
    ok=[q for q in items if q['status']=='ok' and q['known_iou'] is not None]
    sums={k:sum(v[k] for v in ok) for k in ('intersection','false_foreground','missed','unknown','boundary_px','boundary_known')}
    denom=sums['intersection']+sums['false_foreground']+sums['missed']
    metric=summary([v['known_boundary_lower_px']['median'] for v in ok if v['known_boundary_lower_px']['count']])
    return dict(requested=len(items),observed=len(ok),known_pixel_iou=sums['intersection']/denom if denom else None,
                median_boundary_lower_bound_px=metric,**sums)


def validate(path,identity,mesh,texture,dark,held,bgdir,out, *,outline_n=24):
    start=time.monotonic()
    m=manifest()
    c=m['blind']
    train=m['train']
    times=m['test']
    cams=range(c)
    r,x,pos,q,ref,anchor=load_map(path)
    if set(pos)-set(train) or c in q[:,1]:
        raise ValueError('检测到验证泄漏')
    with np.load(identity) as d:
        supported=d['confirmed']
    with np.load(mesh) as d:
        v,f=d['vertices'],d['faces']
    lookup=dictionary(q,texture,dark)
    keys=[(c,i) for i in train]+[(k,i) for i in times for k in cams]
    det,pairs=held_detections(lookup,held,keys,out)
    print('独立外观匹配完成',len(keys),round(time.monotonic()-start,2))
    arr,agreed,stability=independent_tracks(m,Path(held)/'dark',c,train,pairs)
    np.save(out/'camera_tracks.npy',arr)
    checks=defaultdict(list)
    direct=[]
    for i in train:
        if i in pos:
            direct.append(score(r,x,pos[i],det,pairs,[c],i,'camera',supported,agreed))
    view_rows=np.vstack(direct)
    clock_rows=[]
    holdpose={}
    seeds={}
    for i in times:
        pose,support=locate_hold(r,x,det,pairs,cams,i)
        if pose is None:
            continue
        holdpose[i]=pose
        seeds[i]=support
        clock_rows.append(score(r,x,pose,det,pairs,cams,i,'time',supported,set()))
    time_rows=np.vstack(clock_rows) if clock_rows else np.empty((0,14))
    np.savez(out/'validation.npz',camera=view_rows,time=time_rows,solved=np.array(sorted(holdpose)),
             columns='index camera id raw_detection projection_x projection_y measured_x measured_y radius distance inside supported repeated front'.split())
    def sample(seq):
        return [seq[k] for k in np.linspace(0,len(seq)-1,min(len(seq),outline_n),dtype=int)]
    for i in sample(train):
        if i not in pos:
            checks['camera'].append(dict(c=c,i=i,status='missing_pose'))
            continue
        ids=[k for j,k in pairs[c,i] if (i,k) in agreed]
        checks['camera'].append(one_outline(m,bgdir,c,i,det[c,i],ids,r,v,f,pos[i]))
    for c0 in cams:
        for i in sample(times):
            if i not in holdpose:
                checks['time'].append(dict(c=c0,i=i,status='missing_pose'))
                continue
            checks['time'].append(one_outline(m,bgdir,c0,i,det[c0,i],seeds[i][c0],r,v,f,holdpose[i]))
    report=dict(camera=dict(total_times=len(train),predicted=len(pos),**quality(view_rows),stability=stability,
                            contour=contour_report(checks['camera'])),
                time=dict(total_times=len(times),located=len(holdpose),**quality(time_rows),contour=contour_report(checks['time'])),
                seconds=time.monotonic()-start,
                interpretation='外观对应含错配。留机重复为独立光流与编号一致；留时重复为不同相机独立给出相同编号。无人工真值。')
    # 仅基于被冻结的训练姿态，不让待测机的识别结果参与投影。
    from geometry_support import inspect
    inspect(r, x, supported, {(c,i): pose for i,pose in pos.items()}, det, train, [c], bgdir, out)
    write_json(out/'contours.json',checks)
    write_json(out/'validation.json',report)
    for key in ('camera','time'):
        print(key,report[key]['appearance_all'],report[key]['supported_and_repeated'])
        print(key,report[key]['contour'])


if __name__=='__main__':
    if os.environ['PHASE']!='eval':
        raise RuntimeError('必须在独立核验环境运行')
    validate(*sys.argv[1:],Path(os.environ.get('OUTPUT','/out')))
