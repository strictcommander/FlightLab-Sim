"""按机体坐标下的实际方向和测量支持选择视图，生成不含推测补面的网格。"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from clips import manifest, image, workers, write_json
from keypoints import atomic_png, backgrounds
from grow import load_map, rig_project
from bundle import project_rows
from detect_all import read
from silhouette import segment
import surface


def transform(r,pose,c):
    R,t=pose
    return r['R'][c]@R,r['R'][c]@t+r['t'][c]


def spatial_support(q,n):
    num=np.bincount(q[:,2],minlength=n)
    counts=np.zeros((n,q[:,1].max()+1),int)
    np.add.at(counts,(q[:,2],q[:,1]),1)
    return num,counts


def choose(path,n,width,height):
    r,x,p,q,ref,anchor=load_map(path)
    counts,cameras=spatial_support(q,len(x))
    with np.load(path) as file:
        xy=file['xy']
        residual=np.linalg.norm(file['residual'],axis=1)
    # 只用有独立重测的点作分割种子，全部测量仍进入几何误差和证据表。
    multiple=(cameras>1).sum(axis=1)>=2
    center=np.median(x[multiple],axis=0)
    by={}
    for j,(i,c,a,k) in enumerate(q):
        by.setdefault((int(i),int(c)),[]).append(j)
    candidates=[]
    for (i,c),ids in sorted(by.items()):
        ids=np.array(ids)
        times=counts[q[ids,2]]
        stable=ids[(times>=5)&(residual[ids]<3.)&multiple[q[ids,2]]]
        if len(stable)<6:
            continue
        M,t=transform(r,p[i],c)
        v=-M.T@t-center
        direction=v/np.linalg.norm(v)
        proj,z=rig_project(r,x[multiple]@p[i][0].T+p[i][1],c)
        ok=(z>0)&(proj[:,0]>=0)&(proj[:,0]<width)&(proj[:,1]>=0)&(proj[:,1]<height)
        span=cv2.contourArea(cv2.convexHull(xy[stable].astype(np.float32)))/(width*height)
        # 所有候选机位的姿态信息矩阵都采用相同的物体参考尺度。
        # 低信息侧视图可约束轮廓，但不能只靠方向新颖性压倒大范围刚性观测。
        ids3=q[stable,2]
        vec=(x[ids3]-center)@M.T
        cam=vec+M@center+t
        _,j,_=project_rows(cam,r['K'][c:c+1],r['dist'][c:c+1],True)
        jac=np.concatenate([np.cross(vec[:,None,:],j),j],axis=2).reshape(-1,6)
        sign,logdet=np.linalg.slogdet(jac.T@jac)
        if sign<=0:
            continue
        strength=np.exp(logdet/6)
        candidates.append((i,c,strength,direction,bool(np.all(ok)),stable))
    if len(candidates)<2:
        raise ValueError('可观测视角不足')
    directions=np.array([k[3] for k in candidates])
    strength=np.array([k[2] for k in candidates])
    gains=strength/strength.max()
    chosen=[]
    distance=np.ones(len(directions))*2
    for _ in range(min(n,len(candidates))):
        best=np.argmax(distance*gains)
        chosen.append(candidates[best])
        distance=np.minimum(distance,np.maximum(0.,1-directions@directions[best]))
        gains[best]=0
    return (r,x,p,q,xy),chosen


def masks(path,dark,bgdir,out,n):
    before=time.monotonic()
    m=manifest()
    bg=backgrounds(bgdir,range(m['blind'] if os.environ['PHASE']=='train' else len(m['streams'])))
    h,w=bg[0][0].shape
    data,selected=choose(path,n,w,h)
    r,x,p,q,xy=data
    def one(item):
        i,c,score,direction,entire,good=item
        g=image(c,i,m)
        det=read(dark,c,i)
        mask=segment(g,*bg[c],det,xy[good])
        border=np.concatenate((mask[0],mask[-1],mask[:,0],mask[:,-1]))
        touches=bool(np.any(border==255))
        complete=entire and not touches
        name=f'{c}_{i}'
        atomic_png(out/(name+'.png'),mask)
        M,t=transform(r,p[i],c)
        pred,z=rig_project(r,x@p[i][0].T+p[i][1],c)
        pos=np.rint(pred).astype(int)
        valid=(pos[:,0]>=0)&(pos[:,0]<w)&(pos[:,1]>=0)&(pos[:,1]<h)&(z>0)
        inside=pos[valid]
        val=mask[inside[:,1],inside[:,0]]
        return dict(i=i,c=c,name=name,original=m['streams'][c]['files'][i],
                    K=r['K'][c].tolist(),dist=r['dist'][c].tolist(),R=M.tolist(),t=t.tolist(),
                    complete=complete,dir=direction.tolist(),support=len(good),score=float(score),
                    fg=int(np.sum(mask==255)),unknown=int(np.sum(mask==127)),
                    conflicts=int(np.sum(val==0)),verified=int(np.sum(val==255)),
                    touches=touches)
    with ThreadPoolExecutor(max_workers=workers()) as ex:
        views=list(ex.map(one,selected))
    write_json(out/'views.json',views)
    print('完整视图',sum(v['complete'] for v in views),'/',len(views))
    print('观测数、前景、未知和点冲突',np.percentile([[v[k] for k in ('support','fg','unknown','conflicts')] for v in views],[0,25,50,75,100],axis=0).astype(int).tolist())
    print('轮廓用时',round(time.monotonic()-before,2))


def read_views(root):
    m=manifest()
    views=json.loads((Path(root)/'views.json').read_text())
    for v in views:
        v['image']=image(v['c'],v['i'],m)
        v['mask']=cv2.imread(str(Path(root)/(v['name']+'.png')),0)
        for k in ('R','t','K','dist'):
            v[k]=np.asarray(v[k])
    return views


def motion_evidence(path,root,out,phase):
    from material import classify
    before=time.monotonic()
    m=manifest()
    r,x,p,q,ref,anchor=load_map(path)
    items=json.loads((Path(root)/'views.json').read_text())
    def one(v):
        i,c=int(v['i']),int(v['c'])
        g=image(c,i,m)
        original=cv2.imread(str(Path(root)/(v['name']+'.png')),0)
        mask,stats=classify(c,i,original,r,p,m,g,full=phase=='full')
        atomic_png(out/(v['name']+'.png'),mask)
        v['motion']=stats
        v['fg']=int(np.sum(mask==255));v['unknown']=int(np.sum(mask==127))
        v['touches']=bool(np.any(mask[[0,-1],:]==255) or np.any(mask[:,[0,-1]]==255))
        v['complete']=v['complete'] and not v['touches']
        pred,z=rig_project(r,x@p[i][0].T+p[i][1],c)
        pos=np.rint(pred).astype(int)
        h,w=g.shape
        inside=pos[(pos[:,0]>=0)&(pos[:,0]<w)&(pos[:,1]>=0)&(pos[:,1]<h)&(z>0)]
        val=mask[inside[:,1],inside[:,0]]
        v['conflicts']=int(np.sum(val==0));v['verified']=int(np.sum(val==255))
        return v
    with ThreadPoolExecutor(max_workers=workers()) as pool:
        result=list(pool.map(one,items))
    write_json(out/'views.json',result)
    print('运动证据',len(result),'增加',sum(v['motion']['added'] for v in result),
          '冲突',sum(v['motion']['rejected'] for v in result),'用时',round(time.monotonic()-before,1))


def calibrate_votes(views,r,x,p,q):
    # 在其他时刻、不同相机重复出现的点，是该刚体已知的空间样本。
    # 比较其在图中得到的材料支持和整个变化区域中同样事件的频率。
    # 这是似然比判别量，邻近视角相关，不将其解释为相互独立的概率。
    _,counts=spatial_support(q,len(x))
    estimates=[]
    for v in views:
        c,i=v['c'],v['i']
        other=counts.copy()
        same=q[(q[:,0]==i)&(q[:,1]==c),2]
        other[same,c]-=1
        valid=(other>1).sum(axis=1)>=2
        labels=surface._mask(surface._prepare(v),x[valid])
        field=v['mask']
        hits=int(np.sum(labels==255))
        trials=int(np.sum(labels!=0))
        if not trials:
            raise ValueError('视图缺乏刚性验证信息')
        # 伯努利频率用 Jeffreys 先验防止有限样本端点使对数发散。
        u=(hits+.5)/(trials+1)
        v0=(int(np.sum(field==255))+.5)/(int(np.sum(field!=0))+1)
        v['votes']=[float(np.log(u/v0)),float(np.log((1-u)/(1-v0)))]
        estimates.append(dict(name=v['name'],observed=hits,possible=trials,material=u,reference=v0,log_likelihood=v['votes']))
    if not all(row['material']>row['reference'] for row in estimates):
        raise ValueError('有图像缺乏可辨识的材料证据')
    return estimates


def fuse(path,root,out,cells):
    r,x,p,q,ref,anchor=load_map(path)
    views=read_views(root)
    classifier=calibrate_votes(views,r,x,p,q)
    write_json(out/'votes.json',classifier)
    report=surface.reconstruct(views,x,out,cells=int(cells))
    print('网格',report['vertices'],report['faces'],'立体表面支持',report['stereo_vertices'],
          '范围',report['grid_shape'],'格距',report['pitch'],'耗时',round(report['total_seconds'],2))
    print('点位情况',report['point_status'])


if __name__=='__main__':
    out=Path(os.environ.get('OUTPUT','/out'))
    command=sys.argv[1]
    if command=='masks':
        masks(*sys.argv[2:5],out,int(sys.argv[5]))
    elif command=='motion':
        motion_evidence(*sys.argv[2:4],out,os.environ['PHASE'])
    elif command=='surface':
        fuse(*sys.argv[2:4],out,int(sys.argv[4]))
    else:
        raise ValueError(command)
