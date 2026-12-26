"""给每个有支持的三维点保留各台相机的原始像素证据，不用误差挑画面。"""
from collections import defaultdict
import base64
from pathlib import Path

import cv2
import numpy as np

from clips import image, write_json
from identity import summary


def sample_views(rows, valid, views):
    # 要覆盖的元素是“机位、点号”，优先采用已经展示的整幅画面，余下按新覆盖数选。
    covers=defaultdict(set)
    for i,c,j,_ in rows:
        if valid[j]:
            covers[int(i),int(c)].add((int(c),int(j)))
    pool=set().union(*covers.values())
    ordered=list(views)
    result=[]
    while pool:
        if ordered:
            item=ordered.pop(0)
        else:
            item=max(sorted(covers),key=lambda k: len(covers[k]&pool))
        pairs=covers.pop(item,set())&pool
        if pairs:
            result.append((item,sorted(j for _,j in pairs)))
            pool-=pairs
        elif not ordered and not covers and pool:
            raise RuntimeError('存在无来源的点位')
    return result


def build(rows,uv,residual,valid,views,identity,meta,out,*,size=96):
    ids=np.flatnonzero(valid)
    loc={(int(i),int(c),int(j)):h for h,(i,c,j,_) in enumerate(rows) if valid[j]}
    err=np.linalg.norm(residual,axis=1)
    if len(loc)!=int(np.sum(valid[rows[:,2]])):
        raise ValueError('同一身份在单张图中重复')
    samples=sample_views(rows,valid,views)
    mapping=defaultdict(list)
    for n,key in enumerate(rows[:,2]):
        mapping[int(key)].append(n)
    proof={}
    for j in ids:
        indices=mapping[int(j)]
        record=summary(err[indices])
        record.update(id=int(j),cameras=len(np.unique(rows[indices,1])),times=len(np.unique(rows[indices,0])),
                      repeat=float(identity['split_ratio'][j]),radius=float(identity['apparent_radius'][j]),
                      patches=[])
        proof[int(j)]=record
    log=[]
    for (i,c),points in samples:
        g=image(c,i,meta)
        h,w=g.shape
        for j in points:
            k=loc[i,c,j]
            pt=uv[k]
            x0,y0=np.maximum(np.floor(pt+.5).astype(int)-size//2,0)
            patch=g[y0:min(y0+size,h),x0:min(x0+size,w)]
            if not patch.size:
                raise ValueError('原始点坐标超出画面')
            ok,png=cv2.imencode(".png",patch,[cv2.IMWRITE_PNG_COMPRESSION,2])
            if not ok:
                raise IOError('像素证据无法编码')
            measured=pt-[x0,y0]
            info=dict(camera=meta['streams'][c]['id'],frame=int(meta['frames'][i]),index=i,
                      file=meta['streams'][c]['files'][i],u0=int(x0),v0=int(y0),uv=measured.tolist(),
                      pred=(measured+residual[k]).tolist(),error=float(err[k]),w=patch.shape[1],h=patch.shape[0])
            log.append(dict(id=j,**info))
            proof[j]['patches'].append(dict(**info,png=base64.b64encode(png.tobytes()).decode('ascii')))
    for record in proof.values():
        record['patches'].sort(key=lambda p:p['camera'])
        if len(record['patches'])!=record['cameras']:
            raise ValueError('并非所有观测机位均可回查')
    write_json(Path(out)/'source_pixels.json',dict(
        full_images_decoded=len(samples),observations=log,coordinate='measured u = uv[0]+u0, v = uv[1]+v0'))
    print('原片局部证据',len(log),'覆盖',len(ids),'个编号，取自',len(samples),'幅原图')
    return [proof[int(j)] for j in ids]
