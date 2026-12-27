"""将三维点、网格、原始观测、轨迹和不确定性保存在同一相对坐标系。"""
import csv
import os
import sys
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from clips import image, manifest, write_json
from grow import load_map
from identity import summary
from timing import report
from fusion import transform
import viewer
import source_pixels


def motion_csv(out,m,pos,rows,e):
    n=len(m['frames'])
    times=np.array(m['streams'][0]['ticks'],np.int64)
    times=(times-times[0])*1e-9
    with (out/'trajectory.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['index','frame','time_s','state','tx_rel','ty_rel','tz_rel','qx','qy','qz','qw',
                    'obs','median_px','rms_px','maximum_px'])
        for i in range(n):
            prefix=[i,m['frames'][i],times[i]]
            if i in pos:
                U,t=pos[i]
                st=summary(e[rows[:,0]==i])
                w.writerow([*prefix,'solved',*t,*Rotation.from_matrix(U).as_quat(),st['count'],
                            st['median'],st['rms'],st['maximum']])
            else:
                skip='reserved' if os.environ['PHASE']=='train' and i not in m['train'] else 'unobserved'
                w.writerow([*prefix,skip,*['']*7,0,'','',''])


def frame_choices(rows,poses,n):
    # 展示样本只由匿名观测覆盖决定，不得按通过率或核验误差择帧。
    q=rows
    counts=np.zeros((max(poses)+1,n),int)
    np.add.at(counts,(q[:,0],q[:,1]),1)
    t=np.argmax(np.log1p(counts).sum(axis=1))
    if not counts[t].sum():
        raise ValueError('无原始观测制作同步对照')
    # 每台相机另保留观测最丰富的画面，排除与同步组相同的画面。
    common=[(int(t),c) for c in range(n)]
    single=[(int(i),c) for c,i in enumerate(np.argmax(counts,axis=0)) if i!=t and counts[i,c]]
    return common+single


def build_view(out,geometry,r,x,p,q,uv,m,confirmed,n,stats,depth,residual,identity,local,motion):
    ids=np.flatnonzero(confirmed)
    views=[]
    selected=frame_choices(q,p,n)
    proof=source_pixels.build(q,uv,residual,confirmed,selected,identity,m,out)
    for info, j in zip(proof,ids,strict=True):
        valid = bool(local['valid'][j])
        item = dict(verified=valid, status=str(local['status'][j]))
        if valid:
            center, normal = local['xyz'][j], local['normals'][j]
            if not np.isfinite(center).all() or not np.isclose(np.linalg.norm(normal),1.):
                raise ValueError("局部纹理位置或法向无效")
            item.update(center=center.tolist(), normal=normal.tolist(),
                        offset=float(np.linalg.norm(center-x[j])))
        info['local'] = item
        info['near_envelope'] = bool(identity['confirmed'][j])
    for i,c in selected:
        sel=(q[:,0]==i)&(q[:,1]==c)
        obs=np.full((len(x),2),np.nan)
        obs[q[sel,2]]=uv[sel]
        M,t=transform(r,p[i],c)
        views.append(dict(name=f"{m['streams'][c]['id']} · 第 {m['frames'][i]} 帧",
                          image=image(c,i,m),K=r['K'][c],dist=r['dist'][c],R=M,t=t,uv=obs[ids]))
    return viewer.build(out,Path(geometry)/'mesh.npz',x[ids],ids,views,stats,depth,proof,motion)


def export(path,id_root,geometry,depth_root,local_root,material_root,out,m):
    r,x,pos,q,ref,anchor=load_map(path)
    n=m['blind'] if os.environ['PHASE']=='train' else len(m['streams'])
    with np.load(path,allow_pickle=False) as data:
        uv=data['xy']
        residual=data['residual']
        e=np.linalg.norm(residual,axis=1)
    # 原身份判定在局部纹理核验之前已经完成。按原始字节随交付物保留，不因纹理失败重新编号。
    for name in ('identity.npz','identity.json','points_3d.csv'):
        with (out/name).open('xb') as f:
            f.write((Path(id_root)/name).read_bytes())
    with np.load(Path(local_root)/'local_surface.npz',allow_pickle=False) as data:
        local = {key:data[key] for key in ('valid','status','xyz','normals','id')}
    if not np.array_equal(local['id'],np.arange(len(x))):
        raise ValueError("局部证据和点号不匹配")
    with np.load(Path(depth_root)/'stereo_depth.npz',allow_pickle=False) as d:
        depth=d['xyz'][d['valid']]
    with np.load(out/'identity.npz') as ids:
        identity=dict(ids)
        confirmed=identity['confirmed']
        tracks=identity['track_consistent']
        if np.any(confirmed & ~tracks):
            raise ValueError("外壳相容编号必须来自重复且无歧义的轨迹")
    sync=report(q,uv,r,m)
    write_json(out/'timing.json',sync)
    motion_csv(out,m,pos,q,e)
    centers=-np.einsum('nji,nj->ni',r['R'],r['t'])
    pair=[int(k) for k in anchor]
    camera=dict(sensor='Brown radial k1, square pixels, center principal point',
                axes='x right, y down, z forward',pixels='top-left center (0,0)',
                world='X_camera = R @ X_world + t',body='X_world = R_body @ X_body + t_body',
                unit='relative',time_unit='second',origin_frame=m['frames'][ref],quaternion='x y z w',
                baseline_pair=pair,baseline_length=float(np.linalg.norm(centers[pair[1]]-centers[pair[0]])),
                cameras=[dict(id=k['id'],K=r['K'][c].tolist(),dist=r['dist'][c].tolist(),
                              R=r['R'][c].tolist(),t=r['t'][c].tolist(),center=centers[c].tolist())
                         for c,k in enumerate(m['streams'])])
    write_json(out/'cameras.json',camera)
    status=json.loads((Path(geometry)/'surface.json').read_text())
    total=len(m['train']) if n==m['blind'] else len(m['frames'])
    metadata={'阶段':'三机建模，第四机留出' if n==m['blind'] else (
                  '四机连续留时建模' if m.get('scope') else '四机全片建模'),
              '位姿有解':f'{len(pos)} / {total} 个时刻',
              '自动生成的三维候选':len(x),'多机复测且无冲突的编号':int(tracks.sum()),
              '其中接近包络表面的编号':int(confirmed.sum()),
              '参与联合优化的图像观测':len(q),'重投影中位误差':f'{np.median(e):.3f} 像素',
              '全部观测的均方根误差':f'{np.sqrt(np.mean(e*e)):.3f} 像素',
              '最大误差':f'{e.max():.3f} 像素','纹理深度通过的顶点':status['stereo_vertices'],
              '独立多视图测深的位置':len(depth),
              '通过分时局部纹理核验的显示点':int((local['valid'] & tracks).sum()),
              '尺度依据':'视频未提供已知长度，仅报告相对尺度',
              '位姿定义':f'机体系方向取自第 {m["frames"][ref]} 帧，坐标轴不代表机头方向'}
    from motion_depth import display_source
    motion=display_source(material_root,m,n,r,pos)
    build_view(out,geometry,r,x,pos,q,uv,m,tracks,n,metadata,depth,residual,identity,local,motion)
    write_json(out/'summary.json',metadata)
    with (out/'measurements.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['index','frame','camera','id','detection','u_px','v_px','err_px','confirmed','track_consistent'])
        for (i,c,j,k),(u,v),err in zip(q,uv,e,strict=True):
            w.writerow([i,m['frames'][i],c,j,k,u,v,err,int(confirmed[j]),int(tracks[j])])
    print('交付目录',len(x),int(confirmed.sum()),'姿态',len(pos),'/',total,'观测',len(q))


if __name__=='__main__':
    export(*sys.argv[1:],Path(os.environ.get('OUTPUT','/out')),manifest())
