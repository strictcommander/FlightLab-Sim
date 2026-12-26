"""只读逐观测视线审计，不修改位姿、三维点、网格、身份或支持判定。

从机体系内的相机光心沿测量三维点方向作射线，三角面双面求交。
参数 1 是实测点。正的深度差意为网格交点位于点之前，并非遮挡真值。
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


_LEAF = 4
_CHUNK = 32768
_INF_ID = np.iinfo(np.int64).max
_EPS = np.finfo(np.float64).eps


def _check(ok, message):
    if not ok:
        raise ValueError(message)


class _BVH:
    """三角面重心的最长轴中位分割；每个节点的包围盒覆盖完整三角面。"""

    def __init__(self, vertices, faces, stereo, bracketed):
        self.v = vertices
        self.f = faces
        # NumPy 将 uint64 与 int64 相加时会提升为浮点，必须先统一为整数索引。
        self.stereo = np.asarray(stereo,dtype=np.intp)
        self.bracketed = bracketed
        self.box_tests = self.triangle_tests = 0
        self.degenerate = 0
        self.layers = []
        n = len(faces)
        if not n:
            return
        tris = vertices[faces]
        centers = tris.mean(axis=1)
        area = np.cross(tris[:,1]-tris[:,0], tris[:,2]-tris[:,0])
        self.flat = np.all(area==0,axis=1)
        self.degenerate = int(self.flat.sum())
        del area
        order = np.arange(n)
        starts = np.zeros(1, np.int64)
        sizes = np.array([n])
        # 每层的分组长度至多有两种。批量分割，无逐三角面 Python 循环。
        while sizes.max() > _LEAF:
            for length in np.unique(sizes):
                indices = starts[sizes==length,None] + np.arange(length)
                pool = order[indices]
                dim = np.argmax(np.ptp(centers[pool],axis=1),axis=1)
                values = centers[pool,dim[:,None]]
                permutation = np.argpartition(values, length//2, axis=1)
                order[indices] = np.take_along_axis(pool,permutation,axis=1)
            starts = np.column_stack((starts,starts+sizes//2)).ravel()
            sizes = np.diff(np.r_[starts,n])
        self.order, self.starts, self.sizes = order, starts, sizes
        # 向外舍入，不让恰在包围盒公共边界的候选面提前消失。
        lo = np.nextafter(np.minimum.reduceat(tris.min(axis=1)[order],starts), -np.inf)
        hi = np.nextafter(np.maximum.reduceat(tris.max(axis=1)[order],starts), np.inf)
        while True:
            self.layers.append((lo,hi))
            if len(lo) == 1:
                break
            lo = np.minimum(lo[::2],lo[1::2])
            hi = np.maximum(hi[::2],hi[1::2])

    @staticmethod
    def _boxes(origin, direction, lo, hi, r, node):
        # 平行于某轴的射线需单独检验是否在该轴的闭区间，避免 0 乘无穷。
        near = np.zeros(len(r))
        far = np.full(len(r),np.inf)
        for k in range(3):
            p, d = origin[r,k], direction[r,k]
            left, right = lo[node,k]-p, hi[node,k]-p
            parallel = d == 0
            divisor = np.where(parallel,1.,d)
            l, h = left/divisor, right/divisor
            near = np.maximum(near,np.where(parallel,0.,np.minimum(l,h)))
            far = np.minimum(far,np.where(parallel,np.inf,np.maximum(l,h)))
            far[parallel & ((left>0)|(right<0))] = -np.inf
        return near <= far*(1+8*_EPS)

    def _triangles(self, origin, direction, r, fid):
        # 以每条射线绝对值最大的方向作投影轴。共享边的两个面使用
        # 同一对端点的有向面积，保留边、顶点相交，不剔除背向面。
        D = direction[r]
        tri = self.v[self.f[fid]] - origin[r,None,:]
        z = np.argmax(np.abs(D),axis=1)
        x, y = (z+1)%3, (z+2)%3
        j, k = np.arange(len(r)), np.arange(3)
        def columns(axis):
            return tri[j[:,None], k, axis[:,None]]
        h = columns(z)
        dz = D[j,z,None]
        u = columns(x) * dz - h * D[j,x,None]
        v = columns(y) * dz - h * D[j,y,None]
        a = u[:,1]*v[:,2] - v[:,1]*u[:,2]
        b = u[:,2]*v[:,0] - v[:,2]*u[:,0]
        c = u[:,0]*v[:,1] - v[:,0]*u[:,1]
        inside = ((a>=0)&(b>=0)&(c>=0)) | ((a<=0)&(b<=0)&(c<=0))
        den = a+b+c
        # 共面或零面积情形不能提供唯一的横穿交点，单列其候选数。
        tangent = r[(inside & (den==0)) | self.flat[fid]]
        ix = np.flatnonzero(inside & (den!=0) & ~self.flat[fid])
        t = (a[ix]*h[ix,0]+b[ix]*h[ix,1]+c[ix]*h[ix,2])/(den[ix]*dz[ix,0])
        ok = (t > 0) & np.isfinite(t)
        hit = ix[ok]
        return r[hit], fid[hit], t[ok], tangent

    def trace(self, origin, direction):
        """分组记录不同顶点支持数的首个交点，独立记录三顶点均有边界括定的面。"""
        nr = len(origin)
        fraction = np.full((nr,5),np.inf)
        face = np.full((nr,5),_INF_ID,np.int64)
        tangent = np.zeros(nr,np.int32)
        def record(ray, fid, t, group):
            slots = 5*ray+group
            best, owner = fraction.ravel(), face.ravel()
            owner[slots[t < best[slots]]] = _INF_ID
            np.minimum.at(best,slots,t)
            kept = t == best[slots]
            # 几何上等深时用最小面号作可复现的索引，另保留各支持组首交。
            np.minimum.at(owner,slots[kept],fid[kept])
        def visit(level, ray, node):
            lo,hi = self.layers[level]
            self.box_tests += len(ray)
            for base in range(0,len(ray),_CHUNK):
                r = ray[base:base+_CHUNK]
                q = node[base:base+_CHUNK]
                ok = self._boxes(origin,direction,lo,hi,r,q)
                if not ok.any():
                    continue
                r, q = r[ok], q[ok]
                if level:
                    child = 2*q
                    visit(level-1,np.repeat(r,2),np.column_stack((child,child+1)).ravel())
                else:
                    row, off = np.nonzero(np.arange(_LEAF)<self.sizes[q,None])
                    ids = self.order[self.starts[q[row]]+off]
                    self.triangle_tests += len(ids)
                    rays, faces, param, edge = self._triangles(origin,direction,r[row],ids)
                    np.add.at(tangent,edge,1)
                    record(rays,faces,param,self.stereo[faces])
                    sel = self.bracketed[faces] == 3
                    record(rays[sel],faces[sel],param[sel],4)
        if self.layers:
            valid = np.flatnonzero((direction!=0).any(axis=1))
            visit(len(self.layers)-1,valid,np.zeros(len(valid),np.int64))
        fraction[~np.isfinite(fraction)] = np.nan
        face[face==_INF_ID] = -1
        return fraction,face,tangent


def _rays(data):
    rows, xyz = data["rows"],data["xyz"]
    t,c,p,_ = rows.T
    ts = data["times"]
    _check(np.all(ts[1:]>ts[:-1]) and np.isin(t,ts).all(), "观测有缺失或重复的位姿时刻")
    _check(np.all(rows>=0) and c.max()<len(data["R"]) and p.max()<len(xyz), "观测索引越界")
    fi = np.searchsorted(ts,t)
    # 机体到世界为 Q X + u，世界到相机为 R Y + t。
    # 光心为 Q.T(-R.T t - u)，光轴在机体系中的方向为 Q.T R.T e_z。
    camera_world = -np.einsum("nji,nj->ni",data["R"],data["t"])
    pose = data["rot"][fi]
    center = np.einsum("nji,nj->ni",pose,camera_world[c]-data["pos"][fi])
    axis = np.einsum("nji,nj->ni",pose,data["R"][c,2])
    direction = xyz[p]-center
    depth = np.einsum("ij,ij->i",axis,direction)
    return center,direction,depth


def _hit_info(tree, center, direction, depth, t, face, pitch):
    size = len(face)
    length = np.linalg.norm(direction,axis=1)
    hit = face >= 0
    valid = (length>0) & (depth>0)
    gap = (1-t)*length
    cosine = np.full(size,np.nan)
    eps = np.full(size,np.nan)
    for start in range(0,size,_CHUNK):
        ids = np.flatnonzero(hit[start:start+_CHUNK])+start
        if not len(ids):
            continue
        a,b,c = tree.v[tree.f[face[ids]]].transpose(1,0,2)
        normal = np.cross(b-a,c-a)
        cosine[ids] = -np.sum(normal*direction[ids],axis=1)/(np.linalg.norm(normal,axis=1)*length[ids])
        # 仅用于区分浮点舍入与点前相交，不把体素宽度冒充真实深度精度。
        scale = np.maximum(np.abs(a).max(axis=1),np.abs(center[ids]).max(axis=1))+length[ids]
        eps[ids] = 64*_EPS*scale/np.maximum(np.abs(cosine[ids]),_EPS)
    # 0 无横穿交点，1 点后，2 数值重合或掠射不可辨，3 点前，4 观测方向无效。
    state = np.zeros(size,np.uint8)
    state[hit] = 2
    state[hit & (gap < -eps)] = 1
    state[hit & (gap > eps)] = 3
    state[~valid] = 4
    far = (state==3) & (gap > np.sqrt(3.)*pitch)
    return dict(first_face=face, first_fraction=t, first_range=t*length, first_z=t*depth,
                gap_range=gap, gap_z=(1-t)*depth, numerical_band=eps,
                normal_toward_camera=cosine, state=state, beyond_cell_diagonal=far)


def _columns(tree, rows, center, vector, depth, confirmed, pitch):
    fraction,face,tangent = tree.trace(center,vector)
    best = np.min(np.where(face[:,:4]>=0,fraction[:,:4],np.inf),axis=1)
    chosen = np.min(np.where(fraction[:,:4]==best[:,None],face[:,:4],_INF_ID),axis=1)
    chosen[chosen==_INF_ID] = -1
    best[chosen<0] = np.nan
    result = _hit_info(tree,center,vector,depth,best,chosen,pitch)
    direct = _hit_info(tree,center,vector,depth,fraction[:,3],face[:,3],pitch)
    support = np.full(len(rows),-1,np.int8)
    brackets = support.copy()
    hits = chosen>=0
    support[hits] = tree.stereo[chosen[hits]]
    brackets[hits] = tree.bracketed[chosen[hits]]
    result.update({"stereo_"+name:val for name,val in direct.items()})
    result.update(rows=rows, confirmed=confirmed[rows[:,2]], center_body=center,
                  target_range=np.linalg.norm(vector,axis=1),target_z=depth,
                  first_stereo_vertices=support, first_bracketed_vertices=brackets,
                  support_first_fractions=fraction,support_first_faces=face,
                  coplanar_or_degenerate_candidates=tangent)
    return result


def _summary(data, idx):
    state = data["state"][idx]
    valid = state!=4
    before = state==3
    large = data["beyond_cell_diagonal"][idx]
    src = data["first_stereo_vertices"][idx]
    measured = data["stereo_state"][idx]==3
    tangent = data["coplanar_or_degenerate_candidates"][idx]
    gap = data["gap_range"][idx]
    strict = valid & (data["first_fraction"][idx]<1.)
    out = dict(observations=len(idx), points=len(np.unique(data["rows"][idx,2])),
               invalid=int((~valid).sum()), no_hit=int((state==0).sum()),
               no_hit_with_tangent=int(((state==0)&(tangent>0)).sum()),
               only_after_point=int((state==1).sum()), coincident_or_grazing=int((state==2).sum()),
               raw_before=int(strict.sum()), before=int(before.sum()), beyond_diagonal=int(large.sum()),
               first_backfacing=int((valid&(data["normal_toward_camera"][idx]<0)).sum()),
               before_bracketed=int((before&(data["first_bracketed_vertices"][idx]==3)).sum()),
               direct_no_hit=int((data["stereo_state"][idx]==0).sum()),
               direct_only_after_point=int((data["stereo_state"][idx]==1).sum()),
               direct_coincident_or_grazing=int((data["stereo_state"][idx]==2).sum()),
               any_direct_before=int(measured.sum()),
               any_direct_beyond_diagonal=int(data["stereo_beyond_cell_diagonal"][idx].sum()))
    for kind,mask in (("envelope",src==0), ("mixed",(src==1)|(src==2)), ("direct",src==3)):
        out[kind+"_first"] = int((valid&mask).sum())
        out[kind+"_before"] = int((before&mask).sum())
        out[kind+"_beyond_diagonal"] = int((large&mask).sum())
    finite = valid & (state!=0)
    for name,values in (("gap_range",gap[finite]),("gap_z",data["gap_z"][idx][finite]),
                        ("front_gap_range",gap[before]),("front_gap_z",data["gap_z"][idx][before]),
                        ("direct_front_gap_range",data["stereo_gap_range"][idx][measured]),
                        ("direct_front_gap_z",data["stereo_gap_z"][idx][measured])):
        out[name+"_median"] = float(np.median(values)) if len(values) else None
        out[name+"_p95"] = float(np.percentile(values,95)) if len(values) else None
        out[name+"_max"] = float(np.max(values)) if len(values) else None
    _check(out["observations"] == sum(out[k] for k in ("invalid","no_hit","only_after_point",
                                                       "coincident_or_grazing","before")),
           "视线计数不守恒")
    return out


def _table(path, iterable):
    it = iter(iterable)
    first = next(it)
    with path.open("x", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(it)


def _by_point(data, confirmed, per_camera):
    rows = data["rows"]
    order = np.argsort(rows[:,2],kind="stable")
    parts = np.split(order,np.cumsum(np.bincount(rows[:,2].astype(np.intp,copy=False),minlength=len(confirmed)))[:-1])
    for i,idx in enumerate(parts):
        info = dict(id=i,confirmed=int(confirmed[i]))
        if per_camera:
            cameras = rows[idx,1]
            for c in np.unique(cameras):
                yield dict(**info,camera=int(c),**_summary(data,idx[cameras==c]))
        else:
            yield dict(**info,**_summary(data,idx))


def audit(map_path, mesh_dir, identity_path, output):
    """读取同一批次的原始三维点、局部网格和身份判定，输出只增不改。"""
    start = time.perf_counter()
    out,root = Path(output),Path(mesh_dir)
    names = ["sightlines.json","sightlines.csv","sightlines_camera.csv","sightlines_point_camera.csv","sightlines.npz"]
    _check(not any((out/name).exists() for name in names), "输出目录已有同名结果")
    with np.load(map_path,allow_pickle=False) as m:
        data = {k:m[k] for k in ("xyz","times","rot","pos","R","t","rows")}
    for key in ("xyz","rot","pos","R","t"):
        data[key] = data[key].astype(float,copy=False)
    rows = data["rows"]
    _check(rows.ndim==2 and rows.shape[1]==4 and len(rows)>0 and rows.dtype.kind in "iu", "观测表须为整数四列")
    with np.load(identity_path,allow_pickle=False) as ids:
        confirmed = ids["confirmed"]
    _check(confirmed.dtype==np.bool_ and confirmed.shape==(len(data["xyz"]),), "身份表和点表不对应")
    with np.load(root/"mesh.npz",allow_pickle=False) as mesh:
        v,f = mesh["vertices"].astype(float),mesh["faces"]
        stereo,bracketed = mesh["stereo_supported"],mesh["same_view_bracketed"]
    with np.load(root/"surface_evidence.npz",allow_pickle=False) as e:
        pitch = float(e["grid_pitch"])
    _check(np.isfinite(pitch) and pitch>0, "缺少有效的网格尺度")
    _check(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all() and f.ndim==2 and f.shape[1]==3
           and f.dtype.kind in "iu" and np.all((f>=0)&(f<len(v))), "三角网格格式或编号异常")
    _check(stereo.shape==bracketed.shape==(len(v),) and np.isin(stereo,[0,1]).all()
           and np.isin(bracketed,[0,1]).all(), "顶点证据表异常")
    _check(all(np.isfinite(a).all() for a in data.values()), "输入位姿或三维测量出现非有限数")
    center,vector,depth = _rays(data)
    tc = time.perf_counter()
    tree = _BVH(v,f,stereo[f].sum(axis=1),bracketed[f].sum(axis=1))
    tb = time.perf_counter()
    result = _columns(tree,rows,center,vector,depth,confirmed,pitch)
    tr = time.perf_counter()
    report = dict(faces=len(f),vertices=len(v),degenerate_faces=tree.degenerate,
                  pitch=pitch,cell_diagonal=float(np.sqrt(3)*pitch),
                  box_tests=tree.box_tests,triangle_tests=tree.triangle_tests,
                  inputs=[str(map_path),str(mesh_dir),str(identity_path)],
                  definitions=DEFINITIONS)
    cameras = []
    for group,idx in (("all",np.arange(len(rows))), ("confirmed",np.flatnonzero(result["confirmed"]))):
        report[group] = _summary(result,idx)
        for cam in np.unique(rows[:,1]):
            ix = idx[rows[idx,1]==cam]
            cameras.append(dict(group=group,camera=int(cam),**_summary(result,ix)))
    report["camera_groups"] = cameras
    out.mkdir(exist_ok=True,parents=True)
    _table(out/names[1], _by_point(result,confirmed,False))
    _table(out/names[2], cameras)
    _table(out/names[3], _by_point(result,confirmed,True))
    with (out/names[4]).open("xb") as fp:
        np.savez_compressed(fp, **result)
    report["seconds"] = dict(input=tc-start,bvh=tb-tc,intersections=tr-tb,
                             total=time.perf_counter()-start)
    with (out/names[0]).open("x",encoding="utf-8") as fp:
        json.dump(report,fp,ensure_ascii=False,allow_nan=False,indent=2)
    return report


DEFINITIONS = {
    "limits":"网格为部分重建。同一批相机和姿态同时用于建面和核验，前交仅提示几何冲突；无交点可能是开口、覆盖不足或射线未穿越，不表示一定可见。",
    "ray":"从机体系相机光心指向实测三维点。双面求最近正向交点；不按残差、身份或朝向删观测。参数 1 对应点本身。",
    "depth":"gap_range 为点到光心距离减首交距离，gap_z 为点相机深度减首交相机深度。均用地图相对单位，正值表示首交更靠近相机。",
    "state":"0 无横穿交点，1 仅点后命中，2 机器舍入带内重合或掠射未分辨，3 点前相交，4 点相机深度非正或光心与点重合。",
    "before":"raw_before 直接比较首交参数和 1，before 另排除浮点舍入带。beyond_diagonal 是点前且沿射线差超过原网格一格体对角线，不是公差或置信区间。",
    "support":"首交面三个顶点均有三视图纹理支持记 direct，零个为 envelope，一个或两个为 mixed。顶点有证据不等于面内每个位置都被直接测量。bracketed 指三个顶点均有同视图内外证据。",
    "detail":"逐条压缩表按原 rows 顺序。support_first_faces 及 fractions 各列 0 至 3 分别为有该数目立体支持顶点的面，第 4 列为三个顶点均有边界括定的面。缺失时面号为 -1、几何量为 NaN。",
    "direct":"stereo_ 前缀为仅看三个顶点都有立体证据时的独立首交；any_direct_before 不要求它是所有面中最近的面。等深时以面号较小者作为索引。",
    "orientation":"法线指向相机余弦为正表示正面。背向面未剔除。共面或零面积候选不算唯一横穿交点，另计候选数。",
}


if __name__ == "__main__":
    if len(sys.argv)!=4:
        raise SystemExit("sightlines.py <map.npz> <mesh目录> <identity.npz>")
    stats = audit(*sys.argv[1:],os.environ.get("OUTPUT","/out"))
    print("计算耗时",stats["seconds"],"三角面测试次数",stats["triangle_tests"])
    for key in ("all","confirmed"):
        print(key, {k:stats[key][k] for k in ("observations","before","beyond_diagonal",
                    "any_direct_beyond_diagonal","no_hit","only_after_point","invalid")})
