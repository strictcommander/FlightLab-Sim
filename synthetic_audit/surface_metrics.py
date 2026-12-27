"""真值闭合凸体并集边界与独立的双面三角形首交、点到三角形最短距离。"""
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree


def check(ok, message):
    if not ok:
        raise ValueError(message)


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def area(t):
    return .5*np.linalg.norm(np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0]), axis=1)


def _edges(v):
    for a, b in zip(v, np.roll(v, -1, axis=0)):
        yield tuple(sorted((tuple(a), tuple(b))))


def _shells(polygons):
    # 几个闭合实体可能恰好共用边。只沿恰有两面的边连通，闭壳再核查各自全部边。
    bank = defaultdict(list)
    for i, p in enumerate(polygons):
        for e in _edges(p):
            bank[e].append(i)
    adjacency = [set() for _ in polygons]
    for ids in bank.values():
        check(len(ids) >= 2 and len(ids)%2 == 0, "真值面片含开边或非闭合接缝")
        if len(ids) == 2:
            a, b = ids
            adjacency[a].add(b)
            adjacency[b].add(a)
    remaining = set(range(len(polygons)))
    parts = []
    while remaining:
        q = [min(remaining)]
        ids = set(q)
        while q:
            new = adjacency[q.pop()] - ids
            ids.update(new)
            q.extend(new)
        remaining -= ids
        parts.append(sorted(ids))
    # 生成契约中每个闭合棱柱连续写入。若共享整个接缝而拆散了连通面，按闭壳断点验证归属。
    def counts(ids):
        d = defaultdict(int)
        for i in ids:
            for e in _edges(polygons[i]):
                d[e] += 1
        return d
    if all(set(counts(ids).values()) == {2} for ids in parts):
        return parts
    parts, ids = [], []
    for i in range(len(polygons)):
        ids.append(i)
        d = counts(ids)
        check(max(d.values()) <= 2, "重合边的闭体归属不唯一")
        if set(d.values()) == {2}:
            parts.append(ids)
            ids = []
    check(not ids, "无法恢复闭体面片归属")
    return parts


def _split(p, signed):
    """一条支撑直线将凸面片分为两个凸片。边界本身不计面积。"""
    inside, outside = [], []
    for j, point in enumerate(p):
        a, b = signed[j-1], signed[j]
        if a*b < 0:
            cross = p[j-1] + (a/(a-b))*(point-p[j-1])
            inside.append(cross)
            outside.append(cross)
        if b <= 0.:
            inside.append(point)
        if b >= 0.:
            outside.append(point)
    return np.asarray(inside), np.asarray(outside)


def _subtract(p, n, body, priority, eps):
    normals, offsets = body
    values = p @ normals.T - offsets
    # 与对方同向的外表面只由编号较小的实体保留。反向重合的密合内壁应从两体都扣除。
    shared = (np.max(np.abs(values), axis=0) <= eps) & ((normals @ n) > 0.)
    if np.any(shared) and priority:
        return [p]
    if np.any(np.min(values, axis=0) > eps):
        return [p]
    pieces = []
    for direction, limit in zip(normals, offsets):
        s = p @ direction - limit
        s[np.abs(s) <= eps] = 0.
        if np.all(s <= 0.):
            continue
        if np.all(s >= 0.):
            pieces.append(p)
            break
        p, out = _split(p, s)
        if len(out) >= 3:
            pieces.append(out)
        if len(p) < 3:
            break
    return pieces


def exterior(mesh):
    """每个原始凸面减去其他闭凸体内部。只合并重合面，保留不可见外表面。"""
    polygons = [np.asarray(f["vertices"], float) for f in mesh["faces"]]
    check(polygons and all(p.ndim == 2 and p.shape[1] == 3 and len(p) >= 3
                            and np.isfinite(p).all() for p in polygons), "真值面片非法")
    eps = 128*np.finfo(float).eps * max(1., np.max(np.abs(np.vstack(polygons))))
    parts = _shells(polygons)
    bodies = []
    raw_area = 0.
    for ids in parts:
        vertices = np.vstack([polygons[i] for i in ids])
        inside = vertices.mean(axis=0)
        planes, bounds = [], []
        for i in ids:
            p = polygons[i]
            edge = np.roll(p, -1, axis=0)-p
            norm = np.cross(p-p[0], edge).sum(axis=0)
            length = np.linalg.norm(norm)
            check(length > 0., "退化的真值面")
            raw_area += .5*length
            n = norm/length
            side = np.cross(n, edge)
            check(np.all(p @ side.T >= dot(p, side)-eps)
                  and np.all(np.abs((p-p[0]) @ n) <= eps), "真值面必须为平面凸多边形")
            if (p[0]-inside) @ n < 0.:
                n = -n
            check((p[0]-inside) @ n > eps and np.all((vertices-p[0]) @ n <= eps),
                  "无法唯一确定真值闭凸体的内外")
            planes.append(n)
            bounds.append(p[0] @ n)
        bodies.append((np.array(planes), np.asarray(bounds)))
    triangles = []
    for a, ids in enumerate(parts):
        for i, n in zip(ids, bodies[a][0]):
            pieces = [polygons[i]]
            for b, other in enumerate(bodies):
                if a != b and pieces:
                    pieces = [q for p in pieces for q in _subtract(p, n, other, a < b, eps)]
            for p in pieces:
                triangles.extend((p[0], p[j-1], p[j]) for j in range(2, len(p)))
    check(triangles, "并集外表面为空")
    t = np.asarray(triangles)
    areas = area(t)
    keep = areas > eps**2
    report = dict(closed_convex_bodies=len(parts), input_polygon_count=len(polygons),
                  raw_area_m2=raw_area, exterior_area_m2=areas[keep].sum(),
                  internal_or_duplicate_area_m2=raw_area-areas[keep].sum(),
                  clipping_tolerance_m=eps, exterior_triangles=int(keep.sum()))
    return t[keep], report


def _dist2(tri, p):
    """精确最短距离取投影落入三角形内的垂距，否则取三条边的最近点。"""
    a, b, c = tri.transpose(1,0,2)
    normal = np.cross(b-a, c-a)
    inside = np.ones(len(a), bool)
    d2 = np.full(len(a), np.inf)
    for start, end in ((a,b), (b,c), (c,a)):
        r, edge = p-start, end-start
        inside &= dot(np.cross(edge, r), normal) >= 0.
        t = np.clip(dot(edge,r)/dot(edge,edge), 0., 1.)
        delta = r - t[:,None]*edge
        d2 = np.minimum(d2, dot(delta, delta))
    return np.where(inside, dot(p-a, normal)**2/dot(normal,normal), d2)


def _intersect(tri, center, d):
    a, b, c = tri.transpose(1,0,2)
    e, f = b-a, c-a
    h, v = np.cross(d, f), center-a
    q = np.cross(v, e)
    det = dot(e, h)
    tol = 64*np.finfo(float).eps
    nonparallel = np.abs(det) > tol * np.sqrt(dot(e,e)*dot(h,h))
    inv = np.divide(1., det, out=np.zeros_like(det), where=nonparallel)
    x, y, t = dot(v,h)*inv, dot(d,q)*inv, dot(f,q)*inv
    ok = nonparallel & (t > 0.) & (x >= -tol) & (y >= -tol) & (x+y <= 1.+tol)
    return np.where(ok, t, np.inf)


class Surface:
    """包围盒层次只裁剪不可能改善答案的节点。最终都计算连续三角形，并允许开放面和两种面序。"""
    def __init__(self, triangles):
        tri = np.asarray(triangles, float)
        check(tri.ndim == 3 and tri.shape[1:] == (3,3) and np.isfinite(tri).all(), "三角面坐标非法")
        a = area(tri)
        self.zero = int(np.sum(a == 0.))
        self.tri = tri[a > 0.]
        self.areas = a[a > 0.]
        self.total = self.areas.sum()
        self.n = len(self.tri)
        if not self.n:
            return
        midpoint = self.tri.mean(axis=1)
        self.tree = cKDTree(midpoint)
        leaf = 8
        leaves = 1 << ((self.n-1)//leaf).bit_length()
        self.order = np.arange(self.n)
        self.lo = np.zeros((2*leaves,3))
        self.hi = np.zeros_like(self.lo)
        self.start = np.zeros(2*leaves,int)
        self.stop = np.zeros(2*leaves,int)
        def build(node, start, stop):
            ids = self.order[start:stop]
            if node >= leaves:
                self.start[node], self.stop[node] = start, stop
                self.lo[node] = self.tri[ids].min(axis=(0,1))
                self.hi[node] = self.tri[ids].max(axis=(0,1))
                return
            q = midpoint[ids]
            axis = np.argmax(np.ptp(q,axis=0))
            mid = (stop+start)//2
            self.order[start:stop] = ids[np.argpartition(q[:,axis], mid-start)]
            build(2*node,start,mid)
            build(2*node+1,mid,stop)
            self.lo[node] = np.minimum(self.lo[2*node],self.lo[2*node+1])
            self.hi[node] = np.maximum(self.hi[2*node],self.hi[2*node+1])
        build(1,0,self.n)
        self.leaves = leaves
        self.eps = 128*np.finfo(float).eps*max(1.,np.max(np.abs(self.tri)))
        self.lo -= self.eps
        self.hi += self.eps

    def sample(self, n, rng):
        if not self.n:
            return np.empty((0,3))
        ids = rng.choice(self.n,size=n,p=self.areas/self.total)
        u, v = rng.random((2,n))
        root = np.sqrt(u)
        weights = np.column_stack((1.-root,root*(1.-v),root*v))
        return np.einsum("nji,nj->ni", self.tri[ids], weights)

    def _query(self, x, origin=None):
        cast = origin is not None
        answer = np.full(len(x), np.inf)
        if not self.n or not len(x):
            return answer
        if cast:
            # 射线平行某坐标轴时，该轴只需原点落在对应闭区间内。
            parallel = x == 0.
            inverse = np.divide(1.,x,out=np.zeros_like(x),where=~parallel)
        else:
            ids = self.tree.query(x)[1]
            answer[:] = _dist2(self.tri[ids],x)
        stack = [(np.arange(len(x)),np.ones(len(x),int))]
        while stack:
            row, node = stack.pop()
            lo, hi = self.lo[node], self.hi[node]
            if cast:
                a, b = (lo-origin)*inverse[row], (hi-origin)*inverse[row]
                zero = parallel[row]
                ok = ~np.any(zero & ((origin < lo) | (origin > hi)), axis=1)
                near = np.where(zero,-np.inf,np.minimum(a,b)).max(axis=1)
                far = np.where(zero,np.inf,np.maximum(a,b)).min(axis=1)
                ok &= (far >= np.maximum(near,0.)) & (near <= answer[row]+self.eps)
            else:
                delta = np.maximum(0.,np.maximum(lo-x[row],x[row]-hi))
                ok = dot(delta,delta) <= answer[row] + self.eps**2
            if not np.any(ok):
                continue
            row, node = row[ok], node[ok]
            if node[0] < self.leaves:
                for offset in range(0,len(row),8192):
                    ids = node[offset:offset+8192]*2
                    rr = row[offset:offset+8192]
                    stack.append((np.tile(rr,2),np.r_[ids,ids+1]))
                continue
            for offset in range(0,len(row),4096):
                ids = node[offset:offset+4096]
                take = self.start[ids,None] + np.arange(8)
                k, j = np.nonzero(take < self.stop[ids,None])
                r = row[offset+k]
                t = self.tri[self.order[take[k,j]]]
                vals = _intersect(t,origin,x[r]) if cast else _dist2(t,x[r])
                np.minimum.at(answer,r,vals)
        return answer if cast else np.sqrt(answer)

    def cast(self, camera, directions):
        return self._query(directions,camera)

    def shortest(self, points):
        if self.n:
            return self._query(points)
        return np.full(len(points),np.nan)
