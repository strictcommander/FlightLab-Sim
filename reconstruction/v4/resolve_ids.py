"""在固定相机和刚体姿态下核实重复编号。仅一次性合并互相唯一的二元组。

独立拟合的输入始终是当前编号的实际像点，既不继承原点位置作分段初值，
也不改变检测、筛掉异常行或重新估计相机。相机和姿态仍然是共享的。
"""
from collections import Counter
from functools import lru_cache
import csv
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.special import fdtri
from bundle import project_rows, reprojection


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Unresolved(Exception):
    """证据不足以估计一个三维点。原测量继续保留。"""


def slices(ids, n):
    return np.split(np.argsort(ids, kind="stable"), np.cumsum(np.bincount(ids, minlength=n))[:-1])


def rowcheck(q):
    require(q.ndim == 2 and q.shape[1] == 4 and len(q) and q.dtype.kind in "iu"
            and (q >= 0).all(), "观测必须为非负整数四元组")
    require(len(np.unique(q[:, [0, 1, 3]], axis=0)) == len(q), "同幅图同一检测重复分配")
    require(len(np.unique(q[:, :3], axis=0)) == len(q), "同幅图同一编号有多个检测")


def summarize(e):
    d = np.linalg.norm(e, axis=1)
    return dict(count=len(e), rms=float(np.sqrt(np.mean(d*d))), median=float(np.median(d)),
                p95=float(np.percentile(d, 95)), maximum=float(d.max()))


class Evidence:
    def __init__(self, path, dark):
        with np.load(path, allow_pickle=False) as f:
            self.data = {k: f[k] for k in ("K", "dist", "R", "t", "xyz", "times", "rot",
                                          "pos", "rows", "xy", "reference", "base")}
        data = self.data
        rowcheck(data["rows"])
        self.q = data["rows"].astype(np.int64)
        self.t, self.c, self.p, self.k = self.q.T
        self.xyz = data["xyz"].astype(float)
        self.xy = data["xy"].astype(float)
        self.rig = {k: data[k].astype(float) for k in ("K", "dist", "R", "t")}
        self.nc, self.n = len(data["R"]), len(self.xyz)
        ts = data["times"]
        require(all(np.isfinite(v).all() for v in data.values()), "地图含非有限值")
        require(self.xy.shape == (len(self.q), 2) and self.xyz.shape == (self.n, 3)
                and self.p.max() < self.n and self.c.max() < self.nc, "观测索引或坐标格式错误")
        require(np.all(ts[1:] > ts[:-1]) and np.isin(self.t, ts).all(), "姿态缺失、重复或未排序")
        self.fi = np.searchsorted(ts, self.t)
        self.view = self.t*self.nc + self.c
        self.groups = slices(self.p, self.n)
        self.groups = [g[np.argsort(self.view[g])] for g in self.groups]
        self.radii = np.empty(len(self.q))
        self.safe = np.empty(len(self.q))
        self.precision = np.empty(len(self.q))
        self.read_detections(dark)
        self.residual = self.errors(self.xyz, self.p)
        # 把世界坐标变换合成每条观测的机体到相机变换。求解迭代中不再改动。
        R, K, D = (self.rig[k] for k in ("R", "K", "dist"))
        self.A = R[self.c] @ data["rot"][self.fi]
        self.b = np.einsum("nij,nj->ni", R[self.c], data["pos"][self.fi])+self.rig["t"][self.c]
        inv = np.empty_like(self.xy)
        for c in np.unique(self.c):
            idx = self.c == c
            require(K[c, 0, 0] > 0 and K[c, 0, 0] == K[c, 1, 1] and not np.any(D[c, 2:]),
                    "投影必须与本版两项径向畸变模型一致")
            coeff = np.array([D[c, 0], D[c, 1], 0., 0.])
            inv[idx] = cv2.undistortPoints(self.xy[idx, None], K[c], coeff).reshape(-1, 2)
        self.M = self.A[:, :2]-inv[:, :, None]*self.A[:, 2:]
        self.y = inv*self.b[:, 2:]-self.b[:, :2]

    def read_detections(self, root):
        # 所有检测参与最近邻唯一性检验，包括没有进入地图的检测。
        order = np.argsort(self.view)
        for g in np.split(order, np.flatnonzero(np.diff(self.view[order]))+1):
            t, c = self.q[g[0], :2]
            with np.load(Path(root)/f"{c}_{t}.npz", allow_pickle=False) as f:
                a = f["spots"]
            k = self.k[g]
            require(a.ndim == 2 and a.shape[1] >= 3 and k.max() < len(a)
                    and np.isfinite(a[:, :3]).all() and np.all(a[k, 2] > 0), "检测表索引、半径或坐标有误")
            require(np.array_equal(a[k, :2], self.xy[g]), "检测位置与对应原始观测不一致")
            self.radii[g] = a[k, 2]
            d = cKDTree(a[:, :2]).query(self.xy[g], k=2)[0][:, 1]
            # 以实测中心为圆心、最近其它中心距离的一半为半径的开圆盘，
            # 完全位于本次检测的最近邻域内；再与实测等效半径取交集。
            self.safe[g] = np.minimum(d/2, self.radii[g])
            ulp = np.abs(np.spacing(a[k, :2])).astype(float)
            self.precision[g] = np.sum(ulp**2, axis=1)/12
        # 数值零残差时只保留坐标存储量化与投影浮点运算的精度下界。
        scale = np.maximum(1., np.max(np.abs(self.xy), axis=1))
        self.precision += 2*(64*np.finfo(float).eps*scale)**2

    def errors(self, xyz, ids):
        e, z = reprojection(self.rig, xyz, self.data["rot"], self.data["pos"],
                            self.fi, self.c, ids, self.xy)
        require(np.isfinite(e).all() and np.all(z > 0), "地图存在非正深度或非法投影")
        return e

    def fit(self, g):
        """分组用独立的去畸变射线初值，原图像素域等权拟合全部测量。"""
        if len(g) < 2:
            raise Unresolved("few_rows")
        x, _, rank, _ = np.linalg.lstsq(self.M[g].reshape(-1, 3), self.y[g].ravel(), rcond=None)
        if rank < 3:
            raise Unresolved("ray_rank")
        A, b, obs = self.A[g], self.b[g], self.xy[g]
        K, D = self.rig["K"][self.c[g]], self.rig["dist"][self.c[g]]

        def evaluate(z, jacobian=False):
            v = A@z+b
            if not np.all(v[:, 2] > 0):
                raise Unresolved("nonpositive_depth")
            if jacobian:
                return (project_rows(v, K, D, True)[1]@A).reshape(-1, 3)
            return (project_rows(v, K, D)-obs).ravel()

        fit = least_squares(evaluate, x, jac=lambda z: evaluate(z, True), method="lm",
                            x_scale="jac", ftol=1e-11, gtol=1e-11, xtol=1e-11)
        if not fit.success or not np.isfinite(fit.x).all():
            raise Unresolved("fit_failed")
        singular = np.linalg.svd(fit.jac, compute_uv=False)
        if singular[-1] <= singular[0]*max(fit.jac.shape)*np.finfo(float).eps:
            raise Unresolved("projection_rank")
        rss = float(fit.fun@fit.fun)
        var = max(rss/(2*len(g)-3), self.precision[g].mean()/2)
        # 从固定姿态的投影雅可比求局部空间分辨尺度，使用各视图中最小的
        # 等效半径除以投影的最大放大率；不引入实物尺寸或固定世界距离。
        magnifier = np.linalg.svd(fit.jac.reshape(-1, 2, 3), compute_uv=False)[:, 0]
        if not np.all(magnifier > 0):
            raise Unresolved("projection_scale")
        resolution = float(np.min(self.radii[g]/magnifier))
        return fit.x, rss, np.sqrt(var)/singular[-1], resolution

    def predict(self, x, g):
        z = self.A[g]@x+self.b[g]
        if not np.all(z[:, 2] > 0):
            raise Unresolved("transfer_depth")
        pred = project_rows(z, self.rig["K"][self.c[g]], self.rig["dist"][self.c[g]])
        if not np.isfinite(pred).all():
            raise Unresolved("transfer_invalid")
        return np.linalg.norm(pred-self.xy[g], axis=1)

class Links:
    """只按真实的相机、时刻、检测号回指关联边。保留重复描述子和未分配端。"""
    def __init__(self, ev, root):
        self.ev = ev
        stride = int(ev.k.max())+1
        keys = ev.view*stride+ev.k
        order = np.argsort(keys)
        keys = keys[order]

        def index(v, k):
            m = v*stride+k
            where = np.minimum(len(keys)-1, np.searchsorted(keys, m))
            return np.where((k >= 0) & (k < stride) & (keys[where] == m), order[where], -1)

        blocks = []
        self.counts = {}
        for kind, name in enumerate(("temporal", "stereo")):
            data = np.load(Path(root)/(name+".npy"), mmap_mode="r", allow_pickle=False)
            require(data.ndim == 2 and data.shape[1] == (10 if kind == 0 else 9), "关联表维度错误")
            used = 0
            for start in range(0, len(data), 65536):
                raw = data[start:start+65536, :5]
                a, b, c, k, l = raw.astype(np.int64).T
                require(np.array_equal(raw, np.stack([a,b,c,k,l], axis=1)), "关联表索引非整数")
                if kind == 0:
                    require(np.all((a >= 0)&(a < ev.nc)&(b >= 0)&(c > b)&(k >= 0)&(l >= 0)),
                            "时序关联索引异常")
                    u, v = b*ev.nc+a, c*ev.nc+a
                else:
                    require(np.all((a >= 0)&(a < b)&(b < ev.nc)&(c >= 0)&(k >= -1)&(l >= -1)),
                            "跨机关联索引异常")
                    u, v = c*ev.nc+a, c*ev.nc+b
                left, right = index(u, k), index(v, l)
                ok = ((left >= 0)|(right >= 0)) & (k >= 0) & (l >= 0)
                ix = np.flatnonzero(ok)
                used += len(ix)
                if len(ix):
                    blocks.append(np.column_stack((np.full(len(ix), kind), start+ix, left[ix], right[ix],
                                                   u[ix], v[ix], k[ix], l[ix])))
            self.counts[name] = dict(raw=len(data), assigned_endpoint_and_two_detections=used)
        self.edges = np.vstack(blocks) if blocks else np.empty((0, 8), np.int64)
        del blocks
        l, r = self.edges[:, 2:4].T
        both = (l >= 0)&(r >= 0)
        pairs = np.sort(np.stack((ev.p[l[both]], ev.p[r[both]]), axis=1), axis=1)
        self.direct = set(map(tuple, np.unique(pairs[pairs[:,0] != pairs[:,1]], axis=0)))
        # 按原始编号建立两个方向的边索引。跨组冲突可指向未入图的原始检测。
        self.parts = []
        for endpoint in (l, r):
            ix = np.flatnonzero(endpoint >= 0)
            self.parts.append([ix[g] for g in slices(ev.p[endpoint[ix]], ev.n)])

    def compare(self, a, b):
        counts = np.zeros(2, int)
        conflicts = []
        for p, q in ((a, b), (b, a)):
            g = self.ev.groups[q]
            dest = self.ev.view[g]
            for side in (0, 1):
                ix = self.parts[side][p]
                if not len(ix) or not len(g):
                    continue
                views = self.edges[ix, 5-side]
                j = np.minimum(np.searchsorted(dest, views), len(g)-1)
                overlap = dest[j] == views
                rows = g[j[overlap]]
                e = ix[overlap]
                good = self.edges[e, 3-side] == rows
                # 同一条支持边从两个方向都能遇到，按原始边仅计一次。
                if p == a:
                    counts += np.bincount(self.edges[e[good], 0], minlength=2)
                if not np.all(good):
                    bad = e[~good]
                    conflicts.append(np.column_stack((bad, self.edges[bad, 2+side], rows[~good])))
        return counts, np.vstack(conflicts) if conflicts else np.empty((0, 3), np.int64)


def propose(ev, links):
    # 空间索引只用于提议，不凭三维邻近判同。扩展量包含实测像斑投影大小和
    # 固定姿态下沿最弱方向的位置尺度。原始直接关联不受空间搜索窗的限制。
    fit = []
    xyz = ev.xyz.copy()
    widths = np.zeros(ev.n)
    penalty = np.sqrt(3*np.log(2*len(ev.q)))
    for j, g in enumerate(ev.groups):
        try:
            result = ev.fit(g)
        except Unresolved as err:
            result = str(err)
        fit.append(result)
        if not len(g):
            continue
        if not isinstance(result, str):
            xyz[j] = result[0]
            widths[j] = penalty*result[2]
        z = (ev.A[g]@xyz[j]+ev.b[g])[:, 2]
        widths[j] += np.max(ev.radii[g]*z/ev.rig["K"][ev.c[g], 0, 0])
    tree = cKDTree(xyz)
    # 从较大搜索半径的端点发起查询，避免单个弱约束点扩大所有点的窗口。
    near = set()
    for j, w in enumerate(widths):
        for i in tree.query_ball_point(xyz[j], 2*w):
            if j != i and np.linalg.norm(xyz[j]-xyz[i]) <= w+widths[i]:
                near.add((min(i, j), max(i, j)))
    return fit, xyz, widths, near


@lru_cache(maxsize=4096)
def uncertainty_factor(n):
    # 三维坐标、2n 个标量观测。每个坐标椭球用 97.5% 分位，
    # 并集界给出一对椭球在固定姿态及局部高斯假设下至少 95% 名义覆盖。
    return np.sqrt(3*fdtri(3, 2*n-3, .975))


def model(ev, left, right, fit_a=None, fit_b=None):
    """共同未知像素方差的高斯模型，分开估计比共同估计多三个坐标参数。"""
    if fit_a is None:
        fit_a, fit_b = ev.fit(left), ev.fit(right)
    for item in (fit_a, fit_b):
        if isinstance(item, str):
            raise Unresolved(item)
    g = np.r_[left, right]
    together = ev.fit(g)
    k = 2*len(g)
    floor = ev.precision[g].sum()
    rss1, rss2 = together[1], fit_a[1]+fit_b[1]
    gain = 3*np.log(k)-k*np.log(max(rss1, floor)/max(rss2, floor))
    # 单靠两组互相投影接近无法排除沿视线的深度差。只有两点距离的
    # 局部上界也小于两侧最细分辨尺度，才允许检验通过。
    upper = (np.linalg.norm(fit_a[0]-fit_b[0])
             + uncertainty_factor(len(left))*fit_a[2]+uncertainty_factor(len(right))*fit_b[2])
    resolution = min(fit_a[3], fit_b[3])
    if not np.isfinite(upper) or not 0 < resolution < np.inf:
        raise Unresolved("invalid_uncertainty")
    return float(gain), together[0], fit_a[0], fit_b[0], rss1, rss2, upper, resolution

PAIR = ("a b distance search direct same_view shared_times flow stereo conflicts "
        "first_late bic_all rss_joint rss_separate bic_early bic_late "
        "upper_all resolution_all upper_early resolution_early upper_late resolution_late "
        "joint_outside joint_max_ratio cv_rows cv_outside cv_nonunique cv_max_ratio "
        "cv_worst_row cv_rms_px joint_x joint_y joint_z verdict").split()


def evaluate(ev, links, fits, near, a, b, rec, conflicts):
    left, right = ev.groups[a], ev.groups[b]
    times = np.intersect1d(ev.t[left], ev.t[right])
    common = np.intersect1d(ev.view[left], ev.view[right], assume_unique=True)
    rec.update(a=a, b=b, distance=float(np.linalg.norm(ev.xyz[a]-ev.xyz[b])),
               search=int((a,b) in near), direct=int((a,b) in links.direct),
               same_view=len(common), shared_times=len(times))
    count, bad = links.compare(a,b)
    rec.update(flow=count[0], stereo=count[1], conflicts=len(bad))
    if len(bad):
        e, src, expected = bad.T
        for i, s, row in zip(e, src, expected):
            kind, ix, l, r, _, _, k, m = links.edges[i]
            conflicts.writerow([a, b, int(kind), ix, s, row, ev.k[row],
                                m if s == l else k, r if s == l else l])
    if len(common):
        return "incompatible_same_view"
    full = model(ev, left, right, fits[a], fits[b])
    score, x = full[:2]
    rec.update(bic_all=score, rss_joint=full[4], rss_separate=full[5],
               joint_x=x[0], joint_y=x[1], joint_z=x[2], upper_all=full[6], resolution_all=full[7])
    if score <= 0:
        return "separate_model"
    g = np.r_[left, right]
    d = ev.predict(x, g)
    rec.update(joint_outside=int((d >= ev.safe[g]).sum()), joint_max_ratio=float((d/ev.radii[g]).max()))
    # 前后各需两个共同观测时刻。以中间共同时间作唯一切口，任何一帧都不拆开。
    if len(times) < 4:
        return "insufficient_common_times"
    cut = rec["first_late"] = int(times[len(times)//2])
    ae, al = left[ev.t[left] < cut], left[ev.t[left] >= cut]
    be, bl = right[ev.t[right] < cut], right[ev.t[right] >= cut]
    early = model(ev, ae, be)
    late = model(ev, al, bl)
    rec.update(bic_early=early[0], bic_late=late[0], upper_early=early[6], resolution_early=early[7],
               upper_late=late[6], resolution_late=late[7])
    # 交叉预测从另一个编号、另一个时间段估计坐标。每个目标观测恰好一次。
    residual = np.r_[ev.predict(early[2], bl), ev.predict(early[3], al),
                     ev.predict(late[2], be), ev.predict(late[3], ae)]
    target = np.r_[bl, al, be, ae]
    ratio = residual/ev.radii[target]
    outside = residual >= ev.radii[target]
    contested = (residual >= ev.safe[target]) & ~outside
    rec.update(cv_rows=len(target), cv_outside=int(outside.sum()), cv_nonunique=int(contested.sum()),
               cv_max_ratio=float(ratio.max()), cv_worst_row=int(target[np.argmax(ratio)]),
               cv_rms_px=float(np.sqrt(np.mean(residual**2))))
    if min(early[0], late[0]) <= 0:
        return "split_disagreement"
    if rec["joint_outside"] or np.any(outside | contested):
        return "projection_not_certified"
    if any(result[6] >= result[7] for result in (full, early, late)):
        return "insufficient_3d_resolution"
    if len(bad):
        return "contradictory_link"
    return "eligible"


def decision(ev, links, out):
    fits, _, widths, near = propose(ev, links)
    records = []
    options = [set() for _ in ev.groups]
    with (out/"id_conflicts.csv").open("x", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow("a b kind edge_index source_row expected_row expected_detection linked_detection linked_row".split())
        for a, b in sorted(near | links.direct):
            rec = dict.fromkeys(PAIR)
            try:
                verdict = evaluate(ev, links, fits, near, a, b, rec, writer)
            except Unresolved as err:
                verdict = str(err)
            rec["verdict"] = verdict
            records.append(rec)
            # 硬互斥或统计代价明确支持分开才排除竞争。其余待辨候选会阻止
            # 非唯一合并，不能仅按最低误差挑一个或把相邻关系传递给第三点。
            if verdict not in ("incompatible_same_view", "separate_model"):
                options[a].add(b)
                options[b].add(a)
    parent = np.arange(ev.n)
    resolved = ev.xyz.copy()
    reasons = ["unresolved" if x else "unchanged" for x in options]
    for rec in records:
        a, b = rec["a"], rec["b"]
        if rec["verdict"] != "eligible":
            continue
        if options[a] != {b} or options[b] != {a}:
            rec["verdict"] = "ambiguous_competitor"
            continue
        parent[b] = a
        resolved[a] = [rec["joint_"+axis] for axis in "xyz"]
        reasons[a] = reasons[b] = rec["verdict"] = "merged"
    kept, ids = np.unique(parent, return_inverse=True)
    result = resolved[kept]
    with (out/"id_pairs.csv").open("x", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=PAIR)
        writer.writeheader()
        writer.writerows(records)
    with (out/"id_map.csv").open("x", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow("old_id new_id rows cameras times old_x old_y old_z new_x new_y new_z search_radius fit_status status possible_partners".split())
        for j, g in enumerate(ev.groups):
            status = fits[j] if isinstance(fits[j], str) else "ok"
            writer.writerow([j, ids[j], len(g), len(np.unique(ev.c[g])), len(np.unique(ev.t[g])),
                             *ev.xyz[j], *result[ids[j]], widths[j], status, reasons[j],
                             "|".join(map(str, sorted(options[j])))])
    summary = dict(pairs_total=ev.n*(ev.n-1)//2, geometric_candidates=len(near),
                   link_candidates=len(links.direct), evaluated=len(records),
                   outside_search=ev.n*(ev.n-1)//2-len(records),
                   verdicts=dict(Counter(rec["verdict"] for rec in records)),
                   merged_linked=sum(r["verdict"]=="merged" and r["direct"]==1 for r in records),
                   merged_geometric_only=sum(r["verdict"]=="merged" and r["direct"]==0 for r in records),
                   links=links.counts, link_contradictions=sum(r["conflicts"] for r in records),
                   unfit_points=int(sum(isinstance(x, str) for x in fits)),
                   unresolved_old_ids=reasons.count("unresolved"))
    return ids, result, np.array(reasons), summary


def resolve(map_path, dark, links, out):
    start = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = ("map.npz", "id_map.npz", "id_map.csv", "id_pairs.csv", "id_conflicts.csv", "resolve_ids.json")
    require(not any((out/k).exists() for k in names), "输出已存在，禁止覆盖")
    ev = Evidence(map_path, dark)
    edges = Links(ev, links)
    new, xyz, statuses, report = decision(ev, edges, out)
    rows = ev.data["rows"].copy()
    rows[:, 2] = new[ev.p]
    rowcheck(rows)
    require(np.array_equal(rows[:, [0,1,3]], ev.q[:, [0,1,3]]) and np.array_equal(rows[:,2], new[ev.p]),
            "原始观测的索引或次序发生改变")
    residual = ev.errors(xyz, rows[:,2])
    # 仅替换编号、共同拟合出的三维坐标和全量重算的像素残差。
    final = dict(ev.data, xyz=xyz, rows=rows, residual=residual)
    with (out/"map.npz").open("xb") as fp:
        np.savez(fp, **final)
    with (out/"id_map.npz").open("xb") as fp:
        np.savez_compressed(fp, source_row=np.arange(len(rows)), old_to_new=new, status=statuses,
                            old_xyz=ev.xyz, new_xyz=xyz, old_rows=ev.data["rows"], new_rows=rows,
                            xy=ev.xy, old_residual=ev.residual, new_residual=residual,
                            detection_radius=ev.radii, unique_radius=ev.safe, links=edges.edges)
    report.update(original_ids=ev.n, final_ids=len(xyz), merged_pairs=ev.n-len(xyz),
                  observations_before=len(ev.q), observations_after=len(rows),
                  row_order_preserved=True, same_view_conflicts_after=0,
                  before_px=summarize(ev.residual), after_px=summarize(residual),
                  per_camera={str(c): dict(before_px=summarize(ev.residual[ev.c==c]),
                                           after_px=summarize(residual[ev.c==c])) for c in np.unique(ev.c)},
                  inputs=list(map(str,[map_path,dark,links])), view_stride=ev.nc,
                  definitions=DEFINITIONS, seconds=time.monotonic()-start)
    with (out/"resolve_ids.json").open("x", encoding="utf-8") as fp:
        json.dump(report, fp, allow_nan=False, ensure_ascii=False, indent=2)
    return report


DEFINITIONS = {
    "limits": "相机和姿态共享，分时检验仅为内部证据。合并表示当前观测支持共用三维位置，不证明实物身份。保留原编号不等于证明点不同。",
    "search": "空间候选为射影半径加最弱方向线性化尺度的球相交。累计行数为 N，尺度乘 sqrt(3 ln(2N))。另加入全部直接关联。窗口外未经检验。",
    "bic": "全段和两半段分别比较同方差独立高斯像素偏差模型。增益为分开 BIC 减共同 BIC，须均大于零。像素量化和浮点精度仅决定残差平方和下界。相关误差会削弱其解释力。",
    "depth": "分别用整段和两半段计算两点位置差上界。upper 为拟合距离加两侧局部 97.5% 三维椭球的最长半轴，resolution 为所有观测等效半径除投影雅可比最大奇异值的最小值。三组均要求 upper < resolution。仅在固定相机姿态、局部线性高斯假设下每组有至少 95% 名义覆盖，不是物理误差保证。",
    "time": "按共同观测时刻中位切分，各段至少两个共同时间。从一个编号单段实测像点出发预测另一编号另一段全部检测，不继承全段三维点。相机和姿态不变。",
    "uniqueness": "共同拟合与跨组跨时预测均须在实测等效半径及最近其它检测间距一半之内。同帧同机互斥。所有可竞争的邻接编号均需互为唯一，不作传递合并。",
    "links": "id_map.npz 的 links 列为种类、源表行、两侧原图观测行、两侧视图号、两侧检测号。视图号为时刻乘 view_stride 加机位。种类 0 双向光流，1 同帧描述子。未入图行 -1。",
    "conflict": "id_conflicts.csv 列出某编号关联到对应视图内不同检测的边，含未入图检测。原始边允许多描述子，按行保留。矛盾阻止合并，缺少链接本身不证伪。",
    "mapping": "编号及原始行索引均从零开始。status 依据原编号。unresolved 表示可能同一但证据不足。所有拟合与残差使用原像点，无插值、删点或异常值降权。",
}


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("resolve_ids.py <map.npz> <dark目录> <links目录>")
    result = resolve(*sys.argv[1:], os.environ.get("OUTPUT", "/out"))
    print("原编号", result["original_ids"], "合并对", result["merged_pairs"],
          "未消歧编号", result["unresolved_old_ids"], "保留观测", result["observations_after"],
          "耗时", round(result["seconds"], 3))
