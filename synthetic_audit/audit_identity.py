"""按真实可见圆盘认领像点，用固定训练时段的一对一跨帧票数确定编号。"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from audit_input import GROUPS, check, div, group_masks, stats


LABELS = ("unique", "outside", "no_surface", "off_dot", "occluded_center", "ambiguous")


def ray(pixel, K, k):
    """真值单项径向模型在正导数分支上的解析逆。"""
    xy = (pixel - K[:2, 2]) / K.diagonal()[:2]
    if k:
        rd = np.linalg.norm(xy, axis=1)
        a = np.sqrt(3. * abs(k))
        v = 1.5 * a * rd
        if k > 0:
            r = 2. * np.sinh(np.arcsinh(v)/3.) / a
        else:
            check(np.all(v < 1.), "真值像素处径向映射不可逆")
            r = 2. * np.sin(np.arcsin(v)/3.) / a
        xy *= np.divide(r, rd, out=np.ones_like(r), where=rd > 0)[:, None]
    return np.column_stack((xy, np.ones(len(xy))))


class Disks:
    """沿连续检测中心求最前表面。忽略相机解、地图点和模型的重投影。"""
    def __init__(self, tr):
        faces = tr.mesh["faces"]
        self.radius = float(tr.mesh["radius_m"])
        check(self.radius > 0, "圆点半径必须为正")
        self.plane = np.empty((len(faces), 3))
        self.offset = np.empty(len(faces))
        self.owner = np.full(len(tr.xyz), -1, int)
        sides, lower = [], []
        width = max(len(f["vertices"]) for f in faces)
        for a, face in enumerate(faces):
            v = np.asarray(face["vertices"], float)
            edge = np.roll(v, -1, axis=0) - v
            n = np.cross(edge[0], edge[1])
            n /= np.linalg.norm(n)
            self.plane[a] = n
            self.offset[a] = v[0] @ n
            s = np.cross(n, edge)
            s /= np.linalg.norm(s, axis=1)[:, None]
            b = (s * v).sum(axis=1)
            check(np.all(v @ s.T >= b - 1e-11) and np.all(np.abs(v @ n - self.offset[a]) < 1e-11),
                  "仅支持真值中的凸平面片")
            sides.append(np.pad(s, ((0, width-len(s)), (0, 0))))
            lower.append(np.pad(b, (0, width-len(b))))
            for label in face["ids"]:
                j = tr.number[label]
                check(self.owner[j] < 0 and abs(tr.xyz[j] @ n-self.offset[a]) < 1e-10, "点的面片归属错误")
                self.owner[j] = a
        check(np.all(self.owner >= 0), "真值点缺少支撑面")
        self.sides, self.lower = np.asarray(sides), np.asarray(lower)

    def locate(self, tr, i, c, xy):
        R = tr.R[c] @ tr.rot[i]
        origin = -R.T @ (tr.R[c] @ tr.pos[i] + tr.t[c])
        dirs = ray(xy, tr.K[c], tr.dist[c, 0]) @ R
        denom = dirs @ self.plane.T
        depth = np.divide(self.offset - self.plane @ origin, denom, out=np.zeros_like(denom),
                          where=np.abs(denom) > 1e-14)
        x = origin + depth[:, :, None] * dirs[:, None, :]
        inside = (np.einsum("rfi,fki->rfk", x, self.sides) >= self.lower-1e-12).all(axis=2)
        z = np.where((depth > 0.) & inside, depth, np.inf)
        front = z.min(axis=1)
        valid = np.isfinite(front)
        first = valid[:, None] & (z <= front[:, None]+1e-11)
        contact = origin + np.where(valid, front, 0.)[:, None]*dirs
        distance = np.linalg.norm(contact[:, None, :] - tr.xyz, axis=2)
        possible = first[:, self.owner] & (distance <= self.radius+1e-12)
        any_dot = np.any(possible, axis=1)
        ambiguous = any_dot & ((first.sum(axis=1) > 1) | (possible.sum(axis=1) > 1))
        best = possible.argmax(axis=1)
        vis = any_dot & ~ambiguous & tr.visible[i, c, best]
        state = np.where(~valid, 2, np.where(~any_dot, 3, np.where(ambiguous, 5, np.where(vis, 0, 4))))
        on_disk = np.where(any_dot & ~ambiguous, distance[np.arange(len(xy)), best], np.nan)
        return np.where(vis, best, -1), state, on_disk


def multiplicity(keys):
    if not len(keys):
        return np.zeros(0, int)
    _, idx, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return count[idx]


def cross_time(i, j, h, valid):
    """每个模型编号每时刻最多投一票。跨机指向不同身份时该时刻明确记为冲突。"""
    triples = np.unique(np.column_stack((i[valid], j[valid], h[valid])), axis=0)
    agree = multiplicity(triples[:, :2]) == 1
    return triples[agree], int(np.unique(triples[~agree, :2], axis=0).shape[0])


def assign(votes):
    # 只有跨至少两个时刻的证据才可能锁定身份。删除某边后同分意味着最优配对不唯一。
    weights = np.where(votes >= 2, votes, 0)
    mapping = np.full(len(weights), -1, int)
    margin = np.zeros(len(weights), int)
    a, b = linear_sum_assignment(weights, maximize=True)
    total = int(weights[a, b].sum())
    for j, h in zip(a, b):
        old = weights[j, h]
        if not old:
            continue
        weights[j, h] = 0
        u, v = linear_sum_assignment(weights, maximize=True)
        margin[j] = total - weights[u, v].sum()
        weights[j, h] = old
        if margin[j] > 0:
            mapping[j] = h
    return mapping, margin, total


def switches(i, j, h, ok):
    triples, conflict = cross_time(i, j, h, ok)
    order = np.lexsort((triples[:, 0], triples[:, 1]))
    time, point, owner = triples[order].T
    same = np.diff(point) == 0
    adjacent = same & (np.diff(time) == 1)
    change = np.diff(owner) != 0
    return dict(consistent_point_times=len(time), conflicting_point_times=conflict,
                consecutive_transitions=int(adjacent.sum()), consecutive_switches=int((adjacent & change).sum()),
                observed_transitions=int(same.sum()), observed_switches=int((same & change).sum()))


class Match:
    def __init__(self, tr, m, report):
        i, c, j, k = m.rows.T
        self.owner = np.full(m.nr, -1, int)
        self.state = np.ones(m.nr, int)
        self.radial = np.full(m.nr, np.nan)
        in_frame = np.all((m.xy >= -.5) & (m.xy < tr.size[c]-.5), axis=1)
        disks = Disks(tr)
        for a, b in np.unique(m.rows[in_frame, :2], axis=0):
            keep = np.flatnonzero(in_frame & (i == a) & (c == b))
            self.owner[keep], self.state[keep], self.radial[keep] = disks.locate(tr, a, b, m.xy[keep])
        h = self.owner
        support = h >= 0
        self.hit = np.full(m.nr, -1, int)
        oi, oc, oh = tr.opportunities.T
        self.opp_group, self.eligible = tr.groups[oi, oc], m.eligible[oi, oc]
        where = np.full(tr.visible.shape, -1, int)
        where[oi, oc, oh] = np.arange(len(oi))
        self.hit[support] = where[i[support], c[support], h[support]]
        self.hits = np.bincount(self.hit[support], minlength=len(oi))
        self.point_mult = multiplicity(m.rows[:, :3])
        self.det_mult = multiplicity(m.rows[:, [0, 1, 3]])
        self.mult = np.zeros(m.nr, int)
        self.mult[support] = self.hits[self.hit[support]]
        self.unique = support & (self.mult == 1) & (self.point_mult == 1) & (self.det_mult == 1)
        fit = self.unique & (m.groups == 0)
        votes, conflicts = cross_time(i, j, h, fit)
        self.votes = np.zeros((m.np, len(tr.ids)), int)
        np.add.at(self.votes, (votes[:, 1], votes[:, 2]), 1)
        self.map, self.margin, score = assign(self.votes)
        self.inverse = np.full(len(tr.ids), -1, int)
        lock = self.map >= 0
        self.inverse[self.map[lock]] = np.flatnonzero(lock)
        self.correct = self.unique & (self.map[j] == h)
        self.credited = np.zeros(len(oi), bool)
        self.credited[self.hit[self.correct]] = True
        self.centroid = np.full(m.nr, np.nan)
        self.centroid[support] = np.linalg.norm(m.xy[support] - tr.uv[i[support], c[support], h[support]], axis=1)
        self.incidence = np.zeros_like(self.votes)
        np.add.at(self.incidence, (j[support], h[support]), 1)
        report["identity"] = dict(model_points=m.np, physical_points=len(tr.ids), locked=int(lock.sum()),
            unmatched_models=int((~lock).sum()), unmatched_physical=int((self.inverse < 0).sum()),
            eligible_multi_time_edges=int((self.votes >= 2).sum()),
            unlocked_with_multi_time_votes=int(((~lock) & np.any(self.votes >= 2, axis=1)).sum()),
            objective_votes=score, fixed_votes=int(self.votes[lock, self.map[lock]].sum()),
            conflicting_fit_point_times=conflicts,
            split_truth_ids=int(((self.incidence > 0).sum(axis=0) > 1).sum()),
            merged_model_ids=int(((self.incidence > 0).sum(axis=1) > 1).sum()),
            fit_split_truth_ids=int(((self.votes >= 2).sum(axis=0) > 1).sum()),
            fit_merged_model_ids=int(((self.votes >= 2).sum(axis=1) > 1).sum()),
            rule="训练偶位时刻的非留机中心射线。每编号每时刻至多一票，至少两时刻。全局最大票数配对，只有所有同分最优解共有的边计为锁定。")
        report["detection"] = {}
        for name, rows in group_masks(m.groups):
            opp = np.ones(len(oi), bool) if name == "all" else self.opp_group == GROUPS.index(name)
            allowed = opp & self.eligible
            nr, no = int(rows.sum()), int(allowed.sum())
            covered = int((allowed & (self.hits > 0)).sum())
            good = int((allowed & self.credited).sum())
            # 仅为解释重排分母，求同一分区事后选择任一一对一置换所能命中的最多行数。
            # 只保留标量上界，置换本身既不发布，也不反馈给坐标对齐或任何下游替换。
            test = rows & self.unique
            table = np.zeros_like(self.votes)
            np.add.at(table, (j[test], h[test]), 1)
            u, v = linear_sum_assignment(table, maximize=True)
            maximum = int(table[u, v].sum())
            check(good <= maximum, "冻结配对不能优于事后最优一对一重排")
            report["detection"][name] = dict(
                posterior_relabel_upper_hits=maximum,
                posterior_relabel_upper_precision=div(maximum, nr),
                posterior_relabel_upper_recall=div(maximum, no),
                rows=nr, eligible_opportunities=no, all_visible=int(opp.sum()),
                not_observed_by_design=int((opp & ~self.eligible).sum()),
                support_rows=int((rows & support).sum()), distinct_hits=covered, missed=no-covered,
                redundant_hits=int((self.hits[allowed]-1).clip(min=0).sum()),
                ambiguous_opportunities=int((allowed & (self.hits > 1)).sum()),
                repeated_detection_rows=int((rows & (self.det_mult > 1)).sum()),
                repeated_model_rows=int((rows & (self.point_mult > 1)).sum()),
                unique_rows=int((rows & self.unique).sum()), correct_credited=good,
                wrong_locked=int((rows & self.unique & lock[j] & (self.map[j] != h)).sum()),
                unique_unlocked=int((rows & self.unique & ~lock[j]).sum()),
                support_states={k: int((rows & (self.state == x)).sum()) for x,k in enumerate(LABELS)},
                detection_recall=div(covered, no), detection_precision=div(covered, nr),
                id_recall=div(good, no), id_precision=div(good, nr),
                center_error_px=stats(self.centroid[rows & support]),
                temporal=switches(i, j, h, rows & self.unique))
