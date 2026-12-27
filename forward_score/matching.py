"""以可见真值中心核对检测。定名、参考段、机体变换均只确定一次。"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist

from contracts import require

# 复用同仓库的独立评测函数。固定比例为一，不使用旧场景的尺度拟合或求解程序。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synthetic_audit"))
from audit_geometry import angle, procrustes
from audit_identity import assign, cross_time, switches
from audit_input import stats

PIXEL_LIMIT = 1.
BLOCK = 16


def split(b):
    learn = np.zeros_like(b.held)
    if b.delivered:
        for start in range(0, len(b.held) - BLOCK + 1, BLOCK):
            part = slice(start, start + BLOCK)
            if not b.held[part].any():
                learn[part] = True
                break
    return dict(reference=learn, evaluation=~learn, held=b.held.copy(),
                other=~(learn | b.held), full=np.ones_like(learn))


@dataclass
class Match:
    raw: np.ndarray
    pairs: np.ndarray
    owners: np.ndarray
    votes: np.ndarray
    locked: np.ndarray
    margin: np.ndarray
    conflicts: int
    pixel: np.ndarray
    delta: np.ndarray
    centroid: np.ndarray


def image_match(peak, coords, centers, ids):
    """同一峰只计一次。最大匹配只用于数量，存在歧义的边不用于定名。"""
    unique, index, inverse, counts = np.unique(
        peak, return_index=True, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    xy = coords[index]
    require(np.array_equal(xy[inverse], coords), "同一机位同一时刻同一原始峰有多组坐标")
    owner = np.full(len(coords), -1, int)
    if not len(unique) or not len(ids):
        return len(unique), 0, owner
    edges = cdist(xy, centers) <= PIXEL_LIMIT
    assignment = maximum_bipartite_matching(csr_matrix(edges), perm_type="column")
    u, v = np.nonzero(edges)
    good = (edges.sum(1)[u] == 1) & (edges.sum(0)[v] == 1) & (counts[u] == 1)
    owner[index[u[good]]] = ids[v[good]]
    return len(unique), int((assignment >= 0).sum()), owner


def associate(t, b, reference):
    n, c, m = b.peak.shape
    raw, pairs = np.zeros((n, c), int), np.zeros((n, c), int)
    owners = np.full_like(b.peak, -1)
    for i in range(n):
        for k in range(c):
            j = np.flatnonzero(b.peak[i, k] >= 0)
            h = np.flatnonzero(t.visible[i, k])
            raw[i, k], pairs[i, k], owners[i, k, j] = image_match(
                b.peak[i, k, j], b.pix[i, k, j], t.uv[i, k, h], h)
    i, k, j = np.nonzero(owners >= 0)
    hits, conflicts = cross_time(i, j, owners[i, k, j], reference[i])
    votes = np.zeros((m, len(t.names)), int)
    np.add.at(votes, (hits[:, 1], hits[:, 2]), 1)
    locked, margin, _ = assign(votes)
    # 冻结后直接按标号比较，保留错点、极端偏差及争议点，不再以半径筛除。
    i, k, j = np.nonzero((b.peak >= 0) & (locked >= 0))
    keep = t.visible[i, k, locked[j]]
    i, k, j = i[keep], k[keep], j[keep]
    delta = np.full_like(b.pix, np.nan)
    delta[i, k, j] = b.pix[i, k, j] - t.uv[i, k, locked[j]]
    center = np.full_like(b.pix, np.nan)
    center[i, k, j] = b.pix[i, k, j] - t.centroid[i, k, locked[j]]
    return Match(raw, pairs, owners, votes, locked, margin, conflicts,
                 np.linalg.norm(delta, axis=-1), delta, np.linalg.norm(center, axis=-1))


@dataclass
class Position:
    direct: np.ndarray
    rigid: np.ndarray
    possible: np.ndarray
    translation: np.ndarray
    attitude: np.ndarray
    fit: dict


def position(t, b, match):
    n, m = b.tri.shape[:2]
    direct = np.full((n, m), np.nan)
    rigid = np.full_like(direct, np.nan)
    possible = np.zeros((n, m), bool)
    translation, attitude = np.full(n, np.nan), np.full(n, np.nan)
    j = np.flatnonzero(match.locked >= 0)
    h = match.locked[j]
    possible[:, j] = t.observable[:, h]
    u, v = b.transform[:3, :3], b.transform[:3, 3]
    for src, out in ((b.tri, direct), (b.rigid, rigid)):
        world = src[:, j] @ u.T + v
        out[:, j] = 1000 * np.linalg.norm(world - t.world[:, h], axis=-1)
    mapping, fit = procrustes(b.body[j], t.body[h], scale=1.)
    if mapping is not None:
        scale, q, d = mapping
        require(scale == 1., "不允许拟合尺度")
        use = b.solved
        # 真机体坐标为 Q 乘算法机体坐标再加 d。必须先把原点偏移转到世界系。
        r = u @ b.r[use] @ q.T
        p = b.t[use] @ u.T + v - r @ d
        translation[use] = 1000 * np.linalg.norm(p - t.t[use], axis=-1)
        attitude[use] = angle(r @ t.r[use].transpose(0, 2, 1))
    return Position(direct, rigid, possible, translation, attitude, fit)


def camera_errors(cal, rig):
    dc = 1000 * np.linalg.norm(cal.centers - rig.centers, axis=-1)
    dr = angle(cal.matrices[:, :, :3] @ rig.matrices[:, :, :3].transpose(0, 2, 1))
    dp = cal.params - rig.params
    by_name = {name: dict(center_mm=dc[k], rotation_deg=dr[k], focal_xy_px=dp[k, :2],
                          principal_xy_px=dp[k, 2:4], distortion=dp[k, 4:])
               for k, name in enumerate(cal.names)}
    a, b = np.triu_indices(len(cal.names), 1)
    def baselines(c):
        return np.linalg.norm(c.centers[a] - c.centers[b], axis=1)
    differences = 1000 * (baselines(cal) - baselines(rig))
    pairs = [dict(cameras=[cal.names[i], cal.names[j]], signed_error_mm=v)
             for i, j, v in zip(a, b, differences)]
    return dict(by_name=by_name, pairs=pairs, center_mm=stats(dc), rotation_deg=stats(dr),
                absolute_baseline_mm=stats(abs(differences)))


def events(match, selected):
    i, k, j = np.nonzero((match.owners >= 0) & selected[:, None, None])
    return switches(i, j, match.owners[i, k, j], np.ones(len(i), bool))
