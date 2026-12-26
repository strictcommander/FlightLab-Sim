"""只读几何核验。原始面索引、顶点、身份和深度一律不变。"""
import argparse
import csv
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone, timedelta

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _labels(n, i, j):
    graph = coo_matrix((np.ones(len(i), np.int32), (i, j)), shape=(n, n)).tocsr()
    return connected_components(graph, directed=False)


def _triangle_area(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    return .5*np.linalg.norm(np.cross(b-a, c-a), axis=1)


def _topology(v, f, area):
    """面片按公共边连通。顶点处另查三角扇，能识别仅以一个点接触的两片。"""
    nv, nf = len(v), len(f)
    a = f.ravel()
    b = np.roll(f, -1, axis=1).ravel()
    edge = np.minimum(a, b)*nv + np.maximum(a, b)
    order = np.argsort(edge, kind='stable')
    equal = edge[order[1:]] == edge[order[:-1]]
    left, right = order[:-1][equal], order[1:][equal]
    starts = np.r_[0, np.flatnonzero(~equal)+1]
    degree = np.diff(np.r_[starts, len(order)])
    first = order[starts]
    src, dst = a[first], b[first]
    size = np.linalg.norm(v[src]-v[dst], axis=1)
    ncomp, face_label = _labels(nf, left//3, right//3)
    mass = np.bincount(face_label, area, minlength=ncomp)
    rank = np.argsort(-mass, kind='stable')
    inverse = np.empty(ncomp, int)
    inverse[rank] = np.arange(ncomp)
    labels = inverse[face_label]
    edge_label = labels[first//3]
    total = float(area.sum())
    opening = degree == 1
    bad_edge = degree > 2
    two = starts[degree == 2]
    flipped = (a[order[two]] == a[order[two+1]])
    # 每个有向边的两个端点各有一个角索引。沿同一条边只连接相同顶点的角。
    here = np.arange(len(a))
    nxt = np.roll(here.reshape(-1, 3), -1, axis=1).ravel()
    lower, upper = np.where(a < b, here, nxt), np.where(a < b, nxt, here)
    fan_count, fan = _labels(len(a), np.r_[lower[left], upper[left]], np.r_[lower[right], upper[right]])
    first_corner = np.unique(fan, return_index=True)[1]
    if len(first_corner) != fan_count:
        raise ValueError('三角扇连通性计算失败')
    fans = np.bincount(a[first_corner], minlength=nv)
    border_vertices = np.r_[src[opening], dst[opening]]
    endpoint_count = np.bincount(border_vertices, minlength=nv)
    bad_vertex = (fans > 1) | ((endpoint_count != 0) & (endpoint_count != 2))
    bad_vertex[np.r_[src[bad_edge], dst[bad_edge]]] = True
    bad_vertex[f[area == 0].ravel()] = True
    border_count, loops = 0, 0
    if opening.any():
        points, pair = np.unique(border_vertices, return_inverse=True)
        border_count, border_labels = _labels(len(points), *pair.reshape(2, -1))
        loops = int((np.bincount(border_labels, endpoint_count[points] != 2) == 0).sum())
    used = np.unique(a)
    by_vertex = np.unique(labels.repeat(3)*nv+a)
    distinct = np.unique(np.sort(f, axis=1), axis=0)
    duplicates = nf-len(distinct)
    data = dict(
        faces=nf, vertices=nv, vertices_used=len(used), isolated_vertices=nv-len(used),
        components=int(ncomp), area_rel2=total, largest_component_share=float(mass.max()/total),
        largest_five_share=float(mass[rank[:5]].sum()/total), edges=len(degree),
        open_edges=int(opening.sum()), open_length_rel=float(size[opening].sum()),
        boundary_components=int(border_count), closed_boundary_loops=loops,
        boundary_branches=int(border_count-loops), nonmanifold_edges=int(bad_edge.sum()),
        nonmanifold_vertices=int(bad_vertex.sum()), multiple_fans=int((fans > 1).sum()),
        inconsistent_orientation_edges=int(flipped.sum()), zero_area_faces=int((area == 0).sum()),
        duplicate_faces=int(duplicates), euler_characteristic=int(len(used)-len(degree)+nf),
        closed_oriented_manifold=bool(not (opening.any() or bad_edge.any() or bad_vertex.any()
                                          or flipped.any() or duplicates)))
    def counts(array):
        return np.bincount(array, minlength=ncomp)
    per = dict(
        faces=counts(labels), vertices=counts(by_vertex//nv), area_rel2=mass[rank],
        area_share=mass[rank]/total, cumulative_share=np.cumsum(mass[rank])/total,
        open_edges=counts(edge_label[opening]),
        open_length_rel=np.bincount(edge_label[opening], size[opening], minlength=ncomp),
        nonmanifold_edges=counts(edge_label[bad_edge]),
        nonmanifold_vertices=counts((by_vertex//nv)[bad_vertex[by_vertex % nv]]),
        inconsistent_orientation_edges=counts(labels[order[two[flipped]]//3]))
    return data, labels, per


def _support(area, faces, present):
    """三角面按有证据的角点数量分组，双重报告面积和个数。"""
    hits = present[faces].sum(1)
    amount = np.bincount(hits, area, minlength=4)
    total = area.sum()
    result = dict(vertices=int(present.sum()), faces_by_corners=np.bincount(hits, minlength=4).tolist(),
                  area_by_corners_rel2=amount.tolist(), share_by_corners=(amount/total).tolist(),
                  all_three_share=float(amount[3]/total), any_share=float(amount[1:].sum()/total),
                  barycentric_vertex_share=float(np.dot(amount, np.arange(4))/(3.*total)))
    return result, hits


def _subdivide(t):
    """仅为面积积分细分参数域，不产生新网格或新测量。"""
    a, b, c = t.transpose(1, 0, 2)
    ab, bc, ca = .5*(a+b), .5*(b+c), .5*(c+a)
    return np.stack([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca], axis=1).reshape(-1, 3, 3)


def _coverage(triangles, cloud, radii, max_level=5):
    """测算原包络到实际测深样点集的距离覆盖，并给出可验证的面积上下界。

    一个球包含三角形所有角点时必包含整面。到点集距离满足 1-Lipschitz，
    故中心距离减去最远角点半径超过阈值时，整个小面都在覆盖区外。
    """
    n = len(triangles)
    lower, upper = np.zeros((2, len(radii), n))
    if not len(cloud):
        return lower, upper
    tree = cKDTree(cloud)
    for k, radius in enumerate(radii):
        upper[k] = 1.
        for start in range(0, n, 4096):
            part = triangles[start:start+4096]
            origin = np.arange(start, start+len(part))
            for level in range(max_level+1):
                center = part.mean(axis=1)
                d, nearest = tree.query(center)
                d2 = np.sum((part-cloud[nearest, None])**2, axis=2)
                inside = np.max(d2, axis=1) <= radius**2
                r = np.sqrt(np.max(np.sum((part-center[:, None])**2, axis=2), axis=1))
                outside = d-r > radius
                weight = 4.**(-level)
                np.add.at(lower[k], origin[inside], weight)
                np.add.at(upper[k], origin[outside], -weight)
                unresolved = ~(inside | outside)
                if level == max_level or not unresolved.any():
                    break
                part = _subdivide(part[unresolved])
                origin = np.repeat(origin[unresolved], 4)
    if (lower > upper).any() or (np.diff(lower, axis=0) < 0).any() or (np.diff(upper, axis=0) < 0).any():
        raise ValueError('覆盖面积界不一致')
    return lower, upper


def _closest_squared(x, tri):
    """对每个三角形分别检查三条边和面内垂足，退化面也保留。"""
    a, b, c = tri.transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    n2 = np.sum(normal*normal, axis=1)
    u = np.sum(np.cross(x-a, c-a)*normal, axis=1)
    v = np.sum(np.cross(b-a, x-a)*normal, axis=1)
    proj = (n2 > 0) & (u >= 0) & (v >= 0) & (u+v <= n2)
    d2 = np.divide(np.sum((x-a)*normal, axis=1)**2, n2, out=np.full(len(tri), np.inf), where=proj)
    for p, q in ((a, b), (b, c), (c, a)):
        edge = q-p
        width = np.sum(edge*edge, axis=1)
        t = np.divide(np.sum((x-p)*edge, axis=1), width, out=np.zeros(len(tri)), where=width > 0)
        residual = (x-p)-np.clip(t, 0., 1.)[:, None]*edge
        d2 = np.minimum(d2, np.sum(residual*residual, axis=1))
    return d2


def _nearest_mesh(xyz, triangles, available):
    """先用三角形中心的包围球界排除不可能更近的面，再求精确点面距离。"""
    ids = np.flatnonzero(available)
    near = np.full(len(xyz), -1, int)
    dist = np.full(len(xyz), np.nan)
    if len(ids):
        t = triangles[ids]
        center = t.mean(axis=1)
        radius = np.sqrt(np.sum((t-center[:, None])**2, axis=2).max())
        tree = cKDTree(center)
        bound = tree.query(xyz)[0] + radius
        for i, x in enumerate(xyz):
            candidates = tree.query_ball_point(x, np.nextafter(bound[i], np.inf))
            d2 = _closest_squared(x, t[candidates])
            j = int(np.argmin(d2))
            near[i] = ids[candidates[j]]
            dist[i] = np.sqrt(d2[j])
    return near, dist


def _stats(x):
    finite = np.isfinite(x)
    if not finite.any():
        return None
    q = np.percentile(x[finite], [5, 50, 95, 100])
    return dict(n=int(finite.sum()), p05=float(q[0]), median=float(q[1]), p95=float(q[2]), maximum=float(q[3]))


def _write_table(path, columns):
    with path.open('x', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for row in zip(*columns.values(), strict=True):
            writer.writerow('' if isinstance(x, (float, np.floating)) and not np.isfinite(x) else x for x in row)


def _identities(directory):
    with np.load(directory/'identity.npz', allow_pickle=False) as ident:
        confirmed = ident['confirmed']
        repeatable = ident['repeatable']
    with (directory/'points_3d.csv').open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    ids = np.asarray([int(r['id']) for r in rows])
    if (confirmed.shape != (len(rows),) or repeatable.shape != confirmed.shape
            or not np.array_equal(np.sort(ids), np.arange(len(rows)))):
        raise ValueError('身份表行号与点编号无法对应')
    xyz = np.array([[float(r[k]) for k in ('x_rel', 'y_rel', 'z_rel')] for r in rows], float).reshape(-1, 3)
    if not np.isfinite(xyz).all():
        raise ValueError('坐标存在非有限值，将无法对全部黑点执行等价核验')
    return ids, xyz, confirmed[ids], repeatable[ids], [r['status'] for r in rows]


def _point_report(info, measured, sigma, valid, pitch, triangles, facesets, labels):
    ids, xyz, confirmed, repeatable, status = info
    columns = dict(id=ids, x_rel=xyz[:, 0], y_rel=xyz[:, 1], z_rel=xyz[:, 2],
                   confirmed=confirmed, repeatable=repeatable, original_status=status)
    support = np.flatnonzero(valid)
    if len(support):
        dist, index = cKDTree(measured[support]).query(xyz)
        nearest = support[index]
        uncertainty = sigma[nearest]
    else:
        dist = np.full(len(ids), np.nan)
        nearest = np.full(len(ids), -1)
        uncertainty = np.full(len(ids), np.nan)
    columns.update(depth_vertex=nearest, sample_dist_rel=dist, sample_dist_cells=dist/pitch,
                   sample_conditional_sigma_rel=uncertainty)
    ranges = {'half_cell': .5, 'one_cell': 1., 'cell_diagonal': np.sqrt(3)}
    for name, ratio in ranges.items():
        columns['sample_within_'+name] = dist <= ratio*pitch
    columns['sample_status'] = np.where(~np.isfinite(dist), 'no_samples',
                                        np.where(dist <= np.sqrt(3)*pitch, 'sample_nearby', 'unknown_locally'))
    distances = {'sample': dist}
    for key, use in facesets.items():
        near, distance = _nearest_mesh(xyz, triangles, use)
        columns[key+'_face'] = near
        columns[key+'_component'] = np.where(near >= 0, labels[near], -1)
        columns[key+'_dist_rel'] = distance
        distances[key] = distance
    report = {}
    for name, subset in (('all', np.ones(len(ids), bool)), ('confirmed', confirmed),
                         ('repeatable', repeatable), ('not_confirmed', ~confirmed)):
        entry = dict(points=int(subset.sum()))
        for k, distance in distances.items():
            d = distance[subset]
            entry[k] = dict(distance_rel=_stats(d), distance_cells=_stats(d/pitch),
                            unavailable=int((~np.isfinite(d)).sum()),
                            within={tag: int((d <= r*pitch).sum()) for tag, r in ranges.items()})
        entry['unknown_local_sample'] = int(np.count_nonzero(subset & (columns['sample_status'] != 'sample_nearby')))
        report[name] = entry
    return report, columns


def audit(surface_dir, depth_dir, identity_dir, output):
    """核验指定的一批原始文件，不搜索或复用外部结果。"""
    start = time.perf_counter()
    surface_dir, depth_dir, identity_dir, out = map(Path, (surface_dir, depth_dir, identity_dir, output))
    names = ['geometry_audit.json', 'geometry_components.csv', 'geometry_points.csv', 'geometry_faces.npz']
    if any((out/file).exists() for file in names):
        raise FileExistsError('几何核验结果已存在，拒绝覆盖')
    info = _identities(identity_dir)
    with np.load(surface_dir/'mesh.npz', allow_pickle=False) as m:
        v, envelope = np.asarray(m['vertices'], float), np.asarray(m['envelope_vertices'], float)
        f = m['faces'].astype(np.int64)
        local, bracket = m['stereo_supported'], m['same_view_bracketed']
    with np.load(surface_dir/'surface_evidence.npz', allow_pickle=False) as e:
        pitch = float(e['grid_pitch'])
        front, keys = e['front_views'], e['view_names']
        if not np.array_equal(e['boundary_views'] > 0, bracket):
            raise ValueError('同一视图的边界证据不一致')
        state = e['grid_state']
        grid = dict(shape=list(state.shape), exterior=int((state == -1).sum()),
                    unknown=int((state == 0).sum()), interior=int((state == 1).sum()))
        del state
    with np.load(depth_dir/'stereo_depth.npz', allow_pickle=False) as d:
        sample, valid = d['sampled'], d['valid']
        measured, sigma, used = d['xyz'], d['sigma'], d['views']
        shift = d['shift']
        if pitch != float(d['pitch']) or not np.array_equal(keys, d['view_names']):
            raise ValueError('网格格距或相机视图清单与深度结果不一致')
    if (not np.isfinite(pitch) or pitch <= 0 or v.shape != envelope.shape or v.shape != (len(v), 3)
            or not np.isfinite(v).all() or not np.isfinite(envelope).all()
            or not len(f) or f.shape != (len(f), 3) or f.min() < 0 or f.max() >= len(v)):
        raise ValueError('网格几何或三角面索引无效')
    if (not all(x.shape == (len(v),) for x in (sample, valid, sigma, shift, local, bracket, front))
            or measured.shape != v.shape or len(used) != len(v)
            or not all(x.dtype.kind == 'b' for x in (sample, valid, local, bracket))):
        raise ValueError('逐点证据与网格不等长或类型不符')
    if (np.any(valid & ~sample) or not np.isfinite(measured[valid]).all()
            or not np.all(np.isfinite(sigma[valid]) & (sigma[valid] > 0))
            or not np.isnan(measured[~valid]).all() or not np.isnan(sigma[~valid]).all()
            or not np.allclose(np.linalg.norm(measured[valid]-envelope[valid], axis=1),
                               abs(shift[valid]), rtol=1e-9, atol=1e-9*pitch)):
        raise ValueError('实测位移、测深状态与包络无法逐项对应')
    for row in used[valid]:
        chosen = row[row >= 0]
        if len(chosen) < 4 or len(chosen) % 2 or chosen.max() >= len(keys) or len(set(chosen)) != len(chosen):
            raise ValueError('独立观察对的视图索引不符合要求')
    area, basearea = _triangle_area(v, f), _triangle_area(envelope, f)
    if min(area.sum(), basearea.sum()) <= 0:
        raise ValueError('没有可核算的正面积表面')
    topology, labels, per = _topology(v, f, area)
    envelope_area = float(basearea.sum())
    component_area = np.bincount(labels, basearea)
    per['envelope_area_rel2'] = component_area
    evidence, hits = {}, {}
    def weighted(values):
        return np.bincount(labels, basearea*values)
    for key, supported in (('potential_front', front > 0), ('same_view_boundary', bracket),
                           ('initial_stereo', local), ('multibaseline_depth', valid)):
        evidence[key], hits[key] = _support(basearea, f, supported)
        per[key+'_all_rel2'] = weighted(hits[key] == 3)
        per[key+'_any_rel2'] = weighted(hits[key] > 0)
    touched = per['multibaseline_depth_any_rel2'] > 0
    all_three = per['multibaseline_depth_all_rel2'] > 0
    coverage = dict(components_with_samples=int(touched.sum()),
                    components_with_full_corner_face=int(all_three.sum()),
                    area_share_of_components_without_samples=float(component_area[~touched].sum()/envelope_area))
    radii = np.array([.5, 1., np.sqrt(3.)])
    lower, upper = _coverage(envelope[f], measured[valid], pitch*radii)
    coverage['proximity'] = []
    for j, tag in enumerate(('half_cell', 'one_cell', 'cell_diagonal')):
        lo, hi = weighted(lower[j]), weighted(upper[j])
        per[tag+'_lower_rel2'], per[tag+'_upper_rel2'] = lo, hi
        coverage['proximity'].append(dict(band=tag, radius_cells=float(radii[j]), radius_rel=float(pitch*radii[j]),
                                          area_bounds_rel2=[float(lo.sum()), float(hi.sum())],
                                          share_bounds=[float(lo.sum()/envelope_area), float(hi.sum()/envelope_area)]))
    facesets = {'mesh': np.ones(len(f), bool), 'bracketed': hits['same_view_boundary'] == 3,
                'initial_stereo': hits['initial_stereo'] == 3, 'depth_anchors': hits['multibaseline_depth'] == 3}
    point_report, columns = _point_report(info, measured, sigma, valid, pitch, v[f], facesets, labels)
    out.mkdir(parents=True, exist_ok=True)
    _write_table(out/names[1], dict(component=np.arange(len(component_area)), **per))
    _write_table(out/names[2], columns)
    with (out/names[3]).open('xb') as file:
        np.savez_compressed(file, component=labels, area_rel2=area, envelope_area_rel2=basearea,
                            support_lower=lower, support_upper=upper, radius_cells=radii, **hits)
    report = dict(
        time_beijing=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        sources=dict(surface=str(surface_dir), depth=str(depth_dir), identity=str(identity_dir)),
        grid_pitch_rel=pitch, grid=grid, envelope_area_rel2=envelope_area, topology=topology,
        evidence=evidence, spatial_support=coverage, measured_vertices=int(valid.sum()),
        sampled_vertices=int(sample.sum()), conditional_sigma_rel=_stats(sigma[valid]),
        shift_rel=_stats(shift[valid]), points=point_report, elapsed_seconds=time.perf_counter()-start,
        notes=[
            '面积为输入相对单位的平方。连通片按共享边定义，按交付网格面积降序编号，从 0 开始。点接触不合并面片。',
            '拓扑使用原交付网格。面积证据和空间覆盖的分母使用原轮廓包络，不把封闭性或包络当实物精度。',
            '边界证据逐顶点核算，每个顶点至少在某一张图内有前景和背景夹界，不要求三个顶点来自同一相机。',
            'potential_front 只描述朝向及前景条件。角点支持面积和重心分摊面积仅是取样位置的代理量，未实测三角形内部。',
            '独立测深使用同批训练影像和已解姿态，视图对不共享图像。相机、轮廓和黑点可能共享误差，未建立外部真值。',
            '距离覆盖界使用实际测深坐标周围等半径球与原包络相交的面积。最多细分五次用于积分，不写入任何几何修补。',
            'sample 是到离散测深样点的最近距离。bracketed、initial_stereo、depth_anchors 是到三个角点都有对应证据的原网格面的距离，不连接新点。',
            '格距和体对角线只定义空间邻域，不能视为精度阈值。unknown_locally 表示该邻域缺测，不能据此判定黑点偏离真实表面。',
            '黑点全部保留。分组可重叠。测深误差按给定姿态条件估计，不能把散点距离当成实物表面偏差或测量误差。'])
    with (out/names[0]).open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('surface', type=Path)
    parser.add_argument('depth', type=Path)
    parser.add_argument('identity', type=Path)
    args = parser.parse_args()
    result = audit(args.surface, args.depth, args.identity, Path(os.environ.get('OUTPUT', '/out')))
    print('网格', json.dumps(result['topology'], ensure_ascii=False))
    print('测深', result['measured_vertices'], '有实测角点的连通片', result['spatial_support']['components_with_samples'])
    for item in result['spatial_support']['proximity']:
        print(item['band'], item['share_bounds'])
    for key in ('all', 'confirmed', 'repeatable'):
        data = result['points'][key]
        print(key, data['points'], '测深邻域覆盖', data['sample']['within'], '测深邻域未知', data['unknown_local_sample'])
    print('核验秒数', round(result['elapsed_seconds'], 3))
