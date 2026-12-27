"""四表归档的逐帧核查。只读既有解，所有输出进入一个不存在的新目录。

用法：python frame_evidence.py <归档目录> <新输出目录>
"""
import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np


_EPS = np.finfo(np.float64).eps
_POSE = 'tx_rel ty_rel tz_rel qx qy qz qw'
_TRAJECTORY = 'index frame time_s state '+_POSE+' obs median_px rms_px maximum_px'
_POINTS = 'id x_rel y_rel z_rel obs times repeat_cameras track_consistent track_and_envelope'
_MEASURE = 'index frame camera id detection u_px v_px err_px confirmed track_consistent'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def records(folder, name, fields):
    with (folder/name).open('r', encoding='utf-8-sig', newline='') as fp:
        reader = csv.reader(fp, strict=True)
        header = next(reader, None)
        check(header and len(set(header)) == len(header), name+' 表头缺失或重复')
        active = fields.split()
        check(set(active).issubset(header), name+' 缺列 '+str(sorted(set(active)-set(header))))
        cols = [header.index(key) for key in active]
        for row in reader:
            check(len(row) == len(header), f'{name} 第 {reader.line_num} 行列数不一致')
            yield tuple(row[i] for i in cols)


def read_rig(folder):
    d = json.loads((folder/'cameras.json').read_text(encoding='utf-8-sig'))
    expected = dict(axes='x right, y down, z forward', pixels='top-left center (0,0)',
                    world='X_camera = R @ X_world + t', body='X_world = R_body @ X_body + t_body',
                    unit='relative', time_unit='second', quaternion='x y z w')
    for k, v in expected.items():
        check(d[k] == v, '不支持的相机坐标或单位字段 '+k)
    cams = d['cameras']
    names = [v['id'] for v in cams]
    check(len(cams) >= 2 and all(isinstance(s, str) and s for s in names)
          and len(set(names)) == len(names), '标定相机须至少两台且标识不重复')
    rig = dict(names=names, origin=int(d['origin_frame']))
    for key, shape in [('K',(3,3)), ('R',(3,3)), ('t',(3,)), ('center',(3,)), ('dist',(5,))]:
        array = np.array([v[key] for v in cams], dtype=float)
        check(array.shape == (len(cams), *shape) and np.isfinite(array).all(), '无效相机字段 '+key)
        rig[key] = array
    K, R, C = rig['K'], rig['R'], rig['center']
    check((K[:, [0, 1], [0, 1]] > 0).all() and not K[:, [0,1], [1,0]].any()
          and (K[:, 2] == [0, 0, 1]).all(), '需要无斜切的针孔内参')
    # 这里只检查归档内部的数值一致性，不用于筛除像点。
    check(np.allclose(R.transpose(0,2,1)@R, np.eye(3), atol=1e-10, rtol=1e-10)
          and (np.linalg.det(R) > 0).all(), '相机旋转不满足右手正交约束')
    check(np.allclose(C, -np.einsum('nji,nj->ni', R, rig['t']), atol=1e-10, rtol=1e-10),
          '光心与外参不一致')
    i, j = map(int, d['baseline_pair'])
    check(0 <= i < len(cams) and 0 <= j < len(cams) and i != j and float(d['baseline_length']) > 0
          and np.isclose(np.linalg.norm(C[i]-C[j]), float(d['baseline_length']), rtol=1e-10, atol=0),
          '标定基线不一致')
    return rig


def read_archive(folder):
    rig = read_rig(folder)
    p = sorted(records(folder, 'points_3d.csv', _POINTS), key=lambda r:int(r[0]))
    f = list(records(folder, 'trajectory.csv', _TRAJECTORY))
    check(p and f, '点表或轨迹表为空')
    ids = [int(r[0]) for r in p]
    lookup = {j:k for k,j in enumerate(ids)}
    check(ids[0] >= 0 and len(lookup) == len(ids), '点号重复或为负')
    model = np.array([r[1:4] for r in p], float)
    counts = np.array([r[4:7] for r in p], np.int64)
    flags = np.array([r[7:9] for r in p], np.int64)
    check(np.isfinite(model).all() and (counts >= 0).all(), '点坐标或覆盖计数无效')
    check(np.isin(flags, [0, 1]).all() and (flags[:, 1] <= flags[:, 0]).all(), '点身份字段矛盾')
    frames = np.array([r[1] for r in f], np.int64)
    times = np.array([r[2] for r in f], float)
    states = [r[3] for r in f]
    check([int(r[0]) for r in f] == list(range(len(f))), '轨迹索引必须从零起连续且有序')
    check((np.diff(frames) > 0).all() and np.isfinite(times).all()
          and (np.diff(times) > 0).all(), '原始帧号及参考时间须严格递增')
    check((frames >= 0).all() and max(int(frames[-1]), ids[-1]) < 2**53, '帧号或点号超出网页精确整数范围')
    pose = np.full((len(f), 7), np.nan)
    obs = np.array([r[11] for r in f], np.int64)
    check((obs >= 0).all(), '出现负观测数')
    solved = np.array([s == 'solved' for s in states])
    for i, r in enumerate(f):
        if solved[i]:
            pose[i] = r[4:11]
        else:
            check(states[i] in ('reserved', 'unobserved') and not any(r[4:11]) and obs[i] == 0,
                  '无解帧的状态、位姿或观测数不一致，索引 '+str(i))
        if not obs[i]:
            check(not any(r[12:15]), '零观测帧含有残差统计')
    check(np.isfinite(pose[solved]).all() and
          np.allclose(np.linalg.norm(pose[solved, 3:], axis=1), 1., rtol=0., atol=1e-10),
          '已解位姿缺项或四元数未归一')
    check(rig['origin'] in frames[solved], '参考帧没有有效位姿')
    n = sum(map(int, obs))
    camera_n = len(rig['names'])
    check(n == sum(map(int, counts[:, 0])) and n <= len(p)*len(f)*camera_n,
          '轨迹与点表观测分母不一致或超出容量')
    check(max(n, camera_n, len(p)) < 2**32, '表格超出离线索引容量')
    rows = np.empty((n, 4), np.int64)
    uv = np.empty((n, 2))
    error = np.empty(n)
    actual = 0
    for r in records(folder, 'measurements.csv', _MEASURE):
        i, frame, c, j, k = map(int, r[:5])
        check(actual < n and 0 <= i < len(f) and frames[i] == frame and solved[i]
              and 0 <= c < camera_n and j in lookup and k >= 0,
              '观测行的时刻、相机、点号或检测号不匹配，数据行 '+str(actual+1))
        l = lookup[j]
        check(int(r[8]) == flags[l,1] and int(r[9]) == flags[l,0], '观测和点表的身份字段不一致')
        rows[actual] = i, l, c, k
        uv[actual], error[actual] = r[5:7], r[7]
        actual += 1
    check(actual == n and np.isfinite(uv).all() and np.isfinite(error).all()
          and (error >= 0).all(), '观测总数、像点或重投影误差无效')
    # 同帧同机的检测不能被多个身份重复占用。所有检查均在交会之前完成。
    i, j, c, k = rows.T
    ordered = rows[np.lexsort((k, c, i))][:, [0, 2, 3]]
    check(not np.all(ordered[1:] == ordered[:-1], axis=1).any(), '重复使用同一原图检测')
    order = np.lexsort((c, j, i))
    rows, uv, error = rows[order], uv[order], error[order]
    check(not np.all(rows[1:, :3] == rows[:-1, :3], axis=1).any(), '同帧同号在同相机重复记录')
    i, j, c, _ = rows.T
    start = np.searchsorted(i, np.arange(len(f)+1))
    check(np.array_equal(np.diff(start), obs), '逐帧观测总数不一致')
    for k in np.flatnonzero(obs):
        e = error[start[k]:start[k+1]]
        reported = np.asarray(f[k][12:15], float)
        computed = [np.median(e), np.sqrt(np.mean(e**2)), e.max()]
        check(np.allclose(reported, computed, atol=0., rtol=1e-11), '归档误差统计不一致，索引 '+str(k))
    # 按原始帧号及点号唯一分组。即使整帧无交会也保留该行。
    offsets = np.flatnonzero(np.r_[True, np.any(rows[1:, :2] != rows[:-1, :2], axis=1)]) if n else np.empty(0,int)
    point_cam = np.zeros((len(p), camera_n), np.int64)
    np.add.at(point_cam, (j, c), 1)
    per_point = np.stack((point_cam.sum(1), np.bincount(j[offsets], minlength=len(p)),
                          (point_cam >= 2).sum(1)), 1)
    check(np.array_equal(counts, per_point), '点号的观测数、时刻数或重复机位数不一致')
    cam_count = np.zeros((len(f), camera_n), np.int64)
    np.add.at(cam_count, (i, c), 1)
    check(np.array_equal(cam_count.sum(1), obs), '相机覆盖分母不一致')
    return dict(rig=rig, ids=ids, model=model, flags=flags, frames=frames, times=times,
                states=states, solved=solved, pose=pose, obs=obs, cam_count=cam_count,
                rows=rows, uv=uv, groups=np.r_[offsets, n], group_f=i[offsets], group_p=j[offsets])


def brown(x, d, jac=False):
    """五参数 Brown 畸变，顺序 k1、k2、p1、p2、k3。"""
    u, v = x.T
    a, b, c, e, f = d.T
    r = u*u+v*v
    scale = 1+r*(a+r*(b+r*f))
    y = np.column_stack((u*scale+2*c*u*v+e*(r+2*u*u), v*scale+c*(r+2*v*v)+2*e*u*v))
    if not jac:
        return y
    grad = 2*(a+2*b*r+3*f*r*r)
    return y, scale+grad*u*u+2*c*v+6*e*u, grad*u*v+2*c*u+2*e*v, scale+grad*v*v+6*c*v+2*e*u


def bearings(rig, camera, uv):
    k, d = rig['K'][camera], rig['dist'][camera]
    target = (uv-k[:, :2, 2])/k[:, (0,1), (0,1)]
    x = target.copy()
    for _ in range(32):
        y, a, b, c = brown(x, d, True)
        det = a*c-b*b
        check(np.isfinite(y).all() and (a > 0).all() and (det > 0).all(), '像点位于畸变折叠域')
        err = y-target
        if (abs(err) <= 128*_EPS*np.maximum(1., abs(target))).all():
            break
        x -= np.column_stack((c*err[:,0]-b*err[:,1], a*err[:,1]-b*err[:,0]))/det[:,None]
    else:
        raise ValueError('畸变反解未达到浮点精度')
    ray = np.einsum('ni,nij->nj', np.column_stack((x, np.ones(len(x)))), rig['R'][camera])
    return ray/np.linalg.norm(ray, axis=1)[:, None]


def intersect(rig, camera, uv, offsets):
    """每组仅使用其外参、内参及本帧同号像点，最小化至全部实测射线的垂距平方和。

    直接分解堆叠的正交投影矩阵，不对法方程求逆。退化和非正深度均单列。
    """
    size = np.diff(offsets)
    xyz = np.full((len(size),3), np.nan)
    status = np.ones(len(size), np.uint8)  # 1 单机，2 秩不足，3 非正深度，4 全部机位正深度
    bad_rays = np.zeros(len(size), int)
    condition = np.full(len(size), np.nan)
    reprojection = np.full(len(size), np.nan)
    rays = bearings(rig, camera, uv)
    for m in np.unique(size[size >= 2]):
        subset = np.flatnonzero(size == m)
        for first in range(0, len(subset), 8192):
            group = subset[first:first+8192]
            index = offsets[group, None]+np.arange(m)
            c = camera[index]
            u = rays[index]
            P = np.eye(3)-u[..., :, None]*u[..., None, :]
            A = P.reshape(len(group), 3*m, 3)
            centers = rig['center'][c]
            # 以第一条射线光心为局部原点，减小大平移带来的消减误差。
            disp = centers-centers[:, :1]
            b = np.einsum('nmij,nmj->nmi', P, disp).reshape(len(group), 3*m)
            left, s, right = np.linalg.svd(A, full_matrices=False)
            condition[group] = s[:, 2]/s[:, 0]
            # 与 NumPy 默认的数值矩阵秩一致。未设置几何角度或残差门限。
            good = s[:, 2] > _EPS*max(A.shape[1:])*s[:, 0]
            # 旋转共心机位即使像点含噪也没有基线，不能由此得到深度。
            good &= (disp != 0).any(axis=(1, 2))
            status[group] = 2
            if not good.any():
                continue
            z = np.einsum('nij,ni->nj', left[good], b[good])/s[good]
            X = centers[good, 0]+np.einsum('nji,nj->ni', right[good], z)
            check(np.isfinite(X).all(), '交会发生数值溢出')
            cg = c[good]
            y = np.einsum('nmij,nj->nmi', rig['R'][cg], X)+rig['t'][cg]
            bad = (y[:, :, 2] <= 0).sum(1)
            hit = group[good]
            status[hit], bad_rays[hit] = 3, bad
            positive = bad == 0
            if not positive.any():
                continue
            dest = hit[positive]
            status[dest], xyz[dest] = 4, X[positive]
            raw = index[good][positive].ravel()
            value = y[positive].reshape(-1, 3)
            cc = camera[raw]
            K = rig['K'][cc]
            pred = brown(value[:, :2]/value[:, 2:], rig['dist'][cc])
            delta = pred*K[:, (0,1), (0,1)]+K[:, :2, 2]-uv[raw]
            reprojection[dest] = np.sum((delta*delta).reshape(len(dest), -1), axis=1)
    check(np.isfinite(reprojection[status == 4]).all(), '回投误差无效')
    return dict(xyz=xyz, status=status, bad_rays=bad_rays, condition=condition, sse=reprojection)


def rotate(q, xyz):
    """xyzw 单位四元数作用在机体系点上。"""
    u = np.cross(q[:3], xyz)
    return xyz+2*(q[3]*u+np.cross(q[:3], u))


def changes(d):
    pose, solved = d['pose'], d['solved']
    n = len(solved)
    continuous = solved[1:] & solved[:-1] & (np.diff(d['frames']) == 1)
    current = np.flatnonzero(continuous)+1
    q = pose[:, 3:].copy()
    q[solved] /= np.linalg.norm(q[solved], axis=1)[:, None]
    a, b = q[current-1], q[current].copy()
    b[(a*b).sum(1) < 0] *= -1
    angle = np.full(n, np.nan)
    shift = np.full(n, np.nan)
    # 四元数的正负号表示相同旋转。半角弦长公式在接近零时仍保有分辨率。
    angle[current] = np.degrees(4*np.arctan2(np.linalg.norm(a-b, axis=1), np.linalg.norm(a+b, axis=1)))
    shift[current] = np.linalg.norm(pose[current, :3]-pose[current-1, :3], axis=1)
    return q, angle, shift


def value(x):
    return float(x) if np.isfinite(x) else None


def analyze(d):
    m = intersect(d['rig'], d['rows'][:,2], d['uv'], d['groups'])
    q, angle, shift = changes(d)
    n, cameras = d['cam_count'].shape
    p = len(d['ids'])
    solved = d['solved']
    start = np.searchsorted(d['group_f'], np.arange(n+1))
    count = np.zeros((n, 5), np.int64)
    np.add.at(count, (d['group_f'], m['status']), 1)
    direct = count[:, 4]
    covered = (d['cam_count'] > 0).sum(1)
    active = count.sum(1)
    sizes = np.diff(d['groups'])
    check(np.all((active <= p) & (active <= d['obs'])) and int(active.sum()) == len(sizes),
          '逐帧点号覆盖不一致')
    check(np.array_equal(np.bincount(d['group_f'], weights=sizes, minlength=n), d['obs']),
          '同号分组分母不一致')
    check(np.array_equal(count[:, 2:].sum(1),
                         np.bincount(d['group_f'][sizes >= 2], minlength=n)), '多机组未完整分类')
    rank = np.zeros(n, int)
    ratio = np.full(n, np.nan)
    rows = []
    def peak(x):
        if not np.isfinite(x).any():
            return None
        k = int(np.nanargmax(x))
        return dict(index=k, from_frame=int(d['frames'][k-1]), frame=int(d['frames'][k]),
                    value=float(x[k]), dt_s=float(d['times'][k]-d['times'][k-1]))
    largest_rotation, largest_shift = peak(angle), peak(shift)
    for i in range(n):
        cut = slice(start[i], start[i+1])
        k = d['group_p'][cut]
        st = m['status'][cut]
        good = st == 4
        X, j = m['xyz'][cut][good], k[good]
        rms, separation, worst = None, None, None
        valid_observations = int(sizes[cut][good].sum())
        if len(X):
            # 从首点作差再去中心，避免大世界坐标掩盖极小的相对尺度。
            centered = X-X[:1]
            centered -= centered.mean(0)
            s = np.linalg.svd(centered, compute_uv=False)
            rank[i] = np.count_nonzero(s > _EPS*max(centered.shape)*s[0])
            if len(s) > 1 and s[0] > 0:
                ratio[i] = s[1]/s[0]
            rms = float(np.sqrt(m['sse'][cut][good].sum()/valid_observations))
            model = rotate(q[i], d['model'][j])+d['pose'][i, :3]
            delta = np.linalg.norm(X-model, axis=1)
            separation = float(np.sqrt(np.mean(delta**2)))
            worst = float(delta.max())
        def ids_for(status):
            return '|'.join(str(d['ids'][l]) for l in k[st == status])
        dt = float(d['times'][i]-d['times'][i-1]) if np.isfinite(angle[i]) else None
        row = dict(index=i, frame=int(d['frames'][i]), time_s=float(d['times'][i]), state=d['states'][i],
                   **dict(zip(_POSE.split(), map(value, d['pose'][i]))),
                   obs=int(d['obs'][i]), cameras_with_rows=int(covered[i]), cameras_without_rows=int(cameras-covered[i]),
                   # 四表中没有逐机的曝光清单，所有机位的实际曝光状态都不可确知。
                   exposure_metadata_missing=cameras, **{f'cam_{c}_obs':int(v) for c,v in enumerate(d['cam_count'][i])},
                   total_ids=p, observed_ids=int(active[i]), unseen_ids=int(p-active[i]),
                   single_ids=int(count[i,1]), multi_ids=int(active[i]-count[i,1]),
                   degenerate_ids=int(count[i,2]), nonpositive_ids=int(count[i,3]),
                   nonpositive_rays=int(m['bad_rays'][cut].sum()), direct_ids=len(X),
                   direct_observations=valid_observations, direct_track_consistent=int(d['flags'][j,0].sum()),
                   direct_ratio=len(X)/p, direct_rank=int(rank[i]), second_over_first=value(ratio[i]),
                   three_noncollinear=int(len(X)>=3 and rank[i]>=2),
                   min_ray_s3_s1=float(m['condition'][cut][st>1].min()) if np.any(st>1) else None,
                   direct_rms_px=rms, direct_vs_pose_rms_rel=separation, direct_vs_pose_max_rel=worst,
                   previous_frame=int(d['frames'][i-1]) if dt is not None else None, dt_s=dt,
                   translation_step_rel=value(shift[i]), rotation_step_deg=value(angle[i]),
                   is_maximum_rotation=int(largest_rotation is not None and i == largest_rotation['index']),
                   is_maximum_translation=int(largest_shift is not None and i == largest_shift['index']),
                   single_list=ids_for(1), degenerate_list=ids_for(2), nonpositive_list=ids_for(3), direct_list=ids_for(4))
        rows.append(row)
    three = (direct >= 3) & (rank >= 2)
    no_direct = direct == 0
    insufficient = (direct > 0) & ~three
    check(int(three.sum()+no_direct.sum()+insufficient.sum()) == n, '帧状态总数不符')
    check(sum(r['direct_observations'] for r in rows) == int(sizes[m['status']==4].sum()),
          '直接交会的观测分母不一致')
    camera_stats = []
    for c, name in enumerate(d['rig']['names']):
        col = d['cam_count'][:, c]
        camera_stats.append(dict(index=c, name=name, total_frames=n, frames_with_rows=int((col>0).sum()),
                                 frames_without_rows=int((col==0).sum()), measurements=int(col.sum())))
    def grouped(mask):
        return dict(frames=int(mask.sum()), without_measurements=int((mask & (covered == 0)).sum()),
                    single_camera=int((mask & (covered == 1)).sum()), multiple_cameras=int((mask & (covered >= 2)).sum()),
                    no_direct=int((mask & no_direct).sum()), direct_but_insufficient=int((mask & insufficient).sum()),
                    three_noncollinear=int((mask & three).sum()), without_three=int((mask & ~three).sum()))
    summary = dict(
        frames=n, first_frame=int(d['frames'][0]), last_frame=int(d['frames'][-1]),
        skipped_frame_numbers=int(d['frames'][-1]-d['frames'][0]+1-n),
        all_frames=grouped(np.ones(n, bool)), solved=grouped(solved), unsolved=grouped(~solved),
        reserved=d['states'].count('reserved'), unobserved=d['states'].count('unobserved'),
        cameras=camera_stats, camera_frame_slots=n*cameras, slots_with_rows=int(covered.sum()),
        slots_without_rows=int(n*cameras-covered.sum()), exposure_metadata_missing=n*cameras,
        actual_exposures_missing=None, model_ids=p, model_track_consistent=int(d['flags'][:,0].sum()),
        model_track_and_envelope=int(d['flags'][:,1].sum()), measurement_rows=int(d['obs'].sum()),
        all_id_frame_slots=n*p, id_frames_with_rows=int(active.sum()), id_frames_unseen=int(n*p-active.sum()),
        single_id_frames=int(count[:,1].sum()), multi_id_frames=int(count[:,2:].sum()),
        degenerate_id_frames=int(count[:,2].sum()), nonpositive_id_frames=int(count[:,3].sum()),
        nonpositive_camera_depths=int(m['bad_rays'].sum()), positive_direct_id_frames=int(direct.sum()),
        direct_measurement_rows=int(sizes[m['status']==4].sum()),
        direct_by_camera_count={str(k):int(np.sum((sizes==k) & (m['status']==4))) for k in range(2,cameras+1)},
        adjacent_solved_pairs=int(np.isfinite(angle).sum()), broken_adjacencies=int(np.isnan(angle[1:]).sum()),
        maximum_rotation_deg=largest_rotation, maximum_translation_rel=largest_shift,
        notes=[
            '帧分母为轨迹表所有行。缺失的原始帧号不补入。单机帧按整帧有记录的相机数判定。',
            '摄像机索引按标定表顺序从零开始。参考时间来自首机，四表没有逐机曝光时钟或采集清单，不能确认同步或丢帧。',
            '逐帧同号观测按全部不同相机联合交会。仅反解畸变、使用相机标定和原始像点，未使用全段三维点或运动姿态定位。',
            '交会采用全部射线垂距平方和最小化，要求光心不全相同、投影矩阵堆叠后秩为三且所有参与相机深度为正。保留退化与非正深度的计数和点号。',
            '点云秩按中心化坐标求奇异值，容差为双精度机器精度乘最大矩阵维数和最大奇异值。至少三点且秩不低于二表示数值非共线。',
            '次主轴比为第二与第一奇异值之比。min_ray_s3_s1 为本帧多机射线组中最小的第三与第一奇异值之比。零分母留空。',
            '覆盖率按全部模型编号计算。不依据轨迹或外壳标记删点。交会与全段模型共享相机和身份，几何秩和两者差值都不能证明物理精度。',
            '相邻转角为两单位四元数的最短旋转角，忽略符号。原始帧号不连续或缺解时不计算差值，不跨空段连线。长度为相对单位。'])
    check(summary['positive_direct_id_frames'] == sum(summary['direct_by_camera_count'].values()),
          '交会机位组合计数不符')
    return m, rows, summary, start


def packed(x, dtype):
    return base64.b64encode(np.asarray(x, dtype=dtype).tobytes(order='C')).decode('ascii')


def page_data(d, m, rows, summary, start):
    # 稀疏分组只存实际出现的编号和射线，三维坐标采用双精度原值。网页不需要联网或另读文件。
    pose = [values.tolist() if good else None for values, good in zip(d['pose'], d['solved'])]
    fields = ('direct_rank','second_over_first','direct_rms_px','direct_vs_pose_rms_rel',
              'translation_step_rel','rotation_step_deg','three_noncollinear','nonpositive_rays')
    positive = (m['status'] == 4).astype(np.uint32)
    offsets = np.r_[0, np.cumsum(positive, dtype=np.int64)][start]
    return dict(summary=summary, ids=d['ids'], model=d['model'].tolist(), flags=d['flags'].tolist(),
                frames=d['frames'].tolist(), times=d['times'].tolist(), states=d['states'], poses=pose,
                obs=d['obs'].tolist(), cameras=d['cam_count'].tolist(), start=start.tolist(),
                metrics={k:[r[k] for r in rows] for k in fields}, xyzStart=offsets.tolist(),
                binary=dict(point=packed(d['group_p'],'<u4'), state=packed(m['status'],'u1'),
                            rays=packed(d['groups'],'<u4'), camera=packed(d['rows'][:,2],'<u4'),
                            uv=packed(d['uv'],'<f8'), xyz=packed(m['xyz'][positive.astype(bool)],'<f8')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    check(args.source.is_dir(), '归档目录不存在')
    check(not args.output.exists() and not args.output.is_symlink(), '请指定不存在的新输出目录')
    with np.errstate(invalid='raise', divide='raise', over='raise'):
        data = read_archive(args.source)
        m, rows, summary, start = analyze(data)
        display = page_data(data, m, rows, summary, start)
    content = json.dumps(display, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'frames.csv').open('x', encoding='utf-8-sig', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output/'summary.json').open('x', encoding='utf-8') as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False, allow_nan=False)
    with (args.output/'index.html').open('x', encoding='utf-8') as fp:
        fp.write(_HTML)
        fp.write('<script id="archive" type="application/json">'+content+'</script>\n')
        fp.write(_JS)
    print('归档帧数', len(rows), '已解', summary['solved']['frames'],
          '三点非共线帧', summary['all_frames']['three_noncollinear'],
          '原始观测', summary['measurement_rows'], '网页字节', (args.output/'index.html').stat().st_size)


_HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';script-src 'unsafe-inline';style-src 'unsafe-inline';connect-src 'none';base-uri 'none';object-src 'none'">
<title>逐帧交会核查</title>
<style>
:root{color-scheme:dark;--bg:#0b1119;--ink:#e7edf5;--muted:#a3b2c5;--line:#2c394c;--panel:#121c29;--teal:#52ded0;--amber:#ffc078;--red:#ff828e;--blue:#9bb9ff;--sub:#172434}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);font:14px/1.5 "Microsoft YaHei UI","PingFang SC",system-ui,sans-serif;color:var(--ink);font-variant-numeric:tabular-nums}
main{max-width:1640px;margin:auto;padding:14px 22px 22px}
h1,h2,p,figure{margin:0}h1{font-size:22px;letter-spacing:1px}h2{font-size:14px}
small,.sub,footer{color:var(--muted);font-size:12px}
.row,.between,.legend{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.between{justify-content:space-between}
header{padding:2px 0 12px}header strong{font-size:16px;color:var(--teal)}
button,input,select{font:inherit;color:var(--ink);accent-color:var(--teal)}
button,select,.number{border-radius:6px;border:1px solid #3a495e;background:var(--sub);min-height:32px;padding:4px 10px}
button,select,input[type=range],label{cursor:pointer}button:hover,select:hover{border-color:var(--teal)}
:focus-visible{outline:2px solid var(--teal);outline-offset:2px}
button:disabled{opacity:.45;cursor:default}.primary{background:var(--teal);color:#062521;font-weight:700;border-color:transparent;min-width:68px}
.number{width:104px;text-align:center}.tag{font-size:12px;border-radius:4px;padding:3px 8px;background:#243349;color:var(--blue)}
.cyan{color:var(--teal)}.warn{color:var(--amber)}.bad{color:var(--red)}.mono{font-family:ui-monospace,Consolas,monospace}
.box{border:1px solid var(--line);border-radius:10px;background:var(--panel)}
nav{padding:10px 12px;margin-bottom:10px}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 332px;gap:10px}
figure{overflow:hidden;display:grid;grid-template-rows:auto minmax(360px,1fr) auto;min-width:0}
.figbar,.legend{padding:10px 13px}.figbar{border-bottom:1px solid var(--line)}.legend{border-top:1px solid var(--line);font-size:12px;gap:14px}
label{display:inline-flex;gap:4px;align-items:center;white-space:nowrap}label input{margin:0}
.scene{position:relative;background:radial-gradient(ellipse at center,#162739,#0a121d 83%);min-height:clamp(380px,51vh,670px)}
#view{position:absolute;inset:0;width:100%;height:100%;touch-action:none;cursor:grab}#view:active{cursor:grabbing}
.overlay{position:absolute;left:14px;right:14px;top:12px;pointer-events:none;align-items:flex-start}
#stamp{font-size:20px;line-height:1.35;text-shadow:0 1px 3px #07101b}
#stamp small{display:block;font-size:13px}.scene .hint{position:absolute;bottom:10px;right:14px;pointer-events:none}
aside{overflow:hidden}aside section{padding:12px 14px}aside section+section{border-top:1px solid var(--line)}
.pairs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 14px;margin:8px 0}
.pairs div{display:grid}.pairs b{font-size:18px;font-weight:550;line-height:1.35}
.camera{display:grid;grid-template-columns:1fr minmax(55px,.85fr) 4ch;gap:8px;align-items:center;margin-top:5px;font-size:12px}
.camera .track{height:5px;background:#27364b;border-radius:5px;overflow:hidden}.fill{height:100%;background:var(--blue)}
.camera span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#flags{line-height:1.85}#pointInfo{min-height:85px;font-size:12px;overflow-wrap:anywhere}
#pointInfo p{margin:3px 0}#rawPixels{max-height:103px;overflow:auto;font-size:12px;margin-top:5px;color:var(--muted)}
#ruler{width:100%;height:84px;display:block;cursor:crosshair;touch-action:none}
.timeline{padding:9px 13px;margin-top:10px}#seek{display:block;width:100%;margin:3px 0 6px}
#note{min-height:18px;font-size:12px}.jump button{font-size:12px}
footer{padding:11px 2px 0;line-height:1.75}footer summary{cursor:pointer;color:var(--ink)}footer p{margin-top:4px}
@media(max-width:960px){.layout{grid-template-columns:1fr}aside{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}aside section+section{border-left:1px solid var(--line);border-top:0}.scene{min-height:430px}}
@media(max-width:630px){main{padding:9px}.layout{gap:8px}aside{display:block}aside section+section{border-left:0;border-top:1px solid var(--line)}.scene{min-height:355px}.hint{max-width:60%;text-align:right}.overlay{left:10px;right:10px}.legend{gap:8px}.row,.between{gap:6px}button,.number,select{padding:4px 8px}.number{width:88px}header h1{font-size:19px}.tag{font-size:11px}}
</style></head><body><main>
<header class="between"><div><h1>逐帧交会核查</h1><p class="sub">同号像点独立交会 · 全段位姿对照 · 长度为相对单位</p></div>
<div id="overview"></div></header>
<nav class="box between">
<div class="row"><button id="back" aria-label="上一帧">上一帧</button><button class="primary" id="play">播放</button>
<button id="next">下一帧</button><select id="speed" aria-label="播放速度"><option value=".1">0.1×</option><option value=".25" selected>0.25×</option><option value=".5">0.5×</option><option value="1">1×</option><option value="2">2×</option></select>
<form class="row" id="locate"><label>原始帧号 <input type="text" class="number mono" id="frame" inputmode="numeric" autocomplete="off" required></label><button>定位</button></form></div>
<div class="row jump"><button id="peakA">最大转角</button><button id="peakD">最大平移</button><select id="issue" aria-label="选取待查帧"><option value="mono">单机帧</option><option value="empty">无交会</option><option value="weak">秩不足</option><option value="none">无解帧</option></select><button id="find">下一处</button></div>
</nav>
<div class="layout">
<figure class="box">
<div class="figbar between"><div class="row"><label><input type="checkbox" id="showDirect" checked>本帧交会</label><label><input type="checkbox" id="showModel" checked>全段模型</label><label><input type="checkbox" id="labels">点号</label><label><input type="checkbox" id="history">历史轨迹 H</label></div>
<div class="row"><select id="focus" aria-label="取景范围"><option value="local">跟随当前帧</option><option value="world">全程固定视角</option></select><button id="reset">复位</button></div></div>
<div class="scene"><canvas id="view" aria-label="可旋转的当前帧三维点位" tabindex="0"></canvas>
<div class="between overlay"><div id="stamp"></div><div id="badge" class="tag"></div></div>
<small class="hint">拖动旋转 · 滚轮缩放 · Shift 拖动平移 · 点选编号</small></div>
<div class="legend"><span class="cyan">● 同帧多机交会</span><span>○ 全段模型位置</span><span class="warn">◇ 仅单机，画在模型位置</span><span class="bad">× 交会无效，画在模型位置</span><span class="sub">无观测编号用灰色空心圆</span></div>
</figure>
<aside class="box">
<section><div class="between"><h2>本帧覆盖</h2><span id="support" class="tag"></span></div>
<div class="pairs"><div><small>直接交会 / 全部编号</small><b id="direct" class="cyan"></b></div><div><small>有记录机位 / 标定机位</small><b id="cams"></b></div>
<div><small>点云数值秩</small><b id="rank"></b></div><div><small>次主轴 / 主轴</small><b id="ratio"></b></div></div>
<div id="flags" class="sub"></div><div id="bars"></div>
<p class="sub" style="margin-top:6px">机位条按原始像点行数计。逐机曝光时刻缺失。</p></section>
<section><div class="between"><h2>相邻已解帧</h2><small id="pair"></small></div>
<div class="pairs"><div><small>转角变化</small><b id="angle"></b></div><div><small>平移变化</small><b id="shift"></b></div></div>
<p class="sub" id="residual"></p><div id="pose" class="sub mono"></div>
<div class="between" style="margin:12px 0 6px"><h2>同号点明细</h2><select id="point" aria-label="点号"></select></div>
<div id="pointInfo"></div><div id="rawPixels" class="mono"></div></section>
</aside></div>
<section class="timeline box"><div class="between"><h2>全程证据分布</h2><div class="legend" style="padding:0;border:0">
<span class="cyan">非共线</span><span class="warn">秩不足</span><span class="bad">无交会</span><span class="sub">无解</span><span style="color:var(--blue)">转角</span><span style="color:#daf699">平移</span></div></div>
<canvas id="ruler" aria-label="点选切换时刻，转角和平移独立定标"></canvas>
<input type="range" id="seek" min="0" value="0" aria-label="帧位置">
<div class="between"><small id="extent"></small><div id="note" role="status" class="warn"></div><small>← → 逐帧 · 空格播放 · H 显隐轨迹</small></div></section>
<footer><details><summary>口径和限制</summary><div id="notes"></div></details></footer></main>
'''
_JS = r'''<script>
"use strict";
(()=>{
const $=id=>document.getElementById(id), tag=$('archive'), D=JSON.parse(tag.textContent);
tag.remove();
const S=D.summary, M=D.metrics, N=D.frames.length, P=D.ids.length, C=S.cameras.length;
function bytes(key,Type){
  const t=atob(D.binary[key]), u=new Uint8Array(t.length);
  for(let i=0;i<t.length;i++)u[i]=t.charCodeAt(i);
  return new Type(u.buffer);
}
if(new Uint8Array(new Uint32Array([1]).buffer)[0]!==1)throw Error('需要小端序浏览器');
const pid=bytes('point',Uint32Array), status=bytes('state',Uint8Array), rays=bytes('rays',Uint32Array),
      cam=bytes('camera',Uint32Array), uv=bytes('uv',Float64Array), xyz=bytes('xyz',Float64Array);
delete D.binary;
const solved=i=>D.poses[i]!==null;
const maxA=S.maximum_rotation_deg, maxD=S.maximum_translation_rel;
const currentFrame=new Map(D.frames.map((f,i)=>[f,i]));
const groupCount=i=>D.start[i+1]-D.start[i], directN=i=>D.xyzStart[i+1]-D.xyzStart[i];
const ncam=i=>D.cameras[i].filter(n=>n>0).length;
const issue={
  mono:i=>ncam(i)===1,
  empty:i=>directN(i)===0,
  weak:i=>directN(i)>0 && !M.three_noncollinear[i],
  none:i=>!solved(i)
};
const fmt=(x,p=4)=>x==null?'—':(x!==0 && Math.abs(x)<10**(-p)?x.toExponential(2):x.toFixed(p));
const line=p=>p?p.map(a=>fmt(a,5)).join('  '):'—';
const text=(id,t)=>{$(id).textContent=t};
function child(node,kind,t,cls=''){
  const v=document.createElement(kind);v.textContent=t;v.className=cls;node.appendChild(v);return v;
}
const teal='#52ded0', red='#ff828e', amber='#ffc078', blue='#9bb9ff', pale='#c6d5ea';
const plus=(a,b)=>a.map((x,k)=>x+b[k]), sub=(a,b)=>a.map((x,k)=>x-b[k]),
      times=(s,a)=>a.map(x=>x*s), len=a=>Math.hypot(...a), norm=a=>times(1/len(a),a),
      dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],
      cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function rotate(q,p){
  const a=cross(q,p);
  return plus(p,times(2,plus(times(q[3],a),cross(q,a))));
}
function product(a,b){
  const v=cross(a,b);
  return norm([0,1,2].map(k=>a[3]*b[k]+b[3]*a[k]+v[k]).concat(a[3]*b[3]-dot(a,b)));
}
// 所有层共用同一世界坐标及正交投影。取景只影响绘图，不修改轨迹。
function bounds(){
  let lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
  return {
    add(p,r=0){for(let k=0;k<3;k++){lo[k]=Math.min(lo[k],p[k]-r);hi[k]=Math.max(hi[k],p[k]+r)}},
    get(){if(!isFinite(lo[0]))return null;return {center:times(.5,plus(lo,hi)),radius:.5*len(sub(hi,lo))}}
  };
}
const box=bounds();
let size=0;
for(const p of D.model)size=Math.max(size,len(p));
for(const p of D.poses)if(p)box.add(p,size);
for(let k=0;k<xyz.length;k+=3)box.add(xyz.subarray(k,k+3));
const world=box.get();
if(!world)throw Error('没有可显示的坐标');
const initQ=norm([.21,-.24,.04,.94]);
let index=maxA?maxA.index:D.poses.findIndex(Boolean), selected=0, active=null;
let rotation=initQ, zoom=1, offset=[0,0], hit=[], playing=false, timer=null;
const canvas=$('view'), ruler=$('ruler');
function setup(c){
  const d=window.devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight,
        a=Math.round(w*d),b=Math.round(h*d);
  if(c.width!==a||c.height!==b){c.width=a;c.height=b}
  const g=c.getContext('2d');
  g.setTransform(1,0,0,1,0,0);g.clearRect(0,0,c.width,c.height);
  g.setTransform(d,0,0,d,0,0);g.lineJoin='round';g.lineCap='round';
  return {g,w,h};
}
function load(i){
  const pose=D.poses[i], model=Array(P).fill(null), direct=Array(P).fill(null);
  const codes=new Uint8Array(P), groups=new Int32Array(P).fill(-1);
  const b=bounds();let counts=[0,0,0,0,0], rank=D.xyzStart[i];
  if(pose){
    const q=norm(pose.slice(3)), t=pose.slice(0,3);
    for(let j=0;j<P;j++){model[j]=plus(t,rotate(q,D.model[j]));b.add(model[j])}
  }
  for(let k=D.start[i];k<D.start[i+1];k++){
    const j=pid[k], s=status[k];
    groups[j]=k;codes[j]=s;counts[s]++;
    if(s===4){
      direct[j]=[xyz[3*rank],xyz[3*rank+1],xyz[3*rank+2]];rank++;b.add(direct[j]);
    }
  }
  counts[0]=P-groupCount(i);
  if(rank!==D.xyzStart[i+1])throw Error('当前帧交会偏移错误');
  return {model,direct,codes,groups,counts,bbox:b.get()};
}
function detail(){
  const j=selected, s=active.codes[j], g=active.groups[j];
  const p=active.model[j], a=active.direct[j], e=$('pointInfo'), raw=$('rawPixels');
  e.replaceChildren();raw.replaceChildren();
  const names=['没有本帧像点','仅单机，无法交会','射线几何退化','存在非正深度','同帧直接交会'];
  child(e,'p',names[s]+' · '+(D.flags[j][0]?'原轨迹一致':'原轨迹未确认'),s===4?'cyan':s===1?'warn':s?'bad':'sub');
  child(e,'p','交会  '+line(a),'mono cyan');
  child(e,'p','模型  '+line(p),'mono');
  child(e,'p','两位置距离  '+fmt(a&&p?len(sub(a,p)):null,6),'sub');
  if(g>=0)for(let k=rays[g];k<rays[g+1];k++){
    child(raw,'div',S.cameras[cam[k]].name+'  '+fmt(uv[2*k],2)+', '+fmt(uv[2*k+1],2)+' px');
  }
}
function info(){
  const i=index, pose=D.poses[i], counts=active.counts, a=M.rotation_step_deg[i], b=M.translation_step_rel[i];
  $('seek').value=i;$('seek').setAttribute('aria-valuetext','原始帧 '+D.frames[i]);
  $('frame').value=D.frames[i];$('back').disabled=i===0;$('next').disabled=i===N-1;
  text('stamp','第 '+D.frames[i]+' 帧');
  child($('stamp'),'small',fmt(D.times[i],6)+' s  ·  '+(i+1)+' / '+N);
  let badges=[];
  if(!pose)badges.push(D.states[i]==='reserved'?'留出 · 无解':'无解');
  else if(ncam(i)===0)badges.push('无像点');
  else if(issue.mono(i))badges.push('单机帧');
  if(issue.empty(i))badges.push('无交会');
  else if(issue.weak(i))badges.push('秩不足');
  else badges.push('三点非共线');
  if(maxA&&i===maxA.index)badges.push('最大转角');
  if(maxD&&i===maxD.index)badges.push('最大平移');
  text('badge',badges.join(' · '));
  $('badge').style.color=!pose||!directN(i)?red:issue.weak(i)?amber:teal;
  text('support','观测 '+D.obs[i]+' 行');text('direct',counts[4]+' / '+P);text('cams',ncam(i)+' / '+C);
  text('rank',counts[4]?M.direct_rank[i]:'—');text('ratio',fmt(M.second_over_first[i],5));
  text('flags','仅单机 '+counts[1]+' · 退化 '+counts[2]+' · 非正深度 '+counts[3]+' · 未观测 '+counts[0]);
  const bars=$('bars');bars.replaceChildren();
  D.cameras[i].forEach((v,k)=>{
    const row=child(bars,'div','','camera');
    child(row,'span',S.cameras[k].name).title=S.cameras[k].name;
    const track=child(row,'div','','track');
    child(track,'div','','fill').style.width=(100*v/P)+'%';
    child(row,'span',String(v),'mono');
  });
  text('pair',a===null?'无连续解':(D.frames[i-1]+' → '+D.frames[i]));
  text('angle',a==null?'—':fmt(a,3)+'°');text('shift',fmt(b,6));
  text('residual','交会回投 RMS '+fmt(M.direct_rms_px[i],3)+' px · 两位置 RMS '+fmt(M.direct_vs_pose_rms_rel[i],5));
  text('pose',pose?'t  '+line(pose.slice(0,3)):'本帧无全段位姿');
  $('pose').title=pose?'四元数 xyzw  '+pose.slice(3).map(x=>fmt(x,8)).join('  '):'';
  detail();
}
function scene(){
  const {g,w,h}=setup(canvas);hit=[];
  const local=$('focus').value==='local', box=local&&active.bbox?active.bbox:world;
  const scale=zoom*.39*Math.min(w,h)/(box.radius||1);
  const X=w*.5+offset[0], Y=h*.51+offset[1];
  const project=p=>{
    const u=rotate(rotation,sub(p,box.center));
    return [X+u[0]*scale,Y-u[1]*scale,u[2]];
  };
  const line2=(a,b,color,width=1)=>{
    g.strokeStyle=color;g.lineWidth=width;g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.stroke();
  };
  // 历史层仅画已解机体系原点。没有连续原帧或没有相邻姿态时另起一段。
  if($('history').checked){
    g.beginPath();g.strokeStyle='#92b3f280';g.lineWidth=1.25;
    for(let j=0;j<=index;j++){
      if(!D.poses[j])continue;
      const p=project(D.poses[j].slice(0,3));
      if(M.rotation_step_deg[j]===null)g.moveTo(p[0],p[1]);else g.lineTo(p[0],p[1]);
    }
    g.stroke();
    if(D.poses[index]){
      const p=project(D.poses[index].slice(0,3));
      g.fillStyle=blue;g.fillRect(p[0]-3,p[1]-3,6,6);
    }
  }
  let dots=[];
  for(let j=0;j<P;j++){
    const p=$('showModel').checked&&active.model[j]?project(active.model[j]):null;
    const a=$('showDirect').checked&&active.direct[j]?project(active.direct[j]):null;
    if(a&&p)line2(a,p,j===selected?'#e3fff2':'#83bfcb65');
    if(p)dots.push({j,p,actual:false,label:!a});
    if(a)dots.push({j,p:a,actual:true,label:true});
  }
  // 层次固定为模型空心轮廓和交会实心点，重合时仍能看到两种证据。
  dots.sort((a,b)=>Number(a.actual)-Number(b.actual)||a.p[2]-b.p[2]);
  for(const {j,p,actual,label} of dots){
    const [x,y]=p,s=active.codes[j],chosen=j===selected;
    const color=actual?teal:s===1?amber:s===2||s===3?red:s===4?pale:'#8294ac';
    g.lineWidth=chosen?2:1.4;g.strokeStyle=color;g.fillStyle=color;
    g.beginPath();
    if(actual){g.arc(x,y,chosen?4.3:3.35,0,Math.PI*2);g.fill()}
    else if(s===1){g.moveTo(x,y-5);g.lineTo(x+5,y);g.lineTo(x,y+5);g.lineTo(x-5,y);g.closePath();g.stroke()}
    else if(s===2||s===3){g.moveTo(x-4,y-4);g.lineTo(x+4,y+4);g.moveTo(x-4,y+4);g.lineTo(x+4,y-4);g.stroke()}
    else{g.arc(x,y,5.2,0,Math.PI*2);g.stroke()}
    if(chosen){g.strokeStyle='#f8f9ff';g.lineWidth=1;g.beginPath();g.arc(x,y,9,0,Math.PI*2);g.stroke()}
    if(label&&(chosen||$('labels').checked)){
      g.font='12px ui-monospace,monospace';g.fillStyle=chosen?'#fff':color;
      g.fillText('#'+D.ids[j],x+10,y-7);
    }
    hit.push({x,y,j});
  }
  if(!dots.length){
    g.textAlign='center';g.font='14px sans-serif';g.fillStyle=pale;
    g.fillText(!solved(index)?'本帧无解，未绘制模型点':!directN(index)?'本帧没有可用交会点':'当前图层已关闭',w/2,h/2);
    g.textAlign='left';
  }
  g.font='11px ui-monospace,monospace';
  for(let i=0;i<3;i++){
    const u=rotate(rotation,[0,1,2].map(k=>Number(i===k))),a=[44,h-48];
    const b=[44+28*u[0],h-48-28*u[1]], c=[red,teal,blue][i];
    line2(a,b,c,1.8);g.fillStyle=c;g.fillText('XYZ'[i],b[0]+2,b[1]-3);
  }
  // 以当前正交投影比例计算长度标记，数值只在图上使用。
  const unit=10**Math.floor(Math.log10(85/scale)), width=scale*unit;
  g.fillStyle=pale;g.fillText(fmt(unit,4)+' 相对单位',12,76);
  line2([12,83],[12+width,83],pale,1.5);
}
function timeline(){
  const {g,w,h}=setup(ruler),dx=w/N;
  const a=maxA?maxA.value:0,t=maxD?maxD.value:0;
  const colors=['#596577',red,amber,teal];
  // 每个竖条只代表一帧；缺测处不画跳变量，也不连结相邻数值。
  for(let i=0;i<N;i++){
    const x=i*dx,breadth=Math.max(1,dx);
    g.fillStyle=colors[!solved(i)?0:!directN(i)?1:issue.weak(i)?2:3];
    g.fillRect(x,3,breadth,10);
    if(M.rotation_step_deg[i]===null)continue;
    if(a>0){g.fillStyle=blue;g.fillRect(x,46,breadth,-29*M.rotation_step_deg[i]/a)}
    if(t>0){g.fillStyle='#daf699';g.fillRect(x,h-3,breadth,-29*M.translation_step_rel[i]/t)}
  }
  const x=(index+.5)*dx;
  g.fillStyle='#000b';g.fillRect(x-2,0,5,h);
  g.fillStyle='#fff';g.fillRect(x,0,1.5,h);
}
function redraw(){scene();timeline()}
function seek(i){
  index=Math.max(0,Math.min(N-1,i));
  active=load(index);info();redraw();
}
function stop(){
  clearTimeout(timer);playing=false;text('play','播放');
}
function go(i,message=''){
  stop();seek(i);text('note',message);
}
function schedule(){
  clearTimeout(timer);
  if(!playing||index+1>=N){stop();return}
  const dt=(D.times[index+1]-D.times[index])*1000/Number($('speed').value);
  timer=setTimeout(()=>{if(playing){seek(index+1);schedule()}},dt);
}
function toggle(){
  if(playing){stop();return}
  if(index===N-1)seek(0);
  text('note','逐帧按参考时间播放，不补帧。渲染耗时可能影响播放速度。');
  playing=true;text('play','暂停');schedule();
}
function pick(j){
  selected=j;$('point').value=String(j);detail();scene();
}
function reset(){
  rotation=initQ;zoom=1;offset=[0,0];scene();
}
function magnify(v){
  zoom=Math.max(.02,Math.min(250,zoom*v));scene();
}
$('play').onclick=toggle;$('speed').onchange=()=>{if(playing)schedule()};
$('next').onclick=()=>go(index+1);$('back').onclick=()=>go(index-1);
$('seek').max=N-1;$('seek').oninput=e=>go(Number(e.target.value));
$('locate').onsubmit=e=>{
  e.preventDefault();stop();
  const s=$('frame').value.trim(),k=currentFrame.get(Number(s));
  if(!/^\d+$/.test(s)||k===undefined){text('note','归档中没有这个原始帧号，当前画面保留。');return}
  go(k);
};
$('frame').onfocus=stop;
$('peakA').disabled=!maxA;$('peakD').disabled=!maxD;
$('peakA').onclick=()=>go(maxA.index,'最大相邻转角对应的后一帧');
$('peakD').onclick=()=>go(maxD.index,'最大相邻平移对应的后一帧');
$('find').onclick=()=>{
  stop();const fn=issue[$('issue').value];
  for(let j=1;j<=N;j++){
    const k=(index+j)%N;
    if(fn(k)){go(k);return}
  }
  text('note','归档中没有符合该条件的帧。');
};
$('reset').onclick=reset;
for(const key of ['labels','showDirect','showModel','history'])$(key).onchange=scene;
$('focus').onchange=()=>{zoom=1;offset=[0,0];scene()};
$('point').onchange=e=>pick(Number(e.target.value));
function pointOnBall(event){
  const b=canvas.getBoundingClientRect(),r=.44*Math.min(b.width,b.height);
  const x=(event.clientX-b.left-b.width/2)/r,y=(b.top+b.height/2-event.clientY)/r;
  return norm([x,y,Math.sqrt(Math.max(0,1-x*x-y*y))]);
}
let drag=null;
canvas.oncontextmenu=e=>e.preventDefault();
canvas.onpointerdown=e=>{
  if(drag||!e.isPrimary)return;
  canvas.setPointerCapture(e.pointerId);
  drag={id:e.pointerId,a:pointOnBall(e),x:e.clientX,y:e.clientY,distance:0,pan:e.shiftKey||e.button!==0};
};
canvas.onpointermove=e=>{
  if(!drag||drag.id!==e.pointerId)return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
  drag.distance+=Math.hypot(dx,dy);
  if(drag.pan)offset=[offset[0]+dx,offset[1]+dy];
  else{
    const a=drag.a,b=pointOnBall(e),v=cross(a,b),w=1+dot(a,b);
    // 轨道球对径时叉积为零，选取垂直于起点的坐标方向作半转轴。
    const turn=w>0?norm(v.concat(w)):norm(cross(a,Math.abs(a[0])<.8?[1,0,0]:[0,1,0]).concat(0));
    rotation=product(turn,rotation);drag.a=b;
  }
  drag.x=e.clientX;drag.y=e.clientY;scene();
};
canvas.onpointerup=e=>{
  if(!drag||drag.id!==e.pointerId)return;
  if(!drag.pan&&drag.distance<4){
    const b=canvas.getBoundingClientRect();let best=13,j=-1;
    for(const v of hit){
      const dist=Math.hypot(v.x-e.clientX+b.left,v.y-e.clientY+b.top);
      if(dist<=best){best=dist;j=v.j}
    }
    if(j>=0)pick(j);
  }
  drag=null;
};
canvas.onlostpointercapture=canvas.onpointercancel=()=>{drag=null};
canvas.addEventListener('wheel',e=>{e.preventDefault();magnify(Math.exp(-e.deltaY*.0015))},{passive:false});
canvas.ondblclick=reset;
function fromRuler(e){
  const r=ruler.getBoundingClientRect();
  go(Math.floor((e.clientX-r.left)*N/r.width));
}
ruler.onpointerdown=e=>{ruler.setPointerCapture(e.pointerId);fromRuler(e)};
ruler.onpointermove=e=>{if(ruler.hasPointerCapture(e.pointerId))fromRuler(e)};
document.addEventListener('keydown',e=>{
  if(e.ctrlKey||e.altKey||e.metaKey||e.target.matches('input[type=text],input:not([type]),select,textarea'))return;
  const k=e.key.toLowerCase();
  if(k==='arrowleft')go(index-1);
  else if(k==='arrowright')go(index+1);
  else if(k===' '&&!e.target.matches('button'))toggle();
  else if(k==='h'&&!e.repeat){$('history').checked=!$('history').checked;scene()}
  else if(k==='r')reset();
  else if(k==='+'||k==='=')magnify(1.2);
  else if(k==='-')magnify(1/1.2);
  else return;
  e.preventDefault();
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
for(let j=0;j<P;j++)$('point').add(new Option('#'+D.ids[j],String(j)));
for(const node of $('issue').options){
  const count={mono:S.all_frames.single_camera,empty:S.all_frames.no_direct,weak:S.all_frames.direct_but_insufficient,none:S.unsolved.frames};
  node.text+=' '+count[node.value];
}
child($('overview'),'strong',S.solved.frames+' / '+N+' 帧有解');
child($('overview'),'div','三点非共线 '+S.all_frames.three_noncollinear+' 帧 · '+S.measurement_rows.toLocaleString('zh-CN')+' 条观测','sub');
text('extent','原始帧 '+D.frames[0]+' – '+D.frames[N-1]+' · 上排转角、下排平移，分别按最大值定标');
for(const s of S.notes)child($('notes'),'p',s);
child($('notes'),'p','历史轨迹为机体系原点。转动视角不会改变坐标。点选任意编号可查看本帧原始像点。');
seek(index);
const first=active.codes.indexOf(4);
if(first>=0)pick(first);
text('note',maxA?'当前定位至最大相邻转角的后一帧。':'没有连续的已解相邻帧。');
const observer=new ResizeObserver(redraw);observer.observe(canvas);observer.observe(ruler);
})();
</script></body></html>
'''


if __name__ == '__main__':
    main()
