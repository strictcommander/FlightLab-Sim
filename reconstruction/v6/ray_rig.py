"""在给定内参和旋转时，用唯一的多视静态轨迹联合初始化光心和背景点。

输入为与 K 对应的针孔像素，左上像素中心为 (0,0)。非零畸变须在调用前
独立反解，不能将畸变坐标当作已知针孔坐标。这里只提供后续原像素 BA 的初值。
"""
from itertools import combinations

import numpy as np


_EPS = np.finfo(float).eps


def _fail(info, reason):
    # 放在调用时导入，允许 rig 在模块头部导入本文件。
    from rig import Unobservable
    info.update(status="unobservable", reason=reason)
    raise Unobservable(reason)


def _spectrum(a):
    s = np.linalg.svd(a, compute_uv=False)
    # 欠定矩阵的省略零方向也计入未知参数维数。
    s = np.pad(s, (0, a.shape[1]-len(s)))
    tol = max(a.shape)*_EPS*max(1., s[0])
    rank = int((s > tol).sum())
    return dict(rows=a.shape[0], columns=a.shape[1], rank=rank, singular_values=s, tolerance=tol,
                condition=float(s[0]/s[-1]) if rank == a.shape[1] else None)


def _direction_radius(first, second, limit):
    """最小右奇异向量与任一单位向量（残差不超过 limit）之间的无向弦长上界。"""
    if first > limit or second <= first:
        return None
    if limit >= second:
        return np.sqrt(2.)
    # 将任意单位向量按最小方向及其正交补分解，利用正交补的最小奇异值。
    sin2 = (limit-first)*(limit+first)/((second-first)*(second+first))
    return np.sqrt(2.*sin2/(1.+np.sqrt(max(0.,1.-sin2))))


def _centered(a, count, bound):
    """取零均值光心的正交坐标。把任一参考机和参考边留在求解之外。"""
    # Helmert 基的列正交归一、列和为零，Q@q 与 q 有同一 Frobenius 范数。
    q = np.zeros((count,count-1))
    for j in range(1,count):
        q[:j,j-1] = 1./np.sqrt(j*(j+1.))
        q[j,j-1] = -j*q[0,j-1]
    # 原消元矩阵约定 C0=0。同一轨迹中光心整体平移可被该点平移抵消。
    # 因而下式等价于在所有光心上一并作用零均值基，不引入首机特权。
    matrix = a @ np.kron(q[1:]-q[0],np.eye(3))
    rows, dim = matrix.shape
    # 欠定时保留完整右零空间；高矩阵只取经济型分解，避免建立观测数平方的左矩阵。
    _, singular, vt = np.linalg.svd(matrix,full_matrices=rows<dim)
    singular = np.pad(singular,(0,dim-len(singular)))
    epsilon = _EPS * max(matrix.shape)*max(1.,singular[0])
    first, second = singular[-1], singular[-2]
    gap = second-first
    # 一次奇异值最多随算子扰动移动其二范数，故间隔至多缩小两倍扰动量。
    resolved = bool(gap > 2.*epsilon)
    stress = bound+epsilon
    possible = bool(first <= stress)
    separated = bool(gap > 2.*stress)
    info = dict(rows=rows, columns=dim, singular_values=singular,
        rank=int(np.sum(singular>epsilon)), tolerance=epsilon, smallest_gap=gap,
        direction_resolved=resolved, spectral_perturbation_bound=bound,
        consistency_necessary_condition=possible,
        separation_certified_under_stress=separated,
        direction_chord_bound_if_exact_model=_direction_radius(first,second,stress),
        numerical_chord_bound=_direction_radius(first,second,first+2.*epsilon),
        interpretation="中心化整体二范数固定为一。最小两奇异值的间隔须超过两倍数值容差。扰动下间隔不能保证仅表示证据不足；弦长界另假设存在相容的精确几何。")
    return q @ vt[-1].reshape(count-1,3), info


def _orient(centered, directions, info):
    """同一方向须与全部有向基线一致。任何一条冲突都不能由多数表决掩盖。"""
    status = info["centered"]
    if not status["direction_resolved"]:
        _fail(info,"中心化系统最小方向在数值精度下不可分辨")
    v = np.array([(centered[j]-centered[i]) @ d for (i,j),d in directions.items()])
    # 任意两光心之差作为线性算子的范数为 sqrt(2)。该界假定各定向向量本身固定。
    margin = np.sqrt(2.)*status["numerical_chord_bound"]
    status.update(orientation_pairs=list(directions), orientation_roundoff_margin=margin,
                  minimum_absolute_projection=float(np.min(np.abs(v))))
    if not np.isfinite(v).all() or np.any(np.abs(v)<=margin):
        _fail(info,"存在投影符号在数值精度下不可分辨的有向基线")
    if np.any(v<0.) and np.any(v>0.):
        status["raw_signed_projections"] = v
        _fail(info,"相对方向冲突，无法为全部有向基线选定同一符号")
    sign = 1. if np.all(v>0.) else -1.
    radius = status["direction_chord_bound_if_exact_model"]
    status.update(signed_projections=sign*v,
                  orientation_certified_if_directions_fixed=bool(
                      radius is not None and np.min(np.abs(v))>np.sqrt(2.)*radius))
    return sign*centered


def _topology(count, cameras, usable):
    """单视图割点两侧可分别绕该光心缩放。即使噪声使代数矩阵满秩，尺度也未连接。"""
    neighbors = [set() for _ in range(count)]
    groups = {}
    for views, valid in zip(cameras, usable):
        if not valid:
            continue
        key = tuple(map(int, views))
        groups[key] = groups.get(key, 0)+1
        for i, j in combinations(key, 2):
            neighbors[i].add(j)
            neighbors[j].add(i)

    def connected(remove):
        active = set(range(count)) - {remove}
        seen = {min(active)}
        stack = list(seen)
        while stack:
            new = (neighbors[stack.pop()] & active)-seen
            stack.extend(new)
            seen.update(new)
        return seen == active

    # 同一组 m 台不同光心的相机，其全部轨迹至多限制 3m-4 个方向。
    # 每条交会点满秩的轨迹又至多贡献 2m-3 个标量。只作必要条件检查。
    capacity = sum(min(n*(2*len(g)-3), 3*len(g)-4) for g,n in groups.items())
    connected_all = connected(None)
    cuts = [i for i in range(count) if not connected(i)] if connected_all else []
    return dict(connected=connected_all, articulation_cameras=cuts, constraint_capacity=capacity,
                required=3*count-4, camera_sets=[dict(cameras=g, tracks=n) for g,n in sorted(groups.items())],
                criterion="仅为必要条件，不能代替数值可观测性检查", passed=connected_all and not cuts and capacity >= 3*count-4)


def _project_tracks(camera_count, ci, dirs, angular):
    """每条视线的两个正交法向给出 B(X-C)=0。用点块左零空间消元，不组正规方程。"""
    n, m = ci.shape
    axis = np.eye(3)[np.argmin(np.abs(dirs), axis=2)]
    first = np.cross(dirs, axis)
    first /= np.linalg.norm(first, axis=2, keepdims=True)
    A = np.stack((first, np.cross(dirs, first)), axis=2).reshape(n,2*m,3)
    B = np.zeros((n,2*m,camera_count,3))
    B[np.arange(n)[:,None], np.arange(2*m), np.repeat(ci,2,axis=1)] = A
    B = B[:,:,1:,:].reshape(n,2*m,3*(camera_count-1))
    u, s, vt = np.linalg.svd(A, full_matrices=True)
    rank = np.sum(s > s[:,:1]*(max(2*m,3)*_EPS), axis=1)
    valid = rank == 3
    left = u[valid,:,:3].transpose(0,2,1)
    right = u[valid,:,3:].transpose(0,2,1)
    # 给定光心后的点回代系数；秩亏点未作伪逆补解。
    recovery = vt[valid].transpose(0,2,1) @ ((left @ B[valid])/s[valid,:,None])
    rows = right @ B[valid]

    # 使用等价的三维正交投影 P=I-ddᵀ 给扰动界。B 含不同光心，算子范数不超过 1。
    # 角误差正弦上界为 e 时，||ΔP||<=e。点列空间投影变化至多 ||ΔA||/s_min，
    # 若该比值超过一则只用两个正交投影之差的通用上界一。
    e = angular[ci[valid]]
    ratio = np.linalg.norm(e,axis=1)/s[valid,-1]
    perturb = e.max(axis=1) + np.minimum(1.,ratio)
    return rank, s, rows, recovery, perturb, ratio


def _depth_and_pixels(x, centers, k, r, pi, ci, uv):
    local = np.einsum("nij,nj->ni", r[ci], x[pi]-centers[ci])
    depth = local[:,2]
    raw = np.einsum("nij,nj->ni", k[ci], local)
    predicted = np.divide(raw[:,:2], raw[:,2,None], out=np.full_like(uv,np.nan),
                          where=raw[:,2,None]!=0.)
    return depth, np.linalg.norm(predicted-uv,axis=1)


def initialize(features, edges, k, rotations, relative, report, *, scale_pair=None, pixel_bound=None):
    """返回 centers, (xyz, point_id, camera_id, uv, feature_id)，顺序与 rig._landmarks 一致。

    edges 只传训练关联。relative[(i,j)]=(R_ij,t_ij,支持权重) 取自正深度通过的边；
    每条边的方向只用于定一次尺度及验符号，不把同源极线作为额外数据重复拟合。
    先以零均值、整体二范数为一求最小方向，再按所有有向边选符号。
    最后沿申请边（默认支持最大边）固定投影为一，C0=0。光心和点均在原世界旋转下。
    可选 pixel_bound 为每个像点误差向量的确定性上限，且假设 K、R 完全正确。
    默认只用 report 中的 sigma_px 作灵敏度情景，不把噪声标准差当作确定性上限。
    """
    from rig import _components, _stats

    info = report["translation_system"] = dict(
        status="incomplete", method="唯一跨机轨迹逐点正交消元，中心化光心整体单位范数下的最小方向",
        conditional_on_K_R=True, self_calibration_certified=False, metric_scale=False,
        rank_note="满秩仅指固定内参和旋转后的线性初值。加噪可抬高零奇异值，不能据此证明尺度可观测。",
        loss_note="同权最短正交射线距离，单位为相对长度，不等价于原图像素似然。后续需作像素域优化。")
    k, r = np.asarray(k,float), np.asarray(rotations,float)
    count = len(k)
    if (count < 2 or len(features)!=count or k.shape!=(count,3,3) or r.shape!=k.shape
            or not np.isfinite(k).all() or not np.isfinite(r).all()
            or not np.allclose(k[:,2],[0.,0.,1.],rtol=0.,atol=1e-12)
            or np.any(k[:,0,0]<=0.) or np.any(k[:,1,1]<=0.)
            or not np.allclose(r @ r.transpose(0,2,1),np.eye(3),atol=1e-7,rtol=0.)
            or np.any(np.linalg.det(r)<=0.)):
        raise ValueError("针孔内参或世界到相机旋转非法")
    stress = float(report.get("sigma_px",0.) if pixel_bound is None else pixel_bound)
    if not np.isfinite(stress) or stress < 0.:
        raise ValueError("像素扰动幅度非法")
    if not relative:
        _fail(info,"无通过正深度检验的相机对")
    dim = 3*(count-1)
    directions, strengths = {}, {}
    for (i,j), (_, t, weight) in sorted(relative.items()):
        if i == j or min(i,j)<0 or max(i,j)>=count or (i,j) not in edges:
            raise ValueError("相机边索引有误或缺少训练对应")
        d = -r[j].T @ np.asarray(t,float).reshape(3)
        if not np.isfinite(d).all() or not np.linalg.norm(d)>0. or not np.isfinite(weight):
            _fail(info,"有向基线退化")
        directions[i,j] = d/np.linalg.norm(d)
        strengths[i,j] = float(weight)
    pair = max(strengths,key=strengths.get) if scale_pair is None else tuple(scale_pair)
    if pair not in directions:
        raise ValueError("尺度边不属于可用相机对")
    info["initial_scale_pair"] = pair
    # 不含已拒绝的几何边。每个像点仅参与一个连通分量，重复环边不重复加权。
    graph = {ij:edges[ij] for ij in directions}
    components = {}
    for node,root in _components(graph).items():
        components.setdefault(root,[]).append(node)
    tracks = [sorted(nodes) for _,nodes in sorted(components.items())
              if len(nodes) == len({i for i,_ in nodes}) and len(nodes)>=2]
    summary = report["components"] = dict(total=len(components), conflicting=len(components)-len(tracks),
                                          unique=len(tracks), input_edges=sum(map(len,graph.values())))
    if not tracks:
        _fail(info,"没有机位编号唯一的背景轨迹")
    n = len(tracks)
    sizes = np.array([len(q) for q in tracks])
    ids = np.repeat(np.arange(n),sizes)
    ci, fi = np.array([node for q in tracks for node in q],int).T
    if np.any(fi<0) or np.any(fi>=np.asarray(list(map(len,features)))[ci]):
        raise ValueError("背景特征编号越界")
    uv = np.asarray([features[c][f] for c,f in zip(ci,fi)],float)
    if uv.shape!=(len(ids),2) or not np.isfinite(uv).all():
        raise ValueError("训练像素必须为有限二维坐标")
    inv = np.linalg.inv(k)
    opt = np.einsum("nij,nj->ni",inv[ci],np.column_stack((uv,np.ones(len(uv)))))
    dirs = np.einsum("nji,nj->ni",r[ci],opt)
    dirs /= np.linalg.norm(dirs,axis=1,keepdims=True)
    angular = np.minimum(1.,stress*np.linalg.norm(inv[:,:,:2],ord=2,axis=(1,2)))
    views = [tuple(c for c,_ in track) for track in tracks]
    recovery = np.zeros((n,3,dim))
    ranks, spectra = np.zeros(n,int), np.zeros((n,3))
    deltas, ratios = np.zeros(n), np.zeros(n)
    matrices, origins = [], []
    for m in np.unique(sizes):
        track = np.flatnonzero(sizes==m)
        obs = np.flatnonzero(sizes[ids]==m).reshape(-1,m)
        rank, s, A, rec, perturb, ratio = _project_tracks(count,ci[obs],dirs[obs],angular)
        ranks[track], spectra[track] = rank,s
        chosen = track[rank==3]
        recovery[chosen], deltas[chosen], ratios[chosen] = rec, perturb, ratio
        matrices.append(A.reshape(-1,dim))
        origins.append(np.repeat(chosen,2*m-3))
    usable = ranks==3
    report["point_blocks"] = dict(rank_counts=np.bincount(ranks,minlength=4),
        smallest_singular=_stats(spectra[:,-1]), rank_deficient_ids=np.flatnonzero(~usable),
        rank_deficient_sites=[tracks[i] for i in np.flatnonzero(~usable)],
        condition=_stats(spectra[usable,0]/spectra[usable,-1]),
        rank_not_certified_under_stress=int(np.sum(ratios[usable]>=1.)))
    summary.update(rank_three=int(usable.sum()),rank_failed=int((~usable).sum()),
                   failed_triangulation=int((~usable).sum()))
    A, parent = np.vstack(matrices), np.concatenate(origins)
    ai, aj = pair
    row = np.zeros((count,3))
    row[ai], row[aj] = -directions[pair], directions[pair]
    row = row[1:].ravel()
    # 保留原参考边规范下的谱和扰动界供诊断，绝不以该规范下的非齐次残差选择光心。
    basis = np.linalg.svd(row[None],full_matrices=True)[2][1:].T
    reduced = A @ basis
    info.update(_spectrum(reduced))
    homogeneous = _spectrum(A)
    info["homogeneous"] = homogeneous
    topology = info["topology"] = _topology(count,views,usable)
    # 各轨迹的光心选择算子与零均值正交基相乘后，二范数仍不超过一。
    # 三维投影消元的扰动界因此也适用于中心化系统的奇异值。
    bound = float(np.linalg.norm(deltas))
    floor = homogeneous["singular_values"][-1]
    weakest = info["singular_values"][-1]
    info["sensitivity"] = dict(pixel_radius=stress, hard_bound=pixel_bound is not None,
        spectral_perturbation_bound=bound, minimum_constrained_singular=weakest,
        rank_certified_if_K_R_fixed=bool(weakest>bound+info["tolerance"] and topology["passed"]),
        consistency_necessary_condition=bool(floor<=bound+homogeneous["tolerance"]),
        weakest_homogeneous_ratio=float(floor/homogeneous["singular_values"][-2])
              if homogeneous["singular_values"][-2]>0. else None,
        interpretation="固定内参旋转、同名点无误配、每点位移不超过指定半径时，沿申请边固定投影的算子扰动界。界不足只表示未证实，不是置信区间。")
    candidate, centered_info = _centered(A,count,bound)
    info["centered"] = centered_info
    if not topology["passed"]:
        _fail(info,"唯一轨迹图存在断连、割点或独立尺度约束不足")
    if pixel_bound is not None and not centered_info["consistency_necessary_condition"]:
        _fail(info,"在声明的固定内参与旋转及像素误差界内，对应不相容")
    centered = _orient(candidate,directions,info)
    # 仅在全部机位选定方向后恢复旧接口：沿申请基线的已知方向投影为一，首机为原点。
    scale = (centered[aj]-centered[ai]) @ directions[pair]
    centers = (centered-centered[0])/scale
    c = centers[1:].ravel()
    info.update(scale_projection=float(row@c), residual_norm=float(np.linalg.norm(A@c)),
                baseline_length=float(np.linalg.norm(centers[aj]-centers[ai])),
                centered_rms_before_rescale=float(np.sqrt(np.mean(np.sum(centered**2,axis=1)))),
                centered_anchor_projection=float(scale))
    # 旧误差界的适用条件。设 H 为减去全体均值的映射，s 为最小中心化奇异值，
    # 初解 c 满足 AᵀAc=s²HᵀHc。真解 c* 采用相同投影规范，h=c*-c，
    # 则 ||Ah||²-s²||Hh||²=||Ac*||²-s²||Hc*||²。
    # 若投影切空间最小奇异值大于扰动上界，则相对误差至多为上界除以该奇异值。
    estimate = max(info["tolerance"],centered_info["tolerance"])+bound
    info["sensitivity"]["relative_center_bound_if_exact_same_gauge"] = (
        float(estimate/weakest) if weakest>estimate and centered_info["consistency_necessary_condition"]
        and centered_info["orientation_certified_if_directions_fixed"] else None)
    pixels = report.setdefault("pairs",{})
    signed = []
    for (i,j),d in directions.items():
        value = float((centers[j]-centers[i])@d)
        pixels.setdefault(f"c{i}_c{j}",{})["directed_baseline"] = value
        signed.append(value)
    if not np.isfinite(c).all() or not all(x>0. for x in signed):
        _fail(info,"光心解存在非正有向基线或非有限数")
    x = recovery @ c
    rows = usable[ids]
    depth, errors = _depth_and_pixels(x,centers,k,r,ids[rows],ci[rows],uv[rows])
    positive = usable.copy()
    positive[ids[rows][(depth<=0.) | ~np.isfinite(depth)]] = False
    dropped = np.flatnonzero(usable & ~positive)
    summary.update(positive_depth=int(positive.sum()),failed_triangulation=int((~positive).sum()),
        nonpositive_depth_tracks=len(dropped),nonpositive_sites=[tracks[i] for i in dropped],
        multiplicity=np.bincount(sizes[positive]), observations_unique=len(ids),
        observations_returned=int(positive[ids].sum()), reprojection_before_depth_filter_px=_stats(errors),
        nonpositive_depth_observations=int((depth<=0).sum()))
    # 非正深度不进入针孔 BA；首次光心解不重拟合，且保留前后两套分母和尺度可观测性。
    kept = info["positive_system"] = _spectrum(reduced[positive[parent]])
    kept["topology"] = _topology(count,views,positive)
    kept["spectral_perturbation_bound"] = float(np.linalg.norm(deltas[positive]))
    kept["rank_certified_if_K_R_fixed"] = bool(kept["topology"]["passed"] and
        kept["singular_values"][-1] > kept["spectral_perturbation_bound"]+kept["tolerance"])
    # 正深度子集仅检查自身能否分辨一个方向，不重新拟合或替换全量解。
    if len(dropped):
        _, post = _centered(A[positive[parent]],count,kept["spectral_perturbation_bound"])
    else:
        post = centered_info
    kept.update(centered_gap=post["smallest_gap"],direction_resolved=post["direction_resolved"],
                separation_certified_under_stress=post["separation_certified_under_stress"])
    if not kept["topology"]["passed"] or not post["direction_resolved"]:
        _fail(info,"正深度轨迹不能独立维持尺度约束")
    warnings = []
    if not centered_info["consistency_necessary_condition"]:
        warnings.append("名义像素扰动不足以解释全部对应；未声明硬界时不据此删除观测")
    if not centered_info["separation_certified_under_stress"] or not kept["separation_certified_under_stress"]:
        warnings.append("给定像素扰动下最小方向的分离未获保证")
    if not centered_info["orientation_certified_if_directions_fixed"]:
        warnings.append("固定相对方向时，给定扰动下的有向投影符号未获保证")
    info["stability_warnings"] = warnings
    cloud = x[positive]
    scene = _spectrum(cloud-cloud.mean(axis=0))
    scene["interpretation"] = "仅为回代点的数值维数。已知内参和旋转时共面点可能约束光心，不能据此认定平面可自标定。"
    info.update(status="conditional_initialization",scene=scene,
                positive_depth_note="只回传可进行原像素 BA 的正深度点。光心线性初解保留全部点块满秩的轨迹，未作二次筛点或重拟合。")
    take = positive[ids]
    pi = (np.cumsum(positive)-1)[ids[take]]
    return centers, (cloud,pi,ci[take],uv[take],fi[take])
