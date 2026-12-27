"""两组独立刚体轨迹的双边相似对齐，固定残差尺度并严格下降。

机体从 A 到 B 为 x_B=s V x_A+b，世界为 y_B=s U y_A+a。
同步位姿满足 R_B=U R_A Vᵀ，t_B=s U t_A+a-R_B b，s>0。
初值、运动激励和分时检验与同版建图接口一致。每半段独立确定尺度。
"""
from math import sqrt

import numpy as np

from align import (AlignmentError, _EPS, _MEDIAN, _CUTOFF, _G, _I, _read, _summary,
                   _origin, _start, _diff, _excitation, _errors)


def _scales(initial, A, B, X, Y):
    # 最小中位数初值在全部同步时刻上的范数中位数。三维各向同性高斯分量
    # 的标准差换算只作尺度模型，不能解释为外部标定精度。舍入下界同样只算一次。
    dr, dt = _diff(initial, A, B, X, Y)
    _, _, s, a, b = initial
    sr = max(float(np.median(np.linalg.norm(dr, axis=(1, 2))))/_MEDIAN, 128*_EPS)
    st = max(float(np.median(np.linalg.norm(dt, axis=1)))/_MEDIAN,
             128*_EPS*(1+s+np.linalg.norm(a)+np.linalg.norm(b)))
    if not np.isfinite([sr, st]).all():
        raise AlignmentError("初始残差尺度无效")
    return float(sr), float(st)


def _residual(model, A, B, X, Y, scales):
    dr, dt = _diff(model, A, B, X, Y)
    sr, st = scales
    return np.column_stack((dr.reshape(len(X), 9)/sr, dt/st))


def _cost(e):
    # q 是同一时刻所有标准化分量的平方和。目标为 1/2 Σ q/(1+q/C)。
    q = np.sum(e*e, axis=1)
    return np.sum(q/(1+q/_CUTOFF))/2


def _move(model, step):
    # 小步直接计算 exp([ω]×)-I，保留二阶项。尺度始终沿对数坐标更新。
    def turn(d):
        angle = np.sqrt(d@d)
        K = np.einsum("k,kij->ij", d, _G)
        if angle == 0:
            return K
        return (np.sin(angle)/angle)*K + .5*(np.sin(angle/2)/(angle/2))**2*(K@K)
    U, V, s, a, b = model
    d = np.asarray(step, dtype=np.longdouble)
    return U+turn(d[:3])@U, V+turn(d[3:6])@V, s*np.exp(d[6]), a+d[7:10], b+d[10:]


def _difference(old, new, A, B, X, scales):
    # 对实际可表示的参数增量精确展开，避免新旧残差分别带上大平移再相减。
    U, V, s, a, b = old
    R, S, t, c, d = new
    dr = ((R-U)@A - B@(S-V))/sqrt(2)
    dt = X@(s*(R-U)+(t-s)*R).T + (c-a) - B@(d-b)
    return np.column_stack((dr.reshape(len(X), 9)/scales[0], dt/scales[1]))


def _decrease(e, delta):
    # ρ(q)-ρ(q')=(q-q')/[2(1+q/C)(1+q'/C)]。不用两个接近的总损失相减。
    q = np.sum(e*e, axis=1)
    after = e+delta
    q2 = np.sum(after*after, axis=1)
    diff = np.sum((2*e+delta)*delta, axis=1)
    return -.5*np.sum(diff/((1+q/_CUTOFF)*(1+q2/_CUTOFF)))


def _quadratic(model, A, B, X, e, scales):
    """对数尺度及左右旋转各自左乘的精确局部二阶模型。"""
    U, V, scale, _, _ = model
    sr, st = scales
    n = len(X)
    ua, z = U@A, scale*(X@U.T)
    q = np.sum(e*e, axis=1)
    root = 1/(1+q/_CUTOFF)
    w = root**2
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise AlignmentError("联合稳健权重超出数值范围")
    J = np.zeros((n, 12, 13))
    J[:, :9, :3] = np.einsum("kij,njl->nilk", _G, ua).reshape(n, 9, 3)/(sqrt(2)*sr)
    J[:, :9, 3:6] = -np.einsum("nij,kjl->nilk", B, _G@V).reshape(n, 9, 3)/(sqrt(2)*sr)
    J[:, 9:, :3] = np.einsum("kij,nj->nik", _G, z)/st
    J[:, 9:, 6] = z/st
    J[:, 9:, 7:10] = _I/st
    J[:, 9:, 10:] = -B/st
    # exp([ω]×) 的二阶项给出 sym(r xᵀ)-tr(r xᵀ)I。还需旋转与尺度的混合项。
    rot = (e[:, :9]*w[:, None]).reshape(n, 3, 3)/(sqrt(2)*sr)
    trans = e[:, 9:]*w[:, None]
    cu = np.einsum("nij,nkj->ik", rot, ua) + trans.T@z/st
    cv = -np.einsum("nji,njk->ik", B, rot)@V.T
    curvature = np.zeros((13, 13))
    for sl, c in ((slice(0, 3), cu), (slice(3, 6), cv)):
        curvature[sl, sl] = (c+c.T)*.5-np.trace(c)*_I
    curvature[:3, 6] = curvature[6, :3] = np.einsum("ni,nij->j", trans, J[:, 9:, :3])
    curvature[6, 6] = np.sum(trans*J[:, 9:, 6])

    M = (J*root[:, None, None]).reshape(-1, 13)
    size = np.linalg.norm(M, axis=0)
    if not np.isfinite(size).all() or np.any(size <= 0):
        raise AlignmentError("联合观测中存在零信息方向")
    L, sv, Rt = np.linalg.svd(M/size, full_matrices=False)
    rank = int(np.sum(sv > max(M.shape)*_EPS*sv[0]))
    if rank < 13:
        raise AlignmentError("双边姿态和尺度联合方程秩不足", rank=rank, singular_values=sv.tolist())
    # M P=L，白化后高斯牛顿曲率为 I。稳健权重导数不能遗漏。
    P = (Rt.T/sv)/size[:, None]
    weighted = (e*root[:, None]).ravel()
    g = L.T@weighted
    Bq = np.einsum("nij,ni->nj", L.reshape(n, 12, 13), e/np.sqrt(_CUTOFF+q[:, None]))
    H = np.eye(13) + P.T@curvature@P - 4*(Bq.T@Bq)
    H = .5*(H+H.T)
    if not np.isfinite(H).all() or not np.isfinite(g).all():
        raise AlignmentError("稳健目标的导数非有限")
    return P, g, H, w, sv, float(np.linalg.norm(weighted))


def _double(model):
    U, V, s, a, b = model
    return U.astype(float), V.astype(float), float(s), a.astype(float), b.astype(float)


def _refine(initial, A, B, X, Y, *, trace=None):
    """保持原七项返回值。记录所有接受步的真实损失差，失败不返回最后一次变换。"""
    scales = _scales(initial, A, B, X, Y)
    state = tuple(np.asarray(x, np.longdouble) for x in initial)
    e = _residual(state, A, B, X, Y, scales)
    evidence = dict(loss="0.5 * sum(q / (1 + q / C))", cutoff=float(_CUTOFF),
                    scale_policy="初值三维残差中位数换算，所有同步时刻，整次拟合固定",
                    fixed_sigma=list(scales), initial_loss=float(_cost(e)), steps=[])
    if trace is not None:
        trace.update(evidence)
        evidence = trace
    for it in range(81):
        model = _double(state)
        P, g, H, w, sv, norm = _quadratic(model, A, B, X, np.asarray(e, float), scales)
        eig, axes = np.linalg.eigh(H)
        sd = float(np.linalg.norm(P[6]))
        predicted = np.linalg.norm(g)
        size = 1+np.linalg.norm(model[3])+np.linalg.norm(model[4])
        evidence.update(iterations=it, final_loss=float(_cost(e)), gradient_norm=float(predicted),
                        weighted_residual_norm=norm, normalized_jacobian_singular_values=sv.tolist(),
                        whitened_curvature=eig.tolist(), scale_log_sd_conditional=sd)
        # 停止条件和原有高斯牛顿投影一致，最多接受 80 步。驻点还必须有正定曲率。
        if np.linalg.norm(P@g) <= 256*_EPS*size or predicted <= sqrt(_EPS)*norm:
            limit = max(12*len(X), 13)*_EPS*max(1., np.abs(eig).max())
            if eig[0] <= limit:
                raise AlignmentError("驻点不是可辨识的严格局部极小值", solver=evidence)
            evidence["curvature_threshold"] = float(limit)
            return model, it, w, *scales, sv, sd
        if it == 80:
            raise AlignmentError("固定目标在原迭代预算内未收敛", solver=evidence)

        # 选择最小的非负谱平移，使白化步长上界不超过当前加权残差范数。
        # 因而方向严格下降。在正定极小值附近平移为零，恢复精确牛顿步。
        shift = max(0., predicted/norm-eig[0])
        direction = -axes@((axes.T@g)/(eig+shift))
        slope = float(direction@g)
        step = P@direction
        if not slope < 0 or not np.isfinite(step).all():
            raise AlignmentError("固定目标没有可表示的下降方向", solver=evidence)
        alpha = 1.
        while alpha > _EPS:
            logscale = np.log(state[2])+alpha*step[6]
            if np.log(np.finfo(float).tiny) < logscale < np.log(np.finfo(float).max):
                trial = _move(state, alpha*step)
                change = _difference(state, trial, A, B, X, scales)
                gain = _decrease(e, change)
                # Armijo 充分下降。不是用固定权重下的平方和代替稳健目标。
                required = -.25*alpha*slope
                if np.isfinite(gain) and gain > 0 and gain >= required:
                    evidence["steps"].append(dict(alpha=alpha, loss_decrease=float(gain),
                                                  required=float(required), shift=float(shift)))
                    state, e = trial, e+change
                    break
            alpha *= .5
        else:
            raise AlignmentError("固定目标无法满足严格下降条件", solver=evidence)


def _fit(times, A,B,X,Y):
    if len(times)<3:
        raise AlignmentError("双边对齐至少需要三个同步时刻", shared=len(times))
    cx,mx = _origin(X,"A")
    cy,my = _origin(Y,"B")
    p,q = (X-cx)/mx,(Y-cy)/my
    initial, diag = _start(A,B,p,q)
    trace = {}
    try:
        model,it,w,sr,st,values,sd = _refine(initial,A,B,p,q,trace=trace)
        diag.update(_excitation(A,B,p,q,model,w,sr,st,sd))
    except AlignmentError as exc:
        exc.diagnostics.setdefault("solver",trace)
        raise
    diag["solver"] = trace
    U,V,s,a,b = model
    s = float(s*my/mx)
    a,b = cy+my*a-s*(U@cx),my*b
    rr,dt = _errors((U,V,s,a,b),A,B,X,Y)
    diag.update(shared=len(times), iterations=it, rank=len(values),
                normalized_jacobian_singular_values=values.tolist(),
                length_units_A=float(mx), length_units_B=float(my),
                rotation_sigma_rad=float(sr), translation_sigma_B=float(st*my),
                rotation_rad=_summary(rr), translation_norm=_summary(dt),
                weights=_summary(w))
    return dict(U=U,V=V,s=s,a=a,b=b,times=times.copy(),rotation_rad=rr,
                translation_norm=dt,weights=w,diagnostics=diag)


def _cross(data, train, test):
    part = [a[train] for a in data]
    info = dict(fit_times=part[0].tolist(),test_times=data[0][test].tolist())
    try:
        result = _fit(*part)
    except AlignmentError as exc:
        return dict(**info, status="unidentifiable", diagnostics=exc.diagnostics)
    tr = tuple(result[k] for k in ("U","V","s","a","b"))
    rr,dt = _errors(tr, *(a[test] for a in data[1:]))
    transform = {k:np.asarray(v).tolist() for k,v in zip(("U","V","s","a","b"),tr)}
    return dict(**info,status="ok",transform=transform,rotation_rad=rr.tolist(),
                translation_norm=dt.tolist(),rotation_summary=_summary(rr),
                translation_summary=_summary(dt),fit_diagnostics=result["diagnostics"])


def align(A, B):
    """返回 U,V,s,a,b、同步时间、所有残差与连续权重、诊断和分段交叉检验。

    每半段独立重估全部十三个参数，不借用全段拟合或另一段的姿态。
    两个地图本身可能使用各自全序列标定，交叉检验不等同于外部真值。
    """
    first,second = _read(A,"A"),_read(B,"B")
    shared = sorted(first.keys() & second.keys())
    coverage = dict(shared=len(shared), only_A=sorted(first.keys()-second.keys()),
                    only_B=sorted(second.keys()-first.keys()))
    if len(shared)<3:
        raise AlignmentError("双边对齐至少需要三个同步时刻", **coverage)
    RA,X = map(np.stack,zip(*(first[t] for t in shared)))
    RB,Y = map(np.stack,zip(*(second[t] for t in shared)))
    data = np.asarray(shared),RA,RB,X,Y
    try:
        result = _fit(*data)
    except AlignmentError as exc:
        exc.diagnostics.update(coverage)
        raise
    result["diagnostics"].update(coverage)
    k = len(shared)//2
    early,late = slice(None,k),slice(k,None)
    result["cross_validation"] = dict(early_to_late=_cross(data,early,late),
                                      late_to_early=_cross(data,late,early))
    return result
