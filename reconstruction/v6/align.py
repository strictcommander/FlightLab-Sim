"""两组独立刚体序列的双边相似对齐。只读取各自 load_map 返回值的 poses。

R_B = U R_A V.T，t_B = s U t_A + a - R_B b，s > 0。
机体坐标 x_B = s V x_A + b，世界坐标 y_B = s U y_A + a。
输入位姿把机体坐标变到各自世界坐标。时间按精确整数索引相交，不补帧。
"""
from itertools import combinations
from math import ceil, comb, log, log1p, sqrt

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2


_EPS = np.finfo(float).eps
_I = np.eye(3)
_G = np.cross(_I[:, None, :], _I[None, :, :]).transpose(0, 2, 1)
_MEDIAN = sqrt(chi2.ppf(.5, 3))
_CUTOFF = chi2.ppf(.95, 6)


class AlignmentError(ValueError):
    """输入异常或运动不足时给出原因和诊断，不返回替代变换。"""

    def __init__(self, reason, **details):
        super().__init__(reason)
        self.diagnostics = dict(reason=reason, **details)


def _read(group, name):
    if not isinstance(group, (tuple, list)) or len(group) < 3 or not isinstance(group[2], dict):
        raise AlignmentError("输入必须是 load_map 返回的序列", group=name)
    out = {}
    for t, pose in group[2].items():
        if isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, np.integer)):
            raise AlignmentError("时刻必须是整数索引", group=name, time=repr(t))
        info = dict(group=name, time=int(t))
        try:
            R0, p0 = pose
            R, p = np.asarray(R0), np.asarray(p0)
            if R.dtype.kind not in "iuf" or p.dtype.kind not in "iuf":
                raise TypeError
            eps = np.finfo(R.dtype).eps if R.dtype.kind=="f" else _EPS
            R, p = R.astype(float), p.astype(float)
        except (ValueError, TypeError, OverflowError) as exc:
            raise AlignmentError("位姿须为实数旋转和平移", **info) from exc
        if R.shape != (3,3) or p.shape != (3,) or not (np.isfinite(R).all() and np.isfinite(p).all()):
            raise AlignmentError("位姿维度或有限性异常", **info)
        defect = float(np.linalg.norm(R.T@R-_I))
        det = float(np.linalg.det(R))
        if not np.isfinite([det,defect]).all() or max(abs(det-1), defect) > max(sqrt(_EPS), 64*eps):
            raise AlignmentError("输入矩阵不属于 SO(3)", determinant=det, orthogonality=defect, **info)
        out[int(t)] = (R,p)
    return out


def _summary(x):
    return dict(count=len(x), median=float(np.median(x)), p95=float(np.percentile(x,95)),
                maximum=float(np.max(x)), rms=float(np.linalg.norm(x)/sqrt(len(x))))


def _origin(P, label):
    center = np.median(P, axis=0)
    mag = np.linalg.norm(P-center)/sqrt(len(P))
    if not np.isfinite(mag) or mag <= 32*_EPS*np.max(np.abs(P)):
        raise AlignmentError("平移无变化或低于输入数值分辨率，尺度不可辨", group=label)
    return center, mag


def _project(matrix):
    left, values, right = np.linalg.svd(matrix)
    if values[-1] <= 32*_EPS*values[0]:
        return None
    return left@right


def _rotation(A, B):
    # M 的作用为 V -> mean(B_i V A_i.T)。M.T M 等于所有有序时刻对的
    # 相对旋转共轭算子平均，避免选择参考帧，也不依赖半周旋转向量的符号。
    M = np.einsum("nij,nkl->ikjl", B, A).reshape(9,9)/len(A)
    L, s, Rt = np.linalg.svd(M)
    if s[0]-s[1] <= 128*_EPS:
        return None
    U, V = L[:,0].reshape(3,3), Rt[0].reshape(3,3)
    su, sv = np.sign(np.linalg.det(U)), np.sign(np.linalg.det(V))
    if su != sv or not su:
        return None
    U, V = _project(su*U), _project(sv*V)
    return (U,V) if U is not None and V is not None else None


def _relative(U, B, X, Y):
    # 消去世界平移，相当于在所有相对运动上求尺度与机体原点变化。
    bm, xm, ym = B.mean(axis=0), X.mean(axis=0), Y.mean(axis=0)
    H = np.column_stack((((X-xm)@U.T).ravel(), (bm-B).reshape(-1,3)))
    v, _, rank, _ = np.linalg.lstsq(H, (Y-ym).ravel(), rcond=128*_EPS)
    s, b = v[0], v[1:]
    if rank < 4 or s <= 0 or not np.isfinite(v).all():
        return None
    return float(s), ym-s*U@xm+bm@b, b


def _draws(n):
    # 最小样本是三个时刻。多数为好观测时，全抽到好时刻的单次概率下界
    # 决定重复次数，使全部错过的概率低于双精度舍入量。小集全部枚举。
    count = comb(n,3)
    lower = comb(n//2+1,3)/count
    if n > 3:
        yield np.arange(n)
    if n == 3 or lower == 1:
        yield np.arange(n)
        return
    budget = ceil(log(_EPS)/log1p(-lower))
    if count <= budget:
        for draw in combinations(range(n),3):
            yield np.array(draw)
    else:
        rng = np.random.default_rng(0)
        for _ in range(budget):
            yield rng.choice(n, 3, replace=False)


def _diff(model, A, B, X, Y):
    U,V,s,a,b = model
    return (U@A-B@V)/sqrt(2), s*(X@U.T)+a-b@B.transpose(0,2,1)-Y


def _start(A, B, X, Y):
    score, best = np.inf, None
    info = dict(draws=0, identifiable_rotation=0, positive_full_rank=0)
    for ids in _draws(len(A)):
        info["draws"] += 1
        pair = _rotation(A[ids],B[ids])
        if pair is None:
            continue
        info["identifiable_rotation"] += 1
        tr = _relative(pair[0], B[ids], X[ids], Y[ids])
        if tr is None:
            continue
        info["positive_full_rank"] += 1
        current = (*pair, *tr)
        dr, dt = _diff(current, A,B,X,Y)
        # 最小中位平方只负责初值。每个初值均用所有同步姿态评分。
        cost = np.median(np.sum(dr*dr,axis=(1,2))+np.sum(dt*dt,axis=1))
        if cost < score:
            best, score = current, cost
    if best is None:
        reason = ("双边旋转有歧义或旋转激励退化" if not info["identifiable_rotation"]
                  else "相对平移不能识别正尺度或机体原点")
        for label, series in (("A",A),("B",B)):
            H = (series-series.mean(axis=0)).reshape(-1,3)/sqrt(len(series))
            info["rotation_singular_"+label] = np.linalg.svd(H,compute_uv=False).tolist()
        raise AlignmentError(reason, **info)
    return best, info


def _system(model, A, B, X, Y):
    U,V,s,a,b = model
    n = len(X)
    dr, dt = _diff(model,A,B,X,Y)
    rn = np.linalg.norm(dr,axis=(1,2))
    tn = np.linalg.norm(dt,axis=1)
    # 三维各向同性误差范数的中位数换算为单分量尺度。
    sr = max(float(np.median(rn))/_MEDIAN, 128*_EPS)
    st = max(float(np.median(tn))/_MEDIAN, 128*_EPS*(1+s+np.linalg.norm(a)+np.linalg.norm(b)))
    # 六维联合残差的 Geman-McClure 权重。所有观测保留各自的连续正权重。
    w = (1+((rn/sr)**2+(tn/st)**2)/_CUTOFF)**-2
    J = np.zeros((n,12,13))
    # SO(3) 左扰动，尺度使用对数坐标，不以截断方式制造正尺度。
    J[:,:9,:3] = np.einsum("kij,njl->nilk", _G,U@A).reshape(n,9,3)/sqrt(2)
    J[:,:9,3:6] = -np.einsum("nij,kjl->nilk", B,_G@V).reshape(n,9,3)/sqrt(2)
    z = s*(X@U.T)
    J[:,9:,:3] = np.einsum("kij,nj->nik", _G,z)
    J[:,9:,6] = z
    J[:,9:,7:10] = _I
    J[:,9:,10:] = -B
    rw = np.sqrt(w)[:,None]/np.r_[np.full(9,sr),np.full(3,st)]
    error = np.column_stack((dr.reshape(n,9),dt))*rw
    matrix = (J*rw[:,:,None]).reshape(-1,13)
    return matrix,error.ravel(),w,sr,st


def _step(J, e):
    size = np.linalg.norm(J,axis=0)
    if (size <= 0).any() or not np.isfinite(size).all():
        raise AlignmentError("联合观测中存在零信息方向")
    L,s,Rt = np.linalg.svd(J/size,full_matrices=False)
    rank = int(np.count_nonzero(s > max(J.shape)*_EPS*s[0]))
    if rank < 13:
        raise AlignmentError("双边姿态和尺度联合方程秩不足", rank=rank, singular_values=s.tolist())
    step = -(Rt.T@((L.T@e)/s))/size
    sd = float(np.linalg.norm(Rt[:,6]/s)/size[6])
    return step,s,sd


def _update(model, step):
    U,V,s,a,b = model
    dU,dV = Rotation.from_rotvec(step[:6].reshape(2,3)).as_matrix()
    return dU@U,dV@V,s*np.exp(step[6]),a+step[7:10],b+step[10:]


def _increment(u):
    # Rodrigues 指数减单位矩阵的稳定形式，避免小角度时直接相减丢失精度。
    phi = np.linalg.norm(u)
    K = np.einsum("k,kij->ij",u,_G)
    return np.sinc(phi/np.pi)*K + 0.5*np.sinc(phi/(2*np.pi))**2*(K@K)


def _change(model, step, A,B,X,w,sr,st):
    U,V,s,_,_ = model
    dU,dV = _increment(step[:3])@U, _increment(step[3:6])@V
    dr = (dU@A-B@dV)/sqrt(2)
    dt = s*(X@(dU+np.expm1(step[6])*(U+dU)).T) + step[7:10] - B@step[10:]
    return (np.column_stack((dr.reshape(len(X),9)/sr,dt/st))*np.sqrt(w[:,None])).ravel()


def _refine(initial, A,B,X,Y):
    model = initial
    for it in range(80):
        J,e,w,sr,st = _system(model,A,B,X,Y)
        step,values,sd = _step(J,e)
        predicted = np.linalg.norm(J@step)
        if (np.linalg.norm(step) <= 256*_EPS*(1+np.linalg.norm(model[3])+np.linalg.norm(model[4]))
                or predicted <= sqrt(_EPS)*np.linalg.norm(e)):
            return model, it, w, sr, st, values, sd
        alpha = 1.
        # 固定本次权重做下降检查。若目标未下降，不接受这一步。
        while alpha > _EPS:
            offset = alpha*step
            if abs(offset[6])+abs(log(model[2])) < log(np.finfo(float).max):
                change = _change(model,offset,A,B,X,w,sr,st)
                if (2*e+change)@change < 0:
                    model = _update(model,offset)
                    break
            alpha *= .5
        if alpha <= _EPS:
            return _failed_update("联合方程不能产生下降方向", it, model, A,B,X,Y,w,sr,st,values,sd)
    return _failed_update("稳健对齐未收敛", it+1, model, A,B,X,Y,w,sr,st,values,sd)


def _failed_update(reason,it,model,A,B,X,Y,w,sr,st,values,sd):
    # 失败时只保留诊断。没有收敛的候选变换不向调用方暴露。
    try:
        condition = _excitation(A,B,X,Y,model,w,sr,st,sd)
    except AlignmentError as exc:
        condition = exc.diagnostics
    rr,dt = _errors(model,A,B,X,Y)
    raise AlignmentError(reason, iterations=it, rank=len(values),
                         normalized_jacobian_singular_values=values.tolist(),
                         last_rotation_rad=_summary(rr), last_translation_normalized=_summary(dt),
                         last_observability=condition)


def _excitation(A,B,X,Y,model,w,sr,st,sd):
    """消去两个原点变化，分别量化旋转与尺度的独立信息。"""
    U,V,s,a,b = model
    sw = w.sum()
    n_eff = float(sw**2/(w@w))
    if n_eff <= 2:
        raise AlignmentError("平移方程的有效剩余自由度不足", effective_poses=n_eff)
    def centered(data):
        delta = data - np.average(data,axis=0,weights=w)
        return (delta*np.sqrt(w/sw).reshape((-1,)+(1,)*(data.ndim-1))).reshape(3*len(w),-1)
    HA, HB = centered(A), centered(B)
    LA,va,_ = np.linalg.svd(HA,full_matrices=False)
    L,vb,_ = np.linalg.svd(HB,full_matrices=False)
    x,y = centered(X).ravel(),centered(Y).ravel()
    # 两边分别消去各自的固定转心。不可用 B 的带噪旋转解释 A 的轨迹，
    # 否则共同的旋转误差本身就可能产生虚假的平移信号。
    free_a = x-LA@(LA.T@x)
    free_b = y-L@(L.T@y)
    transported = s*(free_a.reshape(-1,3)@U.T).ravel()
    px,py = np.linalg.norm(free_a),np.linalg.norm(free_b)
    gap = np.linalg.norm(transported-free_b)
    corr = float(transported@free_b/(s*px*py)) if s*px*py > 0 else None
    floor_r = sr*sqrt(chi2.ppf(.95,2*(n_eff-1))/n_eff)
    floor_t = st*sqrt(chi2.ppf(.95,3*n_eff-6)/n_eff)
    rsig, tsig = min(va[-1],vb[-1]), min(s*px,py)
    info = dict(effective_poses=n_eff, rotation_singular_A=va.tolist(), rotation_singular_B=vb.tolist(),
                scale_excitation_A=float(px), scale_excitation_B=float(py),
                rotation_noise_bound=float(floor_r), scale_noise_bound=float(floor_t),
                scale_log_sd_conditional=sd, independent_motion_gap=float(gap),
                independent_motion_correlation=corr)
    # 由局部各向同性噪声和有效样本数得到的可辨性诊断，不是绝对标定精度。
    if rsig <= max(128*_EPS,floor_r):
        raise AlignmentError("旋转变化不足以区分双边坐标轴", **info)
    # 两边实测的剩余运动必须互相预测得比各自纯绕定点模型更好。
    if gap >= tsig:
        raise AlignmentError("消去固定转心后，两组剩余平移不能互相预测，尺度不可辨", **info)
    if tsig <= max(128*_EPS,floor_t) or not np.isfinite(sd) or sd*np.sqrt(chi2.ppf(.95,1)) >= 1:
        raise AlignmentError("尺度不能与原点变化及测量噪声区分", **info)
    return info


def _errors(model, A,B,X,Y):
    U,V,s,a,b = model
    dr = (U@A@V.T)@B.transpose(0,2,1)
    dt = s*(X@U.T)+a-B@b-Y
    return Rotation.from_matrix(dr).magnitude(),np.linalg.norm(dt,axis=1)


def _fit(times, A,B,X,Y):
    if len(times)<3:
        raise AlignmentError("双边对齐至少需要三个同步时刻", shared=len(times))
    cx,mx = _origin(X,"A")
    cy,my = _origin(Y,"B")
    p,q = (X-cx)/mx,(Y-cy)/my
    initial, diag = _start(A,B,p,q)
    model,it,w,sr,st,values,sd = _refine(initial,A,B,p,q)
    diag.update(_excitation(A,B,p,q,model,w,sr,st,sd))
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
