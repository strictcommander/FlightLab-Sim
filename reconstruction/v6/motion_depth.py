"""用已解运动和原片纹理估计相对深度。点位不依赖外包络，禁止反馈给建图过程。

首帧光线方向固定，前后各一帧估计同一材料点的逆深度。
另以前后各一帧作位置复核，只用于检查，不能重新估计点位。
"""
from pathlib import Path
import csv
import json

import numpy as np


def inverse_interval(tr, source_error):
    """按去畸变成像平面的误差半径，限制同一材料点在首帧的逆深度。

    将两帧成像等式投到视差方向。首帧和末帧均允许在误差圆盘内移动，
    首帧误差对末帧深度分母的影响一起保留。不用逆深度拟合残差估计容差。
    区间是必要条件，区间相交不能证明在同一物体上。
    """
    b = tr["B"]
    d = tr["d"]
    e = tr["target_error"]
    span = np.linalg.norm(b,axis=1)
    valid = tr["valid"] & np.isfinite(span) & (span>0)
    axis = np.divide(b,span[:,None],out=np.zeros_like(b),where=valid[:,None])
    shift = (axis*d).sum(axis=1)
    # 允许首帧光线改变，计算该变化在末帧视差方向上可能产生的最大偏移。
    mat = tr["anchor_xy"]
    shear = axis[:,0:1]*mat[:,0,:]+axis[:,1:2]*mat[:,1,:]
    h = tr["az"]+source_error*tr["anchor_z"]
    slack = source_error*np.linalg.norm(shear,axis=1)+e*h
    z = tr["tz"]
    lower,upper = np.zeros_like(span),np.full_like(span,np.inf)
    # 三个半空间分别来自深度为正与有向投影误差的两侧界限。
    for a,g in ((np.full_like(span,-z),h),(span-e*z,shift+slack),(-span-e*z,-shift+slack)):
        valid &= np.isfinite(a) & np.isfinite(g) & ((a!=0) | (g>=0))
        edge = np.divide(g,a,out=np.zeros_like(span),where=(a!=0)&valid)
        lower = np.where(a<0,np.maximum(lower,edge),lower)
        upper = np.where(a>0,np.minimum(upper,edge),upper)
    # 单次观测本身不能解释或不具备视差时，不用它给另一时刻定性。
    valid &= (upper>0) & (lower<=upper) & np.isfinite(lower)
    return lower,upper,valid


def observations(track, focal, projected, rotation, factor):
    """换算到以焦距为尺度的去畸变平面，计算首帧误差的影响。"""
    jac = rotation[None,:2,:2]-projected[:,:2,None]*rotation[None,2:3,:2]
    return dict(track, anchor_xy=jac*focal[None,:,None]/focal[None,None,:],
                anchor_z=np.linalg.norm(rotation[2,:2]/focal),
                target_error=np.full(len(projected),factor*track["sigma"],dtype=float))


def fit_inverse(near):
    """固定中心光线。用两次近邻观测的加权投影方程求标量逆深度。"""
    if len(near)!=2:
        raise ValueError("逆深度只由对称近邻估计")
    error = np.maximum(near[0]["target_error"],near[1]["target_error"])
    first,second = (inverse_interval(tr,error) for tr in near)
    low,high = np.maximum(first[0],second[0]),np.minimum(first[1],second[1])
    bounded = first[2] & second[2] & (low>0) & np.isfinite(high) & (low<=high)
    info = sum((p["B"]**2).sum(axis=1)/p["sigma"]**2 for p in near)
    num = sum((p["B"]*p["d"]).sum(axis=1)/p["sigma"]**2 for p in near)
    rho = np.divide(num,info,out=np.zeros_like(info),where=info>0)
    usable = bounded & (info>0) & (rho>=low) & (rho<=high)
    return rho,low,high,bounded,usable


def verify_rays(rho, tracks):
    """检查物点在每个邻帧都在相机前方，并给出原始观测对应的像素偏差。"""
    residuals=[]
    passed=[]
    for p in tracks:
        z = p["az"]+p["tz"]*rho
        diff = np.linalg.norm(p["B"]*rho[:,None]-p["d"],axis=1)
        err = np.divide(diff,z,out=np.full_like(diff,np.inf),where=z>0)
        residuals.append(err)
        passed.append(p["valid"] & (z>0) & np.isfinite(err) & (err<=p["target_error"]))
    return np.column_stack(residuals),np.column_stack(passed)


def summary(x):
    if not len(x):
        return dict(n=0)
    return dict(n=len(x),median=float(np.median(x)),p95=float(np.percentile(x,95)),maximum=float(np.max(x)))


def measure(xy, rays, foreground, tracks, transforms, frames, focal, factor, motion_evidence):
    """按观测逐项保留未决。外层传入的相机及机体姿态仅来自当次建图分区。"""
    n = len(xy)
    if not np.isfinite(factor) or factor<=0 or not np.all(np.isfinite(focal)) or np.any(focal<=0):
        raise ValueError("像素尺度无效")
    if len(tracks)!=4 or len(transforms)!=4 or len(frames)!=4:
        raise ValueError("需要前后近邻和前后远邻")
    if xy.shape!=(n,2) or rays.shape!=(n,3) or foreground.shape!=(n,) or motion_evidence.shape!=(n,4):
        raise ValueError("纹理观测数量不匹配")
    if not (frames[2]<frames[0]<frames[1]<frames[3]):
        raise ValueError("近邻和复核帧时序有误")
    # 两条近邻观测独立求值，远邻复核只给出标记。
    def view(k):
        r,q = transforms[k]
        return observations(tracks[k],focal,q,r,factor)

    near = [view(0),view(1)]
    rho,low,high,bounded,usable = fit_inverse(near)
    close,close_ok = verify_rays(rho,near)
    paired = foreground & np.logical_and.reduce([p["valid"] for p in near])
    moving = paired & motion_evidence[:,:2].all(axis=1)
    bracketed = moving & bounded
    located = moving & usable & close_ok.all(axis=1)
    far = [view(2),view(3)]
    distant,distant_ok = verify_rays(rho,far)
    matched = located & np.logical_and.reduce([p["valid"] for p in far])
    checkable = matched & motion_evidence[:,2:].all(axis=1)
    visible = checkable & np.isfinite(distant).all(axis=1)
    accepted = visible & distant_ok.all(axis=1)
    rows = np.flatnonzero(located)
    counts = dict(cells=n,foreground=int(foreground.sum()),paired=int(paired.sum()),
                  moving=int(moving.sum()),bounded=int(bracketed.sum()),located=len(rows),
                  matched=int(matched.sum()),checkable=int(checkable.sum()),visible=int(visible.sum()),accepted=int(accepted.sum()))
    if np.any(np.diff(list(counts.values()))>0):
        raise ValueError("检验分母关系错误")
    camera = rays[rows] / rho[rows,None]
    table = dict(cell=rows,xy=xy[rows],xyz_camera=camera,depth=camera[:,2],
                 near_depth=1./high[rows],far_depth=1./low[rows],near_error=close[rows],
                 checked=checkable[rows],visible=visible[rows],verified=accepted[rows],
                 check_error=np.where(visible[rows,None],distant[rows],np.nan),
                 check_tolerance=np.stack([p["target_error"][rows] for p in far],axis=1))
    return table, counts


def from_tracks(xy, rays, foreground, tracks, models, frames, k, distortion, factor):
    """所有配对都须有可分辨的像移。只用两个近邻求点位。"""
    from material import _rays
    focal = np.asarray([k[0,0],k[1,1]])
    transforms=[]
    moves=[]
    for p,(r,_) in zip(tracks,models,strict=True):
        uv = _rays(p["uv"],k,distortion)
        shift = np.linalg.norm((uv[:,:2]-rays[:,:2])*focal,axis=1)
        moves.append(p["valid"] & (shift>factor*p["sigma"]))
        transforms.append((r,uv))
    return measure(xy,rays,foreground,tracks,transforms,frames,focal,factor,np.column_stack(moves))


def body_frame(table, r, t):
    """将中心帧相机坐标还原到本次测得的机体系，变换正向与投影保持一致。"""
    center = table["xyz_camera"]
    points = (center-t)@r
    if not np.all(np.isfinite(points)) or not np.allclose(points@r.T+t,center,rtol=1.e-8,atol=1.e-8):
        raise ValueError("机体系与原相机位置不一致")
    return points


_FIELDS = dict(camera=(np.int32,()),frame=(np.int64,()),cell=(np.int32,()),
               neighbors=(np.int64,(4,)),xy=(float,(2,)),xyz=(float,(3,)),depth=(float,()),
               near_depth=(float,()),far_depth=(float,()),near_error=(float,(2,)),
               checked=(bool,()),visible=(bool,()),verified=(bool,()),
               check_error=(float,(2,)),check_tolerance=(float,(2,)))
_STEPS = ("cells","foreground","paired","moving","bounded","located","matched","checkable","visible","accepted")


def append_frame(data, frame, camera, frames, xyz):
    """时间写原片帧号。局部下标不用于跨分区比较。"""
    count=len(xyz)
    if not 0<=camera<4 or len(frames)!=4 or not frames[2]<frames[0]<frame<frames[1]<frames[3]:
        raise ValueError("时刻或相机号不符")
    return dict(data,frame=np.full(count,frame),camera=np.full(count,camera),
                neighbors=np.tile(frames,(count,1)),xyz=xyz)


def gather(tables):
    arrays={}
    for key,(dtype,tail) in _FIELDS.items():
        if tables:
            values=np.concatenate([np.asarray(item[key],dtype=dtype) for item in tables])
        else:
            values=np.empty((0,)+tail,dtype=dtype)
        arrays[key]=values
    n=len(arrays["cell"])
    for key,(_,tail) in _FIELDS.items():
        value=arrays[key]
        if value.shape!=(n,)+tail:
            raise ValueError("测量表形状错误 "+key)
        if key=="check_error":
            if not np.array_equal(np.isfinite(value).all(axis=1),arrays["visible"]):
                raise ValueError("远邻复核状态和误差不一致")
        elif not np.isfinite(value).all():
            raise ValueError("非有限测量 "+key)
    x=arrays
    if (np.any(x["near_depth"]<=0) or np.any(x["near_depth"]>x["depth"]) or
            np.any(x["far_depth"]<x["depth"]) or np.any(x["visible"]&~x["checked"]) or
            not np.array_equal(x["verified"],x["visible"]&(x["check_error"]<=x["check_tolerance"]).all(axis=1))):
        raise ValueError("深度或复核状态不符")
    key=np.column_stack([x["camera"],x["frame"],x["cell"]])
    if len(np.unique(key,axis=0))!=n:
        raise ValueError("同一测量重复")
    return arrays


def export_motion(out,views,tables):
    """保存所有近邻有解的测量。复核未通过与无从复核的记录分列。"""
    out=Path(out)
    if len({(v["frame"],v["c"]) for v in views})!=len(views) or any(
            ("counts" in v)==("reason" in v) for v in views):
        raise ValueError("视图重复或缺少测量结果与未测原因")
    arrays=gather(tables)
    counts={key:sum(v.get("counts",{}).get(key,0) for v in views) for key in _STEPS}
    n=len(arrays["cell"])
    ok=arrays["verified"]
    visible=arrays["visible"]
    checked=arrays["checked"]
    if (counts["located"]!=n or counts["accepted"]!=int(ok.sum()) or
            counts["checkable"]!=int(checked.sum()) or counts["visible"]!=int(visible.sum()) or
            np.any(np.diff(list(counts.values()))>0)):
        raise ValueError("测量分母与明细不符")
    depth_ratio=(arrays["far_depth"]-arrays["near_depth"])/arrays["depth"]
    metrics=dict(views=len(views),used=sum("counts" in v for v in views),counts=counts,
                 unresolved=int((~checked).sum()),contradicted=int((checked&~ok).sum()),
                 check_residual_px=summary(arrays["check_error"][visible].ravel()),
                 accepted_residual_px=summary(arrays["check_error"][ok].ravel()),
                 depth_span_rel=summary(depth_ratio),accepted_span_rel=summary(depth_ratio[ok]),
                 notes=["选取图像中的前景纹理，同一台相机前后各一个可用近邻估计深度，再各用一个更远时刻核对。",
                        "各时刻均取自本次建图分区。已有位姿作为条件，核对帧也曾用于建图，不能视为留出试验。",
                        "坐标和深度使用本次基线相对单位。范围由给定像素容差和固定相机与运动参数推出，不是置信区间。",
                        "仅在前后各两帧皆有光流尺度时计算近邻解。逐点复核未决或矛盾仍保留原解，不可测误差留空。",
                        "每行是一次纹理测量。同一材料点可在不同时刻重复出现，不按唯一三维点计数。"])
    with (out/"motion_depth.npz").open("xb") as fp:
        np.savez(fp,**arrays)
    with (out/"motion_depth.json").open("x",encoding="utf8") as fp:
        json.dump(dict(report=metrics,frames=views),fp,ensure_ascii=False,allow_nan=False,indent=2)
    with (out/"motion_depth.csv").open("x",encoding="utf-8-sig",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow(("camera","frame","cell","u","v","X","Y","Z","depth","near_bound","far_bound",
                         "previous","next","earlier_check","later_check","near_prev_px","near_next_px",
                         "verified_earlier_px","verified_later_px","earlier_limit_px","later_limit_px","status"))
        for i in range(n):
            status="通过" if ok[i] else "未决" if not checked[i] else "深度非正" if not visible[i] else "偏差超限"
            errors=arrays["check_error"][i] if visible[i] else ("","")
            writer.writerow((arrays["camera"][i],arrays["frame"][i],arrays["cell"][i],*arrays["xy"][i],
                             *arrays["xyz"][i],arrays["depth"][i],arrays["near_depth"][i],arrays["far_depth"][i],
                             *arrays["neighbors"][i],*arrays["near_error"][i],*errors,*arrays["check_tolerance"][i],status))
    for suffix in ("csv","npz","json"):
        (out/("motion_depth."+suffix)).chmod(0o400)
    return metrics


def display_source(folder, meta, count, rig, poses):
    """核对原始测量表的视图来源和坐标系，按本次相机索引排列显示组。"""
    from material import _rays
    folder=Path(folder)
    summary_data=json.loads((folder/"motion_depth.json").read_text(encoding="utf8"))
    source=summary_data["frames"]
    report=summary_data["report"]
    with np.load(folder/"motion_depth.npz",allow_pickle=False) as raw:
        if set(raw.files)!=set(_FIELDS) or any(raw[k].dtype!=np.dtype(dtype) for k,(dtype,_) in _FIELDS.items()):
            raise ValueError("时序测深明细字段不符")
        a=gather([{k:raw[k] for k in _FIELDS}])
    eligible=set(int(j) for j in meta["train"]) if count==meta["blind"] else set(range(len(meta["frames"])))
    solved=sorted(eligible.intersection(poses))
    marks=meta["frames"]
    slots={i:k for k,i in enumerate(solved)}
    if len({(v["c"],v["i"]) for v in source})!=len(source) or len(source)!=report["views"]:
        raise ValueError("时序测深视图重复或计数不符")
    mark=np.where(a["verified"],1,np.where(a["checked"],2,3))
    groups=[]
    loc=0
    for v in source:
        c,i,f=v["c"],v["i"],v["frame"]
        if not 0<=c<count or i not in slots or marks[i]!=f:
            raise ValueError("来源视图不属于当前建图分区")
        if ("reason" in v)==("counts" in v):
            raise ValueError("测量结果或未决原因不明")
        if "reason" in v:
            continue
        idx=slots[i]
        if idx<2 or idx+2>=len(solved):
            raise ValueError("缺少前后复核时刻")
        neighbors=[marks[solved[idx+d]] for d in (-1,1,-2,2)]
        n=v["counts"]["located"]
        if n<0 or v["frames"]!=neighbors:
            raise ValueError("视图顺序或测量数有误")
        row=slice(loc,loc+n)
        if not (np.all(a["frame"][row]==f) and np.all(a["camera"][row]==c)
                and np.all(a["neighbors"][row]==np.asarray(neighbors))):
            raise ValueError("测量顺序与视图不符")
        if (v["counts"]["accepted"]!=int(a["verified"][row].sum()) or
                v["counts"]["checkable"]!=int(a["checked"][row].sum())):
            raise ValueError("逐图复核结果与明细不符")
        if n==0:
            continue
        # 依照调用者传入的位姿正向回到相机系，不能以不同批次拟合或平移对齐点云。
        R,t=poses[i]
        camera=(a["xyz"][row]@R.T+t)@rig["R"][c].T+rig["t"][c]
        rays=_rays(a["xy"][row],rig["K"][c],rig["dist"][c])
        if not np.allclose(camera,rays*a["depth"][row,None],rtol=1.e-8,atol=1.e-8):
            raise ValueError("测深坐标与本批模型不一致")
        groups.append(dict(name=str(meta["streams"][c]["id"]),frame=f,start=loc,stop=loc+n))
        loc+=n
    if loc!=len(mark) or loc!=report["counts"]["located"] or report["counts"]["accepted"]!=int(a["verified"].sum()):
        raise ValueError("测深分母与明细长度不一致")
    return groups, a["xyz"], mark
