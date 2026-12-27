"""固定合并后的点号和全部原始测量，重新进行静态与运动的联合优化。"""
import json
import os
from pathlib import Path
import sys

import numpy as np

from bundle import refine, reprojection
from static_constraints import load


def require(condition, message):
    if not condition:
        raise ValueError(message)


def centers(r):
    return -np.einsum("nji,nj->ni",r["R"],r["t"])


def describe(rows, error):
    n = np.linalg.norm(error,axis=1)
    require(np.isfinite(n).all() and len(n)==len(rows),"存在无效残差")
    _,i = np.unique(rows[:,0],return_inverse=True)
    ordered = np.argsort(i)
    groups = np.split(n[ordered],np.cumsum(np.bincount(i))[:-1])
    return dict(n=len(n), frames=len(groups), median_px=float(np.median(n)),
                p95_px=float(np.percentile(n,95)), max_px=float(n.max()),
                median_of_frame_medians_px=float(np.median([np.median(x) for x in groups])))


def prepare(m):
    r = {k:m[k] for k in ("R","t","K","dist")}
    x,rot,pos,times = (m[k] for k in ("xyz","rot","pos","times"))
    rows,ref,base = m["rows"],int(m["reference"]),tuple(map(int,m["base"]))
    require(rows.ndim==2 and rows.shape[1]==4 and len(rows)>0 and rows.dtype.kind in "iu"
            and np.all(rows>=0),"原始观测表无效")
    require(len(np.unique(rows[:,[0,1,3]],axis=0))==len(rows)
            and len(np.unique(rows[:,:3],axis=0))==len(rows),"同帧同机有重复检测或点号")
    stamps,fi = np.unique(rows[:,0],return_inverse=True)
    require(np.array_equal(stamps,times) and rot.shape==(len(times),3,3)
            and pos.shape==(len(times),3) and ref in times,"位姿时间集合改变或参考时刻无解")
    require(len(base)==2 and len(set(base))==2 and min(base)>=0 and max(base)<len(r["R"]),
            "基线定义无效")
    ci,pi = rows[:,1],rows[:,2]
    require(ci.max()<len(r["R"]) and pi.max()<len(x) and m["xy"].shape==(len(rows),2),
            "相机、点号或像点表越界")
    data = (fi,ci,pi,m["xy"])
    state = (r,x,rot,pos)
    err,z = reprojection(*state,*data)
    require(np.all(z>0) and m["residual"].shape==err.shape
            and np.allclose(err,m["residual"],rtol=1e-9,atol=1e-7),"输入表投影不一致")
    return state,data,int(np.searchsorted(times,ref)),base


def solve(m,static):
    state,data,ref,base = prepare(m)
    r,x,rot,pos = state
    c = centers(r)
    length = np.linalg.norm(c[base[1]]-c[base[0]])
    require(np.isfinite(length) and length>0,"参考基线长度无效")
    # 固定标号和六维参照，静态与动态使用同一损失及像素尺度。
    # 达到迭代上限仅表示按计划停止，不能据此断言达到全局最优。
    updated,losses = refine(state,data,ref,anchor=base,intrinsics=True,static=static,
                            scale=1.5,steps=20)
    rr,xx,angles,trans = updated
    cc = centers(rr)
    require(np.array_equal(angles[ref],rot[ref]) and np.array_equal(trans[ref],pos[ref])
            and np.array_equal(rr["R"][base[0]],r["R"][base[0]])
            and np.array_equal(rr["t"][base[0]],r["t"][base[0]]),"参考坐标系漂移")
    new_length = np.linalg.norm(cc[base[1]]-cc[base[0]])
    require(abs(length-new_length)<=1e-11*length,"参考基线长度改变")
    require(np.isfinite(losses).all() and (np.diff(losses)<0).all(),"联合目标未严格下降")
    err,z = reprojection(*updated,*data)
    require(np.all(z>0),"优化后观测深度非正")
    model = dict(m,**rr,xyz=xx,rot=angles,pos=trans,residual=err)
    require(all(np.array_equal(model[k],m[k]) for k in ("xy","rows","times","reference","base")),
            "原始证据、点号或顺序改变")
    before = describe(m["rows"],m["residual"])
    after = describe(m["rows"],err)
    delta = np.linalg.norm(err,axis=1)-np.linalg.norm(m["residual"],axis=1)
    report = dict(before=before,after=after,decreased=int(np.sum(delta<0)),
                  increased=int(np.sum(delta>0)),unchanged=int(np.sum(delta==0)),
                  iterations=len(losses)-1, iteration_cap=20, objective=list(map(float,losses)),
                  cameras=len(r["R"]), motion_cameras=np.unique(data[1]).tolist(),
                  center_shift_in_baselines=(np.linalg.norm(cc-c,axis=1)/length).tolist(),
                  focal_shift_px=(rr["K"][:,0,0]-r["K"][:,0,0]).tolist(),
                  radial_shift=(rr["dist"][:,0]-r["dist"][:,0]).tolist(),
                  definition="同一批训练记录重拟合。目标含静态背景。仅列运动观测残差，不能作为独立验证。")
    return model,report


def run(source,background,folder):
    out = Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    with np.load(source,allow_pickle=False) as f:
        m = {k:f[k] for k in f.files}
    static = load(background,len(m["R"]))
    model,report = solve(m,static)
    with (out/"map.npz").open("xb") as fp:
        np.savez(fp,**model)
    with (out/"joint_refine.json").open("x",encoding="utf8") as fp:
        json.dump(report,fp,ensure_ascii=False,indent=2,allow_nan=False)
    print("保留全部观测",report["after"]["n"],"接受步数",report["iterations"],flush=True)


if __name__=="__main__":
    if len(sys.argv)!=3:
        raise SystemExit("joint_refine.py <已统一点号的模型> <静态标定目录>")
    run(*sys.argv[1:],os.environ["OUTPUT"])
