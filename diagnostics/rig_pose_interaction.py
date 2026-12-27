"""冻结留机的相机与姿态互换诊断。不拟合、不校正、不使用照片或新的对应。

相机、点图和姿态共享训练信息。四机留时模型使用过目标机观测，
故换入其参数只用于检查补偿效应，不能用来报告留机精度。
"""
import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import resource
import sys
from time import monotonic
import numpy as np


TZ = timezone(timedelta(hours=8))
CASES = {"frozen":(0,0,0), "intrinsics":(1,0,0), "extrinsics":(0,1,0),
         "camera":(1,1,0), "pose":(0,0,1), "camera_pose":(1,1,1)}
GROUPS = ("all","01_more","2_more","tie")
COLUMNS = "index camera id raw_detection projection_x projection_y measured_x measured_y radius distance inside supported repeated front".split()


def require(flag, message):
    if not flag:
        raise ValueError(message)


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def write_csv(file, lines):
    with file.open("x", encoding="utf-8-sig", newline="") as f:
        stream=iter(lines)
        item=next(stream)
        writer=csv.DictWriter(f, fieldnames=list(item))
        writer.writeheader()
        writer.writerow(item)
        writer.writerows(stream)


def describe(values, key):
    stats = [None]*5
    if len(values):
        x=np.asarray(values,float)
        require(np.isfinite(x).all(), "错误值未单独计数")
        stats = list(map(float,(np.median(x),np.mean(x),np.percentile(x,95),np.sqrt(np.mean(x*x)),np.max(x))))
    return {key+"_"+s:v for s,v in zip(("median","mean","p95","rms","max"),stats)}


def read_model(path, full):
    keys = ["K","dist","R","t","times","base","reference","pos","rot","rows"]
    if not full:
        keys.append("xyz")
    # 四机模型只读姿态、相机和参与记录，绝不读入四机三维点或建立跨图点号对应。
    with np.load(path,allow_pickle=False) as f:
        x = {k:f[k] for k in keys}
    require(all(np.isfinite(v).all() for v in x.values()),"输入存在非有限值")
    require(np.all(np.diff(x["times"])>0) and len(x["times"])==len(x["rot"])==len(x["pos"]),
            "姿态数量或时序不一致")
    require(x["base"].tolist()==[0,1] and np.array_equal(x["R"][0],np.eye(3))
            and np.array_equal(x["t"][0],np.zeros(3)), "规范不是零号机、零一基线")
    for q in (x["rot"],x["R"]):
        require(np.allclose(q@q.transpose(0,2,1),np.eye(3),atol=1e-10,rtol=0)
                and np.allclose(np.linalg.det(q),1.,atol=1e-10,rtol=0),"姿态不是正旋转")
    require(len(x["K"])==4 and (x["dist"][:,2:]==0).all() and
            np.array_equal(x["K"][:,0,0],x["K"][:,1,1]),"相机投影模型不一致")
    return x


def inputs(root):
    three=read(root/"provenance/manifest.json")
    four=read(root/"timefit/manifest.json")
    tr=np.asarray(three["train"],int)
    require(three["blind"]==four["blind"]==3 and four["source_indices"]==three["train"]
            and four["train"]==list(range(len(tr))) and not four["test"] and not four["background"]
            and four["scope"]=="four_camera_training_times", "四机输入并非同一组训练时刻")
    raw=np.asarray(three["frames"],int)
    require(np.all(np.diff(raw)>0) and np.array_equal(raw[tr],four["frames"]), "原始帧号无法一一配对")
    for s, r in zip(three["streams"],four["streams"],strict=True):
        require(s["id"]==r["id"] and all([s[k][j] for j in tr]==r[k] for k in ("ticks","files")),
                "机位、文件标识或采集时间不一致")
    A=read_model(root/"training/model.npz",False)
    B=read_model(root/"timefit/map.npz",True)
    require(np.isin(A["times"],tr).all() and np.isin(B["times"],four["train"]).all()
            and set(A["rows"][:,1])=={0,1,2} and set(B["rows"][:,1])=={0,1,2,3},
            "相机参与范围或留时分区错误")
    checks=[]
    for meta,model,folder in ((three,A,"training"),(four,B,"timefit")):
        calib=read(root/folder/"cameras.json")
        centers = -np.einsum("nji,nj->ni",model["R"],model["t"])
        length = float(np.linalg.norm(centers[0]-centers[1]))
        ref = int(model["reference"])
        ix, = np.flatnonzero(model["times"]==ref)
        model["ref_index"]=ix
        frame = meta["frames"][ref]
        require(length>0 and abs(length-1.)<1e-10 and abs(calib["baseline_length"]-length)<1e-10
                and calib["baseline_pair"]==[0,1] and calib["unit"]=="relative"
                and frame==calib["origin_frame"],"冻结基线、参考帧或量纲不一致")
        require([s["id"] for s in meta["streams"]]==[s["id"] for s in calib["cameras"]],
                "校准中相机顺序不一致")
        for k in ("K","R","dist","t"):
            require(np.allclose(np.asarray([s[k] for s in calib["cameras"]]),model[k],rtol=0,atol=1e-10),
                    "校准文件与模型不符")
        checks.append(dict(folder=folder,reference_index=ref,frame=frame,
                           tick_ns=meta["streams"][3]["ticks"][ref],length=length,
                           base=model["base"].tolist(),poses=len(model["times"])))
    q_diff = float(np.linalg.norm(A["rot"][A["ref_index"]]-B["rot"][B["ref_index"]]))
    p_diff = float(np.linalg.norm(A["pos"][A["ref_index"]]-B["pos"][B["ref_index"]]))
    require(all(checks[0][k]==checks[1][k] for k in ("frame","tick_ns","base"))
            and max(q_diff,p_diff)<1e-10, "参考姿态或机体原点不同，不能直接换入")
    with np.load(root/"validation/validation.npz",allow_pickle=False) as data:
        require(data["columns"].tolist()==COLUMNS, "留机记录字段不兼容")
        rows=data["camera"]
    ti,ci,pi,di=rows[:,:4].astype(int).T
    require((ci==3).all() and np.isin(ti,A["times"]).all() and (rows[:,8]>0).all()
            and np.array_equal(rows[:,:4],np.column_stack((ti,ci,pi,di)))
            and np.isfinite(rows).all() and (pi>=0).all() and pi.max()<len(A["xyz"]), "原始检测或点号错误")
    with np.load(root/"training/identity.npz",allow_pickle=False) as data:
        require(np.array_equal(data["confirmed"][pi],rows[:,11]),"留机对应点号与三机训练图不符")
    # 通过冻结四机清单的 source_indices 将局部时刻反查到原训练清单。
    bt=tr[B["times"]]
    common=np.isin(ti,bt)
    i=np.flatnonzero(common)
    require(len(i)>0,"无两套姿态共同可用的观测")
    ix_a=np.searchsorted(A["times"],ti[i])
    ix_b=np.searchsorted(bt,ti[i])
    require(np.array_equal(A["times"][ix_a],bt[ix_b]),"共同姿态时刻错误")
    support=np.zeros((len(raw),3),np.int64)
    np.add.at(support,tuple(A["rows"][:,:2].T),1)
    group=np.select([support[:,0]+support[:,1]>support[:,2],
                     support[:,0]+support[:,1]<support[:,2]],["01_more","2_more"],default="tie")
    audit=dict(comparable=True,baseline_pair=[0,1],camera_anchor=0,reference_rotation_delta=q_diff,
               reference_translation_delta=p_diff,models=checks,anchor_scale_diff=abs(checks[0]["length"]-checks[1]["length"]),
               stream=three["streams"][3]["id"],camera=3,training_times=len(tr),
               pose_intersection=len(np.intersect1d(A["times"],bt)),all_rows=len(rows),all_pair_times=len(np.unique(ti)),
               common_rows=len(i),common_pair_times=len(np.unique(ti[i])),unpaired_rows=int((~common).sum()),
               all_original_hits=int(rows[:,10].sum()))
    return (A,B),rows,i,(ix_a,ix_b),raw,tr,bt,group,support,audit


def project(models,obs,poses,choice):
    lens, extrinsic, pose=[models[j] for j in choice]
    ix=poses[choice[2]]
    x=models[0]["xyz"][obs[:,2].astype(int)]
    w=np.einsum("nij,nj->ni",pose["rot"][ix],x)+pose["pos"][ix]
    z=w@extrinsic["R"][3].T+extrinsic["t"][3]
    require(np.all(z[:,2]!=0),"存在针孔平面上的未定义投影")
    u=z[:,:2]/z[:,2:]
    r2=(u*u).sum(axis=1,keepdims=True)
    k1,k2=lens["dist"][3,:2]
    K=lens["K"][3]
    pred=K[0,0]*(1+k1*r2+k2*r2*r2)*u+K[:2,2]
    require(np.isfinite(pred).all(),"投影出现非有限值")
    return pred,z[:,2]


def examine(obs,models,poses):
    pred,depth=zip(*(project(models,obs,poses,config) for config in CASES.values()))
    pred=np.stack(pred)
    front=np.stack(depth)>0
    error=np.linalg.norm(pred-obs[None,:,6:8],axis=2)
    within=front & (error<=obs[None,:,8])
    require(np.allclose(pred[0],obs[:,4:6],rtol=0,atol=1e-7)
            and np.array_equal(within[0],obs[:,10]) and np.array_equal(front[0],obs[:,13]),
            "原冻结投影未复现")
    return pred,front,error,within

def aggregate(obs,group,pred,front,error,within):
    times=obs[:,0].astype(int)
    ids=obs[:,2].astype(int)
    available=obs[:,11].astype(bool)
    repeat=obs[:,12].astype(bool)
    result=[]
    interaction=[]
    frame_median={}
    dc,dp,dj=(pred[k]-pred[0] for k in (3,4,5))
    norm=lambda v: np.linalg.norm(v,axis=1)
    for label,mask in (("all",np.ones(len(times),bool)),("supported",available),
                       ("repeated",repeat),("supported_repeated",available&repeat)):
        sel=np.flatnonzero(mask)
        time,idx,count=np.unique(times[sel],return_inverse=True,return_counts=True)
        parts=np.split(sel[np.argsort(idx,kind="stable")],np.cumsum(count)[:-1]) if len(time) else []
        med=np.stack([np.median(error[:,u],axis=1) for u in parts],axis=1) if parts else np.empty((len(CASES),0))
        for j,t in enumerate(time):
            frame_median[label,t]=med[:,j]
        for name in GROUPS:
            select=np.ones(len(time),bool) if name=="all" else group[time]==name
            ix=sel[select[idx]]
            n=len(ix)
            chosen=dict(sample=label,dominant=name,rows=n,frames=int(select.sum()),ids=len(np.unique(ids[ix])))
            for k,mode in enumerate(CASES):
                yes=int(within[k,ix].sum())
                result.append(dict(**chosen,mode=mode,hits=yes,misses=n-yes,hit_fraction=yes/n if n else None,
                                   behind=int((~front[k,ix]).sum()),**describe(error[k,ix],"px"),
                                   **describe(med[k,select],"frame_median_px")))
            # 像素位移相反是几何补偿迹象，不代表哪套参数接近物理真值。
            e=error[:,ix]
            direction=(dc[ix]*dp[ix]).sum(axis=1)
            delta=e[5]**2-e[3]**2-e[4]**2+e[0]**2
            interaction.append(dict(**chosen,opposing=int((direction<0).sum()),
                     joint_smaller_than_either=int((norm(dj[ix])<np.minimum(norm(dc[ix]),norm(dp[ix]))).sum()),
                     joint_error_better_than_either=int((e[5]<np.minimum(e[3],e[4])).sum()),
                     joint_error_better_than_frozen=int((e[5]<e[0]).sum()),
                     **describe(norm(dc[ix]),"camera_shift_px"),**describe(norm(dp[ix]),"pose_shift_px"),
                     **describe(norm(dj[ix]),"joint_shift_px"),**describe(norm(dj[ix]-dc[ix]-dp[ix]),"nonadditive_px"),
                     **describe(delta,"interaction_squared_px")))
    return result,interaction,frame_median


def run(delivery,workspace):
    start=monotonic()
    root=Path(delivery).resolve(strict=True)
    work=Path(workspace).resolve(strict=True)
    require(root!=work and not work.is_relative_to(root),"诊断输出与冻结模型必须隔离")
    (models,all_obs,i,poses,raw,tr,bt,group,support,audit)=inputs(root)
    obs=all_obs[i]
    pred,front,error,hit=examine(obs,models,poses)
    summary,interaction,frame_med=aggregate(obs,group,pred,front,error,hit)
    out=work/datetime.now(TZ).strftime("%Y%m%d_%H%M%S_%f_rig_pose")
    out.mkdir()
    ti=all_obs[:,0].astype(int)
    chosen=np.full(len(ti),-1,np.int64)
    chosen[i]=np.arange(len(i))
    def rows():
        for j,t in enumerate(ti):
            ix=chosen[j]
            item=dict(source_row=j,index=int(t),frame=int(raw[t]),id=int(all_obs[j,2]),
                      detection=int(all_obs[j,3]),radius_px=all_obs[j,8],supported=int(all_obs[j,11]),
                      repeated=int(all_obs[j,12]),dominant=group[t],paired=int(ix>=0),
                      original_error_px=all_obs[j,9],original_hit=int(all_obs[j,10]))
            for k,name in enumerate(CASES):
                item[name+"_px"]=error[k,ix] if ix>=0 else None
                item[name+"_hit"]=int(hit[k,ix]) if ix>=0 else None
                item[name+"_front"]=int(front[k,ix]) if ix>=0 else None
            yield item
    def frames():
        for t in tr:
            sel=np.flatnonzero(obs[:,0]==t)
            nt=int((ti==t).sum())
            item=dict(index=int(t),frame=int(raw[t]),pose_three=int(t in models[0]["times"]),
                      pose_four=int(t in bt),train0=support[t,0],train1=support[t,1],train2=support[t,2],
                      dominant=group[t],original_rows=nt,paired_rows=len(sel),excluded_rows=nt-len(sel))
            for k,name in enumerate(CASES):
                item[name+"_median_px"]=frame_med["all",t][k] if len(sel) else None
                item[name+"_hits"]=int(hit[k,sel].sum())
            yield item
    write_csv(out/"comparison.csv",summary)
    write_csv(out/"interaction.csv",interaction)
    write_csv(out/"frames.csv",frames())
    write_csv(out/"observations.csv",rows())
    audit.update(mode_bits=CASES,
        recorded_beijing=datetime.now(TZ).isoformat(),pid=os.getpid(),command=sys.argv,
        seconds=monotonic()-start,max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        definitions=dict(
        sample="固定第四折留机的 validation.npz/camera 对应及三机三维坐标。只比较两套同时有姿态的同一帧、同一检测。原未配对记录单列。画外投影保留，命中须正深度且误差不超过原检测半径。",
        gauge="相机 0 为世界原点与轴，基线 0 至 1 归一。两图的参考原帧、时钟、机体参考旋转及原点都须一致。尺度与位姿容许 1e-10 数值舍入。不按点云或相机做配准，不另改尺度。",
        groups="仅看三机模型 rows。每个时刻按 0+1 号机和 2 号机的观测总数比较，分为 01_more、2_more、tie。all 为整体。就绪帧无观测时不产生中位数。",
        substitution="三个二进制位依次选择内参与畸变、外参、机体姿态。0 表示冻结三机训练图，1 表示四机留时训练图。仅使用三机点。不计算新姿态、校准或匹配。",
        statistics="每组按观测和按逐帧误差中位数组成的等权分布分别列中位、均值、P95、均方根与最大值。各支持子集重叠，不能相加。",
        compensation="以原投影为共同起点。opposing 指相机单换与姿态单换的位移内积为负。interaction_squared_px 为联换误差平方减两项单换误差平方再加原误差平方。负值表示联合平方损失低于两项增量相加。",
        limits="四机图已使用该机位的同时刻测量。此处只说明冻结模型间的敏感性，不能判定身份对错、校准真值、独立精度或误差因果。"))
    with (out/"audit.json").open("x",encoding="utf-8") as f:
        json.dump(audit,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(out, "进程",os.getpid(), "参考原帧",audit["models"][0]["frame"],"共同测量",len(obs),"/",len(all_obs))
    for r in summary:
        if r["sample"]=="all":
            print(r["dominant"],r["mode"],r["frames"],r["rows"],r["hits"],r["px_median"],r["px_p95"],r["px_rms"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery")
    parser.add_argument("workspace")
    run(**vars(parser.parse_args()))
