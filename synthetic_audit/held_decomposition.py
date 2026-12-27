"""隔离评分。把同一批已指认的留机残差精确分解为几何、身份和中心定位三项。"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import json
import os
import numpy as np

from audit_input import Truth, Frozen, check, stats, project, act
from audit_identity import Match, Disks, multiplicity


def magnitude(v):
    return np.linalg.norm(v, axis=-1)


def dot(x,y):
    return np.einsum("ij,ij->i", x, y)


def project_map(m, i, c, j):
    t, k = m.pose[i], m.camera[c]
    check(np.all(t >= 0) and np.all(k >= 0), "当前批缺少冻结位姿或相机")
    y = act(m.rot[t], m.xyz[j], m.pos[t])
    z = act(m.R[k], y, m.t[k])
    check(np.all(z[:,2] != 0), "射线与像平面平行")
    # 仅为核对已有数值将背向射线同次齐次变号，命中仍须正深度。
    return project(np.where(z[:,2:3]<0, -z, z), m.K[k], m.dist[k]), z[:,2] > 0


def components(pixels, centers, assigned, owner):
    # 差向量可相加，模长和中位数不可相加。保留全部内积项。
    delta = np.stack([pixels-assigned, assigned-owner, owner-centers], axis=1)
    observed = pixels-centers
    names = ("geometry", "identity", "localization")
    check(np.allclose(delta.sum(axis=1),observed,rtol=1e-10,atol=1e-8), "同一组投影向量不闭合")
    tab = dict(rows=len(centers), measured_px=stats(magnitude(observed)))
    if len(centers):
        gram = np.einsum("nid,njd->ij", delta, delta)/len(delta)
        check(np.isclose(gram.sum(), np.mean(dot(observed, observed)),rtol=1e-10,atol=1e-10),
              "含交互项的均方误差不闭合")
        tab.update(components_px={key:stats(magnitude(delta[:,k])) for k,key in enumerate(names)},
                   gram_px2=gram.tolist(), axes=list(names))
    return tab


def score(tr, m, link, file):
    with np.load(file, allow_pickle=False) as z:
        check(z["columns"].tolist()==("index camera id raw_detection projection_x projection_y "
                                      "measured_x measured_y radius distance inside supported repeated front").split(),
              "留机表列或顺序不符")
        a=z["camera"].astype(float)
    check(len(a)>0 and np.all(np.isfinite(a)), "无配对或非有限行")
    i,c,j,k=a[:,:4].astype(int).T
    check(np.array_equal(a[:,:4],np.column_stack((i,c,j,k))) and np.all(i>=0) and np.all(c==tr.blind)
          and np.all(j>=0) and np.all(j<m.np) and np.all(k>=0) and np.all(np.isin(i,tr.train)), "留机索引或分区错误")
    check(not np.any(m.rows[:,1]==tr.blind), "拟合使用了留机运动观测")
    check(np.all(multiplicity(np.c_[i,c,j])==1) and np.all(multiplicity(np.c_[i,c,k])==1), "原表存在多重指认")
    pred, measured = a[:,4:6],a[:,6:8]
    replay, front = project_map(m,i,c,j)
    error=magnitude(pred-measured)
    check(np.allclose(pred,replay,rtol=1e-10,atol=1e-7), "原冻结投影复算不符")
    check(np.allclose(error, a[:,9]) and np.array_equal(front, a[:,13]), "原分母内的误差或深度不符")
    check(np.array_equal((error<=a[:,8])&front,a[:,10]), "检测半径判定不符")
    physical=np.full(len(a),-1,int)
    state=np.full(len(a),1,int)
    disks=Disks(tr)
    in_image=np.all((measured>=-.5)&(measured<tr.size[c]-.5),axis=1)
    for frame in np.unique(i):
        selected=np.flatnonzero((i==frame)&in_image)
        if not len(selected):
            continue
        physical[selected],state[selected],_=disks.locate(tr,frame,tr.blind,measured[selected])
    hits=physical>=0
    single=np.zeros(len(a),bool)
    if np.any(hits):
        single[hits]=multiplicity(np.c_[i[hits],c[hits],physical[hits]])==1
    named=link.map[j]
    good=(named>=0)&single
    same=good&(named==physical)
    different=good&(named!=physical)
    subsets={"all_unambiguous":good,"same":same,"different":different,
             "repeated":good&(a[:,12]==1),"supported_repeated":good&(a[:,12]==1)&(a[:,11]==1)}
    table={}
    for name,v in subsets.items():
        observed_center=tr.uv[i[v],c[v],physical[v]]
        claimed_center=tr.uv[i[v],c[v],named[v]]
        test=components(pred[v],measured[v],claimed_center,observed_center)
        test["claimed_occluded"]=int((~tr.visible[i[v],c[v],named[v]]).sum())
        test["hits"]=int(a[v,10].sum())
        test["frame_medians_px"]=stats([np.median(error[v&(i==f)]) for f in np.unique(i[v])])
        valid=np.zeros(len(v),bool)
        valid[v]=link.inverse[physical[v]]>=0
        ids=link.inverse[physical[valid]]
        changed,positive=project_map(m,i[valid],c[valid],ids)
        before=error[valid]
        after=magnitude(changed-measured[valid])
        test["use_true_owner_id"]=dict(rows=int(valid.sum()), missing=int(v.sum()-valid.sum()),
                frozen_px=stats(before),corrected_px=stats(after),change_px=stats(after-before),
                frozen_hits=int(a[valid,10].sum()),corrected_hits=int((positive&(after<=a[valid,8])).sum()),
                behind=int((~positive).sum()))
        table[name]=test
    counts=dict(assigned=len(a),seen_times=len(np.unique(i)),
                no_unique_visible_support=int((~hits).sum()),duplicate_support=int((hits&~single).sum()),
                no_frozen_name=int((single&(named<0)).sum()),same=int(same.sum()),different=int(different.sum()))
    check(sum(counts[q] for q in ("no_unique_visible_support","duplicate_support","no_frozen_name","same","different"))
          ==len(a), "分类互斥分母不闭合")
    owners=np.zeros(len(a),bool)
    owners[single]=link.inverse[physical[single]]>=0
    traced,positive=project_map(m,i[owners],c[owners],link.inverse[physical[owners]])
    updated=magnitude(traced-measured[owners])
    corrected=dict(rows=int(owners.sum()),unmapped=int(single.sum()-owners.sum()),
                   before_px=stats(error[owners]),after_px=stats(updated),
                   before_hits=int(a[owners,10].sum()),after_hits=int((positive&(updated<=a[owners,8])).sum()),
                   behind=int((~positive).sum()))
    return dict(all_known_owners=corrected,label="只核对已经指认的留机观测，未指认的可见点另计。", counts=counts,
                raw_px=stats(error), states=np.bincount(state,minlength=6).tolist(),
                state_names=["可见且唯一","画外","无交点","不在圆点上","不可见圆点","边界歧义"],
                details=table, meaning="按原始曝光的第一可见表面与整段唯一编号复算。几何项比较声明点的冻结投影与其理论中心，身份项比较两个真值中心，定位项比较实物中心和检测。新点号由真实归属和整段唯一映射确定，作事后诊断。")


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("truth","model","manifest","validation","dest"):
        cli.add_argument(field,type=Path)
    args=cli.parse_args(argv)
    report={}
    tr=Truth(args.truth,args.manifest)
    model=Frozen(args.model,tr,"train",report)
    link=Match(tr,model,report)
    result=score(tr,model,link,args.validation)
    result.update(finished=datetime.now(timezone(timedelta(hours=8))).isoformat(),pid=os.getpid())
    with args.dest.open("x",encoding="utf8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=1,allow_nan=False,
                  default=lambda value:value.item())
    print(result["counts"])


if __name__=="__main__":
    main()
