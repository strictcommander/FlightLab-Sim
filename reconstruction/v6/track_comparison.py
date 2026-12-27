"""按冻结的外观表做同机轨迹检验。提名与评分分开运行。"""
from pathlib import Path
import argparse
import os

import numpy as np

from clips import manifest, write_json
from track_labels import compare, reconcile


def propose(m, appearance, links, out):
    c = m["blind"]
    times = m["train"]
    with np.load(appearance, allow_pickle=False) as z:
        if z["columns"].tolist()!="index camera id raw_detection".split():
            raise ValueError("外观记录字段不符")
        rows = z["rows"]
    if rows.dtype.kind not in "iu" or rows.shape[1:]!=(4,):
        raise ValueError("外观记录类型不符")
    held = rows[rows[:,1]==c]
    if not np.isin(held[:,0],times).all():
        raise ValueError("留机外观记录不在建图时段")
    first = np.argsort(held[:,0])
    ordered = held[first]
    lo = np.searchsorted(ordered[:,0],times)
    hi = np.searchsorted(ordered[:,0],times,side="right")
    pairs = {(c,i):ordered[a:b,2:] for i,a,b in zip(times,lo,hi,strict=True)}
    edges = np.load(links,allow_pickle=False)
    _, rows, stats = reconcile(m,c,times,pairs,edges)
    if len(rows)!=len(held):
        raise ArithmeticError("原始指认没有完整保留")
    with (out/"paths.npz").open("xb") as stream:
        np.savez(stream,rows=rows,columns="index camera track detection primary proposed assigned_votes winning_votes other_votes".split())
    write_json(out/"paths.json",stats)
    print("提名",stats["assigned"],stats["changed"],stats["ambiguous"],stats["unassigned"],flush=True)


def evaluate(m, decisions, model, identity, validation, out):
    from grow import load_map, rig_project
    c = m["blind"]
    with np.load(decisions,allow_pickle=False) as z:
        paths = z["rows"]
    if paths.ndim!=2 or paths.shape[1]!=9 or paths.dtype.kind not in "iu" or np.any(paths[:,1]!=c):
        raise ValueError("轨迹判定表格式错误")
    if not np.isin(paths[:,0],m["train"]).all():
        raise ValueError("存在留时观测")
    rig,x,poses,q,_,_ = load_map(model)
    if c in q[:,1] or set(poses)-set(m["train"]):
        raise ValueError("模型包含留机或留时信息")
    with np.load(identity,allow_pickle=False) as z:
        supported=z["confirmed"]
    with np.load(validation,allow_pickle=False) as z:
        a,columns=z["camera"],z["columns"]
    keys = {(int(row[0]),int(row[3])):int(i) for i,row in enumerate(a)}
    if len(keys)!=len(a) or np.any(a[:,1]!=c):
        raise ValueError("原始留机表检测冲突")
    available = np.isin(paths[:,0],list(poses))
    source = paths[available]
    raw = np.array([keys[int(row[0]),int(row[3])] for row in source],int)
    if not np.array_equal(np.sort(raw),np.arange(len(a))) or not np.array_equal(source[:,4],a[raw,2]):
        raise ValueError("原指认与可求投影分母不一致")
    v = source[:,5]>=0
    primary_index = raw[v]
    aligned = source[v]
    b = a[primary_index].copy()
    if np.any(aligned[:,5]>=len(x)):
        raise IndexError("轨迹提名超出点号范围")
    if len(np.unique(aligned[:,[0,5]],axis=0))!=len(b):
        raise ArithmeticError("同帧的轨迹提名不互斥")
    for f in np.unique(aligned[:,0]):
        at=np.flatnonzero(aligned[:,0]==f)
        ids=aligned[at,5]
        R,t=poses[int(f)]
        uv,depth=rig_project(rig,x[ids]@R.T+t,c)
        if not np.isfinite(uv).all():
            raise ValueError("轨迹提名投影非有限")
        error=np.linalg.norm(uv-b[at,6:8],axis=1)
        b[at,2], b[at,4:6], b[at,9] = ids, uv, error
        b[at,10] = (depth>0)&(error<=b[at,8])
        b[at,11] = supported[ids]
        b[at,12] = aligned[at,8]>0
        b[at,13] = depth>0
    unchanged=b[:,2]==a[primary_index,2]
    if not np.allclose(b[unchanged,4:6],a[primary_index[unchanged],4:6],rtol=1e-10,atol=1e-7):
        raise ArithmeticError("同点号的重复投影与原记录不符")
    details=compare(a,b)
    details.update(assigned=len(paths),unsolved=int((~available).sum()),
                   pending=int((~v).sum()),verified=len(b),
                   interpretation="只比较相同的原始检测。未决仍计入原始分母。新表 repeated 表示同一条直接光流路径上另有时刻支持该提名，无几何真值。")
    if details["assigned"] != details["unsolved"]+details["pending"]+details["verified"]:
        raise ArithmeticError("留机指认分母不闭合")
    with (out/"validation.npz").open("xb") as stream:
        np.savez(stream,camera=b,columns=columns,original_index=primary_index,unresolved_index=raw[~v])
    write_json(out/"paired.json",details)
    print("同机光流核对",details["primary_on_common"],details["track_on_common"],flush=True)


def main():
    if os.environ["PHASE"]!="eval":
        raise RuntimeError("仅允许在独立检验阶段运行")
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest="operation",required=True)
    for key,items in [("propose",("appearance","links")),("evaluate",("decisions","model","identity","validation"))]:
        cmd=commands.add_parser(key)
        for item in items:
            cmd.add_argument(item,type=Path)
    opts=vars(cli.parse_args())
    operation=opts.pop("operation")
    run=propose if operation=="propose" else evaluate
    run(manifest(),**opts,out=Path(os.environ.get("OUTPUT","/out")))


if __name__=="__main__":
    main()
