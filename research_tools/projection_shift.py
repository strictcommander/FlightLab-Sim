"""对同一检测的两个预测位置计算位移及其能解释的偏差上限。"""
import argparse
import json
from pathlib import Path

import numpy as np
from temporal_check import analyze, read, put, require


def describe(x):
    if not len(x):return dict(n=0)
    return dict(n=len(x),minimum=float(np.min(x)),median=float(np.median(x)),p95=float(np.percentile(x,95)),maximum=float(np.max(x)))


def shift(a,b):
    """实测位移约束距同一个图像点的两条距离之差，不推断误差来源。"""
    d=np.linalg.norm(a[:,4:6]-b[:,4:6],axis=1)
    x=np.linalg.norm(a[:,4:6]-a[:,6:8],axis=1)
    y=np.linalg.norm(b[:,4:6]-b[:,6:8],axis=1)
    if not (np.allclose(a[:,9],x,rtol=1.e-12,atol=1.e-12) and np.allclose(b[:,9],y,rtol=1.e-12,atol=1.e-12) and
            (np.abs(x-y)<=d+1.e-9).all() and (d<=x+y+1.e-9).all() and np.isfinite(d).all()):
        raise ValueError("投影位移与配对距离不相符")
    total=dict(movement=describe(d),count=len(d),frames=int(np.unique(a[:,0]).size),front=int(((a[:,13]==1)&(b[:,13]==1)).sum()))
    # 100 像素是事后描述大偏差的分界，保留全部匹配，不用于筛除观测。
    for key,cut in (("radius",a[:,8]),("two",2.),("hundred",100.)):
        ax=x>cut
        bx=y>cut
        keep=x-d>cut
        if np.any(keep&~bx):raise ValueError("三角不等式核验异常")
        total[key]=dict(four_out=int(ax.sum()),three_out=int(bx.sum()),both=int((ax & bx).sum()),
                necessary=int(keep.sum()),frames=int(np.unique(a[ax,0]).size),ids=int(np.unique(a[ax,2]).size),
                displacement=describe(d[ax]))
    return total,d,x,y


def export(root,out):
    section = root/"四机留时段"
    m = read(root/"运行/manifest.json")
    table = read(section/"fourfold.json")
    with np.load(section/"fourfold.npz",allow_pickle=False) as ar:
        checks,_,a,b = analyze(m,table,ar)
    report,d,x,y = shift(a,b)
    require(report["count"]==checks["paired"]["difference"]["n"],"漏记配对")
    report.update(definition="仅按像素距离统计。d4 和 d3 是两种投影距同一检测中心的距离，delta 是两处投影之间的距离。",
                  bound="d3 至少为 d4−delta。若这个下界仍超过所选距离，则改变位移方向也不足以回到该范围。",
                  scope="按每次实测半径、2 像素和事后描述用的 100 像素分别计数。仅对两种定位都成功的共同检测计分，不推断偏差成因。",
                  necessary="四机定位的距离减去投影位移后仍超出指定距离的次数。",unit="px")
    out.mkdir(parents=True,exist_ok=False)
    cols=["frame","camera","id","detection","radius","four_x","four_y","three_x","three_y",
          "measured_x","measured_y","d4","d3","delta","d4_minus_delta","four_front","three_front"]
    rows=((m["frames"][int(l[0])],m["streams"][int(l[1])]["id"],int(l[2]),int(l[3]),l[8],
           l[4],l[5],r[4],r[5],l[6],l[7],u,v,h,u-h,int(l[13]),int(r[13]))
          for l,r,u,v,h in zip(a,b,x,y,d,strict=True))
    put(out/"movement.csv",cols,rows)
    with (out/"summary.json").open("x",encoding="utf8") as fp:
        json.dump(report,fp,ensure_ascii=False,allow_nan=False,indent=2)
    print(report["count"],report["frames"],report["movement"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    export(args.archive,args.output)
