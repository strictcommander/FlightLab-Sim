"""把独立留机、事后替换和合成真值对照分别出图。只从指定原始汇总复算。"""
from pathlib import Path
import argparse
import csv
import json
import math
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, MaxNLocator
import numpy as np


BLUE, RUST, TEAL, INK = "#105487", "#a33a19", "#007465", "#232934"
MUTED, RULE, PALE = "#53606a", "#c8d1d5", "#e5eaec"
WIDTH = 146


def style():
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.family": ["Times New Roman", "SimSun"], "axes.unicode_minus": False,
        "font.size": 8.4, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
        "axes.labelcolor": INK, "axes.edgecolor": MUTED, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.pad": 3, "ytick.major.pad": 3,
        "xtick.major.size": 2.7, "ytick.major.size": 2.7, "xtick.major.width": .55,
        "ytick.major.width": .55, "legend.frameon": False, "lines.solid_capstyle": "round",
        "path.simplify": False, "savefig.facecolor": "white", "axes.axisbelow": True})


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(file):
    return json.loads(file.read_text("utf-8-sig"))


def write(fig, out, stem, source):
    for name in ("pdf", "svg", "png", "json"):
        check(not (out / (stem + "." + name)).exists(), "目标图件已存在，请使用新目录")
    for name in ("pdf", "svg", "png"):
        fig.savefig(out / (stem+"."+name), dpi=450)
    with (out/(stem+".json")).open("x", encoding="utf8") as fp:
        json.dump(source, fp, allow_nan=False, ensure_ascii=False, indent=1)
    plt.close(fig)


def page(height):
    return plt.figure(figsize=(WIDTH/25.4, height/25.4))


def axis(fig, left, top, w, h):
    total = fig.get_size_inches()[1]*25.4
    return fig.add_axes((left/WIDTH, 1-(top+h)/total, w/WIDTH, h/total))


def label(fig, left, top, text, **opts):
    fig.text(left/WIDTH, 1-top/(fig.get_size_inches()[1]*25.4), text, va="center", **opts)


def study(fig_dir, data):
    # 不按近邻重新指定身份，核对每条原始投影差、对应分母以及非命中数。
    summary = rows(data / "camera_summary.csv")
    frames = rows(data / "frames.csv")
    records = rows(data / "observations.csv")
    check(len(summary) == 4, "需要四路完整轮换留机记录")
    fig = page(102)
    ecdf = axis(fig, 14, 14, 65, 42)
    dots = axis(fig, 101, 14, 42, 42)
    strips = axis(fig, 20, 75, 123, 16)
    label(fig, 1, 3.4, "(a)  留机偏差的累积分布", fontsize=9)
    label(fig, 86, 3.4, "(b)  半径内命中率", fontsize=9)
    label(fig, 1, 69.2, "(c)  各时刻的核验情况", fontsize=9)
    ecdf.set_xscale("log")
    ecdf.grid(axis="y", color=PALE, lw=.52)
    ecdf.set(yticks=[0, 25, 50, 75, 100], ylim=(-1, 101), xlabel="投影与外观配对的距离 / px")
    label(fig, 5.5, 10, "比例 / %", fontsize=7.8)
    cols = [BLUE, INK, RUST, TEAL]
    line = ["-", (0, (4, 1.8)), (0, (1.5, 1.4)), (0, (6, 1.6, 1, 1.6))]
    assets, camera_names, lo, hi = [], [], math.inf, -math.inf
    max_hit, max_d = 0, 0
    for j, r in enumerate(summary):
        name = r["stream"]
        title = name.removeprefix("BC-PC")
        camera_names.append(title)
        selected = [z for z in records if z["stream"] == name]
        pairs = [z for z in frames if z["stream"] == name]
        d = np.asarray([[float(z[k]) for k in ("projection_x", "projection_y", "measured_x", "measured_y",
                                                 "radius", "front", "distance")] for z in selected])
        e = np.linalg.norm(d[:, :2]-d[:, 2:4], axis=1)
        check(len(e) == int(r["pairs"]) and np.allclose(e, d[:, -1], rtol=1e-8, atol=2e-6), "复算距离不一致")
        check(np.min(e) > 0, "对数轴无法显示零，请重新设置坐标")
        check(np.isclose(np.median(e), float(r["error_px_median"]), atol=1e-4), "中位值不符")
        hits = np.sum((e <= d[:, 4]) & (d[:, 5] == 1))
        check(hits == int(r["within_radius"]) == sum(int(z["within_radius"]) for z in pairs), "半径命中不符")
        check(len(pairs) == int(r["train_frames"]), "时间分母变化")
        upper = sum(int(z["max_relabel"]) for z in pairs)
        check(hits <= upper == int(r["max_relabel"]), "重排上限异常")
        y = 3-j
        ecdf.step(np.sort(e), 100*np.arange(1, len(e)+1)/len(e), where="post", lw=1,
                  color=cols[j], ls=line[j], label=title, rasterized=True)
        max_d = max(max_d, e.max())
        a, b = [100*x/len(e) for x in (hits, upper)]
        max_hit = max(max_hit, b)
        dots.plot([a,b], [y,y], lw=.9, color=MUTED)
        dots.plot(a, y, "o", ms=4.1, color=INK)
        dots.plot(b, y, marker="D", ms=4.2, mfc="white", mec=RUST, mew=.9)
        f = np.array([int(z["frame"]) for z in pairs])
        lo, hi = min(lo, int(f.min())), max(hi, int(f.max()))
        count = np.array([int(z["pairs"]) for z in pairs])
        hit = np.array([int(z["within_radius"]) for z in pairs])
        check(count.sum() == len(e), "逐帧观测数量不闭合")
        for flag, height, ink in [(count == 0, .24, "#c7ccce"), ((count > 0) & (hit == 0), .53, MUTED),
                                  (hit > 0, .85, RUST)]:
            strips.vlines(f[flag], y-height/2, y+height/2, color=ink, lw=.5)
        assets.append(dict(camera=name, frames=len(pairs), assigned=int((count>0).sum()),
                           with_hit=int((hit>0).sum()), n=len(e), hits=int(hits), upper=upper,
                           median=float(np.median(e)), p95=float(np.percentile(e,95)), maximum=float(e.max())))
    high = 10**math.ceil(math.log10(max_d))
    lower = 10**math.floor(math.log10(min(float(z["distance"]) for z in records)))
    ecdf.set_xlim(lower,high)
    ecdf.xaxis.set_major_locator(FixedLocator(10.**np.arange(round(math.log10(lower)),round(math.log10(high))+1)))
    ecdf.xaxis.set_major_formatter(FuncFormatter(lambda x, pos:f"{x:g}"))
    ecdf.xaxis.set_minor_formatter(NullFormatter())
    ecdf.legend(fontsize=7.7, loc="upper left", handlelength=2.2, handletextpad=.4, borderaxespad=.2, labelspacing=.25)
    dots.set(xlim=(0, math.ceil(max_hit+.25)), ylim=(-.48, 3.48), xlabel="命中比例 / %")
    dots.xaxis.set_major_locator(MaxNLocator(4, integer=True))
    dots.set_yticks([3,2,1,0], labels=camera_names)
    dots.grid(axis="x", lw=.5, color=PALE)
    dots.legend(handles=[Line2D([],[],marker="o",color=INK,ls="",ms=4,label="原配对"),
                         Line2D([],[],marker="D",mec=RUST,mfc="white",ls="",ms=4,label="重排上限")],
                loc="lower right", bbox_to_anchor=(1.05,1),ncol=2,borderaxespad=0,handletextpad=.1,
                handlelength=1.15,columnspacing=.75,fontsize=7.8)
    strips.set(xlim=(lo-2,hi+2), ylim=(-.48,3.48), xlabel="原片帧号")
    strips.set_yticks([3,2,1,0],labels=camera_names)
    strips.tick_params(axis="y",length=0)
    strips.set_xticks(np.round(np.linspace(lo,hi,7)).astype(int))
    strips.spines["left"].set_visible(False)
    strips.legend(handles=[Line2D([],[],color=c,lw=w,label=n) for c,w,n in
                           [("#bdc3c8",1.1,"无配对"),(MUTED,2.35,"有配对但无命中"),(RUST,3.6,"至少一次命中")]],
                  loc="lower right",bbox_to_anchor=(1,1.06),borderaxespad=.1,ncol=3,columnspacing=1.1,handlelength=1.5)
    write(fig,fig_dir,"held",assets)





def effects(fig_dir, folder):
    # 对两解共同的同一批观测比较，逐帧和逐次各保留一套权重。
    observed = rows(folder / "observations.csv")
    records = [r for r in observed if int(r["paired"]) == 1]
    compare = rows(folder / "comparison.csv")
    keys = ["frozen", "intrinsics", "extrinsics", "camera", "pose", "camera_pose"]
    titles = ["维持原解", "仅内参与畸变", "仅外参", "整台相机", "仅逐帧姿态和位置", "相机与飞机位姿"]
    all_info = [v for v in compare if v["dominant"] == "all" and v["sample"] == "all"]
    check(len(records)>0 and len(all_info)==len(keys), "缺少完整的同一批配对")
    frame = np.array([int(r["frame"]) for r in records])
    blocks = [np.flatnonzero(frame == k) for k in np.unique(frame)]
    tot = len(records)
    collect = []
    vals = {}
    for key in keys:
        v = np.array([float(r[key+"_px"]) for r in records])
        by_frame = np.array([np.median(v[b]) for b in blocks])
        median = float(np.median(v))
        middle = float(np.median(by_frame))
        p95 = float(np.percentile(v,95))
        ref = next(x for x in all_info if x["mode"]==key)
        check(np.all(np.isfinite(v)) and len(v)==int(ref["rows"]), "不可用的配对")
        check(np.allclose([median,middle,p95],[float(ref[x]) for x in
                ("px_median","frame_median_px_median","px_p95")],rtol=1e-7,atol=1e-6),"同分母复算不同")
        collect.append(dict(mode=key, n=tot, frames=len(blocks), median=median,
                            frame_median=middle, p95=p95, hits=int(ref["hits"])))
        vals[key] = v
    check(len(set(r["source_row"] for r in records))==tot,"源行重复")
    fig = page(82)
    ax = axis(fig,31,17,53,49)
    bx = axis(fig,99,17,44,49)
    label(fig,1,3.7,"(a)  同一批配对的两种统计口径",fontsize=9)
    label(fig,87,3.7,"(b)  原偏差与联合替换后的偏差",fontsize=9)
    ax.set_xscale("log")
    ax.set(ylim=(-.6,5.6), xlabel="偏差中位数 / px")
    mn = min(min(x["median"],x["frame_median"]) for x in collect)
    mx = max(max(x["median"],x["frame_median"]) for x in collect)
    ax.set_xlim(mn*.7,mx*1.45)
    ax.xaxis.set_major_locator(FixedLocator([3,5,10,20,50,100,200]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_yticks(list(range(5,-1,-1)),labels=titles)
    ax.tick_params(axis="y",length=0)
    ax.grid(axis="x",lw=.55,color=PALE)
    ax.spines["left"].set_visible(False)
    for j,r in enumerate(collect):
        y=5-j
        p,q=r["median"],r["frame_median"]
        ax.plot([p,q],[y,y],lw=1,color="#8395a3")
        ax.plot(q,y,"s",ms=5,mfc="white",mec=RUST,mew=.9)
        ax.plot(p,y,"o",ms=3.5,color=BLUE)
    ax.legend(handles=[Line2D([],[],marker="o",ls="",ms=4,color=BLUE,label="每次观测等权"),
                       Line2D([],[],marker="s",ls="",ms=4.4,mfc="white",mec=RUST,label="各帧中位数等权")],
              bbox_to_anchor=(1.02,1.05),loc="lower right",ncol=2,handlelength=1.1,borderaxespad=0,
              columnspacing=1.2,handletextpad=.35)
    # 全部配对都保留，按同一帧分组的中位数各记一次，以免密集帧覆盖稀疏段。
    av, bv = [[np.median(vals[k][b]) for b in blocks] for k in ("frozen","camera_pose")]
    check(min(av+bv)>0, "负值或零不能进入对数轴")
    smallest, largest = min(av+bv),max(av+bv)
    lim=(smallest*.76,largest*1.27)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set(xlim=lim,ylim=lim,xlabel="原解 / px")
    bx.set_aspect("equal",adjustable="box",anchor="C")
    label(fig,94,12,"联合替换后 / px",fontsize=8)
    bx.plot(lim,lim,ls=(0,(3,2)),color=MUTED,lw=.7,zorder=1)
    worse = np.asarray(bv)>=np.asarray(av)
    for mask,col,marker in ((~worse,BLUE,"o"),(worse,RUST,"^")):
        bx.scatter(np.array(av)[mask],np.array(bv)[mask],s=7,marker=marker,color=col,lw=0,alpha=.76,zorder=2)
    ticks = 10.**np.arange(math.ceil(math.log10(lim[0])),1+math.floor(math.log10(lim[1])))
    for a in (bx.xaxis,bx.yaxis):
        a.set_major_locator(FixedLocator(ticks))
        a.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
        a.set_minor_locator(FixedLocator([]))
    bx.grid(color=PALE,lw=.45)
    report=dict(raw=len(observed), common=tot, frames=len(blocks),
                frame_better=int((~worse).sum()), frame_equal=int(np.sum(np.equal(av,bv))),
                frame_worse=int(np.sum(np.greater(bv,av))),modes=collect)
    write(fig,fig_dir,"interaction",report)





def ray_change(fig_dir, folder):
    comp = read(folder/"paired.json")["groups"]["test_blind"]
    check(comp["common"] == comp["old_m"]["n"] == comp["new_m"]["n"], "配对失衡")
    check(comp["common"] + comp["gained_m"]["n"] == comp["new_hit"], "新增像素数不符")
    check(comp["common"] + comp["lost_m"]["n"] == comp["old_hit"], "消失像素数不符")
    check(comp["truth"] == comp["old_hit"]+comp["new_hit"]-comp["common"]+comp["neither"], "覆盖不闭合")
    curve = comp.pop("cdf")
    check(curve["target"] == comp["truth"] and curve["paired"] == comp["common"], "曲线分母错误")
    fig = page(73)
    left = axis(fig,13,16,58,42)
    right = axis(fig,85,16,58,42)
    label(fig,1,3.7,"(a)  真实前景中可恢复的比例",fontsize=9)
    label(fig,75,3.7,"(b)  两次均命中时的深度误差",fontsize=9)
    for panel,title,ratio,den,key0 in [
            (left,"全部前景视线",comp["truth"],"target",""),
            (right,"共同命中视线",comp["common"],"paired","_paired")]:
        label(fig,13 if panel is left else 85,10.5,title+"   n = "+format(ratio,","),fontsize=8)
        xt = np.arange(len(curve["counts"]["old"])) * curve["step_m"] * 100
        for key,col,ls,name in [("old",BLUE,(0,(5,2)),"原轮廓分类"),("new",RUST,"-","未知像素不投票")]:
            c = np.asarray(curve["counts"][key+key0])
            check(c.min()>=0 and c.max()<=ratio and np.all(np.diff(c)>=0), "累计分布不单调或越界")
            panel.step(xt,c*100/ratio,where="post",lw=1.1,color=col,ls=ls,label=name)
        panel.set(xlim=(0,100),ylim=(0,101),xticks=[0,20,40,60,80,100],yticks=[0,25,50,75,100],
                  xlabel="允许的绝对深度误差 / cm",ylabel="达到要求的比例 / %")
        panel.grid(axis="y",lw=.55,color=PALE)
        if panel is left:
            panel.legend(loc="center right",bbox_to_anchor=(1,.44),fontsize=7.7,
                         handletextpad=.4,borderpad=.2,handlelength=1.9)
        else:
            panel.hlines(50, 0, 100, color=MUTED, lw=.5, ls=":")
            for key,col in (("old",BLUE),("new",RUST)):
                point=100*comp[key+"_m"]["median"]
                panel.plot(point,50,"o",ms=3.4,color=col)
    write(fig,fig_dir,"depth",comp)



def paired_owners(fig_dir, samples, stem="paired"):
    """同一批被检测到的实物点，固定估计几何后核对身份变化对长尾的作用。"""
    records=[]
    for key,folder in samples:
        data=read(folder/"误差分解"/"held_components.json")
        pack=read(folder/"独立验证"/"分组"/"summary.json")["camera"]["raw"]
        headline=data["counts"]
        z=data["all_known_owners"]
        check(pack["observations"]==headline["assigned"] and
              math.isclose(pack["p50"],data["raw_px"]["median"],abs_tol=1e-5),
              "核对表和独立留机分母不同")
        check(z["rows"]==z["before_px"]["n"]==z["after_px"]["n"] and
              z["before_px"]["invalid"]==z["after_px"]["invalid"]==z["behind"]==0,
              "存在不能直接比较的投影")
        check(z["rows"]>0 and z["rows"]<=headline["assigned"],"配对覆盖不成立")
        check(z["rows"]+z["unmapped"]+headline["duplicate_support"]+
              headline["no_unique_visible_support"]==headline["assigned"],"全部观测未闭合")
        records.append({"id":key,"assigned":headline["assigned"],"paired":z["rows"],
                        "before":z["before_px"],"after":z["after_px"],
                        "before_hits":z["before_hits"],"after_hits":z["after_hits"]})
    check(len(records)>=2 and len({x["id"] for x in records})==len(records),"需要独立标记的成对试验")
    height=30+9*len(records)
    fig=page(height)
    label(fig,1,3.4,"(a)  同一批观测的投影偏差",fontsize=9)
    label(fig,83,3.4,"(b)  超出检测半径的比例",fontsize=9)
    a=axis(fig,14,15,61,height-27)
    b=axis(fig,87,15,31,height-27)
    label(fig,121,10,"可核对 / 已配对",fontsize=7.6)
    for ax,field in ((a,"p95"),(b,"rate")):
        for j,r in enumerate(records):
            prior,after=[r[k]["p95"] if field=="p95" else (r["paired"]-r[k+"_hits"])*100/r["paired"]
                         for k in ("before","after")]
            check(field!="p95" or min(prior,after)>0,"零值不能使用对数坐标")
            ax.plot([prior,after],[j,j],color=MUTED,lw=.8,zorder=1)
            ax.plot(prior,j,"o",color=INK,ms=4,zorder=3)
            ax.plot(after,j,marker="D",ms=5,mec=RUST,mfc="none",mew=1.,zorder=4)
            if ax is b:
                ax.text(1.09,j,f"{r['paired']:,} / {r['assigned']:,}",fontsize=7.8,ha="left",
                        va="center",transform=ax.get_yaxis_transform(),clip_on=False)
        ax.set(ylim=(len(records)-.5,-.5),yticks=np.arange(len(records)))
        ax.set_yticklabels([r["id"] for r in records] if ax is a else [])
        ax.grid(axis="x",lw=.55,color=PALE)
    a.set_xscale("log")
    a.xaxis.set_major_formatter(FuncFormatter(lambda x,_:format(x,"g")))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.margins(x=.10)
    values=[r[k]["p95"] for r in records for k in ("before","after")]
    locs=[v*10.**e for e in range(math.floor(math.log10(min(values)))-1, math.ceil(math.log10(max(values)))+1) for v in (1,2,5)]
    ticks=[v for v in locs if a.get_xlim()[0]<=v<=a.get_xlim()[1]]
    a.xaxis.set_major_locator(FixedLocator(ticks))
    b.xaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=3))
    b.margins(x=.11)
    a.set_xlabel("偏差的第 95 百分位数 / px")
    b.set_xlabel("超出半径的比例 / %")
    a.legend(handles=[Line2D([],[],marker="o",color=INK,lw=0,ms=4,label="程序认点"),
                      Line2D([],[],marker="D",color=RUST,lw=0,ms=4,mfc="none",label="事后按真值改号")],
             loc="lower left",bbox_to_anchor=(-.02,1.01),ncol=2,fontsize=7.7,borderaxespad=0,
             handlelength=1,handletextpad=.45,columnspacing=1.2)
    write(fig,fig_dir,stem,records)



def load_envelope(root):
    # 严格读取原有导出格式，不重排点号、不修面。
    info=read(root/"表面"/"surface.json")
    with (root/"表面"/"mesh.ply").open("rb") as h:
        header=[h.readline().decode("ascii").strip() for _ in range(10)]
        check(header==["ply","format binary_little_endian 1.0",f"element vertex {info['vertices']}",
                      "property double x","property double y","property double z",f"element face {info['faces']}",
                      "property list uchar int vertex_indices","property float confidence","end_header"],"网格格式错误")
        v=np.fromfile(h,dtype="<f8",count=info["vertices"]*3).reshape(-1,3)
        f=np.fromfile(h,dtype=[("n","u1"),("idx","<i4",(3,)),("score","<f4")])
    i=f["idx"]
    check(len(f)==info["faces"] and (f["n"]==3).all() and i.min()>=0 and i.max()<len(v),"面与索引不符")
    a=i.ravel()
    b=np.roll(i,1,1).ravel()
    labels=np.arange(len(v))
    while True:
        previous=labels.copy()
        np.minimum.at(labels,a,labels[b])
        np.minimum.at(labels,b,labels[a])
        labels=labels[labels]
        if np.array_equal(labels,previous):
            break
    sizes=np.unique(labels,return_counts=True)[1]
    rec=rows(root/"points_3d.csv")
    q=np.array([[r[c+"_rel"] for c in "xyz"] for r in rec if int(r["track_consistent"])],float)
    on=np.array([int(r["track_and_envelope"]) for r in rec if int(r["track_consistent"])],bool)
    m=q.mean(0)
    _,s,w=np.linalg.svd(q-m,full_matrices=False)
    for row in w[:2]:
        if row[np.argmax(abs(row))]<0:row*=-1
    w[2]=np.cross(w[0],w[1])
    data=dict(summary=info,shown=len(q),supported=int(on.sum()),sizes=sorted(map(int,sizes),reverse=True),
              singular=s.tolist(),basis=w.tolist(),center=m.tolist(),scope="多机复测点的主方向，仅用于正交投影。模型相对单位，保留原始坐标尺度。")
    return (q-m)@w.T,on,(v-m)@w.T,i,data



def envelope_panel(out,root,stem="envelope"):
    """原网格做等尺度正交投影。每个三角形直接投影求并集，不取点云凸包。"""
    import cv2
    from matplotlib.patches import Patch
    q,on,v,faces,info=load_envelope(root)
    union=np.vstack((v,q))
    xmin,xmax=union[:,0].min(),union[:,0].max()
    gap=(xmax-xmin)*.055
    left=xmin-gap
    right=xmax+gap
    h=max(np.ptp(union[:,k]) for k in (1,2))+2*gap
    width=62
    height=h*width/(right-left)
    fig=page(height+32)
    for n,k in enumerate((1,2)):
        offset=8.5+n*73
        label(fig,offset-3,3.6,["(a)  第一、第二主方向","(b)  第一、第三主方向"][n],fontsize=9)
        ax=axis(fig,offset,11,width,height)
        mid=.5*(union[:,k].max()+union[:,k].min())
        low=mid-h/2
        high=mid+h/2
        size=np.ceil(np.array([width,height])*600/25.4).astype(int)
        shape=np.zeros(size[::-1],np.uint8)
        mapping=(v[:,[0,k]]-[left,low])/[right-left,h]*size-.5
        polys=np.rint(mapping*256).astype(np.int32)[faces]
        for triangle in polys:
            cv2.fillConvexPoly(shape,triangle,1,shift=8)
        from matplotlib.colors import ListedColormap
        ax.imshow(shape,cmap=ListedColormap(["white","#c4cdd3"]),vmin=0,vmax=1,origin="lower",
                  extent=(left,right,low,high),interpolation="nearest",aspect="equal")
        for group,ink,marker,s in ((on,BLUE,"o",7.),(~on,RUST,"x",10.)):
            kw=dict(edgecolors="white",linewidths=.25) if marker=="o" else dict(linewidths=.75)
            ax.scatter(q[group,0],q[group,k],c=ink,marker=marker,s=s,zorder=3,**kw)
        ax.set_xlim(left,right)
        ax.set_ylim(low,high)
        ax.set_xticks([.3*i for i in range(math.ceil(left/.3),math.floor(right/.3)+1)])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda z,_:f"{z:g}"))
        ax.set_axisbelow(False)
        ax.tick_params(labelsize=7.6)
        ax.set_xlabel("沿第一主方向的相对位置",labelpad=3)
    handles=[Patch(color="#c4cdd3",label="外包络投影"),
             Line2D([],[],color=BLUE,marker="o",ms=3.5,lw=0,label=f"接近包络的复测点（{int(on.sum())}）"),
             Line2D([],[],color=RUST,marker="x",ms=4,lw=0,label=f"其余复测点（{int((~on).sum())}）")]
    fig.legend(handles=handles,loc="lower center",ncols=3,bbox_to_anchor=(.50,.005),fontsize=8,
               handlelength=1.5,handletextpad=.35,columnspacing=1.15)
    write(fig,out,stem,info)



def rig_panel(out,root,stem="rig"):
    """以同一模型的相机和轨迹绘图。相机中心与旋转平移独立交叉核对。"""
    meta=read(root/"cameras.json")
    cams=meta["cameras"]
    centers=np.array([-np.asarray(q["R"]).T@q["t"] for q in cams])
    check(meta["unit"]=="relative" and np.allclose(centers,np.asarray([k["center"] for k in cams])),"相机坐标不相符")
    a,b=meta["baseline_pair"]
    baseline=np.linalg.norm(centers[a]-centers[b])
    check(math.isclose(baseline,meta["baseline_length"],rel_tol=1e-10),"基线记录不符")
    axisdirs=np.array([np.asarray(k["R"])[2] for k in cams])
    items=rows(root/"trajectory.csv")
    solved=np.array([k["state"]=="solved" for k in items])
    t=np.array([float(k['time_s']) for k in items])
    pos=np.array([[float(d[a+"_rel"]) for a in ("tx","ty","tz")] for d in items if d["state"]=="solved"])
    count=np.array([int(d["obs"]) for d in items])
    check(np.all(np.diff(t)>0) and np.isfinite(pos).all() and not count[~solved].any(),"轨迹数据缺失或时间颠倒")
    fig=page(71)
    scene=axis(fig,10,12,49,47)
    graph=axis(fig,82,12,61,47)
    label(fig,1,3.5,"(a)  相机和机体原点的投影",fontsize=9)
    label(fig,72,3.5,"(b)  各时刻参与建图的观测数",fontsize=9)
    label(fig,5,9,"Z",fontsize=8)
    label(fig,74.5,9,"次数",fontsize=8)
    scene.scatter(pos[:,0],pos[:,2],s=1.8,color=BLUE,linewidth=0)
    c=centers[:,[0,2]]
    axes=axisdirs[:,[0,2]]
    # 各箭头的空间长度都取投影范围的十分之一，只表示光轴正向。
    extent=np.vstack([pos[:,[0,2]],c])
    length=.1*np.ptp(extent,axis=0).max()
    ends=c+length*axes
    allxy=np.vstack([extent,ends])
    span=np.ptp(allxy,axis=0)
    lo=allxy.min(0)-span*[.13,.15]
    hi=allxy.max(0)+span*[.14,.12]
    scene.set_xlim(lo[0],hi[0])
    scene.set_ylim(lo[1],hi[1])
    scene.set_aspect("equal",adjustable="box")
    for idx,(o,v) in enumerate(zip(c,ends)):
        scene.plot(o[0],o[1],marker="s",markersize=3,ls="none",color=RUST)
        scene.annotate("",xy=v,xytext=o,arrowprops=dict(arrowstyle="-|>",lw=.8,mutation_scale=6,color=RUST,shrinkA=0,shrinkB=0))
        d=o-v
        offset=(6,0) if abs(d[0])>abs(d[1]) and d[0]>=0 else ((-8,0) if abs(d[0])>abs(d[1]) else (0,7 if d[1]>=0 else -7))
        scene.annotate(chr(65+idx),xy=o,xytext=offset,textcoords="offset points",ha="center",va="center",fontsize=7.6)
    scene.set_xlabel("X（模型相对单位）",labelpad=2)
    scene.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    scene.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    scene.grid(color=PALE,lw=.5)
    graph.scatter(t[solved],count[solved],color=BLUE,s=2.8,linewidth=0)
    if (~solved).any():
        graph.scatter(t[~solved],count[~solved],color=RUST,marker="x",s=7,linewidth=.75)
    graph.grid(axis="y",color=PALE,lw=.5)
    graph.set_xlabel("采集时刻 / s",labelpad=2)
    graph.set_ylim(bottom=0)
    graph.set_xlim(t[0]-.015*np.ptp(t),t[-1]+.015*np.ptp(t))
    graph.xaxis.set_major_locator(MaxNLocator(nbins=6))
    graph.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    info=dict(cameras=[e["id"] for e in cams],baseline=float(baseline),centers=centers.tolist(),
              directions=axisdirs.tolist(),solved=int(solved.sum()),total=int(len(items)),observations=int(count.sum()),
              time=list(map(float,[t[0],t[-1]])),scope="机体坐标原点的平移轨迹。坐标为模型相对单位，箭头表示光轴，不是视场角。")
    write(fig,out,stem,info)



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,help="仅写入一个新目录")
    parser.add_argument("--held",type=Path,help="各折按检测编号关联的统计目录")
    parser.add_argument("--interaction",type=Path,help="相机和位姿替换的配对统计")
    parser.add_argument("--depth",type=Path,help="含同一像素深度累积分布的目录")
    parser.add_argument("--sample",action="append",nargs=2,metavar=("图中简称","试验目录"))
    parser.add_argument("--real",type=Path,help="全段实拍重建的归档目录")
    opt=parser.parse_args()
    if not any((opt.real,opt.held,opt.interaction,opt.depth,opt.sample)):
        parser.error("没有提供实验输入")
    style()
    dst=opt.output
    dst.mkdir(exist_ok=False,parents=True)
    if opt.held:study(dst,opt.held)
    if opt.interaction:effects(dst,opt.interaction)
    if opt.depth:ray_change(dst,opt.depth)
    if opt.sample:paired_owners(dst,[(name,Path(folder)) for name,folder in opt.sample])
    if opt.real:
        rig_panel(dst,opt.real)
        envelope_panel(dst,opt.real)


if __name__=="__main__":
    main()
