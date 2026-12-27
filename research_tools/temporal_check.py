"""从四机留时段的原始检验表复核定位、同一检测上的投影偏差和缺测。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


FIELDS = ("index camera id raw_detection projection_x projection_y measured_x "
          "measured_y radius distance inside supported repeated front").split()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    return json.loads(name.read_text(encoding="utf-8-sig"))


def put(name, columns, rows):
    with name.open("x", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(columns)
        w.writerows(rows)


def stats(x):
    x = np.asarray(x, float)
    if not len(x):
        return dict(n=0, median=None, p95=None, maximum=None)
    require(np.all(np.isfinite(x)), "统计出现非有限值")
    return dict(n=len(x), median=float(np.median(x)), p95=float(np.percentile(x,95)),
                maximum=float(x.max()))


def by_time(rows):
    order = np.argsort(rows[:,0])
    _, first = np.unique(rows[order,0], return_index=True)
    return [rows[g] for g in np.split(order,first[1:])] if len(rows) else []


def overview(rows):
    # 分母为给定样本内所有外观配对。相机后方、半径外及不能佐证的身份仍列在内。
    return dict(**stats(rows[:,9]), frames=stats([np.median(g[:,9]) for g in by_time(rows)]),
                within_radius=int(rows[:,10].sum()), behind=int(np.sum(rows[:,13]==0)),
                within_2px=int(np.sum((rows[:,13]==1) & (rows[:,9]<=2))))


def audit_rows(a, keys, summary):
    require(a.ndim==2 and a.shape[1]==len(FIELDS) and np.isfinite(a).all(), "检验表不完整")
    require((a[:,:4]>=0).all() and np.array_equal(a[:,:4],a[:,:4].astype(int))
            and (a[:,8]>0).all() and np.isin(a[:,10:],[0,1]).all(), "编号、半径或标志无效")
    require(set(map(tuple,a[:,:2].astype(int)))<=keys,"检测表出现未定位的时刻或相机")
    for col in (2,3):
        require(len(np.unique(a[:,[0,1,col]],axis=0))==len(a),"同一机位时刻重复使用点号或检测")
    dist = np.linalg.norm(a[:,4:6]-a[:,6:8],axis=1)
    require(np.allclose(dist,a[:,9],atol=1e-10,rtol=1e-12)
            and np.array_equal((a[:,13]==1)&(dist<=a[:,8]),a[:,10]),"回投偏差或半径判定有误")
    out = overview(a)
    require(out["n"]==summary["assigned"]==summary["error_px"]["count"]
            and out["within_radius"]==summary["within_radius"] and out["behind"]==summary["behind"]
            and out["frames"]["n"]==summary["times"],"汇总分母或命中记录不同")
    for name in ("median","p95","maximum"):
        if len(a):
            require(np.isclose(out[name],summary["error_px"][name],rtol=1e-12,atol=1e-12),
                    "汇总值不一致 "+name)
    return out


def paired(a,b):
    # 以物体点号和原始检测编号联合分组，禁止在计算距离时重新匹配。
    aa = {tuple(k):j for j,k in enumerate(a[:,:4].astype(int))}
    bb = {tuple(k):j for j,k in enumerate(b[:,:4].astype(int))}
    common = sorted(aa.keys()&bb.keys())
    left, right = a[[aa[k] for k in common]], b[[bb[k] for k in common]]
    require(np.array_equal(left[:,:4],right[:,:4]) and np.array_equal(left[:,6:9],right[:,6:9]),
            "共同检测的编号、圆心或半径改变")
    return left,right


def comparison(left,right):
    diff = right[:,9]-left[:,9]
    return dict(all_views=overview(left),other_views=overview(right),difference=stats(diff),
                smaller=int((diff<0).sum()),equal=int((diff==0).sum()),larger=int((diff>0).sum()))


def analyze(meta, table, raw):
    train, bg, test = (list(meta[k]) for k in ("train","background","test"))
    frames = meta["frames"]
    require(sorted(train+bg+test)==list(range(len(frames))) and sorted(set(frames))==frames
            and list(sum(meta["windows"],[]))==test, "训练、背景或留出时刻有重叠或遗漏")
    cameras = [entry["id"] for entry in meta["streams"]]
    require(len(cameras)==len(set(cameras))==4 and len(frames)>0,"相机记录无效")
    require(raw["columns"].tolist()==FIELDS, "检验表字段改变")
    for label,tail in (("solved",()),("predicted",(2,))):
        v=raw[label]
        require(v.ndim==1+len(tail) and v.shape[1:]==tail and np.isfinite(v).all()
                and np.array_equal(v,v.astype(int)), "定位索引无效 "+label)
    solved = set(map(int,raw["solved"]))
    pred = set(map(tuple,raw["predicted"].astype(int)))
    slots = {(i,c) for i in test for c in range(4)}
    require(solved<=set(test) and pred<=slots
            and table["held_times"]==len(test) and table["training_times"]==len(train)
            and table["input_images"]==len(slots)
            and table["located"]==len(raw["solved"])==len(solved)
            and table["predictions"]==len(raw["predicted"])==len(pred), "留出和预测数量不符")
    a,b = raw["time"],raw["excluded_view"]
    require(not np.any(a[:,2]%3),"留出计分点号混入定位组")
    summary = dict(frames=len(frames),train=len(train),background=len(bg),held=len(test),
                   located=len(solved),images=len(slots),predictions=len(pred),
                   no_pose_frames=[frames[i] for i in test if i not in solved])
    summary["time"]=audit_rows(a,{(i,c) for i in solved for c in range(4)},table["time"]["appearance_all"])
    summary["excluded_view"]=audit_rows(b,pred,table["excluded_view"]["appearance_all"])
    # 定位可以失败。只要两种解都存在，按编号模三留出的检测集合必须完全相同。
    available={tuple(row) for row in a[:,:4].astype(int) if tuple(row[:2]) in pred}
    expected={tuple(row) for row in b[:,:4].astype(int) if row[0] in solved and row[2]%3==0}
    require(available==expected, "共同可定位的影像出现计分编号或检测缺失")
    left,right=paired(a,b)
    summary["paired"]=comparison(left,right)
    entries=[]
    by_cam={}
    for c,name in enumerate(cameras):
        t=a[a[:,1]==c]
        e=b[b[:,1]==c]
        chosen=left[:,1]==c
        by_cam[name]=dict(predicted=sum((i,c) in pred for i in test), time=overview(t),
                          excluded_view=overview(e), paired=comparison(left[chosen],right[chosen]))
        for i in test:
            ti=t[t[:,0]==i]
            ei=e[e[:,0]==i]
            common=chosen & (left[:,0]==i)
            cells=[]
            for rows in (ti,ei,left[common],right[common]):
                value=overview(rows)
                cells.extend(value[k] for k in ("n","within_radius","median","p95"))
            entries.append([frames[i],name,int(i in solved),int((i,c) in pred),*cells])
    summary["cameras"]=by_cam
    # 使用试验前已确定的窗口，分段列出所有定位尝试，包含整段无解的情形。
    summary["windows"]=[]
    for ids in meta["windows"]:
        require(len(ids)>0 and sorted(ids)==ids, "留出窗口为空或未按时刻排列")
        subset=lambda x: x[np.isin(x[:,0],ids)]
        subset_left,subset_right=subset(left),subset(right)
        window=dict(frames=[frames[i] for i in ids], located=len(solved.intersection(ids)),
                    predictions=sum(i in ids for i,c in pred),images=len(ids)*len(cameras),
                    time=overview(subset(a)),excluded_view=overview(subset(b)),
                    paired=comparison(subset_left,subset_right))
        summary["windows"].append(window)
    for key in ("located","predictions","images"):
        require(sum(w[key] for w in summary["windows"])==summary[key],"分段计数不守恒 "+key)
    for section in ("time","excluded_view"):
        for key in ("n","within_radius","within_2px","behind"):
            require(sum(w[section][key] for w in summary["windows"])==summary[section][key],
                    "分段配对计数不守恒 "+section+" "+key)
    require(len(entries)==len(slots),"逐时刻表缺行")
    return summary,entries,left,right


def figures(folder, left, right, font_cn, font_latin):
    """同一计分检测，逐帧等权。保留所有尾部误差和离散跳变。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import FuncFormatter, NullLocator

    require(font_cn.is_file() and font_latin.is_file(), "需要明确提供中西文字体文件")
    cn,west = (FontProperties(fname=str(f),size=8) for f in (font_cn,font_latin))
    matplotlib.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"path",
                                "axes.linewidth":.6,"axes.unicode_minus":False,
                                "path.simplify":False,"agg.path.chunksize":0})
    t1,t2=by_time(left),by_time(right)
    require(len(t1)==len(t2)>0,"缺少共同检测")
    dist=[np.array([np.median(g[:,9]) for g in groups]) for groups in (t1,t2)]
    values=np.concatenate(dist)
    positive=values[values>0]
    require(len(positive)>0,"所有偏差均为零，不能使用对数横轴")
    low,high=int(np.floor(np.log10(positive.min()))),int(np.ceil(np.log10(values.max())))
    if low==high:
        high+=1
    xs=np.power(10.,np.arange(low,high+1))
    fig,ax=plt.subplots(figsize=(94/25.4,62/25.4))
    fig.subplots_adjust(left=.196,right=.935,bottom=.21,top=.80)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:g}"))
    ax.set_xlim(xs[0],xs[-1])
    ax.set_ylim(0,102)
    ax.set_yticks([0,25,50,75,100])
    series=(("四机定位","#164c78","-"),("另三机定位","#983518",(0,(4,2))))
    for d,(label,color,line) in zip(dist,series,strict=True):
        x=np.unique(np.r_[xs[0],d[d>0],xs[-1]])
        y=100*np.searchsorted(np.sort(d),x,side="right")/len(d)
        ax.step(x,y,where="post",label=label,color=color,ls=line,lw=1.)
    for tick in [*ax.get_xticklabels(),*ax.get_yticklabels()]:
        tick.set_fontproperties(west)
    ax.tick_params(direction="out",length=3,width=.6,pad=3)
    # 用独立字族排量名和量纲，避免中文字体代排西文。
    from matplotlib.offsetbox import AnnotationBbox, TextArea, HPacker
    pieces=[TextArea(title,textprops=dict(fontproperties=font))
            for title,font in (("帧内偏差中位数",cn),(" / px",west))]
    packed=HPacker(children=pieces,align="baseline",pad=0,sep=0)
    ax.add_artist(AnnotationBbox(packed,(.5,-.245),xycoords=ax.transAxes,frameon=False,
                                 box_alignment=(.5,.5),annotation_clip=False))
    ax.set_ylabel("累计帧数占比",fontproperties=cn,labelpad=4)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_: f"{y:g}%"))
    ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1.02),
              ncol=2,prop=cn,columnspacing=2.2,handletextpad=.6,handlelength=2.5)
    for ext in ("pdf","svg","png"):
        fig.savefig(folder/("temporal."+ext),dpi=360)
    for line in [*ax.lines,*ax.get_legend().get_lines()]:
        line.set_color("black")
    fig.savefig(folder/"proof_gray.png",dpi=170,facecolor="white")
    plt.close(fig)
    return dict(values=[stats(d) for d in dist],zero_frames=[int((d==0).sum()) for d in dist],
                plotted_frames=len(t1),axis_min=float(xs[0]),axis_max=float(xs[-1]))




def page(output, root, summary, experiment):
    from html import escape
    from os.path import relpath
    from urllib.parse import quote
    v=escape(experiment["version"])
    links=[]
    for label,file in (("留出画面逐帧核对","事后分析/held_views.html"),("整机与黑点","viewer.html"),
                       ("四路回放","camera_replay.html"),("空间轨迹","trajectory.html")):
        dest = root/file
        require(dest.is_file(),"缺少查看器 "+file)
        links.append(f'<a href="{quote(Path(relpath(dest,output)).as_posix())}">{label}</a>')
    def number(x):
        return "无数据" if x is None else f"{x:,.2f}"
    def metrics(name, obs):
        return (f'<tr><th scope="row">{escape(name)}</th><td>{obs["frames"]["n"]}</td>'
                f'<td>{obs["n"]:,}</td><td>{obs["within_radius"]:,}</td>'
                f'<td>{number(obs["median"])}</td><td>{number(obs["p95"])}</td>'
                f'<td>{number(obs["maximum"])}</td><td>{number(obs["frames"]["median"])}</td></tr>')
    def table(rows):
        return ('<div class="table"><table><thead><tr><th>定位条件</th><th>有配对的帧</th>'
                '<th>配对次数</th><th>半径内</th><th>中位数</th><th>95% 分位数</th>'
                '<th>最大值</th><th>逐帧中位数</th></tr></thead><tbody>'+rows+'</tbody></table></div>')
    q=summary
    p=q["paired"]
    a,b = p["all_views"],p["other_views"]
    matched=table(metrics("四机定位",a)+metrics("另三机定位",b))
    all_rows=table(metrics("四机定位",q["time"])+metrics("另三机定位",q["excluded_view"]))
    cameras="".join(
        f'<tr><th scope="row">{escape(name)}</th><td>{data["predicted"]}/{q["held"]}</td>'
        f'<td>{data["excluded_view"]["frames"]["n"]}</td><td>{data["paired"]["all_views"]["n"]:,}</td>'
        f'<td>{number(data["paired"]["all_views"]["median"])}</td>'
        f'<td>{number(data["paired"]["other_views"]["median"])}</td></tr>'
        for name,data in q["cameras"].items())
    windows="".join(
        f'<tr><th scope="row">{w["frames"][0]}–{w["frames"][-1]}</th>'
        f'<td>{w["located"]}/{len(w["frames"])}</td><td>{w["predictions"]}/{w["images"]}</td>'
        f'<td>{w["paired"]["all_views"]["n"]:,}</td>'
        f'<td>{number(w["paired"]["all_views"]["median"])}</td>'
        f'<td>{number(w["paired"]["other_views"]["median"])}</td>'
        f'<td>{number(w["paired"]["other_views"]["p95"])}</td></tr>' for w in q["windows"])
    figure=""
    if a["n"]:
        figure=f"""
<figure><a href="temporal.pdf"><img src="temporal.svg" alt="两种定位条件下各帧共同检测偏差中位数的累计分布"></a>
<figcaption>图 1　同一批检测在两种定位条件下的偏差分布。每帧先在全部共同检测上取中位数，
再对有共同检测的 {a["frames"]["n"]} 帧等权统计。横轴为对数坐标，阶梯在实测值处上升。</figcaption>
</figure>
<p><a href="temporal.pdf">矢量图 PDF</a>　<a href="temporal.svg">可编辑图 SVG</a>　
<a href="temporal.png">预览图 PNG</a>　<a href="paired_frames.csv">逐帧作图数据</a></p>"""
    src="实拍" if experiment["raw"].endswith("/input") else "合成"
    missing="、".join(map(str,q["no_pose_frames"])) or "无"
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{v} · 四机留时段检验</title>
<style>
*{{box-sizing:border-box}}body{{margin:auto;max-width:1040px;padding:3vw 4vw 6vw;font:16px/1.85 "Microsoft YaHei",sans-serif;color:#192836}}
h1,h2{{font-family:"SimSun",serif;line-height:1.4}}h1{{margin:18px 0 8px;font-size:clamp(23px,3vw,34px)}}
h2{{font-size:23px;margin:34px 0 10px}}a{{color:#0d537f;text-underline-offset:4px}}
nav{{display:flex;gap:9px 24px;flex-wrap:wrap;padding:6px 0 12px;border-bottom:1px solid #bac7cd}}
p{{margin:10px 0}}.table{{overflow-x:auto}}table{{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums;
font-size:14px;text-align:right;border-block:1.4px solid}}thead{{border-bottom:1px solid}}tbody th{{font-weight:400}}
td,th{{padding:6px 9px}}th:first-child{{text-align:left}}figure{{margin:18px auto;max-width:670px}}img{{width:100%;display:block}}
figcaption,small{{font-size:14px;color:#4a5a63}}@media print{{nav{{display:none}}figure,table{{break-inside:avoid}}}}
</style><body>
<nav>{"".join(links)}</nav>
<h1>{v}　四机留时段检验</h1>
<p>{src}共 {q["frames"]} 个时刻，{q["background"]} 个用于估计静态背景，{q["train"]} 个用于四机建图。
另留出 {q["held"]} 个时刻供验证。四机在其中 {q["located"]} 帧解出姿态。
依次排除待测相机当帧的图像后，另三机完成了 {q["predictions"]}/{q["images"]} 次姿态求解。</p>
<p>四机未解的原片帧号为 {missing}。缺测在逐帧表中留空。距离单位为像素，保留了外观误配。</p>
<h2>同一检测上的定位差别</h2>
<p>两次都能定位时，按原片帧号、相机、物体点号和检测编号逐项配对。
共 {a["n"]:,} 次。排除待测机当帧后，偏差变小 {p["smaller"]:,} 次，变大 {p["larger"]:,} 次，持平 {p["equal"]:,} 次。</p>
{matched}
<p><small>半径内指投影在相机前方，且与检测中心的距离不超过该次实测半径。逐帧中位数先按帧取中位，再对各帧等权取中位。其余偏差按每次配对计算。</small></p>
{figure}
<h2>分时段核对</h2>
<div class="table"><table><thead><tr><th>原片帧号</th><th>四机定位</th><th>另三机定位</th><th>共同检测</th>
<th>四机中位数</th><th>另三机中位数</th><th>另三机 95% 分位数</th></tr></thead><tbody>{windows}</tbody></table></div>
<p><small>时段由试验开始时划定。每帧只有一次四机定位，另三机定位则轮流排除一台相机，每帧共四次。
后三列只统计两种定位都能计分的相同检测。<a href="windows.csv">下载各时段数据</a></small></p>
<h2>分机位核对</h2>
<div class="table"><table><thead><tr><th>待测机</th><th>另三机定位</th><th>有配对的帧</th>
<th>共同检测</th><th>四机中位数</th><th>另三机中位数</th></tr></thead><tbody>{cameras}</tbody></table></div>
<p><small>有配对的帧按另三机定位的全部外观配对统计。两列中位数仅用该相机的共同检测。</small></p>
<h2>全部外观配对</h2>
<p>四机定位只用点号除以 3 余数为 1 或 2 的点，余数为 0 的点用于计分。
另三机定位不读待测机当帧，待测机的全部外观配对都可计分。两行分母不同。
四台相机的其他建图时刻均参与了建图，这项检验只考察留出时段内的投影一致性。</p>
{all_rows}
<p>整次运行各阶段耗时合计 {q["stages_s"]/60:.2f} 分钟，包含排队时间。其中留段检验 {q["validation_s"]/60:.2f} 分钟。</p>
<p><a href="frame_camera.csv">逐帧逐机明细</a>　<a href="pairs.csv">逐检测配对</a>　<a href="summary.json">核验统计</a></p>
</body></html>"""
    with (output/"index.html").open("x",encoding="utf8") as fp:
        fp.write(html)

def export(root, output, font_cn, font_latin):
    section=root/"四机留时段"
    meta=read(root/"运行/manifest.json")
    result=read(section/"fourfold.json")
    report=read(root/"运行/run.json")
    require(all(float(s["seconds"])>0 for s in report["stages"]), "阶段耗时有缺失")
    require(sum(s["name"]=="fold_validation" for s in report["stages"])==1, "留时执行记录不完整")
    with np.load(section/"fourfold.npz",allow_pickle=False) as f:
        summary,entries,left,right=analyze(meta,result,f)
    summary["stages_s"]=sum(s["seconds"] for s in report["stages"])
    summary["validation_s"]=next(s["seconds"] for s in report["stages"] if s["name"]=="fold_validation")
    output.mkdir(parents=True, exist_ok=False)
    columns=["frame","camera","solved_four","solved_other_three"]
    for name in ("time","excluded","paired_four","paired_three"):
        columns.extend(name+"_"+k for k in ("n","inside","median_px","p95_px"))
    put(output/"frame_camera.csv",columns,entries)
    first=["frame_begin","frame_end","frames","located_four","located_three","images"]
    rest=["n","within_radius","within_2px","median","p95","maximum"]
    fields=first+[scope+"_"+key for scope in ("time","excluded","paired_four","paired_three") for key in rest]
    windows=[]
    for w in summary["windows"]:
        row=[w["frames"][0],w["frames"][-1],len(w["frames"]),w["located"],w["predictions"],w["images"]]
        for obs in (w["time"],w["excluded_view"],w["paired"]["all_views"],w["paired"]["other_views"]):
            row.extend(obs[key] for key in rest)
        windows.append(row)
    put(output/"windows.csv",fields,windows)
    put(output/"pairs.csv",["frame","camera","id","detection","radius","four_px","three_px",
                            "change_px","four_inside","three_inside"],
        ((meta["frames"][int(l[0])],meta["streams"][int(l[1])]["id"],int(l[2]),int(l[3]),
          l[8],l[9],r[9],r[9]-l[9],int(l[10]),int(r[10])) for l,r in zip(left,right,strict=True)))
    each=[]
    for l,r in zip(by_time(left),by_time(right),strict=True):
        require(np.array_equal(l[:,:4],r[:,:4]),"同帧配对顺序变化")
        each.append((meta["frames"][int(l[0,0])],len(l),np.median(l[:,9]),np.median(r[:,9])))
    put(output/"paired_frames.csv",["frame","common","four_px","three_px"],each)
    if len(left):
        summary["figure"]=figures(output,left,right,font_cn,font_latin)
    with (output/"summary.json").open("x",encoding="utf8") as fp:
        json.dump(summary,fp,ensure_ascii=False,allow_nan=False,indent=2)
    page(output,root,summary,read(root/"运行/input.json"))
    print(json.dumps({k:summary[k] for k in ("held","located","predictions","time","excluded_view","paired")},
                     ensure_ascii=False,allow_nan=False))
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("font_cn",type=Path)
    parser.add_argument("font_latin",type=Path)
    opt=parser.parse_args()
    export(opt.archive,opt.output,opt.font_cn,opt.font_latin)
