"""从单次归档的统计表直接生成离线实验说明。无需联网或读取答案。"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
from html import escape
import json
from math import isclose
from pathlib import Path
from statistics import median


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def records(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def valid(test, reason):
    if not test:
        raise ValueError(reason)


def number(x, digits=2):
    return "—" if x is None else f"{x:,.{digits}f}"


def ratio(n, d):
    return f"{n:,} / {d:,}"


def table(headers, body):
    head = "".join(f"<th>{escape(str(k))}</th>" for k in headers)
    rows = "".join("<tr>"+"".join(f"<td>{escape(str(x))}</td>" for x in r)+"</tr>" for r in body)
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>"


def link(p, href, name):
    valid((p/href).is_file() and p in (p/href).resolve().parents, href)
    return f'<a href="{escape(href)}">{escape(name)}</a>'


def time_table(stages):
    sums = defaultdict(float)
    for s in stages:
        sums[s["phase"]] += s["seconds"]
    names = {"init":"原片分区","bg":"背景提取","train":"三机建图","reserved":"留出画面检测",
             "eval":"核验与诊断","full":"四机全段","fold":"四机留时段"}
    labels = [names[k] for k in sums]
    values = list(sums.values())
    pieces = []
    for n,v in zip(labels,values):
        pct = 100*v/sum(values)
        pieces.append(f'<div class="duration"><span>{n}</span><div><i style="width:{pct:.4f}%"></i></div>'
                      f'<strong>{v:,.1f} s</strong></div>')
    return "".join(pieces)


def figure(rows, baseline):
    # 每个有配对的时刻画一个点，未观测的时刻不连线。
    ok = [r for r in rows if int(r["observations"])]
    n = len(baseline)
    valid(ok and n > 1, "没有可绘制的时刻")
    max_count = max(int(r["observations"]) for r in rows)
    max_error = max(float(r["p50"]) for r in ok)
    valid(max_error > 0, "检测不到正偏差")
    x = lambda i: 70 + 745*i/(n-1)
    geom = []
    for label,y,high,unit in (("帧内偏差中位数",123,max_error,"px"),("外观配对数",242,max_count,"次")):
        geom.append(f'<text x="70" y="{y-97}">{label} / {unit}</text>')
        for k in (0, .5, 1):
            h = y-82*k
            geom.append(f'<line x1="70" y1="{h}" x2="815" y2="{h}" stroke="#d9e0e4"/>'
                        f'<text x="60" y="{h+4}" text-anchor="end">{k*high:.2f}</text>')
    for r in rows:
        count = int(r["observations"])
        i = int(r["index"])
        cx = x(i)
        valid(int(r["frame"])==baseline[i],"原始时刻不一致")
        if not count:
            color = "#a43b25" if not int(r["pose"]) else "#637584"
            geom.append(f'<rect x="{cx-.9}" y="39" width="1.8" height="84" fill="{color}">'
                        f'<title>第 {r["frame"]} 帧，无可核验配对</title></rect>')
            continue
        err = float(r["p50"])
        bar = 82*count/max_count
        tooltip = f'第 {r["frame"]} 帧，{count} 次配对，中位偏差 {err:.3f} px'
        geom.append(f'<circle cx="{cx:.2f}" cy="{123-82*err/max_error:.2f}" r="2.1" fill="#14507d">'
                    f'<title>{tooltip}</title></circle>'
                    f'<rect x="{cx-.42*745/n:.2f}" y="{242-bar:.2f}" width="{.84*745/n:.2f}" height="{bar:.2f}" fill="#197267">'
                    f'<title>{tooltip}</title></rect>')
    for i in sorted(set(round(k*(n-1)/7) for k in range(8))):
        geom.append(f'<text x="{x(i)}" y="261" text-anchor="middle">{baseline[i]}</text>')
    return ('<svg role="img" aria-label="各原始时刻的配对数量和像面偏差" viewBox="0 0 840 286" '
            'xmlns="http://www.w3.org/2000/svg">' + "".join(geom) +
            '<text x="442" y="282" text-anchor="middle">原片帧号</text></svg>')


STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f8f9f8;color:#172e3d;font:16px/1.75 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1000px;margin:auto;padding:3.5% 4% 5%;background:white}
header,nav{display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px;align-items:center}
header{color:#166c63;border-bottom:2px solid #166c63;padding-bottom:10px;font-size:14px}
h1{font-size:clamp(25px,4vw,35px);line-height:1.45;margin:28px 0 8px}
h2{font-size:21px;margin:34px 0 9px}
nav{justify-content:flex-start;gap:8px 19px;margin:20px 0}
a{color:#086661;text-underline-offset:4px}
a:hover{color:#a43b25}
nav a:first-child{background:#0e635a;color:#fff;text-decoration:none;padding:6px 16px;border-radius:3px}
table{width:100%;border-collapse:collapse;white-space:nowrap}
td,th{text-align:right;padding:7px 13px;border-bottom:1px solid #dbe1e4}
td:first-child,th:first-child{text-align:left;padding-left:4px}
th{color:#486674;font-size:14px;border-top:1px solid #77919b}
p{margin:10px 0}
.scroll{overflow-x:auto}
small,.note{font-size:14px;line-height:1.7;color:#566873}
.duration{display:grid;grid-template-columns:8em auto 7em;align-items:center;margin:4px 0;font-size:14px}
.duration div{background:#edf1f1}
.duration i{display:block;background:#286c7b;height:7px}
.duration strong{font-weight:400;text-align:right}
svg{width:100%;max-height:390px;min-width:600px;font-size:13px;fill:#314b5a}
footer{border-top:1px solid #cad6dc;margin-top:32px;padding-top:12px}
@media print{body{background:white}main{max-width:none;padding:0}h2{break-after:avoid}.scroll{break-inside:avoid}nav{display:none}}
"""


def compare_same(p, report, pairs):
    parts=[]
    audit_path=p/"误差分解/held_components.json"
    if audit_path.is_file():
        paired=read(audit_path)
        counts=paired["counts"]
        all_rows=paired["details"]["all_unambiguous"]
        valid(counts["assigned"]==pairs["observations"],"同分母对照数量不符")
        valid(isclose(paired["raw_px"]["median"],pairs["p50"],abs_tol=.00001),"同分母对照中位数不符")
        valid(all_rows["rows"]==counts["same"]+counts["different"],"点号计数不闭合")
        valid(sum(counts[k] for k in ("no_unique_visible_support","duplicate_support","no_frozen_name",
              "same","different"))==counts["assigned"],"剖分分母不符")
        parts.append(f"""<h2>同一批观测中，哪些偏差来自认点</h2>
<p>对 {counts["assigned"]:,} 条自动配对逐一追溯。{counts["no_unique_visible_support"]:,} 条未落到唯一可见黑点，{counts["duplicate_support"]:,} 条与其他观测重复指向同一个点，{counts["no_frozen_name"]:,} 条缺少建图点号和实物的唯一对应。其余 {all_rows["rows"]:,} 条中，{counts["same"]:,} 条指认一致，{counts["different"]:,} 条指向了别的点。</p>""")
        body=[]
        for name,kind in (("全部可判定","all_unambiguous"),("点号一致","same"),("点号不同","different")):
            z=paired["details"][kind]
            comp=z.get("components_px",{})
            vals=[comp.get(k,{}).get("p95") for k in ("geometry","identity","localization")]
            body.append([name,z["rows"],*[number(x) for x in vals],number(z["measured_px"].get("p95"))])
        parts.append(table(["配对","次数","几何 P95 / px","点号 P95 / px","定位 P95 / px","总偏差 P95 / px"],body))
        z=paired["all_known_owners"]
        parts.append(f"""<p class="note">几何项是原声明点的投影与其理论中心之差。点号项是两个实物中心之差。定位项是实物中心和检测位置之差。三个二维向量相加可还原总偏差，表中的距离分位数不可直接相加。</p>
<p>另取所有能从实际落点查回建图编号的 {z["rows"]:,} 条，不要求原声明点已建立唯一对应。固定相机、飞机姿态、点位和检测，事后按真实归属改用点号，P95 从 {number(z['before_px'].get('p95'))} 变为 {number(z['after_px'].get('p95'))} px，检测半径内从 {z['before_hits']:,} 变为 {z['after_hits']:,} 条。该项使用答案，不能作为自动测量成绩。</p>""")
        parts.append(link(p,"误差分解/held_components.json","同分母统计及各项内积"))
    surfaces=dict(report["surfaces"])
    path=p/"表面复算/metrics.json"
    if path.is_file():
        extra=read(path)
        valid(extra["stamp"]==report["stamp"],"表面复算批次不符")
        surfaces.update(extra["surfaces"])
    body=[]
    for mode, name in (("train","三机建图"),("fold","四机建图，留出时段"),("full","四机全部时刻")):
        if mode not in surfaces:
            continue
        s=surfaces[mode]
        a=s["rays"]["test_blind"]
        def dist(direction):
            z=s["area"][direction]["all"]["to_opposite_surface_m"]
            return number(100*z["median"]) if z.get("median") is not None else "—"
        body.append([name,ratio(a["common"],a["truth_hits"]),number(a["iou"]*100,1),
                     number(a["absolute_z_m"]["median"]*100 if a["common"] else None),
                     dist("prediction"),dist("truth")])
    parts.append(table(["模型","共同命中 / 真前景","交并比 / %","深度 / cm","网格到真面 / cm","真面到网格 / cm"],body))
    parts.append("""<p class="note">各模型按同一组相机与时刻取样。四机全部时刻包含待测画面。深度为共同命中视线的绝对误差中位数，后两列对两张表面分别按面积抽样，计算到另一张表面的最近距离中位数，覆盖全表面。尺度来自合成评估器。</p>""")
    if path.is_file():
        parts.append(link(p,"表面复算/metrics.json","表面抽样统计"))
    return "".join(parts)


def build(root, description, version, filename="index.html"):
    valid(filename==Path(filename).name and filename.endswith(".html"),"页面名称不合法")
    p=root.resolve(strict=True)
    report=read(p/"独立真值统计/metrics.json")
    run=read(p/"运行/run.json")
    dataset=read(p/"运行/manifest.json")
    raw=read(p/"运行/input.json")
    folds=read(p/"独立验证/分组/summary.json")
    stages=run["stages"]
    start=datetime.fromisoformat(stages[0]["started"])
    duration=sum(r["seconds"] for r in stages)
    study=report["scoring"]
    ground=study["train"]
    full=study["full"]
    profile=read(p/"summary.json")
    view=ground["predictions"]["blind_train"]
    frames=records(p/"独立验证/分组/camera_frames.csv")
    pairs=folds["camera"]["raw"]
    records_all=records(p/"measurements.csv")
    ids=records(p/"points_3d.csv")
    valid(len(dataset['streams'])==4 and raw["version"]==version and raw["hold_camera"]==3,"批次不符")
    valid(read(p/"服务器清单.json")["stamp"]==report["stamp"],"批次不对应")
    valid(len(ids)==full["identity"]["model_points"] and len(records_all)==full["scope"]["raw_rows"],"交付点号表与核验不符")
    valid(sum(int(r["observations"]) for r in frames)==pairs["observations"], "配对分母不符")
    valid(sum(int(r["inside"]) for r in frames)==pairs["inside"], "命中数不符")
    err=median(float(r["err_px"]) for r in records_all)
    valid(isclose(err,full["map_residual"]["self_reprojection_px"]["median"],abs_tol=.0005),"拟合中位值不符")
    check=ground["model_points"]
    shape=report["surfaces"]["train"]["rays"]["test_blind"]
    valid(shape["common"]+shape["missed"]==shape["truth_hits"],"轮廓分母不符")
    valid(isclose(shape["common"]/shape["union"],shape["iou"],abs_tol=1e-10),"轮廓重合率不符")
    pose=study["train"]["trajectory"]["solved"]
    alltime=len(dataset["frames"])
    held=escape(folds["held_camera"])
    parts=[f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(version)} · {escape(description)} | 四机短片</title><style>{STYLE}</style><main>
<header><strong>飞机运动测量　/　{escape(version)}　/　合成验证</strong>
<span>{start.strftime("%Y-%m-%d %H:%M")} 北京时间</span></header>
<h1>{escape(description)}</h1>
<p>四台相机各采集 {alltime} 帧。先用 {len(dataset["background"])} 个时刻估计固定背景，再用三台相机在 {len(dataset["train"])} 个时刻建图。{held} 的运动画面和另 {len(dataset["test"])} 个时刻的画面保留到核验阶段。</p>
<nav>"""]
    for href,caption in [("viewer.html","查看整机和黑点"),("camera_replay.html","四机回放"),
                         ("trajectory.html","空间轨迹"),("points_3d.csv","全部三维候选"),
                         ("表面/mesh.ply","轮廓网格"),("事后分析/held_views.html","留机对照")]:
        parts.append(link(p,href,caption))
    parts.append("</nav>")
    parts.append(f"""<h2>第四台相机看到了什么</h2>
<p>三机解出 {ratio(pose,len(dataset['train']))} 个时刻。评估器在建图完成后，用生成时记录的点号和像素位置核对投影。外观检验则让程序自己辨认同一点，结果同时受认点和几何影响。</p>""")
    def measurement(name,s):
        return [name,format(s["n"],","),number(s["median"]),number(s["p95"]),number(s["max"])]
    parts.append(table(["比较对象","观测数","中位 / px","P95 / px","最大 / px"],
        [measurement("独立合成真值",view["frozen_px"]),
         ["按外观配对",format(pairs["observations"],","),number(pairs["p50"]),number(pairs["p95"]),number(pairs["maximum"])],
         measurement("四机全段内部拟合",full["map_residual"]["self_reprojection_px"])]))
    parts.append(f"""<p class="note">独立投影覆盖 {ratio(view["frozen_px"]["n"],view["opportunities"])} 次可见机会。外观配对中 {ratio(pairs["inside"],pairs["observations"])} 次落在检测半径内。三行分母不同。四机全段拟合用过被测画面。</p>
<div class="scroll">{figure(frames,dataset["frames"])}</div>
<p class="note">图上每个蓝点代表一个时刻。红线表示无位姿，灰线表示有位姿但无配对，留出时段和背景时刻留空。下方为各时刻的外观配对数。</p>
<h2>点号能否对应同一个实物点</h2>""")
    detail=[]
    for mode,title in (("train","三机建图"),("fold","四机建图，留出时段"),("full","四机全部时刻")):
        d=study[mode]
        count=d["identity"]
        hits=d["identity_checks"]
        detail.append([title,d["trajectory"]["solved"],count["model_points"],ratio(count["locked"],count["physical_points"]),
                       count["split_truth_ids"],count["merged_model_ids"],
                       ratio(hits["correct_credited"],hits["eligible_opportunities"])])
    parts.append(table(["范围","有解时刻","候选号","唯一对应","拆号","混号","正确观测 / 可见机会"],detail))
    visible=profile["多机复测且无冲突的编号"]
    parts.append(f"""<p>同一个物理点被记成多个编号，称为拆号。一个编号关联到多个物理点，称为混号。整机视图显示通过多机复测且内部无冲突的 {visible} 个编号。独立核验另按真值建立一次全段对应。</p>
<p>求解器只得到相对尺度。独立评估统一坐标和尺度后，{ratio(check["held_matched"],check["held_total"])} 个未参加机体系对齐的点有对应。该子集的三维距离中位数为 {number(1000*check["held_m"]["median"] if check["held_m"].get("median") is not None else None)} mm。这些点参与过身份学习，结果不能换算成实拍精度。</p>
<h2>轮廓重合与表面深度</h2>
<p>对三机模型，在第四机的 {shape["views"]} 个留出时刻共抽取 {shape["sampled_rays"]:,} 条视线。真实前景有 {shape["truth_hits"]:,} 条，重建与真值同时命中 {shape["common"]:,} 条，漏掉 {shape["missed"]:,} 条，误报 {shape["leakage"]:,} 条。</p>
<p>投影轮廓交并比为 {shape["iou"]*100:.1f}%。只在共同命中的视线上比较距相机最近的表面，光轴方向深度绝对误差中位数为 {number(100*shape["absolute_z_m"]["median"] if shape["common"] else None)} cm。网格含轮廓外包络，灰色区域缺少独立纹理深度支持。</p>
{compare_same(p,report,pairs)}
<h2>时间与记录</h2>
<p>首个阶段开始到最后一个阶段结束共 {duration/60:.2f} 分钟，含队列等待和回放生成。以下各条按该阶段占总时长的比例绘制，不含独立真值的事后评分。</p>
{time_table(stages)}<footer>""")
    for href,caption in [("独立验证/分组/camera_frames.csv","逐帧误差"),("独立验证/分组/camera_points.csv","逐点误差"),
                         ("独立验证/分组/camera_missing.csv","失败时段"),("独立真值统计/metrics.json","真值统计"),
                         ("运行/protocol.json","预定规则"),("运行/复现命令.txt","复现命令"),("运行/run.json","阶段记录")]:
        parts.append(link(p,href,caption)+"　")
    parts.append("</footer></main></html>")
    with (p / filename).open("x",encoding="utf8") as fp:
        fp.write("".join(parts))
    print(f"归档核对完成，共 {len(stages)} 个阶段，用时 {duration:.2f} 秒")


def build_real(root, version, earlier, filename="index.html"):
    p=root.resolve(strict=True)
    valid(filename==Path(filename).name and filename.endswith(".html"),"页面名称不合法")
    dataset=read(p/"运行/manifest.json")
    docs=read(p/"独立验证/分组/summary.json")
    study=docs["camera"]
    frames=records(p/"独立验证/分组/camera_frames.csv")
    held=escape(docs["held_camera"])
    note=f"与{earlier}同观测复算/"
    change=read(p/note/"summary.json")
    old=change["earlier"]
    new=change["later"]
    shared=change["shared_rows"]
    main=study["raw"]
    checks=study["scheduled"]
    valid(sum(int(r["observations"]) for r in frames)==main["observations"],"留机配对分母不符")
    valid(study["unsolved"]+study["no_pairs"]+main["unique_times"]==checks,"可核验时刻分母不符")
    valid(change["camera"]==docs["held_camera"] and main["observations"]==new["all"]["distance_px"]["n"],"检测集合不对应")
    valid(isclose(new["all"]["distance_px"]["median"],main["p50"],abs_tol=1e-5),"留机偏差复算失败")
    outline=study["outline"]
    parts=[f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(version)} · {held} 实拍留机复核</title><style>{STYLE}</style><main>
<header><strong>飞机运动测量　/　{escape(version)}　/　实拍留机</strong><span>{held}</span></header>
<h1>用三台相机预测第四台的画面</h1>
<p>前三台相机用 {checks} 个时刻建图。{held} 只提供静态背景，模型冻结后才读取它的运动画面。偏差是预测像点与程序按外观指认的黑点之间的距离，单位为原图像素。</p>
<p>可比较 {main["unique_times"]} 个时刻，另有 {study["unsolved"]} 个时刻无位姿、{study["no_pairs"]} 个时刻有位姿但无配对。共计 {main["observations"]:,} 次配对，落在检测半径内 {main["inside"]:,} 次，偏差不超过 2 px 且在镜头前方的有 {main["within_2px"]:,} 次。</p>
<nav>"""]
    for item,caption in [("独立验证/分组/camera_frames.csv","逐帧记录"),("独立验证/分组/camera_points.csv","逐点记录"),
                         ("独立验证/分组/camera_missing.csv","失败时段"),(note+"observations.csv","同一批原图检测"),(note+"frames.csv","同一时刻对照")]:
        parts.append(link(p,item,caption))
    parts.append(f"""</nav><div class="scroll">{figure(frames,dataset['frames'])}</div>
<p class="note">蓝点为每帧偏差中位数，下方为配对次数。红线表示无位姿，灰线表示有位姿但无配对，背景和留出时段留空。图中保留大偏差。</p>""")
    def row(key,data):
        r=data["distance_px"]
        return [key,format(r["n"],","),data["times"],number(r.get("median")),number(r.get("p95")),
                number(data["frame_median_px"].get("median")),format(data["in_radius"],",")]
    parts.append("<h2>不同版本在同一批原图检测上的偏差</h2>")
    parts.append(table(["范围","配对数","时刻数","中位 / px","P95 / px","逐帧中位 / px","半径内"],
        [row(earlier+" 全部",old["all"]),row(version+" 全部",new["all"]),
         row(earlier+" 共同",old["shared"]),row(version+" 共同",new["shared"]),
         row(earlier+" 独有",old["only_this"]),row(version+" 独有",new["only_this"])]))
    df=change["frame_median_comparison"]
    dy=change["observation_comparison"]
    parts.append(f"""<p>两轮中原片时刻、机位、检测号、中心坐标和半径完全一致的有 {shared:,} 次。{dy["improved"]:,} 次偏差减小，{dy["worse"]:,} 次增大，{dy["tied"]:,} 次持平。逐帧先算中位数，共同的 {change["shared_times"]} 个时刻中有 {df["improved"]} 个改善、{df["worse"]} 个变差、{df["tied"]} 个持平。</p>
<p class="note">逐帧中位列把各帧偏差中位数再取中位数。程序仍可能把不同的三维点号配给同一处黑点。两版使用同一次拍摄，表内结果不能直接表示毫米精度或换机型表现。</p>
<h2>轮廓能验证到哪里</h2>
<p>预定 {outline["requested"]} 个画面，可核对 {outline["observed"]} 个。已知像素上的轮廓交并比为 {number(100*outline["known_pixel_iou"] if outline["known_pixel_iou"] is not None else None,1)}%。未知像素共 {outline["unknown"]:,} 个，未计入交并比。{outline["boundary_px"]:,} 个边界像素中只有 {outline["boundary_known"]:,} 个具备可比较标签。</p>
<p>轮廓由同一套图像观测提取。物体缺失、手部遮挡和不可辨区域都会影响可检验范围。轮廓一致也不能确定机翼厚度或凹陷深度。</p><footer>""")
    for item,caption in [("独立验证/分组/summary.json","留机统计"),(note+"summary.json","配对统计"),("独立验证/contours.json","轮廓记录")]:
        parts.append(link(p,item,caption)+"　")
    parts.append("</footer></main></html>")
    with (p/filename).open("x",encoding="utf8") as fp:
        fp.write("".join(parts))
    print("复核完成",held,checks,shared)


def build_tracks(root, version, filename="index.html"):
    """为封存后的两种提名生成同分母复核页。外观观测、检测位置、半径全部固定。"""
    import numpy as np
    p = Path(root).resolve()
    test = p/"独立验证"
    a = read(test/"轨迹核验"/"paired.json")
    q = a["primary"]
    t = a["track_on_common"]
    before = a["primary_on_common"]
    left = a["unresolved_primary"]
    valid(t["n"] == before["n"] == a["verified"] and
          a["assigned"] == t["n"] + a["unsolved"] + left["n"] and
          left["n"] == a["pending"] and q["n"] == t["n"] + left["n"], "分母不闭合")
    with np.load(test/"validation.npz", allow_pickle=False) as original:
        x = original["camera"]
    with np.load(test/"轨迹核验"/"validation.npz", allow_pickle=False) as alt:
        y, order, extra = alt["camera"], alt["original_index"], alt["unresolved_index"]
    valid(np.array_equal(np.sort(np.r_[order, extra]), np.arange(len(x))), "非完整互斥指认")
    original = x[order]
    valid(np.array_equal(original[:, [0,1,3,6,7,8]],y[:, [0,1,3,6,7,8]]), "原始检测改变")
    valid(np.isfinite(x[:,9]).all() and np.isfinite(y[:,9]).all(), "投影无效")
    def show(name, rows, summary):
        n = len(rows)
        hits = int(rows[:,10].sum())
        valid(n == summary["n"] and hits == summary["hits"], "计数不符")
        if n:
            valid(np.allclose(np.percentile(rows[:,9],[50,95]),[summary["median_px"],summary["p95_px"]]),"分位不符")
        return [name, f"{n:,}", f"{hits:,}", number(summary["median_px"]),
                number(summary["p95_px"]), number(float(rows[:,9].max()) if n else None)]
    rows = [show("全部外观指认", x, q), show("共同检测 · 外观", original, before),
            show("共同检测 · 轨迹", y, t), show("轨迹未决项原偏差", x[extra], left)]
    changed = y[:,2] != original[:,2]
    valid(int(changed.sum()) == a["reassignments"], "改名计数不符")
    moved = y[changed,9] - original[changed,9]
    first = int((moved < 0).sum())
    second = int((moved > 0).sum())
    tags = read(p/"运行"/"input.json")
    run = read(p/"运行"/"run.json")["stages"]
    frame_count = len(np.unique(y[:,0]))
    total = a["assigned"]
    def complete_rate(record):
        return f"{ratio(record['hits'],total)}（{100*record['hits']/total:.2f}%）" if total else "无提名"
    mode = "合成开发数据" if tags["label"].startswith("dev") else ("合成封存数据" if tags["label"].startswith("hold") else "实际拍摄")
    text = [f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>四机重建 · 轨迹认点复核</title><style>{STYLE}</style>
<main><header><span>四机自动重建　/　{escape(version)}　/　{mode}</span><span>同一批原始检测</span></header>
<h1>沿同一条轨迹核对黑点身份</h1>
<p>三台相机重建，第四台只用静止背景参与标定。冻结模型后，用第四台的运动画面检查每个黑点。原方法逐次识别外观，新方法还检查同一台相机中向前、向后跟踪一致的画面。</p>
<nav>{link(p,"三机建图/viewer.html","旋转查看整机和黑点")}{link(p,"三机建图/points_3d.csv","点位表")}{link(p,"三机建图/trajectory.csv","运动表")}</nav>
<h2>同一个检测，改认点号后偏差如何变化</h2>
<p>共同可比的 {frame_count} 帧有 {t["n"]:,} 次观测。{len(moved):,} 次改变点号，其中偏差减小 {first:,} 次，增大 {second:,} 次，不变 {len(moved)-first-second:,} 次。位置和半径取自同一张图的同一个检测。</p>
{table(["比较范围","观测数","半径内","中位 / px","95% 分位 / px","最大 / px"],rows)}
<p>半径内表示预测中心落在检测半径内。用全部 {total:,} 次提名作分母，外观法命中 {complete_rate(q)}，轨迹法命中 {complete_rate(t)}。其中 {left["n"]:,} 次轨迹未决，{a["unsolved"]:,} 次无对应位姿，都不计作轨迹命中。</p>
<p class="note">用相邻画面核对身份时，模型、相机和运动参数保持不变。共同检测上的误差分位数没有包括未决项。半径命中只反映投影一致性。</p>"""]
    if (p/"独立真值统计"/"metrics.json").is_file():
        truth = read(p/"独立真值统计"/"metrics.json")["scoring"]["train"]
        id_rows = []
        for label, name, expected in [("外观指认","原提名核对",len(x)),("轨迹核对","轨迹核对",len(y))]:
            k = read(p/name/"held_components.json")["counts"]
            unknown = expected-k["same"]-k["different"]
            valid(k["assigned"] == expected and unknown >= 0, "独立身份分母有误")
            id_rows.append([label, expected, k["same"], k["different"], unknown, total-expected])
        text.append(f"""<h2>独立答案能确认的身份</h2>
<p>先用整段一致的点号对应表核实身份。可见区域重叠或证据不足的观测单列，无法确认的检测不计为正确。</p>
{table(["方法","已投影","正确","错误","无法确认","其余提名"],id_rows)}
<p>三机建图时锁定 {ratio(truth["identity"]["locked"],truth["identity"]["physical_points"])} 个物理点。合成样本可以核对身份和几何，实际拍摄仍缺独立的三维测量基准。</p>""")
    text.append(f"""<h2>计算耗时</h2>
<p>从四路原片开始，完成到本次核验共 {sum(s["seconds"] for s in run)/60:.1f} 分钟，含共享队列等待。</p>
{time_table(run)}
<footer>{link(p,"独立验证/轨迹核验/paired.json","核对记录")}　{link(p,"运行/复现命令.txt","运行命令")}　{link(p,"运行/run.json","分阶段耗时")}</footer></main></html>""")
    with (p/filename).open("x", encoding="utf8") as f:
        f.write("".join(text))
    print("复核完成", total, len(y), first, second)


def build_partial(root, description, version, filename="index.html"):
    """独立核验已经完成、四机建图未通过时，保留可用结果及失败证据。"""
    import re
    p=Path(root).resolve()
    run=p/"运行"
    failure=read(run/"四机对齐失败.json")
    track=read(p/"独立验证"/"分组"/"summary.json")["camera"]["raw"]
    owners=read(p/"误差分解"/"held_components.json")
    a=owners["counts"]
    t=a["assigned"]
    x=a["same"]+a["different"]
    valid(t==track["observations"] and t>=x and "reason" in failure, "缺失失败原因或身份核验分母不符")
    raw=(run/"阶段记录.txt").read_text(encoding="utf8")
    records=re.findall(r"(?m)^(\d{4}-\S+) (init|bg|train|reserved|eval|full|fold) ([a-z0-9_]+)$",raw)
    valid(records and records[0][2]=="split" and records[-1][2]=="full_join","日志始末不符")
    valid("AlignmentError" in raw,"终止原因不符")
    starts=[datetime.fromisoformat(s) for s,_,_ in records]
    end=datetime.fromisoformat(re.findall(r"(?m)^(\d{4}-\S+) exit ",raw)[-1])
    durations=[{"name":n,"phase":ph,"seconds":(stop-begin).total_seconds()} for (_,ph,n),begin,stop in zip(records,starts,starts[1:]+[end],strict=True)]
    valid(all(row["seconds"]>0 for row in durations),"阶段时间顺序错误")
    frozen=read(p/"独立真值统计"/"metrics.json")
    train=frozen["scoring"]["train"]
    nums=train["identity"]
    geometry=train["predictions"]["blind_train"]["frozen_px"]
    z=frozen["surfaces"]["train"]["rays"]["test_blind"]
    shared=failure["shared"]
    if isinstance(shared,list):
        shared=len(shared)
    lines=[f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>四机对齐失败记录</title><style>{STYLE}</style>
<main><header><span>四机重建　/　{escape(version)}　/　合成封存试验</span><span>三机核验已完成</span></header>
<h1>{escape(description)}</h1>
<p>三机建图并预测第四机的工作已完成。另一次四机全段重建在两组相机的运动对齐阶段停止。下列模型、误差和覆盖率均来自已完成的三机试验。</p>
<nav>{link(p,"三机建图/viewer.html","拖动查看三机模型")}{link(p,"三机建图/points_3d.csv","三维点位")}{link(p,"三机建图/trajectory.csv","三机运动表")}{link(p,"运行/四机对齐失败.json","四机失败记录")}</nav>
<h2>自动配对能解释多少观测</h2>
<p>在第四机的 {a["seen_times"]} 个时刻，程序给出 {t:,} 次配对。其中偏差落入检测半径 {track["inside"]:,} 次。独立核验确认 {a["same"]:,} 次点号正确，{a["different"]:,} 次认错，还有 {t-x:,} 次缺少唯一可核对的身份。</p>
{table(["核验方式","计入观测","中位 / px","95% 分位 / px","最大 / px"],
[["自动配对",f"{t:,}",number(track["p50"]),number(track["p95"]),number(track["maximum"])],
["按已知点号投影",f"{geometry['n']:,}",number(geometry["median"]),number(geometry["p95"]),number(geometry["max"])]])}
<p class="note">两行的分母不同，不能直接相减来计算认点错误的影响。{link(p,"误差分解/held_components.json","同一批检测的误差分解")}保留可核对的 {x:,} 次配对，固定相机、点位、位姿和检测。</p>
<h2>三机建图的范围</h2>
<p>输出 {nums["model_points"]} 个三维候选。整段点号只允许统一改名一次，锁定 {ratio(nums["locked"],nums["physical_points"])} 个实物点。未知或分裂的编号保留在表内。实物点数来自独立生成端，未输入建图程序。</p>
<p>另在未用于拟合的第四机时刻发射检查射线，模型和真值都命中的有 {z["common"]:,} 条，真值命中共 {z["truth_hits"]:,} 条。轮廓交并比 {number(z["iou"]*100,2)}%，共同射线轴向深度绝对偏差中位数 {number(z["absolute_z_m"]["median"]*1000,1)} 毫米。米制仅用于合成核验。</p>
<h2>四机全段在哪一步停止</h2>
<p>两组共有 {shared} 个运动时刻。迭代 {failure["iterations"]} 次后，程序报告“{escape(failure["reason"])}”。局部方程秩为 {failure["rank"]}，仍不能保证迭代收敛。未生成四机完整模型、四机留时段核验或四机回放，以下计入实际运行和排队时间。</p>
<p>从读取原片到本次停止共 {(end-starts[0]).total_seconds()/60:.1f} 分钟。</p>
{time_table(durations)}<footer>{link(p,"运行/失败阶段记录.txt","停止原因")}　{link(p,"运行/阶段记录.txt","运行记录")}　{link(p,"运行/复现命令.txt","复现命令")}　{link(p,"独立真值统计/metrics.json","核验明细")}</footer>
</main></html>"""]
    with (p/filename).open("x",encoding="utf8") as fp:
        fp.write("".join(lines))
    print("已核验",len(records)-1,"个完成阶段，保留一个失败阶段")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--description",help="合成试验名称")
    mode.add_argument("--earlier",help="同一批原始画面上用于配对复核的先前版本")
    mode.add_argument("--partial",help="只展示四机对齐失败前已经完成的三机结果")
    mode.add_argument("--tracks",action="store_true",help="在相同检测下比较轨迹和外观指认")
    parser.add_argument("--version",required=True)
    parser.add_argument("--filename",default="index.html")
    o=parser.parse_args()
    if o.partial is not None:
        build_partial(o.root,o.partial,o.version,o.filename)
    elif o.tracks:
        build_tracks(o.root,o.version,o.filename)
    elif o.earlier is not None:
        import re
        if not re.fullmatch(r"v[0-9]+(?:\.[0-9]+)?",o.earlier):
            parser.error("对照版本号不合法")
        build_real(o.root,o.version,o.earlier,o.filename)
    else:
        build(o.root,o.description,o.version,o.filename)
