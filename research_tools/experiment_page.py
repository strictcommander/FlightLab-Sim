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


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--description",required=True)
    parser.add_argument("--version",required=True)
    o=parser.parse_args()
    build(o.root,o.description,o.version)
