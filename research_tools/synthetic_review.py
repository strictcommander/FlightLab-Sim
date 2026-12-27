"""将已完成的分区汇总编成离线页面，不读取原片、网格顶点或仿真答案。"""
from pathlib import Path
from html import escape
import argparse
import json
import math


def read(p):
    with p.open(encoding="utf-8-sig") as fp:
        return json.load(fp)


def require(test, message):
    if not test:
        raise ValueError(message)


def number(x, digits=0):
    if x is None:
        return "无"
    require(math.isfinite(x),"不允许非有限汇总")
    return f"{x:,.{digits}f}"


def med(s, unit=1, k="median", digits=3):
    if not s or not s["finite"]:
        return "无"
    require(s["n"]==s["finite"]+s["invalid"],"统计数量有误")
    return number(s[k]*unit,digits)


def pair(a,b):
    return number(a)+" / "+number(b)


def table(title,head,rows):
    def row(values,head=False):
        fields=[]
        for i,v in enumerate(values):
            tag='th scope="col"' if head else ('th scope="row"' if i==0 else 'td')
            fields.append(f'<{tag}>{escape(str(v))}</{tag[:2]}>')
        return "<tr>"+"".join(fields)+"</tr>"
    require(all(len(r)==len(head) for r in rows),"表头与结果项数不符")
    return ('<div class="scroll" tabindex="0"><table><caption>'+escape(title)+'</caption><thead>'+
            row(head,True)+'</thead><tbody>'+''.join(row(r) for r in rows)+'</tbody></table></div>')


_NAMES={"train":"三机建图","full":"四机全片","fold":"四机留段"}


def measurements(parts):
    points=[]
    trajectory=[]
    envelopes=[]
    for key in ("train","full","fold"):
        z=parts[key]
        label=_NAMES[key]
        a,b,t=z["identity"],z["model_points"],z["trajectory"]
        u=z["detections"]
        require(a["locked"]+a["unmatched_models"]==a["model_points"] and
                a["locked"]+a["unmatched_physical"]==a["physical_points"] and
                a["locked"]==b["fitted"]+b["held_matched"] and z["scope"]["mode"]==key,"点号数量不符")
        require(b["held_m"]["finite"]==b["held_matched"],"留点误差数量不符")
        points.append([label,a["model_points"],pair(a["locked"],a["physical_points"]),
                       a["split_truth_ids"],a["merged_model_ids"],pair(b["held_matched"],b["held_total"]),
                       med(b["held_m"],1000),med(b["held_m"],1000,"p95")])
        trajectory.append([label,t["solved"],med(t["attitude_deg"]),med(t["attitude_deg"],1,"p95"),
                           med(t["origin_m"],1000),number(u["rows"]),pair(u["correct_credited"],u["eligible_opportunities"])])
        if "envelope" in z:
            v=z["envelope"]["all"]
            require(v["common"]+v["missed"]+v["leakage"]==v["union"] and v["union"]+v["neither"]==v["sampled_rays"],"射线计数不符")
            envelopes.append([label,number(v["sampled_rays"]),number(v["common"]),
                              number(v["missed"]),number(v["leakage"]),number(v["iou"],4),
                              med(v["common_ray_distance_m"],1000),med(v["common_ray_distance_m"],1000,"p95")])
    first=table("黑点编号与留点位置误差",["分区","候选号","锁定 / 实体","被拆分的实体","合并多个实体的编号",
                                    "可核 / 留点","中位数 (mm)","P95 (mm)"],points)
    second=table("运动与图像观测",["分区","有解帧数","姿态中位数 (°)","姿态 P95 (°)",
                              "原点偏差中位数 (mm)","记录数","正确编号 / 可见机会"],trajectory)
    third=table("像面采样与包络首交点偏差",["分区","采样射线","共同命中","仅命中真值","仅命中包络",
                                    "交并比","中位数 (mm)","P95 (mm)"],envelopes)
    return first,second,third


def hold_camera(z,p):
    rows=[]
    for method,name in [("appearance","单帧外观"),("trajectory","沿轨迹核对")]:
        t=z[method]
        c=t["counts"]
        require(c["same"]+c["different"]==t["identified"] and
                c["assigned"]==t["identified"]+c["no_unique_visible_support"]+
                  c["duplicate_support"]+c["no_frozen_name"],"归属数量不一致")
        rows.append([name,number(c["assigned"]),number(c["same"]),number(c["different"]),
                     number(c["assigned"]-t["identified"]),number(p["assigned"]-c["assigned"])])
    require(p["pending"]+p["verified"]+p["unsolved"]==p["assigned"] and
            p["primary_on_common"]["n"]==p["track_on_common"]["n"]==p["verified"],"共同检测数量不符")
    r=table("留机身份核验",["提名依据","已提名","归属一致","错配","归属不明","原提名未保留"],rows)
    h=[]
    for name,key in [("单帧外观","primary_on_common"),("沿轨迹核对","track_on_common")]:
        v=p[key]
        h.append([name,number(v["n"]),number(v["hits"]),number(v["median_px"],3),number(v["p95_px"],3)])
    return r+table("只比较两种方法均可复投的同一检测",["提名依据","共同检测","半径内","中位数 (px)","P95 (px)"],h)


def timing(folder):
    rows=[]
    for name,path in (("四机全片","分组姿态"),("四机留段","四机留时段/相机时差")):
        c=read(folder/path/"clock_transfer.json")
        require(c["applied_to_model"] is False and c["independent_geometry"] is False,"时差范围已改变")
        a=c["all_centered"]["nonreference"]
        require(c["eligible_observations"]+c["ineligible_observations"]==c["input_observations"],"时差分母")
        rows.append([name,c["blocks"],pair(c["eligible_observations"],c["input_observations"]),number(a["n"]),
                     number(a["baseline"].get("rms_px"),4),number(a["prediction"].get("rms_px"),4)])
    return table("在其他时段估计时差，再检查当前时段",["分区","时间块","可检 / 全部观测","非参考机核对数",
                                                    "原残差 RMS (px)","传递后 RMS (px)"],rows)


def depth(parts):
    rows=[]
    for key in ("train","full","fold"):
        if "motion" not in parts[key]:
            continue
        groups=parts[key]["motion"]["group"]
        for attr in ("count","hit","miss"):
            require(groups["all"][attr]==sum(groups[k][attr] for k in ("verified","contradicted","unresolved")),"测深状态数量")
        for name,k in (("全部","all"),("通过","verified"),("矛盾","contradicted"),("未决","unresolved")):
            v=groups[k]
            p=v["paired"]
            require(p["common"]+p["truth_only"]==v["hit"] and p["envelope_only"]+p["neither"]==v["miss"] and
                    p["common"]==p["smaller"]+p["equal"]+p["larger"],"同像素分母不一致")
            rows.append([_NAMES[key],name,pair(v["hit"],v["count"]),number(p["common"]),
                         med(p["measured_mm"]),med(p["envelope_mm"]),med(p["measured_mm"],1,"p95"),
                         med(p["envelope_mm"],1,"p95"),number(p["smaller"])])
    if not rows:
        return ""
    return table("同一纹理像素的空间偏差 (mm)",["分区","复核","真值命中 / 有解","共同命中",
                   "测深中位数","包络中位数","测深 P95","包络 P95","测深更小"],rows)

_STYLE = "*{box-sizing:border-box}body{margin:0;background:#f1f4f5;color:#132f3c;font:16px/1.7 \"Segoe UI\",\"Microsoft YaHei\",sans-serif;font-variant-numeric:tabular-nums}\nmain{margin:auto;max-width:1160px;padding:36px 40px 64px}header,section,footer{padding:26px 0;border-bottom:1px solid #b7c6cc}\nheader{border-top:5px solid #124d55}small,footer{font-size:14px;color:#345867}h1,h2,p{margin:0}h1{font-size:clamp(26px,4.7vw,43px);font-weight:650;line-height:1.25;margin:10px 0 16px}h2{font-size:24px;margin-bottom:8px}strong{font-weight:650}\nnav,.nav{display:flex;flex-wrap:wrap;gap:8px 22px;margin-top:16px}a{color:#045c68;text-underline-offset:.24em}a:hover{color:#742900}a:focus-visible,.scroll:focus-visible{outline:3px solid #9f590b;outline-offset:4px}\n.lead{font-size:19px;max-width:50em}.note{color:#375465;font-size:15px;max-width:70em;margin-top:14px}.scroll{overflow:auto;margin:18px 0;background:#fff;border:1px solid #cbd6da}table{border-collapse:collapse;width:100%;font-size:15px;white-space:nowrap}caption{background:#e0e9eb;font-weight:650;color:#133f48;text-align:left;padding:10px 14px}\ntd,th{padding:9px 12px;text-align:right;border-bottom:1px solid #e0e6e9}th:first-child{text-align:left}thead th{color:#385762;font-size:14px}tbody th{font-weight:500}tbody tr:hover{background:#e7f3f0}\nblockquote{margin:18px 0 0;background:#e0efef;color:#143f48;border-left:4px solid #307c70;padding:12px 18px}footer{border:0}#top{scroll-margin-top:20px}\n@media(max-width:720px){main{padding:20px 16px}header,section{padding:18px 0}.lead{font-size:17px}table{font-size:14px}td,th{padding:8px}.scroll{box-shadow:inset -4px 0 0 #96adad}}\n@media print{body{background:white}main{padding:0;max-width:none}a,nav,.nav{display:none}body,.note,table,thead th{font-size:9pt}.scroll{overflow:visible;break-inside:avoid}h1{font-size:21pt}h2{font-size:13pt;break-after:avoid}td,th{padding:3pt}header,section{padding:10pt 0}table{white-space:normal}}"


def render(folder, title):
    folder=Path(folder)
    base=folder/"独立评分"
    m=read(base/"summary.json")
    cfg=read(folder/"运行/input.json")
    require(m["schema"]=="simulation-summary-1" and m["stage"] in ("development","reserved") and
            cfg["version"]=="v6" and cfg["label"]==m["job"] and not cfg["raw"].endswith("/input") and
            m["stamp"]==read(folder/"服务器清单.json")["stamp"],"评分与原作业不一致")
    require(set(m["files"])=={k+".json" for k in _NAMES},"分区清单不完整")
    parts={k:read(base/(k+".json")) for k in _NAMES}
    h=read(folder/"留时复核/summary.json")
    p=read(folder/"独立验证/轨迹核验/paired.json")
    data=read(folder/"运行/manifest.json")
    require(h["frames"]==len(data["frames"])==h["background"]+h["train"]+h["held"] and
            len(data["test"])==h["held"] and len(data["train"])==h["train"],"分区时刻数不符")
    phase="开发试验" if m["stage"]=="development" else "封存试验"
    name=escape(title)
    checks=parts["full"]["identity"]
    points,trajectory,surface=measurements(parts)
    held=hold_camera(m["held"],p)
    clock=timing(folder)
    motions=depth(parts)
    note=("本组用于开发，已查看评分。" if m["stage"]=="development" else
          "本组按封存流程生成并独立求解，与同批其他条件共享生成设计。")
    f=h["paired"]
    left,right=f["all_views"],f["other_views"]
    require(left["n"]==right["n"],"共同检测分母不一致")
    paired=table("共同检测的像面偏差",["定位所用画面","检测次数","实测半径内","中位数 (px)","P95 (px)"],[
        [n,number(r["n"]),number(r["within_radius"]),number(r.get("median"),3),number(r.get("p95"),3)]
        for n,r in [("同帧四机",left),("同帧其余三机",right)]])
    links=[("viewer.html","三维模型"),("camera_replay.html","相机回放"),("trajectory.html","运动轨迹"),
           ("事后分析/held_views.html","留机复核"),("留时复核/index.html","留段复核"),
           ("三机建图/viewer.html","三机模型")]
    detail=[("独立评分/"+s+".json",v+"统计") for s,v in _NAMES.items()]
    detail += [("独立评分/summary.json","编号统计"),("独立验证/轨迹核验/paired.json","同一检测结果"),
               ("分组姿态/clock_transfer.json","全片时差"),("四机留时段/相机时差/clock_transfer.json","留段时差")]
    for key,sub in (("train","三机建图/时序测深"),("full","表面/时序测深"),("fold","四机留时段/时序测深")):
        if (folder/sub/"motion_depth.csv").is_file():
            detail.append((sub+"/motion_depth.csv",_NAMES[key]+"测深明细"))
    def nav(items):
        for link,_ in items:
            require((folder/link).is_file() and not (folder/link).is_symlink(),"链接不可达 "+link)
        return "".join(f'<a href="{escape(link)}">{escape(label)}</a>' for link,label in items)
    statuses="、".join(_NAMES[k] for k,v in parts.items() if v["status"]=="partial")
    warning=(f"其中{statuses}有部分对应关系未能确定，位置统计只使用成功锁定的点。" if statuses else "")
    motion_note="<h2>外包络和真值表面</h2>"
    if motions:
        motion_note=f"""<h2>纹理位置和外包络</h2>
<p>在同一相机的前后各一个可用时刻求深度，再用更早和更晚各一个时刻复核。所有时刻都参与该分区的建图，位姿也是共享的。复核只标记结果，不回填模型。</p>
{motions}
<p class="note">每行统计纹理测量次数，同一材料点可在不同时刻出现。真值命中指这个像素的真值光线与机体相交。仅在光线也与包络相交时比较两种方法到真值第一交点的空间距离。“测深更小”给出其中测深偏差较小的次数。各组由图像纹理与运动条件筛选，不能外推到整架飞机。</p>"""
    if "motion" in parts["train"] and not (folder/"三机建图/时序测深/motion_depth.csv").exists():
        require(m["stage"]=="development","正式作业缺少时序测深明细")
        motion_note+="<p class=\"note\">本次时序测深在建图结束后单独试算，按本次三机结果和训练原片复核。只汇出汇总，未改变原模型。</p>"
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{name} · 合成{phase}</title><style>{_STYLE}</style></head><body>
<main id="top"><header><small>四机重建　/　v6　/　合成{phase}</small>
<h1>{name}</h1>
<p class="lead">每台相机 {h["frames"]} 帧。四机全片解出 {parts["full"]["trajectory"]["solved"]} 帧姿态，产生 {checks["model_points"]} 个候选号，能唯一对应 {checks["physical_points"]} 个实体标记中的 {checks["locked"]} 个。</p>
<p class="note">{note}实验只用程序生成的飞机。所有毫米值都经过相似变换对齐，无法据此确定实拍绝对尺度。</p>
<nav aria-label="查看重建结果">{nav(links)}</nav></header>
<section><h2>哪些编号能对应到实体</h2>
<p>留机试验只使用被留相机的静态背景。另三机用 {h["train"]} 个时刻建图。四机留段在这些时刻独立建图，另有 {h["held"]} 个时刻用于检查，{h["background"]} 个时刻用于背景。四机全片允许全部画面参与拟合。</p>
{points}
<p class="note">按预先指定的建图时刻配对，所有同分最优配对中都相同的编号才记为锁定。留点只在机体坐标对齐时排除，仍可参与图像建模。P95 是第 95 百分位。{warning}</p>
{trajectory}
<p class="note">每个物理标记在一幅图上的可见性算一次机会。统计只含当前分区可用的画面。姿态和原点偏差比较同一时刻的三维运动。</p></section>
<section><h2>留机后能否认出同一黑点</h2>
<p>外观法逐帧提名，轨迹法利用同一相机前后画面的光流核对。两张表分别回答是否认对编号、投影能否落在实测斑内。</p>{held}
<blockquote>原有 {number(p["assigned"])} 次提名。轨迹核对后有 {number(p["pending"])} 次未决，{number(p["unsolved"])} 次缺少可用位姿。半径内的投影也可能指错点。</blockquote></section>
<section><h2>留段后还能否定位</h2>
<p>留出 {h["held"]} 帧，其中 {h["located"]} 帧可定位。每帧依次拿掉一台相机，{h["images"]} 次中有 {h["predictions"]} 次可用其余三机定位。下表只统计两种定位都有结果的同一检测。</p>
{paired}{clock}
<p class="note">时差检验只跨时间块传递时差估计，不重新标定相机和点位，也不把估计值应用到模型。RMS 表示均方根。</p></section>
<section>{motion_note}{surface}
<p class="note">两边皆未命中的光线也计入总数。交并比为共同命中数除以至少一方命中数。偏差按真值与外包络均命中的同一条采样射线计算，单位与纹理测深相同，但抽样位置不同。</p></section>
<footer><strong>可复核的汇总与明细</strong><div class="nav">{nav(detail)}<a href="#top">回到开头</a></div>
<p class="note">求解批次 {escape(m["stamp"])} · {escape(m["job"])}</p></footer></main></body></html>"""


def export(folder,title):
    html=render(folder,title)
    p=Path(folder)/"index.html"
    with p.open("x",encoding="utf8",newline="") as fp:
        fp.write(html)
    require(p.read_text("utf8")==html,"网页写入不完整")
    return p


if __name__=="__main__":
    command=argparse.ArgumentParser(description=__doc__)
    command.add_argument("folder",type=Path)
    command.add_argument("title")
    args=command.parse_args()
    print(export(args.folder,args.title))
