"""逐台留出相机动态影像，按相同采集时间核对四次独立建图及其测量。"""
from pathlib import Path
from html import escape
from urllib.parse import quote
import argparse
import csv
import json
import os

import numpy as np

from temporal_check import FIELDS, read, put, require, audit_rows, stats


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def acquisition(m):
    frames=m["frames"]
    train,background,test=[m[k] for k in ("train","background","test")]
    require(sorted(set(frames))==frames and sorted(train+background+test)==list(range(len(frames))),
            "分区未覆盖原始帧或存在重复")
    streams={s["id"]:(s["files"],s["ticks"]) for s in m["streams"]}
    require(len(streams)==len(m["streams"])==4 and m["blind"]==3,"机位记录错误")
    require(all(len(f)==len(t)==len(frames) for f,t in streams.values()),"时间戳或图像清单长度不符")
    return frames,train,background,test,streams


def load_camera(folder,run):
    # 同一留出机的检验表与训练解可能先后归档，必须核对两份采集清单。
    meta=read(folder/"运行/manifest.json")
    info=read(run/"运行/input.json")
    require(meta==read(run/"运行/manifest.json"),"归档与求解使用的原片清单不同")
    frames,train,bg,test,streams=acquisition(meta)
    name=meta["streams"][meta["blind"]]["id"]
    require(name==folder.name and info["hold_camera"]==sorted(streams).index(name),"目标机位不符")
    validation=folder/"独立验证"
    study=validation/"分组"
    rep=read(study/"summary.json")
    require(rep["held_camera"]==name and rep["total_frames"]==len(frames) and
            rep["units"]=="px" and rep["independent_scale"] is False,"留出信息或测量单位不同")
    with np.load(run/"三机建图/model.npz",allow_pickle=False) as model:
        solved=set(map(int,model["times"]))
        data=model["rows"]
        require(solved<=set(train) and len(solved)==len(model["times"])
                and set(data[:,0])==solved and set(data[:,1])<=set(range(meta["blind"])),
                "建图解含有被保留的动态画面")
    with np.load(validation/"validation.npz",allow_pickle=False) as ar:
        require(ar["columns"].tolist()==FIELDS,"验证字段与解释不符")
        a=ar["camera"]
    score=read(validation/"validation.json")["camera"]["appearance_all"]
    all_rows=audit_rows(a,{(i,meta["blind"]) for i in solved},score)
    rows=table(study/"camera_frames.csv")
    require([int(r["index"]) for r in rows]==train,"逐帧表不完整")
    measured={}
    order=np.argsort(a[:,0])
    indices,entries=np.unique(a[order,0],return_index=True)
    for i,group in zip(indices,np.split(order,entries[1:]) if len(order) else [],strict=True):
        measured[int(i)]=a[group]
    values={}
    for row in rows:
        i=int(row["index"])
        require(int(row["frame"])==frames[i] and int(row["pose"])==int(i in solved),"逐帧位姿记录不符")
        group=measured.get(i,a[:0])
        n=len(group)
        inside=int(group[:,10].sum())
        two=int(((group[:,13]==1)&(group[:,9]<=2)).sum())
        require([n,inside,two]==[int(row[k]) for k in ("observations","inside","within_2px")],
                "逐帧计数不符")
        q=stats(group[:,9])
        for source,key in (("p50","median"),("p95","p95")):
            require((not n and row[source]=="") or
                    (n and np.isclose(float(row[source]),q[key],rtol=1.e-10,atol=1.e-10)),
                    "逐帧误差分位数不符")
        status="paired" if n else "no_match" if i in solved else "no_pose"
        values[i]=[status,n,inside,two,q["median"],q["p95"]]
    counts=rep["camera"]
    require([len(train),len(solved),len(train)-len(solved),len(solved)-len(measured)]==
            [counts[k] for k in ("scheduled","solved","unsolved","no_pairs")],"分母不符")
    run_report=read(run/"运行/run.json")["stages"]
    labels=[s["name"] for s in run_report]
    require(labels.count("held_validation")==1,"缺少留机阶段记录")
    stages=run_report[:labels.index("held_validation")+1]
    require(stages[0]["name"]=="split" and all(s["seconds"]>0 for s in stages),"阶段时间记录不完整")
    result=dict(camera=name,version=info["version"],scheduled=len(train),solved=len(solved),
                no_pose=len(train)-len(solved),no_match=len(solved)-len(measured),
                paired=len(measured),scores=all_rows,elapsed_s=sum(s["seconds"] for s in stages))
    return result,values,meta


def compare(collection):
    require(len(collection)==4,"轮换留机必须逐台完成")
    header=acquisition(collection[0][2])
    require(all(acquisition(t[2])==header for t in collection),"四折的帧、拍摄时刻或图像清单不一致")
    frames,train,bg,test,streams=header
    require(sorted(t[0]["camera"] for t in collection)==sorted(streams),"轮换机位不全或重复")
    require(len({t[0]["version"] for t in collection})==1,"只比较同一版本的四次独立求解")
    common=[i for i in train if all(rows[i][0]=="paired" for _,rows,_ in collection)]
    lines=[]
    for i,frame in enumerate(frames):
        if i in bg or i in test:
            entries=[["background" if i in bg else "held",0,0,0,None,None] for _ in collection]
        else:
            entries=[rows[i] for _,rows,_ in collection]
        lines.append([frame,entries])
    cams=[]
    for r,rows,m in collection:
        values=stats([rows[i][4] for i in common])
        cams.append(dict(r,common_frame_median_px=values))
    coverage=[sum(sum(z[0]=="paired" for z in lines[i][1])==j for i in train) for j in range(5)]
    require(sum(coverage)==len(train) and coverage[-1]==len(common) and
            sum(i*n for i,n in enumerate(coverage))==sum(r["paired"] for r in cams),"覆盖统计不闭合")
    summary=dict(version=cams[0]["version"],frames=len(frames),train=len(train),background=len(bg),test=len(test),
                 cameras=cams,observed_camera_counts=coverage,common_frames=[frames[i] for i in common],
                 note="每次从当次原片独立建图，被测相机仅提供静态背景。共同帧只要求时刻相同，点号和检测不跨机对应。",
                 elapsed="从分区开始到该机留出检验结束，含队列等待时间。各次可并行，不能相加当作总工时。")
    return summary,lines


PAGE="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__VERSION__ · 逐台留出相机</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#182f37;background:#f8faf9;font:15px/1.7 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1150px;margin:auto;padding:30px clamp(14px,4vw,52px) 50px}header{display:flex;justify-content:space-between;gap:20px;align-items:baseline;border-bottom:2px solid #24444c;flex-wrap:wrap}
h1,h2{font-family:SimSun,serif;line-height:1.45;margin:0 0 12px;font-weight:bold}h1{font-size:clamp(24px,3vw,35px)}
h2{font-size:23px;margin-top:29px}p{margin:12px 0}a{color:#0d5d6f;text-underline-offset:.23em}
small,.sub{font-size:13px;color:#465b62}a:focus-visible,button:focus-visible,input:focus-visible{outline:3px solid #c8821c;outline-offset:2px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;border-block:1px solid #607479;background:white}
th,td{padding:7px 10px;text-align:right}th:first-child{text-align:left}thead{border-bottom:1px solid #607479}
tbody th{font-weight:normal}tbody tr+tr{border-top:1px solid #e9edee}tbody tr:hover{background:#edf5f6}
ol{list-style:none;display:flex;gap:5px 18px;flex-wrap:wrap;padding:0;margin:0 0 9px;font-size:13px}
li::before{content:"";display:inline-block;width:13px;height:13px;vertical-align:-1px;margin-right:6px;background:var(--col);border:1px solid #182f3728}
#lab{display:grid;grid-template-columns:100px minmax(0,1fr);gap:5px 12px;align-items:center}
#labels{display:grid;grid-template-rows:repeat(4,35px);align-items:center;font-size:13px}
canvas{width:100%;height:140px;display:block;cursor:crosshair;touch-action:pan-y}
#ends{display:flex;justify-content:space-between;font-size:12px}#transport{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:13px 0 11px}
button{border:1px solid #7d9297;color:#16323b;padding:5px 12px;background:white;border-radius:3px;font:inherit;cursor:pointer}
button:disabled{opacity:.35;cursor:default}button:not([disabled]):hover{background:#eaf5f4}
input{accent-color:#0a6a65;min-width:110px;flex:1;margin:0}output{min-width:98px;font-weight:bold}
@media(max-width:650px){#lab{grid-template-columns:89px minmax(0,1fr);gap:4px}#transport input{order:3;flex-basis:100%}h2{font-size:21px}}
@media print{#transport button,#transport input{display:none}main{padding:0}.scroll,canvas{break-inside:avoid}body{background:white}}
</style>
<body><main>
<header><h1>__VERSION__　逐台留出相机</h1><span><a href="frames.csv">逐帧记录</a>　<a href="summary.json">统计依据</a></span></header>
<p>四次重建都从原片开始。每次只用三台相机的动态画面建图，第四台仅提供静态背景，建图后再用它的动态画面检验。点击机位可查该次的点位、缺测和误差。</p>
<h2>同一时刻，换一台相机会怎样？</h2>
<p>__COVER__</p>
<ol id="legend"></ol>
<div id="lab"><div id="labels"></div><canvas id="timeline" aria-label="各留出机每个时刻的配对状态"></canvas>
<span class="sub">原片帧号</span><div id="ends"></div></div>
<div id="transport"><output id="frame" for="range" aria-live="polite"></output>
<button id="prev">上一帧</button><button id="next">下一帧</button>
<input id="range" type="range" min="0" step="1" aria-label="选择原片帧号"></div>
<div class="scroll"><table><thead><tr><th>留出机</th><th>本帧状态</th><th>配对次数</th><th>实测半径内</th><th>2 像素内</th><th>中位数 / px</th><th>95% 分位 / px</th></tr></thead><tbody id="detail"></tbody></table></div>
<p class="sub">每行对应一次独立重建。点击色带或拖动滑块可逐帧对照。灰色两类时刻不计入留机分母。无解指三机未解出姿态，未配对指已有姿态，留出机当帧没有可计分的检测。</p>
<h2>各机位完成情况</h2>
<div class="scroll"><table><thead><tr><th>留出机</th><th>计划帧</th><th>三机有解</th><th>无解</th><th>有解未配对</th><th>有配对帧</th><th>检验用时 / min</th></tr></thead><tbody>__COUNTS__</tbody></table></div>
<p class="sub">用时从原片分区到该机留出检验结束，包括排队时间。多次重建的运行时段有重叠。</p>
<h2>按每次检测计分</h2>
<div class="scroll"><table><thead><tr><th>留出机</th><th>配对次数</th><th>实测半径内</th><th>2 像素内</th><th>中位数 / px</th><th>95% 分位 / px</th><th>最大值 / px</th></tr></thead><tbody>__POINTS__</tbody></table></div>
<p class="sub">保留全部外观配对，含可能认错的点。各相机看到的点数不同，累计次数不代表独立的物体点数。真实尺寸未知，像素偏差不换算为毫米。</p>
<h2>每帧等权的对照</h2>
<div class="scroll"><table><thead><tr><th>留出机</th><th>全部有配对帧</th><th>中位数 / px</th><th>共同帧</th><th>中位数 / px</th><th>95% 分位 / px</th></tr></thead><tbody>__COMMON__</tbody></table></div>
<p class="sub">先按帧计算配对偏差的中位数，再对各帧等权统计。共同帧要求四次重建在该时刻均有配对，仅保证拍摄时刻一致，点号及检测不跨机对应。</p>
</main>
<script>
const source=__PAYLOAD__, rows=source.rows, names=source.names, last=rows.length-1
const types={paired:['有配对','#13756f'],no_match:['未配对','#e1a443'],no_pose:['无解','#283c50'],background:['背景','#b9c4c7'],held:['留时检验','#e2e8ed']}
const get=id=>document.getElementById(id), canvas=get('timeline'), slider=get('range'), ctx=canvas.getContext('2d')
slider.max=last
function node(root,tag,value){const el=document.createElement(tag);el.textContent=value;root.appendChild(el);return el}
for(const s of names)node(get('labels'),'span',s)
for(const [name,color] of Object.values(types))node(get('legend'),'li',name).style.setProperty('--col',color)
for(let i=0;i<=4;i++)node(get('ends'),'span',rows[Math.round(i*last/4)][0])
let pos=0
function draw(){
 const k=Math.max(1,Math.ceil(canvas.clientWidth*devicePixelRatio/rows.length))
 canvas.width=rows.length*k;canvas.height=280
 rows.forEach((row,i)=>row[1].forEach((v,j)=>{ctx.fillStyle=types[v[0]][1];ctx.fillRect(i*k,j*70+6,k,58)}))
 ctx.fillStyle='#fff';ctx.fillRect(pos*k-1,0,k+2,280)
 ctx.fillStyle='#9b2822';ctx.fillRect(pos*k,0,k,280)
}
function at(i){
 pos=Math.max(0,Math.min(i,last));slider.value=pos;const [frame,values]=rows[pos]
 get('frame').value='第 '+frame+' 帧';slider.setAttribute('aria-valuetext',get('frame').value)
 get('prev').disabled=!pos;get('next').disabled=pos===last
 const detail=get('detail');detail.replaceChildren()
 values.forEach(([status,n,inRadius,two,med,p95],j)=>{
   const tr=node(detail,'tr','');node(tr,'th',names[j]).scope='row';node(tr,'td',types[status][0])
   for(const v of [n,inRadius,two])node(tr,'td',status==='paired'?v:'—')
   for(const v of [med,p95])node(tr,'td',v===null?'—':v.toFixed(2))
 })
 draw()
}
get('prev').onclick=()=>at(pos-1);get('next').onclick=()=>at(pos+1)
slider.oninput=()=>at(Number(slider.value))
function select(event){const rect=canvas.getBoundingClientRect();at(Math.floor((event.clientX-rect.left)/rect.width*rows.length))}
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);select(e)}
canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId))select(e)}
window.addEventListener('resize',draw)
at(source.start)
</script></body></html>"""

def build_page(result,lines,folders,out):
    def fmt(x):
        return "—" if x is None else f"{x:,.2f}"

    def row(name,entries):
        target=folders[name]/"index.html"
        require(target.is_file(),"缺少原始留机页面")
        url=quote(Path(os.path.relpath(target,out)).as_posix())
        cells="".join(f"<td>{value}</td>" for value in entries)
        return f'<tr><th scope="row"><a href="{url}">{escape(name)}</a></th>{cells}</tr>'

    counts,points,common=[],[],[]
    for r in result["cameras"]:
        name=r["camera"]
        t=r["scores"]
        c=r["common_frame_median_px"]
        counts.append(row(name,[r["scheduled"],r["solved"],r["no_pose"],r["no_match"],r["paired"],
                                fmt(r["elapsed_s"]/60)]))
        points.append(row(name,[f'{t[k]:,}' for k in ("n","within_radius","within_2px")]+
                               [fmt(t[k]) for k in ("median","p95","maximum")]))
        common.append(row(name,[t["frames"]["n"],fmt(t["frames"]["median"]),c["n"],
                                 fmt(c["median"]),fmt(c["p95"])]))
    hist=result["observed_camera_counts"]
    cover=(f'共 {result["frames"]} 帧，其中 {result["background"]} 帧用于估计静态背景，'
           f'{result["test"]} 帧另作留时检验。其余 {result["train"]} 帧参与留机检验，'
           f'四次都能配对的有 {hist[4]} 帧，只有部分机位能配对的有 {sum(hist[1:4])} 帧，'
           f'四次都没有配对的有 {hist[0]} 帧。')
    selected=next(i for i,v in enumerate(lines) if v[1][0][0] not in ("background","held"))
    payload=dict(rows=lines,names=[c["camera"] for c in result["cameras"]],start=selected)
    text=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    return (PAGE.replace("__VERSION__",escape(result["version"])).replace("__COVER__",cover)
            .replace("__COUNTS__","".join(counts)).replace("__POINTS__","".join(points))
            .replace("__COMMON__","".join(common)).replace("__PAYLOAD__",text))


def export(parent,complete,output):
    all_meta=read(complete/"运行/manifest.json")
    names=sorted(acquisition(all_meta)[4])
    require(all(Path(name).name==name and name not in (".","..") for name in names),"机位路径异常")
    folders={name:parent/name for name in names}
    full_held=all_meta["streams"][all_meta["blind"]]["id"]
    groups=[load_camera(p,complete if name==full_held else p) for name,p in folders.items()]
    result,lines=compare(groups)
    page=build_page(result,lines,folders,output)
    output.mkdir(parents=True,exist_ok=False)
    with (output/"summary.json").open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    put(output/"frames.csv",["frame","held_camera","status","assignments","inside","within_2px","median_px","p95_px"],
        ([frame,name,*values] for frame,row in lines for name,values in zip(names,row,strict=True)))
    with (output/"index.html").open("x",encoding="utf8") as f:
        f.write(page)
    print(result["observed_camera_counts"])
    for r in result["cameras"]:
        t=r["scores"]
        print(r["camera"],r["solved"],r["paired"],t["n"],t["median"],t["p95"],t["within_2px"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","complete","output"):
        parser.add_argument(name,type=Path)
    export(**vars(parser.parse_args()))
