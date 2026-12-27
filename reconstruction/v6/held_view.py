"""离线逐帧查看四机留时外推。保持原始误差和缺测，缩略图只作显示。"""
import json
import os
from pathlib import Path
import sys
from collections import defaultdict
import cv2
import numpy as np

from clips import manifest, image, write_json
from viewer import _payload


def dataset(meta, data):
    tests = meta["test"]
    rows = data["excluded_view"]
    cameras = [s["id"] for s in meta["streams"]]
    expected = {(i, c) for i in tests for c in range(len(cameras))}
    posed = set(map(tuple, data["predicted"]))
    if not posed <= expected or len(posed) != len(data["predicted"]):
        raise ValueError("外推时刻或机位不属于此分区")
    if rows.ndim != 2 or rows.shape[1] != 14 or not np.isfinite(rows).all():
        raise ValueError("位置对照表不完整")
    if not np.allclose(np.linalg.norm(rows[:, 4:6] - rows[:, 6:8], axis=1), rows[:, 9],
                       rtol=1e-9, atol=1e-7):
        raise ValueError("距离与原始像素坐标不一致")
    table = defaultdict(list)
    for row in rows:
        i, c, j, k = row[:4].astype(int)
        if (i, c) not in posed or not np.array_equal(row[:4], [i, c, j, k]):
            raise ValueError("外推记录与位姿状态不一致")
        table[i, c].append([int(j), int(k), *row[4:].tolist()])
    stages = []
    for i in tests:
        views = []
        for c in range(len(cameras)):
            views.append(dict(located=(i, c) in posed, points=table[i, c]))
        seconds = (int(meta["streams"][0]["ticks"][i])-int(meta["streams"][0]["ticks"][0]))*1e-9
        stages.append(dict(index=i, frame=meta["frames"][i], seconds=seconds, views=views))
    return dict(cameras=cameras, stages=stages, observations=len(rows), poses=len(posed))


def write_page(path, data, images, width=1440):
    # 单独存放每张图像，浏览时只解码选中的时刻。所有坐标均使用原图像素。
    with path.open("x", encoding="utf-8") as file:
        file.write(HEAD)
        for a, step in enumerate(data["stages"]):
            for c, record in enumerate(step["views"]):
                g = images(c, step["index"])
                h, w = g.shape
                if g.dtype != np.uint8:
                    raise ValueError("需要八位灰度影像")
                record.update(w=w, h=h)
                if w > width:
                    g = cv2.resize(g, (width, round(h*width/w)), interpolation=cv2.INTER_AREA)
                ok, jpg = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    raise IOError("缩略图编码失败")
                _payload(file, f"img{a}_{c}", jpg)
        encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        file.write('<script type="application/json" id="info">' + encoded.replace("<", "\\u003c") + '</script>')
        file.write(END)


def build(validation, out):
    if os.environ["PHASE"] != "eval":
        raise PermissionError("只允许在独立验证阶段查看原片")
    meta = manifest()
    with np.load(Path(validation)/"fourfold.npz", allow_pickle=False) as archive:
        model = dataset(meta, archive)
    write_page(out/"held_views.html", model, lambda c, i: image(c, i, meta))
    write_json(out/"held_views.json", dict(frames=len(model["stages"]), cameras=len(model["cameras"]),
                                          observations=model["observations"], poses=model["poses"]))
    print("已导出外推原片", len(model["stages"])*len(model["cameras"]), "外观指认", model["observations"])


HEAD = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>四机留帧对照</title>
<style>
:root{color-scheme:dark;font:15px/1.5 system-ui,"Microsoft YaHei",sans-serif;color:#e5eff5;background:#0d151c;--accent:#66e0cd;--mute:#9baeba}
*{box-sizing:border-box}body{margin:0;font-variant-numeric:tabular-nums}main{max-width:1700px;margin:auto;padding:16px 3vw 28px}
header,.bar,nav,.strip,footer,.group{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
header,nav,.strip,footer{justify-content:space-between}header{gap:12px;margin-bottom:14px}
h1{font-size:22px;margin:0;letter-spacing:.02em}b{font-weight:640}small,p,.dim{color:var(--mute)}small{font-size:13px}
button{border:1px solid #394b57;color:inherit;background:#13232e;font:inherit;padding:6px 12px;cursor:pointer;border-radius:6px}
button[aria-pressed=true]{color:#071b1b;border-color:var(--accent);background:var(--accent);font-weight:600}
button:hover{border-color:#91ded9}button:disabled{opacity:.43;cursor:default}:focus-visible{outline:2px solid #b2fff5;outline-offset:3px}
input{accent-color:var(--accent)}#track{min-width:180px;flex:1;margin:3px 12px;height:30px}#clock{font-size:16px}
nav{border-top:1px solid #293d49;padding:12px 0;gap:12px}
#grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
article{background:#111f29;min-width:0;overflow:hidden;border:1px solid #263945;border-radius:8px}
.strip{font-size:13px;padding:7px 11px}.strip b{letter-spacing:.02em}.strip .bad{color:#fac184}
.panel{height:clamp(216px,calc(50vh - 166px),525px);background:#060e13;position:relative}
canvas{display:block;width:100%;height:100%;touch-action:none;cursor:crosshair}
footer{min-height:44px;font-size:14px;gap:9px}p{max-width:1024px;font-size:13px;margin:4px 0}
#read{color:var(--accent)}#legend{gap:16px}.circle,.cross{display:inline-block;width:10px;height:10px;vertical-align:1px;margin-right:5px}
.circle{border:2px solid #3bfbe1;border-radius:50%}.cross{color:#ffab41;font:bold 18px/9px monospace}
#failed{color:#ffbf8f;font-size:18px}#count{color:#92aab9;font-size:14px}
@media(max-width:830px){#grid{grid-template-columns:minmax(0,1fr)}.panel{height:clamp(240px,60vw,500px)}#track{order:3;min-width:90%;margin:0}h1{font-size:19px}button{font-size:14px;padding:6px 10px}.strip{font-size:12px}main{padding:14px 12px}.strip span{flex-shrink:1}}
</style></head>
<body><main>
<header><div><h1>四机留帧对照</h1><small>每幅图的预测只用同一时刻的另外三台相机定位</small></div>
<div class="group"><b id="clock"></b><span id="count"></span></div></header>
<div class="bar"><button id="previous">上一组</button><button id="forward">下一组</button>
<input type="range" id="track" min="0" value="0" step="1" aria-label="留出时刻">
<div class="group"><button id="plain" aria-pressed="false">原片</button><button id="shown" aria-pressed="true">对照</button><button id="reset">复位</button></div></div>
<nav><div class="group" id="legend"><span><i class="circle"></i>原片暗点</span><span><i class="cross">+</i>预测</span><span class="dim">连线表示偏差</span></div>
<small>点选查看原始坐标，拖动平移，滚轮缩放</small></nav>
<div id="failed" hidden></div><div id="grid"></div>
<footer><span id="read" aria-live="polite">选择任一实测点，可联动查看其他机位的同号点。</span><button id="clear">取消选中</button></footer>
<p id="total"></p>
<p>四台相机都参与了其他时刻的建模。这里展示的时刻完全留出。外观相似可能导致编号错误，同号不代表真实身份已经核实。图像只为显示而缩小，距离按原图像素计算。未定位的画面保留原片，未观测的位置留空。</p>
</main>
"""


END = r"""<script>
"use strict";
const $=id=>document.getElementById(id);
function fail(message){$("failed").hidden=false;$("failed").textContent=message;}
window.addEventListener("error",e=>fail(e.message));
const model=JSON.parse($("info").textContent), steps=model.stages;
const panels=[];
let now=0, marker=null, overlay=true;
function clean(){marker=null;$("read").textContent="选择任一实测点，可联动查看其他机位的同号点。";}
function zero(p){p.z=1;p.x=0;p.y=0;}
function render(p){
 const view=steps[now].views[p.c], canvas=p.canvas, w=canvas.clientWidth,h=canvas.clientHeight;
 if(!w||!h)return;
 const r=window.devicePixelRatio||1, cw=Math.round(r*w),ch=Math.round(r*h);
 if(canvas.width!==cw||canvas.height!==ch){canvas.width=cw;canvas.height=ch;}
 const ctx=canvas.getContext("2d");
 ctx.setTransform(r,0,0,r,0,0);
 ctx.clearRect(0,0,w,h);
 p.hits=[];
 if(!p.photo||!p.photo.complete||!p.photo.naturalWidth)return;
 const k=Math.min(w/view.w,h/view.h)*p.z;
 const x0=(w-view.w*k)/2+p.x,y0=(h-view.h*k)/2+p.y;
 ctx.drawImage(p.photo,x0,y0,k*view.w,k*view.h);
 if(!overlay)return;
 ctx.save();ctx.beginPath();ctx.rect(x0,y0,k*view.w,k*view.h);ctx.clip();
 for(const row of view.points){
  const [id,det,u,v,a,b,radius,err,inside,confirmed,repeated,front]=row;
  const x=x0+(a+.5)*k,y=y0+(b+.5)*k,px=x0+(u+.5)*k,py=y0+(v+.5)*k;
  const chosen=marker===id,sz=chosen?6:3;
  p.hits.push({x,y,row});
  ctx.globalAlpha=marker===null||chosen?1:.22;
  ctx.lineWidth=chosen?2:1.05;
  if(front){
   ctx.strokeStyle=chosen?"#fff":"#ffc173";
   ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(px,py);ctx.stroke();
   ctx.strokeStyle="#ffad40";ctx.beginPath();ctx.moveTo(px-sz,py);ctx.lineTo(px+sz,py);
   ctx.moveTo(px,py-sz);ctx.lineTo(px,py+sz);ctx.stroke();
  }
  ctx.strokeStyle="#3bfbe1";ctx.beginPath();ctx.arc(x,y,sz,0,2*Math.PI);ctx.stroke();
  if(chosen){
   const msg="#"+id+"  "+err.toFixed(2)+" px";
   ctx.font="bold 13px system-ui";const width=ctx.measureText(msg).width;
   const xx=Math.max(x0,Math.min(x+10,x0+view.w*k-width-12)),yy=y<y0+34?y+30:y-9;
   ctx.fillStyle="#0b1722";ctx.fillRect(xx-4,yy-15,width+10,22);
   ctx.fillStyle="white";ctx.fillText(msg,xx,yy);
  }
 }
 ctx.restore();
}
function draw(){panels.forEach(render);}
function select(p,x,y){
 let min=13, hit=null;
 for(const a of p.hits){const d=Math.hypot(x-a.x,y-a.y);if(d<min){min=d;hit=a;}}
 if(hit){
  const [id,det,u,v,a,b,radius,err,inside,confirmed,repeated,front]=hit.row;
  marker=id;
  const pair=(x,y)=>"("+x.toFixed(2)+", "+y.toFixed(2)+")";
  $("read").textContent=model.cameras[p.c]+"　#"+id+"　实测 "+pair(a,b)+"　预测 "+pair(u,v)+
    "　偏差 "+err.toFixed(2)+" px"+(front?"":"　预测在镜头后方")+(confirmed?"　有多项支持":"　候选身份");
 }else clean();
 draw();
}
function add(c){
 const tile=document.createElement("article");
 tile.innerHTML='<div class="strip"><b></b><span></span></div><div class="panel"><canvas></canvas></div>';
 $("grid").append(tile);
 tile.querySelector("b").textContent=model.cameras[c];
 const canvas=tile.querySelector("canvas"), p={c,canvas,stat:tile.querySelector("span"),hits:[]};
 canvas.setAttribute("aria-label",model.cameras[c]+" 的原片与位置对照");
 panels.push(p);zero(p);
 let drag=null;
 canvas.onpointerdown=e=>{
  canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,dx:p.x,dy:p.y};
 };
 canvas.onpointermove=e=>{
  if(!drag)return;
  p.x=drag.dx+e.clientX-drag.x;p.y=drag.dy+e.clientY-drag.y;render(p);
 };
 canvas.onpointerup=e=>{
  const box=canvas.getBoundingClientRect();
  if(drag&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<4)select(p,e.clientX-box.left,e.clientY-box.top);
  drag=null;
 };
 canvas.onpointercancel=()=>{drag=null;};
 canvas.addEventListener("wheel",e=>{
  e.preventDefault();
  const box=canvas.getBoundingClientRect(),z=Math.max(1,Math.min(16,p.z*Math.exp(-e.deltaY*.0015)));
  const x=e.clientX-box.left-box.width/2,y=e.clientY-box.top-box.height/2;
  p.x=x-(x-p.x)*z/p.z;p.y=y-(y-p.y)*z/p.z;p.z=z;
  if(z===1)zero(p);render(p);
 },{passive:false});
 canvas.ondblclick=()=>{zero(p);render(p);};
}
function show(t){
 if(!Number.isInteger(t)||t<0||t>=steps.length)return;
 now=t;clean();const stage=steps[now];
 $("track").value=now;$("previous").disabled=!now;$("forward").disabled=now===steps.length-1;
 $("clock").textContent="第 "+stage.frame+" 帧　"+stage.seconds.toFixed(3)+" 秒";
 $("count").textContent=(now+1)+" / "+steps.length;
 for(const p of panels){
  zero(p);
  const v=stage.views[p.c], errors=v.points.map(row=>row[7]).sort((a,b)=>a-b),n=errors.length;
  p.stat.className=!v.located||!n?"bad":"";
  p.stat.textContent=!v.located?"其余机位未定位":!n?"未指认暗点":
    n+" 次指认 · 中位 "+((errors[(n-1)>>1]+errors[n>>1])/2).toFixed(2)+" px";
  const photo=new Image();p.photo=photo;render(p);
  photo.onload=()=>{if(p.photo===photo)render(p);};
  photo.onerror=()=>{if(p.photo===photo)fail("图像读取失败");};
  photo.src="data:image/jpeg;base64,"+$("img"+t+"_"+p.c).textContent;
 }
}
function mode(value){
 overlay=value;$("plain").setAttribute("aria-pressed",!value);$("shown").setAttribute("aria-pressed",value);
 if(!value)clean();draw();
}
model.cameras.forEach((_,i)=>add(i));
$("track").max=steps.length-1;
$("track").oninput=e=>show(+e.target.value);
$("previous").onclick=()=>show(now-1);
$("forward").onclick=()=>show(now+1);
$("reset").onclick=()=>{panels.forEach(zero);draw();};
$("clear").onclick=()=>{clean();draw();};
$("plain").onclick=()=>mode(false);$("shown").onclick=()=>mode(true);
window.addEventListener("resize",draw);
window.addEventListener("keydown",e=>{
 if(e.target===$("track"))return;
 if(e.key==="ArrowLeft")show(now-1);
 if(e.key==="ArrowRight")show(now+1);
});
$("total").textContent="共 "+steps.length+" 个留出时刻，"+model.poses+" / "+(steps.length*panels.length)+" 幅画面可以用其他机位定位，保留 "+model.observations.toLocaleString("zh-CN")+" 次外观指认。";
show(0);
</script></body></html>
"""


if __name__ == "__main__":
    build(sys.argv[1], Path(os.environ.get("OUTPUT", "/out")))
