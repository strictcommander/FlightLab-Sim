"""把所有实际帧的四路等比例预览与刚体点云按帧号并排显示。只用于检查冻结结果。"""
import base64
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from clips import image, manifest, write_json
from trajectory_view import _pack, _PAGE, _JS


def text(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")


def matches(model, d):
    # 不传输置信度不足的点到确认图层。全部候选和异常观测另在测量表中保留。
    with np.load(model, allow_pickle=False) as a:
        rows, uv, residual = (a[k] for k in ("rows", "xy", "residual"))
    index = {int(p): j for j, p in enumerate(d["ids"])}
    result = [[[] for _ in d["cameras"]] for _ in d["frames"]]
    include = np.isin(rows[:, 2], d["ids"])
    for k in np.flatnonzero(include):
        i, c, p, detection = map(int, rows[k])
        result[i][c].append([index[p], *uv[k].tolist(), *residual[k].tolist(), detection])
    bits = np.frombuffer(base64.b64decode(d["observed"]), dtype=np.uint8)
    bits = bits.reshape(len(d["frames"]), len(index), d["stride"])
    for i, row in enumerate(result):
        for c, points in enumerate(row):
            wanted = np.flatnonzero(bits[i, :, c//8] & (1 << (c%8)))
            if sorted(p[0] for p in points) != wanted.tolist():
                raise ValueError("原片记录与三维查看器的可见集合不一致")
    return result, int(include.sum())


def build(model, identity, background, out):
    m = manifest()
    if os.environ.get("PHASE") != "full" or m.get("scope"):
        raise PermissionError("同步查看只接受已经完成的整段结果")
    d = _pack(model, identity, m, background)
    if [cam["index"] for cam in d["cameras"]] != list(range(4)):
        raise ValueError("整段模型必须有四台实测相机")
    points, count = matches(model, d)
    info = dict(points=points, ticks=[[str(t) for t in stream["ticks"]] for stream in m["streams"]])
    target = Path(out)/"camera_replay.html"
    npix = 0
    with target.open("x", encoding="utf8") as f:
        f.write(_PAGE)
        f.write('<script id="data" type="application/json">'+text(d)+'</script>\n')
        f.write('<script id="observations" type="application/json">'+text(info)+'</script>\n')
        for i in range(len(d["frames"])):
            for c, camera in enumerate(d["cameras"]):
                g = image(c, i, m)
                h, w = g.shape
                if [w, h] != camera["size"]:
                    raise ValueError("原片分辨率有变动")
                ratio = min(1., 640/max(w, h))
                preview = cv2.resize(g, (max(1, round(w*ratio)), max(1, round(h*ratio))), interpolation=cv2.INTER_AREA)
                ok, jpg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    raise IOError("预览编码失败")
                npix += g.size
                f.write(f'<script type="application/octet-stream" id="pic{i}_{c}">')
                f.write(base64.b64encode(jpg).decode("ascii"))
                f.write('</script>\n')
        f.write(_FILM)
        f.write(_JS)
    report = dict(input_frames=len(d["frames"]), images=len(d["frames"])*4, source_pixels=npix,
                  observations=count, bytes=target.stat().st_size, format="grayscale JPEG preview, long edge at most 640")
    write_json(Path(out)/"camera_replay.json", report)
    print("原片同步回放", report)


_FILM = r'''<style>
#worldPanel>:not(#footage){display:none}
#footage{display:flex;flex:1;min-width:0;flex-direction:column;background:#0b121a}
#rawBar{padding:10px 14px;display:flex;align-items:center;justify-content:space-between;gap:9px;flex-wrap:wrap}
#rawGrid{flex:1;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));grid-template-rows:repeat(2,minmax(0,1fr));gap:2px;background:#25333f;min-height:305px}
#rawGrid.zoom{grid-template-columns:1fr;grid-template-rows:1fr}
.shot{position:relative;min-width:0;overflow:hidden;background:#070c10}
.shot canvas{position:absolute;inset:0;cursor:crosshair}
.shot .label,.shot .counter{position:absolute;font-size:12px;line-height:1.25;padding:4px 7px;border-radius:3px;background:#09101ad9;pointer-events:none}
.shot .label{top:5px;left:5px}.shot .counter{right:5px;bottom:5px;color:#a1f6ec}
#rawNote{font-size:12px;line-height:1.5;color:var(--muted);padding:9px 14px;min-height:54px;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
#rawNote b{font-weight:500;color:#aceee3}
@media(min-width:801px){main{grid-template-columns:minmax(0,57fr) minmax(0,43fr)}}
@media(max-width:520px){#rawBar{font-size:13px;padding:7px 9px}.shot .label,.shot .counter{font-size:10px;padding:3px}#rawGrid{min-height:282px}}
</style>
<script>
(()=> {
'use strict';
const el=id=>document.getElementById(id),panel=el('worldPanel'),footage=document.createElement('div');
document.title='四机同步原片与三维黑点';
document.querySelector('h1').textContent='四机同步回放';
el('toWorld').textContent='四机原片';
const anchor=document.querySelector('header a');
anchor.textContent='相机布置 ↗';anchor.href='trajectory.html';
footage.id='footage';
footage.innerHTML='<div id="rawBar"><select id="viewSelect" aria-label="选择相机"></select><div class="row"><label><input id="showRaw" type="checkbox" checked>实测</label><label><input id="showRays" type="checkbox">投影</label><button id="nextSeen">下次出现</button></div></div><div id="rawGrid"></div><div id="rawNote"></div>';
panel.append(footage);
const grid=el('rawGrid'),note=el('rawNote'),sel=el('viewSelect');
const tracks=JSON.parse(el('observations').textContent);
const shots=[],d=JSON.parse(el('data').textContent);
sel.add(new Option('四机同看','-1'));

let current=-1,active=-1,choosePoint,seekTo,pause,paused=true,sceneKey='';
function cam(c){return d.cameras[c].name;}
function display(c){
 const q=shots[c],canvas=q.canvas,rect=canvas.getBoundingClientRect();
 const w=rect.width,h=rect.height,p=window.devicePixelRatio||1;
 if(!w||!h||q.box.hidden)return;
 const ctx=canvas.getContext('2d');
 const W=Math.round(w*p),H=Math.round(h*p);
 if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H;}
 ctx.setTransform(W/w,0,0,H/h,0,0);ctx.clearRect(0,0,w,h);
 q.list=[];q.counter.textContent='';canvas.dataset.painted='-1';
 if(current<0||q.frame!==current){
  ctx.fillStyle='#a3b6c6';ctx.textAlign='center';ctx.fillText(current<0?'无共同帧':q.failed===current?'原片读取失败':'读取原片…',w/2,h/2);return;
 }
 const [width,height]=d.cameras[c].size,s=Math.min(w/width,h/height),l=(w-width*s)/2,t=(h-height*s)/2;
 ctx.drawImage(q.img,l,t,s*width,s*height);
 canvas.dataset.painted=String(current);
 const pts=tracks.points[current][c];
 const marks=el('showRaw').checked,projection=el('showRays').checked;
 let has=false;
 for(const sample of pts){
  const [j,u,v,dx,dy]=sample,x=l+(u+.5)*s,y=t+(v+.5)*s,sel=j===active;
  has=has||sel;
  const r=sel?6:(q.box.clientWidth>480?4:2.8);
  if(marks||projection)q.list.push([marks?x:x+dx*s,marks?y:y+dy*s,sample]);
  ctx.globalAlpha=active<0||sel?1:.35;
  if(marks){
   ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.strokeStyle='#061519';ctx.lineWidth=3;ctx.stroke();
   ctx.strokeStyle=sel?'#fff07a':'#63ffe8';ctx.lineWidth=1.45;ctx.stroke();
  }
  if(projection){
   const a=x+dx*s,b=y+dy*s;
   ctx.beginPath();ctx.moveTo(a-r,b);ctx.lineTo(a+r,b);ctx.moveTo(a,b-r);ctx.lineTo(a,b+r);ctx.lineWidth=1.5;ctx.strokeStyle='#ff975c';ctx.stroke();
  }
 }
 ctx.globalAlpha=1;
 q.counter.textContent=active<0?pts.length+' 点':(has?'#'+d.ids[active]+' 已测':'未测到所选点');
}

function describe(){
 if(current<0){note.textContent='采集断段，无原片可显示。';return;}
 let parts=[];
 if(active>=0){
  for(let c=0;c<4;c++){
   const rec=tracks.points[current][c].find(t=>t[0]===active);
   if(!rec)continue;
   parts.push(cam(c)+'  ('+rec[1].toFixed(1)+', '+rec[2].toFixed(1)+')  偏差 '+Math.hypot(rec[3],rec[4]).toFixed(2)+' px');
  }
  note.textContent='#'+d.ids[active]+'　'+(parts.join('　')||'本帧无实测像点。');
 }else{
  const c=Number(sel.value);
  const tips='青圈为实测，橙十字为投影。点击点号联动三维，点击空处切换单机。';
  note.textContent=(c>=0?cam(c)+' · '+tracks.ticks[c][current]+' ns　':'灰度缩略图 · 仅显示多机复测无冲突的编号　')+tips;
 }
}
function shown(c){return Number(sel.value)<0||Number(sel.value)===c;}
function refresh(){
 const solo=Number(sel.value);
 grid.classList.toggle('zoom',solo>=0);
 el('nextSeen').disabled=active<0;
 for(let c=0;c<4;c++){
  const q=shots[c];
  q.box.hidden=!shown(c);
  if(q.box.hidden)continue;
  if(current>=0 && q.request!==current){
   const image=new Image(),i=current;
   q.request=i;
   image.hidden=true;image.decoding="sync";image.loading="eager";
   if(q.pending)q.pending.remove();q.pending=image;q.box.append(image);
   image.onload=()=>{
    if(q.request!==i)return;
    q.frame=i;q.failed=-1;q.img=image;display(c);
   };
   image.onerror=()=>{if(q.request===i){q.frame=-1;q.failed=i;display(c);q.counter.textContent='原片预览读取失败';}};
   image.src='data:image/jpeg;base64,'+el('pic'+i+'_'+c).textContent;
  }
  display(c);
 }
 describe();
}
function pick(camIndex,x,y){
 let found=null,min=10;
 for(const [u,v,a] of shots[camIndex].list){
  const distance=Math.hypot(u-x,v-y);
  if(distance<min){min=distance;found=a;}
 }
 return found;
}
for(let c=0;c<4;c++){
 sel.add(new Option(cam(c),String(c)));
 const box=document.createElement('div');
 box.className='shot';box.innerHTML='<canvas></canvas><span class="label"></span><span class="counter"></span>';
 const canvas=box.querySelector('canvas');
 canvas.setAttribute('aria-label',cam(c)+' 原片缩略图与实测位置');
 box.querySelector('.label').textContent=cam(c);grid.append(box);
 shots.push({canvas,box,counter:box.querySelector('.counter'),request:-1,frame:-1,img:null,list:[]});
 canvas.onclick=e=>{
  pause();const a=pick(c,e.offsetX,e.offsetY);
  if(a){choosePoint(a[0]);return;}
  sel.value=String(Number(sel.value)===-1?c:-1);refresh();
 };
 canvas.onpointermove=e=>{
  if(!paused)return;
  const a=pick(c,e.offsetX,e.offsetY);
  if(!a){describe();return;}
  note.textContent=cam(c)+'  ·  #'+d.ids[a[0]]+'  ·  原片 ('+a[1].toFixed(2)+', '+a[2].toFixed(2)+')  ·  投影偏差 '+Math.hypot(a[3],a[4]).toFixed(2)+' 像素';
 };
 canvas.onpointerleave=describe;
}
sel.onchange=el('showRaw').onchange=el('showRays').onchange=refresh;
el('nextSeen').onclick=()=>{
 if(active<0)return;
 for(let n=1;n<d.frames.length;n++){
  const i=(current+n)%d.frames.length;
  if(tracks.points[i].some((a,c)=>shown(c)&&a.some(p=>p[0]===active))){
   seekTo(i);return;
  }
 }
 note.textContent='所选视角没有该点的其他实测帧。';
};
const layout=new ResizeObserver(()=>{if(choosePoint)refresh();});
layout.observe(grid);
window.cameraReview=(frame,gap,picked,playing,choose,seek,stop)=>{
 choosePoint=choose;seekTo=seek;pause=stop;paused=!playing;
 current=gap?-1:frame;active=picked;
 const key=current+'|'+active+'|'+paused;
 if(key!==sceneKey){sceneKey=key;refresh();}
};
})();
</script>
'''


if __name__ == "__main__":
    build(*sys.argv[1:], Path(os.environ.get("OUTPUT", "/out")))
