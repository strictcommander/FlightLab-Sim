"""把冻结的相机、刚体位姿和已确认点做成无需联网的逐帧核查页。"""
import argparse
import base64
import json
import os
from pathlib import Path
import struct

import numpy as np

from clips import manifest
from grow import load_map
from surface import _undistort


def _rotation(r):
    r = np.asarray(r, float)
    if r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or np.linalg.det(r) <= 0:
        raise ValueError('旋转矩阵不是右手正交基')
    return r


def _camera(rig, i, meta, bgdir):
    r, t = _rotation(rig['R'][i]), np.asarray(rig['t'][i], float).reshape(3)
    name = str(meta['streams'][i]['id'])
    cam = dict(name=name, index=int(i), center=(-r.T@t).tolist(), forward=r[2].tolist())
    if bgdir is not None:
        # 仅解析 PNG 的 IHDR 尺寸，不载入像素。归一化边界射线由本轮内参和畸变决定。
        with (Path(bgdir)/f'bg{i}.png').open('rb') as file:
            head = file.read(24)
        if len(head) != 24 or head[:16] != b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR':
            raise ValueError(f'{name} 背景文件没有合法的 PNG 尺寸头')
        w, h = struct.unpack('>II', head[16:24])
        if not w or not h:
            raise ValueError('背景图像尺寸为零')
        uv = np.array([[0., 0.], [w, 0.], [w, h], [0., h]])-.5
        q = _undistort(uv, {'K': rig['K'][i], 'd': np.asarray(rig['dist'][i]).reshape(5), 'name': name})
        cam.update(size=[w, h], corners=(np.column_stack((q, np.ones(4))) @ r).tolist())
    return cam


def _principal(x):
    # 统计轴只取自本批已确认点。方向符号用于固定显示，不表示机头方向。
    if len(x) == 0:
        return None
    center = x.mean(axis=0)
    y = x-center
    values, vectors = np.linalg.eigh(y.T@y/len(y))
    values = values[::-1]
    axes = vectors[:, ::-1].T.copy()
    for a in axes[:2]:
        if a[np.argmax(abs(a))] < 0:
            a *= -1
    axes[2] = np.cross(axes[0], axes[1])
    tol = np.finfo(float).eps * max(len(y), 3)*max(values[0], 0.)
    isolated = np.sum(abs(values[:, None]-values[None]) <= tol, axis=1) == 1
    projected = y @ axes.T
    return dict(center=center.tolist(), axes=axes.tolist(), length=np.sqrt(np.maximum(0., values)).tolist(),
                ranges=np.stack((projected.min(0), projected.max(0)), axis=1).tolist(),
                distinct=isolated.tolist(), radius=float(np.linalg.norm(y, axis=1).max()))


def _pack(map_path, identity_path, meta, bgdir=None):
    rig, x, poses, rows, ref, _ = load_map(map_path)
    with np.load(identity_path, allow_pickle=False) as data:
        valid = data['track_consistent']
    with np.load(map_path, allow_pickle=False) as data:
        times = data['times']
    if (x.ndim != 2 or x.shape[1] != 3 or valid.shape != (len(x),) or valid.dtype.kind != 'b'
            or not np.isfinite(x[valid]).all()):
        raise ValueError('点号与身份表不能对应')
    if meta['time_unit'] != 'ns':
        raise ValueError('需要原始纳秒时钟')
    frames = np.asarray(meta['frames'], np.int64)
    ticks = np.asarray(meta['streams'][0]['ticks'], np.int64)
    n = len(frames)
    if (n < 2 or len(ticks) != n or not np.all(np.diff(frames) > 0) or not np.all(np.diff(ticks) > 0)):
        raise ValueError('清单帧号或首机时间戳不完整，或没有严格递增')
    if (times.dtype.kind not in 'iu' or len(poses) != len(times) or ref not in poses
            or not np.all((times >= 0) & (times < n))):
        raise ValueError('位姿索引重复、越界或缺少参考帧')
    if rows.ndim != 2 or rows.shape[1] != 4 or rows.dtype.kind not in 'iu' or not len(rows):
        raise ValueError('观测表必须含时刻、相机、点号与检测号')
    frame, cam, point, _ = rows.T
    if (not np.isin(frame, times).all() or point.min() < 0 or point.max() >= len(x)
            or cam.min() < 0 or cam.max() >= min(len(rig['R']), len(meta['streams']))):
        raise ValueError('观测表中存在未知时刻、相机或点号')
    active = np.unique(cam)
    cameras = [_camera(rig, c, meta, bgdir) for c in active]
    ids = np.flatnonzero(valid)
    model = x[ids]
    m = len(ids)
    # 同相机同帧的重复行只记一次。位掩码保存确切的相机集合，不把行数当作相机数。
    observed = np.zeros((n, m, len(active)), bool)
    keep = valid[point]
    observed[frame[keep], np.searchsorted(ids, point[keep]), np.searchsorted(active, cam[keep])] = True
    counts = observed.sum(axis=2)
    multi = (counts >= 2).sum(axis=1)
    single = (counts == 1).sum(axis=1)
    start = int(ref if multi[ref] == multi.max() else np.argmax(multi))
    binary = np.packbits(observed, axis=2, bitorder='little')
    packed = base64.b64encode(binary.tobytes()).decode('ascii')
    states = [None]*n
    for j, (r, t) in poses.items():
        states[int(j)] = dict(r=_rotation(r).tolist(), t=np.asarray(t, float).reshape(3).tolist())
    runs = []
    last = -2
    for j in sorted(map(int, poses)):
        if j != last+1 or frames[j] != frames[last]+1:
            runs.append([])
        runs[-1].append(j)
        last = j
    # 先在整数域减去首时刻，再转秒。另存原始时钟的十进制字符串，避免浏览器截断大整数。
    seconds = [(int(t)-int(ticks[0]))/1e9 for t in ticks]
    return dict(frames=frames.tolist(), ticks=[str(int(t)) for t in ticks], seconds=seconds,
                clock=str(meta['streams'][0]['id']), poses=states, runs=runs, reference=int(ref),
                start=start, cameras=cameras, ids=ids.tolist(), model=model.tolist(), pca=_principal(model),
                multi=multi.tolist(), single=single.tolist(), stride=binary.shape[2], observed=packed)


def build(map_path, identity_path, out, bgdir=None):
    data = _pack(map_path, identity_path, manifest(), bgdir)
    path = Path(out)/'trajectory.html'
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x', encoding='utf-8') as f:
        f.write(_PAGE)
        f.write('<script type="application/json" id="data">'+text+'</script>\n')
        f.write(_JS)
    print('相机', len(data['cameras']), '已确认点', len(data['ids']), '位姿', sum(map(len, data['runs'])),
          '连续段', len(data['runs']), '初始帧', data['frames'][data['start']], '字节', path.stat().st_size)
    return path


_PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; object-src 'none'; connect-src 'none'">
<title>相机与运动回放</title>
<style>
:root{color-scheme:dark;--bg:#0b121a;--panel:#121d28;--edge:#2b3c4d;--ink:#e7edf2;--muted:#9fb3c2;--teal:#62ddd2;--amber:#ffd08a}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--bg);font:14px/1.55 "Microsoft YaHei UI","PingFang SC",sans-serif}
button,select,input,a{font:inherit;color:inherit;accent-color:var(--teal)}
button,select,a{background:#182636;border:1px solid #34485a;border-radius:6px;padding:5px 11px;min-height:34px;text-decoration:none;white-space:nowrap}
button,select,a,label,input{cursor:pointer}
button:hover,select:hover,a:hover{background:#21394d}
:focus-visible{outline:2px solid var(--teal);outline-offset:3px}
button:disabled,select:disabled{opacity:.45;cursor:default}
h1,h2,p{margin:0}
h1{font-size:19px;letter-spacing:.04em;font-weight:600}
h2{font-size:15px;font-weight:600}
#app{min-height:100svh;display:grid;grid-template-rows:auto minmax(0,1fr) auto auto}
header,.bar,.legend,.row,.spread,.ribbon{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header,.bar,.spread,.ribbon{justify-content:space-between}
header,.ribbon,#transport{padding:13px 20px}
header,.bar,.legend,.ribbon{border-bottom:1px solid var(--edge)}
small,.muted,.legend{font-size:12px;color:var(--muted)}
.mono,output,.count,#readFrame,#time{font-family:Consolas,"Microsoft YaHei UI",monospace;font-variant-numeric:tabular-nums}
#summary{margin-left:6px}
main{display:grid;grid-template-columns:minmax(0,46fr) minmax(0,54fr);background:var(--edge);gap:1px}
section{display:flex;flex-direction:column;min-width:0;min-height:360px;background:var(--bg)}
.bar,.legend{padding:10px 15px;min-height:54px}
.bar{background:var(--panel)}
.legend{gap:15px;border-top:1px solid var(--edge)}
label{display:inline-flex;align-items:center;gap:5px}
input[type=checkbox]{width:15px;height:15px;margin:0}
.viewport{position:relative;min-height:300px;flex:1;touch-action:none;overflow:hidden;cursor:grab;background:radial-gradient(ellipse at center,#172a39,#101c28 70%,#0c151f)}
.viewport:active{cursor:grabbing}
canvas{display:block;width:100%;height:100%}
.viewport canvas{position:absolute;inset:0}
.notice{pointer-events:none;position:absolute;top:11px;left:13px;font-size:12px;background:#0a1520de;border-radius:5px;padding:5px 9px;color:#b5c8d7}
#missing{position:absolute;inset:0;display:grid;place-content:center;color:var(--muted);text-align:center;pointer-events:none}
[hidden]{display:none!important}
i{width:10px;height:10px;display:inline-block;border:2px solid currentColor;border-radius:100%;margin-right:4px;vertical-align:middle}
.teal{color:var(--teal)}.amber{color:var(--amber)}.blue{color:#82b4ff}
.count{font-size:14px;color:var(--ink)}
#play{min-width:80px;background:#153d3d;border-color:#438b84;color:#acfff6}
#transport{background:#101a24}
#scrub{position:relative;margin:10px 5px;height:36px}
#scrub canvas,#slider{position:absolute;inset:0;margin:0;width:100%;height:36px}
#slider{opacity:.001}
#scrub:focus-within{outline:1px solid var(--teal)}
#pointInfo,#origin{font-size:13px;overflow-wrap:anywhere}
#time,#readFrame{font-size:16px}
#readFrame{color:var(--teal)}
#point{max-width:160px}
dialog{width:min(660px,94vw);max-height:90svh;padding:22px;background:#111d29;color:var(--ink);border:1px solid var(--edge);border-radius:12px}
dialog::backdrop{background:#05090db8}
dialog p{margin-top:12px;color:#c4d3df;font-size:13px}
table{width:100%;border-collapse:collapse;margin-top:12px;font-size:12px}
td,th{text-align:left;padding:7px 3px;border-bottom:1px solid var(--edge);overflow-wrap:anywhere}
#switcher{display:none}
#axisKey{position:absolute;right:11px;bottom:9px;pointer-events:none;background:#08151ebd;padding:4px 8px;font-size:12px;border-radius:4px;display:flex;gap:10px}
#axisKey[hidden]{display:none}
#axisKey span:nth-child(1){color:#ff9684}#axisKey span:nth-child(2){color:#89e1ac}#axisKey span:nth-child(3){color:#7ebdff}
#switcher button[aria-pressed=true]{color:#9af3ed;background:#163a3b;border-color:#40817d}
#error{position:fixed;z-index:9;inset:10px 6% auto;background:#512329;padding:16px;border:1px solid #ff8c8c;border-radius:8px}
@media(max-width:1050px){header,.bar,.legend,.ribbon,#transport{padding:9px 12px}.legend{min-height:72px;gap:9px}#summary{margin:0}}
@media(max-width:800px){#app{grid-template-rows:auto auto minmax(0,1fr) auto auto}#switcher{display:flex;gap:8px;padding:8px 12px}
#switcher button{flex:1}#app[data-panel=near] #worldPanel,#app[data-panel=world] #nearPanel{display:none}
main{grid-template-columns:minmax(0,1fr)}.viewport{min-height:240px}section{min-height:340px}.legend{min-height:44px}.bar{min-height:48px}h1{font-size:17px}#transport{border-top:1px solid var(--edge)}.row{gap:6px}button,select,a{padding:4px 8px}#play{min-width:62px}#transport .muted{font-size:11px}}
</style></head>
<body><div id="app" data-panel="near">
<header><div class="row"><h1>相机与运动回放</h1><span id="summary" class="muted"></span></div>
<div class="row"><small>相对尺度</small><button id="info">数据说明</button><a href="viewer.html">原片对照 ↗</a></div></header>
<nav id="switcher" aria-label="切换回放视图"><button id="toWorld" aria-pressed="false">相机布置</button><button id="toNear" aria-pressed="true">跟随近景</button></nav>
<main>
<section id="worldPanel"><div class="bar"><h2>世界视角</h2><div class="row"><label><input type="checkbox" id="path" checked>原点轨迹</label><button id="resetWorld">复位</button></div></div>
<div class="viewport" id="world"><canvas aria-label="相机光心、光轴和机体原点"></canvas><div class="notice">拖动旋转 · 滚轮缩放 · Shift 拖动平移</div></div>
<div class="legend"><span class="blue"><i></i>相机光心与朝向</span><span class="amber"><i></i>机体原点</span><span id="segments"></span></div></section>
<section id="nearPanel"><div class="bar"><h2>跟随近景</h2><div class="row"><label><input type="checkbox" id="axes" checked>点云主轴</label><label><input type="checkbox" id="predict" checked>显示预测</label><button id="resetBody">复位</button></div></div>
<div class="viewport" id="close"><canvas aria-label="当前姿态和已确认点"></canvas><div class="notice" id="bodyNote"></div><div id="axisKey"><span>主轴 1</span><span>主轴 2</span><span>主轴 3</span></div><div id="missing" hidden></div></div>
<div class="legend"><span class="teal"><i></i>多机同号 <b id="multi" class="count"></b></span><span class="amber"><i></i>单机记录 <b id="single" class="count"></b></span><span><i></i>仅刚体预测 <b id="predicted" class="count"></b></span></div></section>
</main>
<div class="ribbon"><div class="row"><label for="point">点号</label><select id="point" aria-label="选择黑点编号"></select><output id="pointInfo"></output></div><output id="origin"></output></div>
<div id="transport">
<div class="spread"><div class="row"><button id="prev" aria-label="上一帧">上一帧</button><button id="play">▶ 播放</button><button id="next" aria-label="下一帧">下一帧</button>
<select id="speed" aria-label="播放倍速"><option value=".1">0.1×</option><option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>
<button id="home">回初始帧</button></div><div class="row"><output id="readFrame"></output><output id="time"></output></div></div>
<div id="scrub"><canvas id="track"></canvas><input aria-label="按采集时间定位" type="range" id="slider" min="0" step="any"></div>
<div class="spread muted"><span>时间轴高度表示多机同号数，空白表示缺测</span><span id="stamp" class="mono"></span></div>
</div></div>
<dialog id="details"><div class="spread"><h2>数据与显示方式</h2><button id="dismiss">关闭</button></div>
<p id="method"></p><p>黑点位置由多机复测无冲突的轨迹和当前位姿计算。多机同号表示这一帧有至少两台相机记录该编号，单机表示只有一台。无相机记录时只显示刚体预测。颜色表示观测支持，不代表独立三角测量或真实精度。</p>
<p>跟随近景仅随点云中心平移，保留实际求解的姿态变化。主轴按已确认点的坐标方差排序，线段按点云在该方向的投影范围绘制。重合的主方向不画，轴的正负不指定机头。世界坐标系采用相对单位。</p>
<p>使用采集时钟回放，不对位置、旋转或观测插值。位姿缺测与原始帧号不连续处均断开。显示器刷新可能跳过画面，可用前后帧逐个检查。空格控制播放，左右方向键逐帧。</p>
<p id="lens"></p><table><thead><tr><th>相机</th><th>光心 XYZ</th><th>光轴方向</th></tr></thead><tbody id="cameraTable"></tbody></table>
</dialog><div id="error" role="alert" hidden></div>
'''

_JS = r'''<script>
'use strict';
const $=key=>document.getElementById(key);
window.addEventListener('error',e=>{$('error').hidden=false;$('error').textContent=e.message;});
const D=JSON.parse($('data').textContent),L=D.frames.length,N=D.ids.length,T=D.seconds,end=T[L-1];
const bits=Uint8Array.from(atob(D.observed),x=>x.charCodeAt(0));
function seen(k,j,c){return !!(bits[(k*N+j)*D.stride+(c>>3)]&(1<<(c&7)));}
const add=(a,b)=>a.map((x,i)=>x+b[i]),sub=(a,b)=>a.map((x,i)=>x-b[i]);
const mul=(v,k)=>v.map(x=>x*k),dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const norm=v=>Math.hypot(...v),mv=(m,v)=>[dot(m[0],v),dot(m[1],v),dot(m[2],v)];
const point=(pose,x)=>add(mv(pose.r,x),pose.t);
const vec=v=>'('+v.map(a=>Number(a.toPrecision(5))).join(', ')+')';
const teal='#62ddd2',gold='#ffd08a',blue='#82b4ff',gray='#879dac',white='#f3f8fb';
let frame=D.start,clock=T[frame],gap=false,picked=-1,playing=false,anchor=0,began=0,scheduled=false;
const extent=[...D.cameras.map(c=>c.center)];
const solved=D.poses.filter(Boolean);
for(const p of solved){
 extent.push(p.t);
 if(D.pca)extent.push(point(p,D.pca.center));
}
const lo=extent[0].slice(),hi=lo.slice();
for(const q of extent)for(let a=0;a<3;a++){lo[a]=Math.min(lo[a],q[a]);hi[a]=Math.max(hi[a],q[a]);}
const worldCenter=mul(add(lo,hi),.5);
const worldRadius=extent.reduce((d,q)=>Math.max(d,norm(sub(q,worldCenter))),0);
if(!(worldRadius>0))throw Error('相机和轨迹没有可辨识的空间范围');
function makePanel(key){
 const elem=$(key),canvas=elem.querySelector('canvas');
 return {elem,canvas,c:canvas.getContext('2d'),x:0,y:0,z:1,r:[],hits:[]};
}
const world=makePanel('world'),near=makePanel('close');
function spin(panel,x,y){
 const r=panel.r;
 function turn(a,b,t){
  const c=Math.cos(t),s=Math.sin(t),u=r[a],v=r[b];
  r[a]=add(mul(u,c),mul(v,s));r[b]=sub(mul(v,c),mul(u,s));
 }
 turn(0,2,x);turn(2,1,y);
}
// 初始两轴的包围范围取全部已有姿态，播放期间不逐帧缩放。
function bounds(panel){
 return panel.r.slice(0,2).map(row=>{
  let d=0;
  if(panel===world)for(const p of extent)d=Math.max(d,Math.abs(dot(row,sub(p,worldCenter))));
  if(D.pca)for(const pose of solved){
   const axis=[0,1,2].map(j=>pose.r[0][j]*row[0]+pose.r[1][j]*row[1]+pose.r[2][j]*row[2]);
   const offset=panel===world?dot(row,sub(pose.t,worldCenter)):-dot(axis,D.pca.center);
   for(const x of D.model)d=Math.max(d,Math.abs(dot(axis,x)+offset));
  }
  return d;
 });
}
function reset(panel){
 panel.x=panel.y=0;panel.z=1;
 if(panel===world){
  const q=Math.sqrt(3)/2;
  panel.r=[[q,-.5,0],[.25,q/2,q],[-q/2,-.75,.5]];
 }else{
  const r=D.poses[D.start].r;
  const axes=D.pca&&D.pca.distinct.every(Boolean)?D.pca.axes:[[1,0,0],[0,1,0],[0,0,1]];
  panel.r=axes.map(a=>mv(r,a));spin(panel,-.14,.18);
 }
 panel.extents=bounds(panel);redraw();
}
function resize(canvas,c){
 const w=canvas.clientWidth,h=canvas.clientHeight,d=window.devicePixelRatio;
 if(!w||!h)return null;
 const a=Math.round(w*d),b=Math.round(h*d);
 if(canvas.width!==a||canvas.height!==b){canvas.width=a;canvas.height=b;}
 c.setTransform(a/w,0,0,b/h,0,0);c.clearRect(0,0,w,h);
 return [w,h];
}
function circle(c,p,r,stroke,fill,width=1.5){
 c.beginPath();c.arc(p[0],p[1],r,0,Math.PI*2);
 if(fill){c.fillStyle=fill;c.fill();}
 if(stroke){c.lineWidth=width;c.strokeStyle=stroke;c.stroke();}
}
function line(c,p,q,color,width=1.4){
 c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(p[0],p[1]);c.lineTo(q[0],q[1]);c.stroke();
}
function text(c,p,s,color){
 c.font='12px Consolas,"Microsoft YaHei UI",sans-serif';
 const w=c.measureText(s).width+10,x=Math.max(3,Math.min(c.canvas.clientWidth-w-3,p[0])),y=Math.max(20,Math.min(c.canvas.clientHeight-7,p[1]));
 c.fillStyle='#09141de3';c.fillRect(x,y-15,w,20);c.fillStyle=color;c.fillText(s,x+5,y);
}
function arrow(c,a,b,color){
 const dx=b[0]-a[0],dy=b[1]-a[1],len=Math.hypot(dx,dy);
 line(c,a,b,color,2);
 if(len<6){circle(c,b,4,color,null);return;}
 const u=dx/len,v=dy/len;
 for(const k of [-1,1])line(c,b,[b[0]-8*u+4*k*v,b[1]-8*v-4*k*u],color,2);
}
function axes(c,r,w,h){
 const o=[50,h-49];
 c.font='bold 12px Consolas,monospace';
 for(let j=0;j<3;j++){
  const x=r[0][j],y=-r[1][j],color=['#ff8f83','#88dfa7','#7abaff'][j];
  const t=[o[0]+29*x,o[1]+29*y];
  line(c,o,t,color,1.8);circle(c,t,2,color,color);c.fillStyle=color;
  c.fillText('XYZ'[j],o[0]+40*x-4,o[1]+40*y+4);
 }
}
function setup(p,center){
 p.hits=[];
 const dims=resize(p.canvas,p.c);
 if(!dims)return null;
 const [w,h]=dims,[ex,ey]=p.extents;
 const k=ex||ey?Math.min(.405*w/ex,.39*h/ey)*p.z:0;
 const project=q=>{
  const v=sub(q,center);
  return [w/2+p.x+k*dot(p.r[0],v),h/2+p.y-k*dot(p.r[1],v),dot(p.r[2],v)];
 };
 return {w,h,project};
}
function cameras(c,project){
 // 光轴箭头长度只用于辨认方向。可选视场线通过实际画幅四角。
 for(const cam of D.cameras){
  const p=project(cam.center),k=.15*worldRadius;
  if(cam.corners){
   const q=cam.corners.map(ray=>project(add(cam.center,mul(ray,k))));
   for(let j=0;j<4;j++){
    line(c,p,q[j],'#5687bb90',1);line(c,q[j],q[(j+1)%4],'#79acf5be',1);
   }
  }
  const to=project(add(cam.center,mul(cam.forward,k*1.3)));
  arrow(c,p,to,blue);circle(c,p,4.5,blue,'#172445',2);
  c.font='12px Consolas,"Microsoft YaHei UI",sans-serif';
  const dx=p[0]<c.canvas.clientWidth/2?-c.measureText(cam.name).width-18:8;
  if(p[0]>=0&&p[1]>=0&&p[0]<=c.canvas.clientWidth&&p[1]<=c.canvas.clientHeight)
   text(c,[p[0]+dx,p[1]<c.canvas.clientHeight/2?p[1]-8:p[1]+19],cam.name,blue);
 }
}
function path(c,project){
 for(const run of D.runs){
  c.beginPath();
  run.forEach((i,j)=>{
   const [x,y]=project(D.poses[i].t);
   if(j===0)c.moveTo(x,y);else c.lineTo(x,y);
  });
  c.strokeStyle='#7cc0c3';c.lineWidth=1.6;c.stroke();
  if(run.length===1)circle(c,project(D.poses[run[0]].t),1.7,null,'#7cc0c3');
 }
}
function dots(p,project,cloud){
 const c=p.c,isNear=p===near,r=isNear?4:2;
 for(const [j,xyz,kind] of cloud){
  const [x,y,z]=project(xyz);
  if(x<-10||y<-10||x>p.canvas.clientWidth+10||y>p.canvas.clientHeight+10)continue;
  p.hits.push([x,y,z,j,kind]);
 }
 p.hits.sort((a,b)=>a[4]-b[4]||a[2]-b[2]);
 for(const q of p.hits){
  const kind=q[4],color=[gray,gold,teal][kind];
  if(kind===0)circle(c,q,r*.8,'#8ea5b590',null,1);
  else circle(c,q,r,color,'#081018',isNear?1.9:1.1);
 }
 for(const q of p.hits)if(q[3]===picked){
  circle(c,q,r+4,white,null,1.8);text(c,[q[0]+10,q[1]-10],'#'+D.ids[picked],white);
 }
}
function drawScenes(pose){
 const cloud=[];
 if(pose){
  for(let j=0;j<N;j++){
   let count=0;
   for(let k=0;k<D.cameras.length;k++)if(seen(frame,j,k))count++;
   if(count||$('predict').checked)cloud.push([j,point(pose,D.model[j]),Math.min(count,2)]);
  }
 }
 const scene=setup(world,worldCenter);
 if(scene){
  const {project,w,h}=scene,c=world.c;
  if($('path').checked)path(c,project);
  cameras(c,project);dots(world,project,cloud);
  if(pose){const a=project(pose.t);circle(c,a,6,gold,'#442e0e',1.7);circle(c,a,2,null,gold);}
  axes(c,world.r,w,h);
 }
 const center=pose&&D.pca?point(pose,D.pca.center):[0,0,0];
 const body=setup(near,center);
 const missing=$('missing');
 missing.hidden=!!(pose&&D.pca);
 $('axisKey').hidden=!missing.hidden||!$('axes').checked;
 if(D.pca)Array.from($('axisKey').children).forEach((s,i)=>{s.hidden=!D.pca.distinct[i]||!D.pca.length[i];});
 if(!missing.hidden){missing.textContent=gap?'帧号不连续，暂停绘制机体':!pose?'当前帧没有位姿，未绘制机体':'没有已确认的三维点';return;}
 if(!body)return;
 const {project,w,h}=body,c=near.c;
 if($('axes').checked){
  const colors=['#ff9684','#89e1ac','#7ebdff'];
  for(let j=0;j<3;j++){
   if(!D.pca.distinct[j]||!D.pca.length[j])continue;
   const v=mv(pose.r,D.pca.axes[j]);
   const [a,b]=D.pca.ranges[j].map(q=>project(add(center,mul(v,q))));
   line(c,a,b,colors[j],1.35);
   circle(c,b,2.6,null,colors[j]);
  }
 }
 dots(near,project,cloud);axes(c,near.r,w,h);
}
function timeline(){
 const canvas=$('track'),c=canvas.getContext('2d'),dims=resize(canvas,c);
 if(!dims)return;
 const [w,h]=dims,scale=(w-16)/end;
 const max=D.multi.reduce((m,a)=>Math.max(m,a),1);
 c.fillStyle='#243441';c.fillRect(8,h-3,w-16,2);
 for(let i=0;i<L;i++){
  if(!D.poses[i])continue;
  const x=8+T[i]*scale;
  const width=i+1<L&&D.frames[i+1]===D.frames[i]+1?(T[i+1]-T[i])*scale:1;
  const tall=4+(h-11)*D.multi[i]/max;
  c.fillStyle=D.multi[i]?'#408d8b':'#587282';
  c.fillRect(x,h-4-tall,Math.max(1,width),tall);
 }
 const x=8+clock*scale;
 line(c,[x,0],[x,h],gold,2);
 circle(c,[x,5],4,gold,gold);
}
function render(){
 const pose=gap?null:D.poses[frame];
 drawScenes(pose);timeline();
 if(window.cameraReview)window.cameraReview(frame,gap,picked,playing,choose,seekIndex,stop);
 $('slider').value=clock;
 $('prev').disabled=frame===0&&!gap;$('next').disabled=frame===L-1;
 $('time').textContent=clock.toFixed(6)+' / '+end.toFixed(6)+' s';
 $('readFrame').textContent=gap?'采集断段':'第 '+D.frames[frame]+' 帧';
 $('stamp').textContent=gap?'无共同帧时间戳':D.clock+' · '+D.ticks[frame]+' ns';
 $('origin').textContent=pose?'原点 XYZ '+vec(pose.t):'原点坐标缺测';
 $('bodyNote').textContent=pose?'跟随中心平移 · 保留姿态变化':'本时刻没有可用位姿';
 $('multi').textContent=pose?D.multi[frame]:'—';
 $('single').textContent=pose?D.single[frame]:'—';
 $('predicted').textContent=pose?N-D.multi[frame]-D.single[frame]:'—';
 let message=N?'点击黑点，联动查询当前坐标和记录相机':'无可查询的已确认点';
 if(picked>=0){
  if(!pose)message='当前没有可用位姿';
  else{
   const names=D.cameras.filter((_,j)=>seen(frame,picked,j)).map(c=>c.name);
   const origin=names.length?names.join('、'):($('predict').checked?'仅刚体预测':'仅预测，已隐藏');
   message='世界 XYZ '+vec(point(pose,D.model[picked]))+' · '+origin;
  }
 }
 $('pointInfo').textContent=message;
}
function redraw(){
 if(scheduled)return;
 scheduled=true;requestAnimationFrame(()=>{scheduled=false;render();});
}
function stop(){
 playing=false;$('play').textContent='▶ 播放';
}
function seekIndex(i){
 stop();frame=Math.max(0,Math.min(L-1,i));clock=T[frame];gap=false;redraw();
}
function seekTime(seconds){
 clock=Math.max(0,Math.min(end,seconds));
 let a=0,b=L;
 while(a+1<b){const mid=(a+b)>>1;if(T[mid]<=clock)a=mid;else b=mid;}
 frame=a;
 gap=frame<L-1&&D.frames[frame+1]!==D.frames[frame]+1&&clock>T[frame];
}
let tickToken=0;
function togglePlay(){
 if(playing){stop();return;}
 if(clock>=end)seekTime(0);
 playing=true;$('play').textContent='Ⅱ 暂停';
 anchor=clock;began=performance.now();
 const token=++tickToken;
 function tick(now){
  if(!playing||token!==tickToken)return;
  seekTime(anchor+Math.max(0,now-began)*Number($('speed').value)/1000);
  render();
  if(clock>=end)stop();else requestAnimationFrame(tick);
 }
 requestAnimationFrame(tick);
}
function choose(j){
 picked=j;$('point').value=String(j);redraw();
}
function interact(p){
 const el=p.elem;
 let drag=null;
 const pos=e=>{const box=el.getBoundingClientRect();return [e.clientX-box.left,e.clientY-box.top];};
 el.addEventListener('contextmenu',e=>e.preventDefault());
 el.addEventListener('pointerdown',e=>{
  if(drag)return;
  el.setPointerCapture(e.pointerId);
  const [x,y]=pos(e);
  drag={id:e.pointerId,x,y,pan:e.shiftKey||e.button!==0,changed:false};
 });
 el.addEventListener('pointermove',e=>{
  if(!drag||drag.id!==e.pointerId)return;
  const [x,y]=pos(e),dx=x-drag.x,dy=y-drag.y;
  if(!drag.changed&&Math.hypot(dx,dy)<3)return;
  drag.changed=true;drag.x=x;drag.y=y;
  if(drag.pan){p.x+=dx;p.y+=dy;}else spin(p,.008*dx,.008*dy);
  redraw();
 });
 el.addEventListener('pointerup',e=>{
  if(!drag||drag.id!==e.pointerId)return;
  if(!drag.changed&&!drag.pan){
   const [x,y]=pos(e);let best=12,j=-1;
   for(const [u,v,z,id] of p.hits){
    const d=Math.hypot(x-u,y-v);
    if(d<=best){best=d;j=id;}
   }
   choose(j);
  }
  drag=null;
 });
 el.addEventListener('lostpointercapture',()=>{drag=null;});
 el.addEventListener('dblclick',()=>reset(p));
 el.addEventListener('wheel',e=>{
  e.preventDefault();
  const [x,y]=pos(e),d=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?el.clientHeight:1);
  const z=Math.min(128,Math.max(.1,p.z*Math.exp(-.0014*d))),factor=z/p.z;
  p.x+=(x-el.clientWidth*.5-p.x)*(1-factor);p.y+=(y-el.clientHeight*.5-p.y)*(1-factor);
  p.z=z;redraw();
 },{passive:false});
}
$('summary').textContent=D.cameras.length+' 台相机 · '+N+' 个已确认点 · '+solved.length+' / '+L+' 帧有位姿';
$('segments').textContent=D.runs.length+' 段独立轨迹';
$('method').textContent='首机 '+D.clock+' 的原始纳秒时间戳给出播放间隔，计时从首个共同画面开始。初始帧为多机同号数最多的第 '+D.frames[D.start]+' 帧，解算参考为第 '+D.frames[D.reference]+' 帧。';
$('lens').textContent='蓝色圆点为光心，箭头为相机正向，只表达方向，不表示距离。'+(D.cameras[0].corners?'线框由图像四角的反畸变射线构成，长度仅为显示比例。':'未提供画幅尺寸，不绘制视场边界。');
for(const cam of D.cameras){
 const row=document.createElement('tr');
 for(const value of [cam.name,vec(cam.center),vec(cam.forward)]){
  const td=document.createElement('td');td.textContent=value;row.append(td);
 }
 $('cameraTable').append(row);
}
function panel(key){
 $('app').dataset.panel=key;
 $('toWorld').setAttribute('aria-pressed',String(key==='world'));
 $('toNear').setAttribute('aria-pressed',String(key==='near'));
 redraw();
}
$('toWorld').onclick=()=>panel('world');$('toNear').onclick=()=>panel('near');
$('point').add(new Option('全部点','-1'));
D.ids.forEach((id,j)=>$('point').add(new Option('#'+id,String(j))));
$('point').disabled=N===0;
$('point').onchange=e=>choose(Number(e.target.value));
$('slider').max=String(end);
$('slider').oninput=e=>{stop();seekTime(Number(e.target.value));redraw();};
$('play').onclick=togglePlay;
$('prev').onclick=()=>seekIndex(gap?frame:frame-1);
$('next').onclick=()=>seekIndex(frame+1);
$('home').onclick=()=>{seekIndex(D.start);reset(near);};
$('speed').onchange=()=>{if(playing){anchor=clock;began=performance.now();}};
$('resetWorld').onclick=()=>reset(world);
$('resetBody').onclick=()=>reset(near);
for(const key of ['predict','path','axes'])$(key).onchange=redraw;
$('info').onclick=()=>{stop();$('details').showModal();};
$('dismiss').onclick=()=>$('details').close();
document.addEventListener('keydown',e=>{
 if($('details').open||e.target.matches('input,select,button,a')||e.metaKey||e.ctrlKey||e.altKey)return;
 if(e.code==='Space'){e.preventDefault();togglePlay();}
 if(e.code==='ArrowLeft'){e.preventDefault();$('prev').click();}
 if(e.code==='ArrowRight'){e.preventDefault();$('next').click();}
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
interact(world);interact(near);reset(world);reset(near);
const observer=new ResizeObserver(redraw);
observer.observe(world.elem);observer.observe(near.elem);observer.observe($('scrub'));
window.addEventListener('resize',redraw);
render();
</script></body></html>
'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map', type=Path)
    parser.add_argument('identity', type=Path)
    parser.add_argument('background', type=Path, nargs='?', help='可选，仅从背景 PNG 文件头读取宽高')
    args = parser.parse_args()
    build(args.map, args.identity, Path(os.environ.get('OUTPUT', '/out')), args.background)
