"""创建独立离线查看器。页面仅包含本次输入的网格、点、观测和灰度预览。"""
import base64
import json
from pathlib import Path

import cv2
import numpy as np


def _plain(x):
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return _plain(x.item())
    if isinstance(x, (list, tuple)):
        return [_plain(value) for value in x]
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _json(x):
    # 避免文件名、帧名或中文摘要中的内容被解释成 HTML。
    return json.dumps(_plain(x), allow_nan=False, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')


def _describe(view, xyz):
    image = np.asarray(view['image'])
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError('预览需要原始分辨率的 uint8 灰度图')
    h, w = image.shape
    k = np.asarray(view['K'], float).reshape(3, 3)
    d = np.asarray(view['dist'], float).reshape(5)
    r = np.asarray(view['R'], float).reshape(3, 3)
    t = np.asarray(view['t'], float).reshape(3)
    if not all(np.isfinite(x).all() for x in (k, d, r, t)):
        raise ValueError('相机参数非有限')
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or np.linalg.det(r) <= 0:
        raise ValueError('机体到相机的旋转无效')
    if min(k[0, 0], k[1, 1]) <= 0 or k[0, 1] or k[1, 0] or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError('需要 OpenCV 零斜切内参')
    obs = np.asarray(view['uv'], float)
    if obs.shape != (len(xyz), 2) or not np.all(np.isfinite(obs).all(1) | np.isnan(obs).all(1)):
        raise ValueError('每个观测必须有两项有限坐标或两项 NaN')
    pred = np.full((len(xyz), 2), np.nan)
    front = xyz @ r[2] + t[2] > 0
    if front.any():
        pred[front] = cv2.projectPoints(xyz[front], r, t, k, d)[0].reshape(-1, 2)
        if not np.isfinite(pred[front]).all():
            raise ValueError('重投影非有限')
    pair = front & np.isfinite(obs).all(axis=1)
    residual = np.linalg.norm(pred[pair]-obs[pair], axis=1)
    return dict(name=str(view['name']), w=w, h=h, pred=pred, obs=obs, camera_axes=r*[ [1.], [-1.], [-1.] ],
                valid=int(pair.sum()), median=float(np.median(residual)) if len(residual) else None)


def _payload(file, key, data):
    file.write('<script type="application/octet-stream" id="' + key + '">')
    file.write(base64.b64encode(data).decode('ascii'))
    file.write('</script>\n')


def build(out, mesh_path, xyz, ids, views, meta, depth_points, proof, motion):
    """写入新建的 viewer.html 或指定的 HTML 文件，返回绝对路径。

    机体坐标与长度沿用输入相对尺度。每个视图的 uv 应和 ids 等长同序。
    图像仅重新编码为等尺寸灰度 JPEG，数值投影从原始参数独立计算。
    """
    xyz = np.asarray(xyz, float)
    ids = np.asarray(ids)
    if xyz.shape != (len(ids), 3) or ids.ndim != 1 or not np.all(np.isfinite(xyz)):
        raise ValueError('三维点与身份必须逐项对应')
    if len(ids) and (ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids)):
        raise ValueError('身份必须是唯一整数')
    if not isinstance(meta, dict) or not len(views):
        raise ValueError('需要摘要字典和至少一张视图')
    with np.load(mesh_path, allow_pickle=False) as mesh:
        v = np.asarray(mesh['vertices'], float)
        f = np.asarray(mesh['faces'])
        q = np.asarray(mesh['confidence'], float)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError('网格顶点无效')
    if f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in 'iu' or f.min() < 0 or f.max() >= len(v):
        raise ValueError('三角面索引无效')
    if q.shape != (len(f),) or not np.all((q >= 0) & (q <= 1)):
        raise ValueError('每个三角面必须有一个 0 到 1 的证据分数')
    target = Path(out)
    if target.suffix.lower() not in ('.htm', '.html'):
        target /= 'viewer.html'
    if target.exists():
        raise FileExistsError(target)
    # 网格和黑点先共同平移、等比缩放再绘制，避免大坐标浮点误差。
    d = np.asarray(depth_points, float)
    if d.ndim != 2 or d.shape[1] != 3 or not np.isfinite(d).all():
        raise ValueError('测深点无效')
    all_points = np.vstack((v, xyz, d))
    origin = (all_points.min(axis=0)+all_points.max(axis=0))*.5
    radius = float(np.max(np.linalg.norm(all_points-origin, axis=1)))
    if radius <= 0:
        raise ValueError('三维范围退化')
    desc = [_describe(view, xyz) for view in views]
    # 从本次重建的几何主轴确定查看方向，只用于显示，不参与拟合或点位计算。
    _,vectors = np.linalg.eigh(np.cov(v.T))
    axes=vectors[:,::-1].T.copy()
    for row in axes[:2]:
        if row[np.argmax(abs(row))]<0:
            row*=-1
    axes[2]=np.cross(axes[0],axes[1])
    if [r['id'] for r in proof] != ids.tolist():
        raise ValueError('点号和回查记录顺序不符')
    model = dict(proof=proof,origin=origin,scale=radius,depth=(d-origin)/radius,primary=axes,ids=[str(i) for i in ids], xyz=xyz, points=(xyz-origin)/radius, views=desc,
                 face_count=len(f), only_envelope=int((q == 0).sum()), full_stereo=int((q == 1).sum()),
                 meta=meta)
    groups, samples, marks=motion
    if samples.shape!=(len(marks),3) or not np.isfinite(samples).all() or not np.isin(marks,[1,2,3]).all():
        raise ValueError("时序测深坐标或状态无效")
    projected=((samples-origin)/radius).astype('<f4')
    if not np.isfinite(projected).all():
        raise ValueError("时序测深坐标超出显示范围")
    model["motionViews"]=groups
    encoded = _json(model)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8', newline='\n') as file:
        file.write(_PAGE)
        file.write('<script type="application/json" id="dataset">' + encoded + '</script>\n')
        _payload(file, 'motionPoints', projected.tobytes())
        _payload(file, 'motionState', marks.astype('u1').tobytes())
        _payload(file, 'positions', ((v-origin)/radius).astype('<f4').tobytes())
        _payload(file, 'faces', f.astype('<u4').tobytes())
        _payload(file, 'confidence', np.rint(q*255).astype('u1').tobytes())
        for i, view in enumerate(views):
            ok, jpeg = cv2.imencode('.jpg', np.asarray(view['image']), [cv2.IMWRITE_JPEG_QUALITY, 94])
            if not ok:
                raise ValueError('无法编码预览图像')
            _payload(file, 'image'+str(i), jpeg)
        file.write(_PROGRAM)
    return target.resolve()


_PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; object-src 'none'; connect-src 'none'">
<title>机体三维重建 · 原片对照</title>
<style>
:root{color-scheme:dark;--ink:#e7edf2;--muted:#9baebb;--base:#0b121a;--panel:#121d28;--edge:#2b3c4d;--teal:#62ddd2;--amber:#ffd08a}
*{box-sizing:border-box}
body{margin:0;background:var(--base);color:var(--ink);font:14px/1.6 "Microsoft YaHei UI","PingFang SC",sans-serif}
button,select{font:inherit;color:inherit;background:#172533;cursor:pointer;border:1px solid #34485a;border-radius:6px;min-height:34px;padding:4px 11px;white-space:nowrap}
button:hover,select:hover{background:#22384a}
button:focus-visible,select:focus-visible{outline:2px solid var(--teal);outline-offset:3px}
button[aria-pressed=true]{color:#abf6ee;background:#163835;border-color:#438b84}
button:disabled,select:disabled{opacity:.45;cursor:default}
header,footer,.toolbar,.line,.legend,.group,.title{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,footer,.toolbar,.legend{justify-content:space-between}
header,footer{padding:15px 22px}
header{border-bottom:1px solid var(--edge)}
.title{gap:16px}
h1,h2,p{margin:0}
h1{font-size:19px;letter-spacing:.04em;font-weight:600}
h2{font-size:15px;font-weight:600}
.summary,#count,output,.coords,td{font-family:Consolas,"Microsoft YaHei UI",monospace;font-variant-numeric:tabular-nums}
.hint,.legend,.summary{color:var(--muted);font-size:12px}
#stage{min-height:100svh;display:grid;grid-template-rows:auto minmax(0,1fr) auto}
main{display:grid;grid-template-columns:minmax(0,1.03fr) minmax(0,1fr);gap:1px;background:var(--edge);border-bottom:1px solid var(--edge)}
section{min-width:0;background:var(--base);display:flex;flex-direction:column}
.toolbar,.legend{padding:12px 18px}
.toolbar{background:var(--panel);border-bottom:1px solid var(--edge);min-height:60px}
.legend{border-top:1px solid var(--edge);min-height:51px}
.group{gap:5px}
select{max-width:min(225px,34vw);text-overflow:ellipsis}
.view{flex:1;position:relative;min-height:390px;overflow:hidden;touch-action:none;cursor:grab}
.view:active{cursor:grabbing}
.view canvas{position:absolute;inset:0;width:100%;height:100%;display:block;pointer-events:none}
#space{background:radial-gradient(ellipse at center,#192b3a 0,#101c28 68%,#0d1822 100%)}
#photo{background:#080f16}
.note,.tip{position:absolute;z-index:1;pointer-events:none;font-size:12px;color:#b6c9d6;background:#0b1620df;border-radius:5px;padding:5px 9px}
.note{top:13px;left:14px}
.tip{bottom:13px;right:14px}
#imageInfo{max-width:90%}
i{display:inline-block;background:#8196a9;border-radius:2px;width:11px;height:11px;vertical-align:middle;margin-right:5px}
.teal{color:var(--teal)}
.amber{color:var(--amber)}
#inspect{min-width:150px}
#metric{color:var(--amber)}
#selected,#metric{font-size:13px;overflow-wrap:anywhere}
dialog{color:var(--ink);background:var(--panel);border:1px solid #395166;border-radius:12px;width:min(640px,93vw);padding:22px;max-height:88svh}
dialog::backdrop{background:#05090db8}
table{width:100%;border-collapse:collapse;margin:14px 0}
th,td{padding:8px 4px;text-align:left;border-bottom:1px solid var(--edge);vertical-align:top;overflow-wrap:anywhere}
th{width:35%;font-weight:400;color:var(--muted)}
dialog p{font-size:13px;margin-top:12px;color:#c1cfdb}
#failure{position:fixed;z-index:9;inset:10px 6% auto;background:#512329;padding:16px;border:1px solid #ff8c8c;border-radius:8px}
@media(max-width:1050px){header,footer,.toolbar,.legend{padding:10px 13px}.toolbar{align-content:center;min-height:92px}.view{min-height:320px}}
@media(max-width:820px){main{grid-template-columns:minmax(0,1fr)}.toolbar{min-height:auto}.view{min-height:min(64svh,520px)}select{max-width:42vw}.title{gap:6px}h1{font-size:17px}}
#proof{color:#92eadb;border-color:#447d75}
#pixels{width:min(960px,95vw)}
#proofGrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(188px,1fr));gap:12px;margin:16px 0}
#proofGrid figure{margin:0;border-radius:8px;border:1px solid var(--edge);padding:11px;background:var(--base)}
#proofGrid figcaption{font-size:13px;margin-bottom:8px}
#proofGrid canvas{width:100%;display:block;position:static;height:auto;max-height:none;object-fit:contain;image-rendering:pixelated}
#proofGrid div{font:12px/1.6 Consolas,monospace;overflow-wrap:anywhere;margin-top:9px;color:#c2d9e6}
#proofText{margin:14px 0;font-variant-numeric:tabular-nums}
#proofGrid .low{color:#ffbd7c}
.motionPanel{border-top:1px solid var(--edge);background:var(--panel);padding:9px 18px;font-size:13px}
.motionPanel .line{gap:6px 8px}.motionPanel label{color:var(--ink);font-weight:600}
.motionPanel select,.motionPanel button{min-height:32px;padding:3px 8px}
.motionPanel output{font-size:12px;color:#bed0dd}
.motionKey{padding-top:6px;font-size:12px;color:#bed0dd}
.motionKey span{display:inline-block;margin-right:10px;white-space:nowrap}
@media(max-width:650px){.motionPanel{padding:9px 13px}.motionPanel select{max-width:43vw}.motionPanel output{max-width:100%}}
</style></head>
<body><div id="stage">
<header><div class="title"><h1>飞机重建 · v6</h1><span id="count" class="summary"></span></div>
<div class="line"><span class="hint">机体系 · 相对尺度</span><button id="details">证据与说明</button></div></header>
<main>
<section><div class="toolbar"><h2>三维视图</h2>
<div class="group"><button id="surface" aria-pressed="true">表面</button><button id="markers" aria-pressed="true">黑点</button>
<select id="direction" aria-label="投影方向"><option value="start">立体</option><option value="front">主平面</option><option value="back">反面</option><option value="side">侧面</option><option value="cam">跟随原片方向</option><option value="xy">XY 平面</option><option value="xz">XZ 平面</option><option value="yz">YZ 平面</option><option value="free" disabled>自由旋转</option></select>
<button id="stereo" aria-pressed="false" title="显示全部多视图测深位置，包括背面">独立测深</button><button id="home">复位</button></div></div>
<div class="view" id="space" aria-label="三维视图，拖动旋转，滚轮缩放">
<canvas id="mesh"></canvas><canvas id="dots"></canvas>
<span class="note">拖动旋转 · 滚轮缩放 · Shift 拖动平移</span><span id="evidence" class="tip"></span>
</div>
<div class="legend"><div class="line"><span><i></i>仅轮廓包络</span><span><i style="background:#47c6ba"></i>多视图纹理支持</span></div><div class="line"><button id="normals" title="查看两组原片独立支持的局部法线" aria-pressed="false">局部法线</button><button id="scope" aria-pressed="false" title="切换全部黑点或只看当前图上有直接观测的点">仅本图实测</button></div></div>
<div class="motionPanel" aria-label="时序测深">
<div class="line"><label for="motionKind">时序测深</label>
<select id="motionKind"><option value="0">隐藏</option><option value="1">■ 通过</option><option value="2">× 矛盾</option><option value="3">○ 未决</option><option value="4">全部状态</option></select>
<select id="motionView" aria-label="测量来源"><option value="-1">全部来源</option></select>
<button id="motionFit" title="保持方向，显示原模型和本组全部测量">看全</button>
<output id="motionCount" aria-live="polite"></output></div>
<div id="motionKey" class="motionKey" hidden><span style="color:#8dd9ff">■ 通过</span>
<span style="color:#ff9488">× 矛盾</span><span style="color:#e2b7ff">○ 未决</span>
<span>含背面，每个符号代表一次测量</span></div>
</div>
</section>
<section><div class="toolbar"><h2>原片对照</h2><div class="group">
<button id="prev" aria-label="前一张">‹</button><select id="frame" aria-label="选择画面"></select><button id="next" aria-label="后一张">›</button>
<button id="fit">适配</button></div></div>
<div class="view" id="photo" aria-label="原尺寸图像预览，拖动平移，滚轮缩放"><canvas id="preview"></canvas>
<span class="note" id="imageInfo"></span><span class="tip" id="zoom"></span></div>
<div class="legend"><div class="group" id="modes"><button data-mode="both" aria-pressed="true">对照</button><button data-mode="pred" class="teal">○ 预测</button><button data-mode="obs" class="amber">＋ 观测</button><button data-mode="raw">原片</button></div>
<span>等尺寸灰度 JPEG 94 有损预览</span></div></section>
</main>
<footer><div class="line"><label for="inspect">黑点身份</label><select id="inspect"></select><button id="proof" disabled>查看原始像素</button><output id="selected"></output></div>
<output id="metric" aria-live="polite"></output></footer></div>
<dialog id="info"><div class="line" style="justify-content:space-between"><h2>重建证据</h2><button id="close">关闭</button></div>
<table><tbody id="summary"></tbody></table>
<p>三维位置和长度使用相对单位。方向标取自同一重建机体系，不指定哪根轴指向机头。</p>
<p>局部法线来自两组不同时间的原片。蓝色短线从第一组单独测得的局部位置沿法线画出，长度只为显示方向。未通过两组核对的点不显示法线，保留原三维坐标。</p>
<p>时序测深用同机前后各一个时刻估计纹理点深度，再用两个更远时刻复核。蓝方块表示复核通过，红叉表示与观测矛盾，紫圈表示缺少可用的复核观测。点位都沿用本次建图的位姿，不能算作留出试验。没有符号的位置缺少这项测量。同一点可能在数帧中重复出现，来源选择与右侧画面相互独立。</p>
<p>金色小点是多视图独立测深的空间位置。测深点与黑点都透视显示，包含背面。青色深浅表示一个三角面中获得三视图纹理支持的顶点比例。黑点按多机重复观测和身份冲突单独判定。灰色面只表示轮廓交集的外包络，无法据此确认背面、凹陷或被遮挡处的真实形状。</p>
<p>主平面由三维网格的分布自动确定。跟随原片方向时，左边采用同一方向的正交视图，右边保留相机透视和畸变。</p>
<p>对照模式只显示该画面有实测位置的点。切换到预测可查看所有落在图内的位置。观测缺失时不会补点。预测是所选相机对重建点的投影，可能受到遮挡。像素中心从左上角 (0, 0) 起算，向右和向下为正。图像压缩不参与坐标或误差计算。</p>
<p>单击两侧的点可以联动选择，单击空白处取消选择。双击任一视图复位。页面内嵌全部显示数据，不需要联网。</p>
</dialog>
<dialog id="pixels"><div class="line" style="justify-content:space-between"><h2 id="proofTitle">黑点原始像素</h2>
<div class="group"><button id="annotate" aria-pressed="true">显示标记</button><button id="proofClose">关闭</button></div></div>
<div id="proofText"></div>
<div id="proofGrid"></div>
<div class="line"><span class="teal">○ 预测位置</span><span class="amber">＋ 检测位置</span></div>
<p>每个有观测的机位各取一张原始图像的局部，像素以无损 PNG 存储。机位间可以来自不同帧。选择依据是能同时展示多少个点，未按误差挑选。缺少观测的相机不做补图。</p></dialog>
<div id="failure" hidden role="alert"></div>
'''

_PROGRAM = r'''<script>
'use strict';
const $=id=>document.getElementById(id);
function failure(message){$('failure').textContent=String(message);$('failure').hidden=false;}
window.addEventListener('error',e=>failure(e.message));
window.addEventListener('unhandledrejection',e=>failure(e.reason));
const model=JSON.parse($('dataset').textContent);
const {ids,xyz,points,views}=model;
const number=x=>x.toLocaleString('zh-CN');
const fmt=x=>Number(x.toPrecision(6)).toString();
const have=p=>Array.isArray(p)&&Number.isFinite(p[0])&&Number.isFinite(p[1]);
const inFrame=(p,f)=>have(p)&&p[0]>=-.5&&p[1]>=-.5&&p[0]<f.w-.5&&p[1]<f.h-.5;
function addRow(k,v){
 const row=document.createElement('tr'),key=document.createElement('th'),value=document.createElement('td');
 key.textContent=k;
 value.textContent=v===null?'缺少数据':typeof v==='object'?JSON.stringify(v):String(v);
 row.append(key,value);$('summary').append(row);
}
$('count').textContent=number(ids.length)+' 个多机复测无冲突的黑点  ·  '+number(model.face_count)+' 个三角面  ·  '+views.length+' 幅画面';
$('evidence').textContent=model.only_envelope===model.face_count?'没有三视图纹理证据':'灰色部分缺少纹理深度证据';
addRow('仅轮廓包络',number(model.only_envelope)+' 面');
addRow('部分顶点有纹理证据',number(model.face_count-model.only_envelope-model.full_stereo)+' 面');
addRow('全部顶点有纹理证据',number(model.full_stereo)+' 面');
for(const [key,value] of Object.entries(model.meta))addRow(key,value);
$('details').onclick=()=>$('info').showModal();
$('close').onclick=()=>$('info').close();
$('inspect').add(new Option(ids.length?'全部黑点':'没有可用黑点','-1'));
ids.forEach((id,i)=>$('inspect').add(new Option('#'+id,String(i))));
$('inspect').disabled=!ids.length;
views.forEach((v,i)=>$('frame').add(new Option((i+1)+' / '+views.length+'  '+v.name,String(i))));
let observedOnly=false,normalOn=false;
let frame=0,selected=-1,image=null,mode='both',meshOn=true,dotsOn=true,depthOn=false;
let markerHits=[],photoHits=[];

function decode(key,Type){
 const elem=$(key),raw=atob(elem.textContent),bytes=new Uint8Array(raw.length);
 for(let i=0;i<bytes.length;i++)bytes[i]=raw.charCodeAt(i);
 elem.textContent='';
 return new Type(bytes.buffer);
}
// 网格和黑点覆盖层共同使用同一旋转矩阵、同一中心及同一像素比例。
// 使用原始三角面做正交投影和逐像素深度比较，不简化网格。
function createMesh(){
 const canvas=$('mesh'),context=canvas.getContext('2d');
 const vertices=decode('positions',Float32Array),faces=decode('faces',Uint32Array),conf=decode('confidence',Uint8Array);
 const screen=new Float64Array(vertices.length);
 let imageData=null,depth=null,previous=null;
 return (w,h,k,state)=>{
  const W=canvas.width,H=canvas.height,r=state.r;
  const key=[W,H,w,h,k,state.x,state.y,r[0],r[1],r[2],meshOn];
  if(previous&&key.every((v,j)=>v===previous[j]))return;
  previous=key;
  if(!meshOn){context.clearRect(0,0,W,H);return;}
  if(!imageData||imageData.width!==W||imageData.height!==H){
   imageData=context.createImageData(W,H);depth=new Float64Array(W*H);
  }
  const rgba=imageData.data;rgba.fill(0);depth.fill(-Infinity);
  const kx=k*W/w,ky=k*H/h,ox=W/2+state.x*W/w,oy=H/2+state.y*H/h;
  const [rx,ry,rz]=r;
  for(let j=0;j<vertices.length;j+=3){
   const x=vertices[j],y=vertices[j+1],z=vertices[j+2];
   screen[j]=ox+kx*(rx[0]*x+rx[1]*y+rx[2]*z);
   screen[j+1]=oy-ky*(ry[0]*x+ry[1]*y+ry[2]*z);
   screen[j+2]=rz[0]*x+rz[1]*y+rz[2]*z;
  }
  for(let j=0;j<faces.length;j+=3){
   const a=3*faces[j],b=3*faces[j+1],c=3*faces[j+2];
   const x=screen[a],y=screen[a+1],z=screen[a+2];
   const x1=screen[b],y1=screen[b+1],x2=screen[c],y2=screen[c+1];
   const left=Math.max(0,Math.ceil(Math.min(x,x1,x2)-.5)),right=Math.min(W-1,Math.floor(Math.max(x,x1,x2)-.5));
   const top=Math.max(0,Math.ceil(Math.min(y,y1,y2)-.5)),bottom=Math.min(H-1,Math.floor(Math.max(y,y1,y2)-.5));
   if(left>right||top>bottom)continue;
   const ax=x1-x,ay=y1-y,az=screen[b+2]-z,bx=x2-x,by=y2-y,bz=screen[c+2]-z;
   const det=ax*by-ay*bx;
   if(det===0)continue;
   const ux=by/det,uy=-bx/det,vx=-ay/det,vy=ax/det;
   const nx=(az*by-ay*bz)/ky,ny=(az*bx-ax*bz)/kx,nz=-det/(kx*ky);
   const norm=Math.sqrt(nx*nx+ny*ny+nz*nz),side=nz<0?-1:1;
   const light=.53+(.30*Math.abs(nz)+.24*Math.max(0,side*(-.4*nx+.6*ny+.69*nz)))/norm;
   const score=conf[j/3]/255,red=(130-66*score)*light,green=(150+72*score)*light,blue=(171+31*score)*light;
   for(let row=top;row<=bottom;row++){
    const dy=row+.5-y,line=row*W;
    for(let col=left;col<=right;col++){
     const dx=col+.5-x,u=ux*dx+uy*dy,v=vx*dx+vy*dy;
     if(u<0||v<0||u+v>1)continue;
     const at=line+col,q=z+u*az+v*bz;
     if(q<=depth[at])continue;
     depth[at]=q;
     const index=at*4;
     rgba[index]=red;rgba[index+1]=green;rgba[index+2]=blue;rgba[index+3]=255;
    }
   }
  }
  context.putImageData(imageData,0,0);
 };
}
const renderMesh=createMesh();
const space=$('space'),photo=$('photo'),dotCtx=$('dots').getContext('2d'),photoCtx=$('preview').getContext('2d');
const modelView={z:1,x:0,y:0,r:null},photoView={z:1,x:0,y:0};
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
function rotate(dx,dy){
 const r=modelView.r;
 function spin(a,b,theta){
  const c=Math.cos(theta),s=Math.sin(theta),u=r[a],v=r[b];
  r[a]=u.map((x,i)=>x*c+v[i]*s);
  r[b]=v.map((x,i)=>x*c-u[i]*s);
 }
 spin(0,2,dx);spin(2,1,dy);
}
function reset3d(key='start'){
 const [u,v,n]=model.primary,neg=a=>a.map(x=>-x);
 const axes={start:[u,v,n],front:[u,v,n],back:[u,neg(v),neg(n)],side:[u,n,neg(v)],cam:views[frame].camera_axes,xy:[[1,0,0],[0,1,0],[0,0,1]],xz:[[1,0,0],[0,0,1],[0,-1,0]],yz:[[0,1,0],[0,0,1],[1,0,0]]};
 Object.assign(modelView,{x:0,y:0,z:1,r:axes[key].map(a=>a.slice())});
 if(key==='start')rotate(-.32,.65);
 $('direction').value=key;requestDraw();
}
function resetPhoto(){Object.assign(photoView,{x:0,y:0,z:1});requestDraw();}
function sizeCanvas(el,w,h,ctx){
 const d=window.devicePixelRatio;
 const a=Math.round(w*d),b=Math.round(h*d);
 if(el.width!==a||el.height!==b){el.width=a;el.height=b;}
 if(ctx){ctx.setTransform(a/w,0,0,b/h,0,0);ctx.clearRect(0,0,w,h);}
}
function ring(ctx,x,y,r,color,thick,fill){
 ctx.lineWidth=thick;ctx.strokeStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);
 if(fill){ctx.fillStyle=fill;ctx.fill();}ctx.stroke();
}
function tag(ctx,x,y,label,w,h){
 ctx.font='bold 12px Consolas,monospace';const tw=ctx.measureText(label).width;
 const a=Math.min(w-tw-13,Math.max(4,x+11)),b=Math.max(4,Math.min(h-24,y-23));
 ctx.fillStyle='#12202bee';ctx.fillRect(a,b,tw+10,21);ctx.fillStyle='#ffe1ab';ctx.fillText(label,a+5,b+15);
}
const temporalLayer=(()=>{
// 单机时序测深点不参与网格绘制和黑点命中测试。独立选择来源，不改变右侧原片。
const motionKind=$('motionKind'),motionView=$('motionView'),motionFit=$('motionFit');
const samples=decode('motionPoints',Float32Array),flags=decode('motionState',Uint8Array);
const symbols=['','#8dd9ff','#ff9488','#e2b7ff'],counts=[0,0,0,0];
let first=0,stop=0,kind=0,activeCount=0,bound=1;
if(samples.length!==3*flags.length)throw Error('时序测深位置和状态数不同');
for(const state of flags){
 if(state<1||state>3)throw Error('时序测深状态无效');
 counts[state]++;
}
let cursor=0;
model.motionViews.forEach((v,i)=>{
 if(v.start!==cursor||v.stop<=v.start||v.stop>flags.length)throw Error('时序视图下标异常');
 motionView.add(new Option(v.name+' · 第 '+v.frame+' 帧',String(i)));
 cursor=v.stop;
});
if(cursor!==flags.length)throw Error('时序点分组不全');
for(const [label,n] of [['通过',1],['矛盾',2],['未决',3]]){
 addRow('时序测深 · '+label,number(counts[n])+' 次');
 motionKind.options[n].disabled=counts[n]===0;
}
motionKind.disabled=!flags.length;
motionView.disabled=true;
motionFit.disabled=true;
$('motionCount').textContent=flags.length?'共 '+number(flags.length)+' 次':'没有可定位的观测';
function selectMotion(){
 kind=Number(motionKind.value);
 const choice=Number(motionView.value),source=choice<0?{start:0,stop:flags.length}:model.motionViews[choice];
 first=source.start;stop=source.stop;bound=1;activeCount=0;
 if(kind){
  for(let i=first;i<stop;++i){
   if(kind!==4&&flags[i]!==kind)continue;
   bound=Math.max(bound,Math.hypot(samples[3*i],samples[3*i+1],samples[3*i+2]));
   activeCount++;
  }
 }
 motionView.disabled=!kind;
 motionFit.disabled=!activeCount;
 $('motionKey').hidden=!kind;
 if(!kind)$('motionCount').textContent='共 '+number(flags.length)+' 次';
 requestDraw();
}
motionKind.onchange=selectMotion;
motionView.onchange=selectMotion;
motionFit.onclick=()=>{
 Object.assign(modelView,{x:0,y:0,z:1/bound});
 requestDraw();
};
function drawMotion(c,w,h,k,m){
 if(!kind)return;
 const rx=m.r[0],ry=m.r[1];
 let shown=0;
 c.save();c.lineWidth=1.45;
 // 先画未决，最后画矛盾。重叠的状态可以单独查看。
 for(const s of [3,1,2]){
  if(kind!==4&&kind!==s)continue;
  c.strokeStyle=symbols[s];c.fillStyle=symbols[s];c.beginPath();
  for(let i=first;i<stop;++i){
   if(flags[i]!==s)continue;
   const a=samples[3*i],b=samples[3*i+1],d=samples[3*i+2];
   const x=w*.5+m.x+k*(rx[0]*a+rx[1]*b+rx[2]*d);
   const y=h*.5+m.y-k*(ry[0]*a+ry[1]*b+ry[2]*d);
   if(x<0||y<0||x>=w||y>=h)continue;
   shown++;
   if(s===1){c.fillRect(x-1.6,y-1.6,3.2,3.2);}
   else if(s===2){
    c.moveTo(x-3,y-3);c.lineTo(x+3,y+3);
    c.moveTo(x-3,y+3);c.lineTo(x+3,y-3);
   }else{c.moveTo(x+2.5,y);c.arc(x,y,2.5,0,2*Math.PI);}
  }
  if(s!==1)c.stroke();
 }
 c.restore();
 const value=activeCount?'画内 '+number(shown)+' / '+number(activeCount)+' 次':'本来源没有该状态的测量';
 if($('motionCount').textContent!==value)$('motionCount').textContent=value;
}

return {draw:drawMotion};
})();
function draw3d(){
 const w=space.clientWidth,h=space.clientHeight;
 if(!w||!h)return;
 const m=modelView,k=.425*Math.min(w,h)*m.z,c=dotCtx;
 sizeCanvas($('mesh'),w,h);sizeCanvas($('dots'),w,h,c);
 renderMesh(w,h,k,m);
 markerHits=[];
 if(depthOn){
  c.fillStyle='#ffbe56';
  const size=Math.max(1.6,Math.min(4,k*.007));
  for(const p of model.depth){
   const x=w/2+m.x+k*dot(m.r[0],p),y=h/2+m.y-k*dot(m.r[1],p);
   c.fillRect(x-size/2,y-size/2,size,size);
  }
 }
 temporalLayer.draw(c,w,h,k,m);
 if(dotsOn){
  points.forEach((p,i)=>{
   if(observedOnly&&!have(views[frame].obs[i]))return;
   const x=w/2+m.x+k*dot(m.r[0],p),y=h/2+m.y-k*dot(m.r[1],p);
   if(x>=-9&&x<=w+9&&y>=-9&&y<=h+9)markerHits.push([x,y,i,dot(m.r[2],p)]);
  });
  if(normalOn){
   for(const [x,y,i] of markerHits){
    const m0=model.proof[i].local;
    if(!m0.verified)continue;
    const v=m0.center.map((x,j)=>(x-model.origin[j])/model.scale);
    const a=w/2+m.x+k*dot(m.r[0],v),b=h/2+m.y-k*dot(m.r[1],v);
    const len=selected===i?28:15;
    const u=a+len*dot(m.r[0],m0.normal),s=b-len*dot(m.r[1],m0.normal);
    c.strokeStyle=selected===i?'#fdf3a0':'#77caff';c.lineWidth=selected===i?2.4:1.65;
    c.beginPath();c.moveTo(a,b);c.lineTo(u,s);c.stroke();ring(c,u,s,1.7,c.strokeStyle,1,c.strokeStyle);
   }
  }
  markerHits.sort((a,b)=>a[3]-b[3]);
  const radius=Math.min(5,Math.max(1.8,k*.011));
  for(const [x,y,i] of markerHits)ring(c,x,y,radius,'#eaf8ff',1.05,'#060b11');
  for(const [x,y,i] of markerHits)if(i===selected){
   ring(c,x,y,8,'#ffca78',2.5);tag(c,x,y,'#'+ids[i],w,h);
  }
 }
 c.font='bold 12px Consolas,monospace';
 for(let i=0;i<3;i++){
  const x=m.r[0][i],y=-m.r[1][i],z=m.r[2][i],a=62,b=h-60;
  const color=['#ff8f83','#88dfa7','#7abaff'][i];
  c.fillStyle=c.strokeStyle=color;c.lineWidth=2;
  if(Math.hypot(x,y)<.08){
   ring(c,a,b,5,color,1.6,z>0?color:null);
   if(z<0){c.beginPath();c.moveTo(a-3,b-3);c.lineTo(a+3,b+3);c.stroke();}
   c.fillText('XYZ'[i],a-15,b-8);
  }else{
   c.beginPath();c.moveTo(a,b);c.lineTo(a+36*x,b+36*y);c.stroke();
   ring(c,a+36*x,b+36*y,2.3,color,1,color);
   c.fillText('XYZ'[i],a+46*x-3,b+46*y+4);
  }
 }
}
function imageTransform(){
 const f=views[frame],w=photo.clientWidth,h=photo.clientHeight;
 const k=Math.min(w/f.w,h/f.h)*photoView.z;
 const x=(w-k*f.w)/2+photoView.x,y=(h-k*f.h)/2+photoView.y;
 // 整数坐标表示像素中心，画布中图像边界在 -0.5 和尺寸减 0.5 处。
 return {w,h,k,x,y,xy:p=>[x+(p[0]+.5)*k,y+(p[1]+.5)*k]};
}
function drawPhoto(){
 const c=photoCtx,f=views[frame],{w,h,k,x,y,xy}=imageTransform();
 if(!w||!h)return;
 sizeCanvas($('preview'),w,h,c);photoHits=[];
 $('zoom').textContent=(k*100).toFixed(1)+'% · 滚轮缩放 · 拖动平移';
 if(!image)return;
 c.imageSmoothingEnabled=k<1;c.imageSmoothingQuality='high';
 c.drawImage(image,x,y,k*f.w,k*f.h);
 if(mode==='raw')return;
 c.save();c.beginPath();c.rect(x,y,k*f.w,k*f.h);c.clip();
 function mark(i){
  const a=f.pred[i],b=f.obs[i],pred=mode!=='obs'&&inFrame(a,f),obs=mode!=='pred'&&inFrame(b,f);
  if((!pred&&!obs)||(mode==='both'&&!obs&&selected!==i))return;
  c.globalAlpha=selected<0||selected===i?1:.42;
  if(pred&&obs){
   const [x1,y1]=xy(a),[x2,y2]=xy(b);
   c.beginPath();c.moveTo(x1,y1);c.lineTo(x2,y2);c.strokeStyle='#ff7369';c.lineWidth=1.7;c.stroke();
  }
  if(pred){
   const [u,v]=xy(a);photoHits.push([u,v,i]);
   const size=Math.max(3,Math.min(7,8*k));ring(c,u,v,size,'#071921',2.8);ring(c,u,v,size,'#57f9ee',1.3);
  }
  if(obs){
   const [u,v]=xy(b);photoHits.push([u,v,i]);
   c.beginPath();c.moveTo(u-5,v);c.lineTo(u+5,v);c.moveTo(u,v-5);c.lineTo(u,v+5);
   c.strokeStyle='#321e0d';c.lineWidth=4;c.stroke();c.strokeStyle='#ffcc73';c.lineWidth=2;c.stroke();
  }
  if(selected===i){
   const [u,v]=xy(obs?b:a);ring(c,u,v,11,'#fff',1.5);tag(c,u,v,'#'+ids[i],w,h);
  }
 }
 ids.forEach((_,i)=>{if(i!==selected)mark(i);});
 if(selected>=0)mark(selected);
 c.restore();
}
let annotations=true;
function showProof(){
 if(selected<0)return;
 const proof=model.proof[selected],box=$('proofGrid');
 $('proofTitle').textContent='黑点 #'+proof.id+' 的各机位观测';
 $('proofText').textContent=proof.cameras+' 台相机  ·  '+number(proof.times)+' 个时刻  ·  '+number(proof.count)+' 次观测  ·  误差中位数 '+proof.median.toFixed(3)+' px  ·  最大误差 '+proof.maximum.toFixed(2)+' px';
 $('proofText').textContent+=proof.local.verified?'　局部纹理通过两组核对，法向 ('+proof.local.normal.map(a=>a.toFixed(3)).join(', ')+')，局部中心偏差 '+proof.local.offset.toFixed(6)+' 相对单位':'　局部纹理证据不足，法向未知';
 box.replaceChildren();
 for(const p of proof.patches){
  const fig=document.createElement('figure'),title=document.createElement('figcaption'),pic=document.createElement('canvas'),info=document.createElement('div');
  title.textContent=p.camera+' · 帧 '+p.frame;
  const fmt2=n=>n.toFixed(2);
  info.textContent='u '+fmt2(p.uv[0]+p.u0)+'  v '+fmt2(p.uv[1]+p.v0)+'  ·  '+p.error.toFixed(3)+' px';
  pic.width=p.w*4;pic.height=p.h*4;pic.title=p.file;
  fig.append(title,pic,info);box.append(fig);
  const img=new Image();
  img.onload=()=>{
   if(img.naturalWidth!==p.w||img.naturalHeight!==p.h)throw Error('局部图尺寸不符');
   const c=pic.getContext('2d');
   c.imageSmoothingEnabled=false;
   c.drawImage(img,0,0,pic.width,pic.height);
   if(!annotations)return;
   let [x,y]=p.pred.map(a=>(a+.5)*4);
   ring(c,x,y,13,'#112431',5);ring(c,x,y,13,'#4ff2e1',2.5);
   [x,y]=p.uv.map(a=>(a+.5)*4);
   c.beginPath();c.moveTo(x-10,y);c.lineTo(x+10,y);c.moveTo(x,y-10);c.lineTo(x,y+10);
   c.strokeStyle='#482600';c.lineWidth=5;c.stroke();c.strokeStyle='#ffcc6e';c.lineWidth=2.5;c.stroke();
  };
  img.onerror=()=>failure('无法还原局部原始像素');
  img.src='data:image/png;base64,'+p.png;
 }
}
const supportedNormals=model.proof.filter(item=>item.local.verified).length;
$('normals').textContent='局部法线 '+supportedNormals;
$('normals').disabled=supportedNormals===0;
$('normals').onclick=()=>{normalOn=!normalOn;$('normals').setAttribute('aria-pressed',String(normalOn));requestDraw();};
$('scope').onclick=()=>{observedOnly=!observedOnly;$('scope').setAttribute('aria-pressed',String(observedOnly));requestDraw();};
$('proof').onclick=()=>{showProof();$('pixels').showModal();};
$('proofClose').onclick=()=>$('pixels').close();
$('annotate').onclick=()=>{annotations=!annotations;$('annotate').setAttribute('aria-pressed',String(annotations));showProof();};
function readout(){
 $('proof').disabled=selected<0;
 const f=views[frame];
 $('imageInfo').textContent=f.w+' × '+f.h+' 像素 · '+f.valid+' 组可对照';
 if(selected<0){
  $('selected').textContent=ids.length?'单击黑点查看三维位置':'没有已定位身份';
  $('metric').textContent=f.median===null?'没有成对观测':'本图重投影误差中位数 '+f.median.toFixed(3)+' px';
  return;
 }
 $('selected').textContent='XYZ  ('+xyz[selected].map(fmt).join(', ')+')';
 const a=f.pred[selected],b=f.obs[selected];
 const notes=[model.proof[selected].local.verified?'局部法向已测':'局部法向未知',model.proof[selected].near_envelope?'靠近轮廓外壳':'未获外壳支持'];
 if(!have(a))notes.push('相机后方或深度无效');
 else if(!inFrame(a,f))notes.push('预测在图外');
 if(!have(b))notes.push('缺少观测');
 else if(!inFrame(b,f))notes.push('观测在图外');
 if(have(a)&&have(b)){
  const dx=a[0]-b[0],dy=a[1]-b[1];
  notes.push('预测减观测 ('+dx.toFixed(2)+', '+dy.toFixed(2)+') px');
  notes.push('误差 '+Math.hypot(dx,dy).toFixed(3)+' px');
 }
 $('metric').textContent=notes.join(' · ');
}
let scheduled=false;
function requestDraw(){
 if(scheduled)return;
 scheduled=true;
 requestAnimationFrame(()=>{scheduled=false;draw3d();drawPhoto();readout();});
}
function loadFrame(index){
 frame=index;image=null;if($('direction').value==='cam')reset3d('cam');$('frame').value=String(index);$('frame').title=views[index].name;
 $('prev').disabled=frame===0;$('next').disabled=frame===views.length-1;
 resetPhoto();
 const next=new Image();
 next.onload=()=>{
  if(frame!==index)return;
  if(next.naturalWidth!==views[index].w||next.naturalHeight!==views[index].h)throw Error('预览尺寸与投影坐标不对应');
  image=next;requestDraw();
 };
 next.onerror=()=>failure('无法解码画面 '+views[index].name);
 next.src='data:image/jpeg;base64,'+$('image'+index).textContent;
}
function choose(i){
 selected=i;$('proof').disabled=i<0;$('inspect').value=String(i);
 if(i>=0){
  const f=views[frame],t=imageTransform();
  const target=inFrame(f.obs[i],f)?f.obs[i]:f.pred[i];
  if(inFrame(target,f)){
   const [u,v]=t.xy(target);
   if(u<0||v<0||u>t.w||v>t.h){photoView.x+=t.w/2-u;photoView.y+=t.h/2-v;}
  }
 }
 requestDraw();
}
function interact(elem,state,is3d){
 let drag=null;
 const pos=e=>{const b=elem.getBoundingClientRect();return [e.clientX-b.left,e.clientY-b.top];};
 elem.addEventListener('contextmenu',e=>e.preventDefault());
 elem.addEventListener('pointerdown',e=>{
  if(drag)return;
  elem.setPointerCapture(e.pointerId);
  const [x,y]=pos(e);
  drag={id:e.pointerId,x,y,x0:x,y0:y,pan:!is3d||e.shiftKey||e.button!==0,button:e.button,moved:false};
 });
 elem.addEventListener('pointermove',e=>{
  if(!drag||drag.id!==e.pointerId)return;
  const [x,y]=pos(e);
  if(!drag.moved&&Math.hypot(x-drag.x0,y-drag.y0)<3)return;
  drag.moved=true;
  const dx=x-drag.x,dy=y-drag.y;drag.x=x;drag.y=y;
  if(drag.pan){state.x+=dx;state.y+=dy;}
  else{rotate(dx*.008,dy*.008);$('direction').value='free';}
  requestDraw();
 });
 elem.addEventListener('pointerup',e=>{
  if(!drag||drag.id!==e.pointerId)return;
  const [x,y]=pos(e);
  if(!drag.moved&&drag.button===0){
   let dist=13,id=-1;
   for(const [u,v,i] of (is3d?markerHits:photoHits)){
    const d=Math.hypot(x-u,y-v);
    if(d<=dist){dist=d;id=i;}
   }
   choose(id);
  }
  drag=null;
 });
 elem.addEventListener('lostpointercapture',()=>{drag=null;});
 elem.addEventListener('wheel',e=>{
  e.preventDefault();
  const [u,v]=pos(e),delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?elem.clientHeight:1);
  const z=Math.max(Math.min(.1,state.z),Math.min(128,state.z*Math.exp(-.0014*delta))),factor=z/state.z;
  state.x+=(u-elem.clientWidth/2-state.x)*(1-factor);
  state.y+=(v-elem.clientHeight/2-state.y)*(1-factor);
  state.z=z;requestDraw();
 },{passive:false});
 elem.addEventListener('dblclick',()=>is3d?reset3d():resetPhoto());
}
interact(space,modelView,true);interact(photo,photoView,false);
$('frame').onchange=e=>loadFrame(Number(e.target.value));
$('prev').onclick=()=>loadFrame(frame-1);
$('next').onclick=()=>loadFrame(frame+1);
$('inspect').onchange=e=>choose(Number(e.target.value));
$('direction').onchange=e=>reset3d(e.target.value);
$('home').onclick=()=>reset3d();$('fit').onclick=resetPhoto;
$('surface').onclick=()=>{meshOn=!meshOn;$('surface').setAttribute('aria-pressed',String(meshOn));requestDraw();};
$('stereo').disabled=model.depth.length===0;
$('stereo').onclick=()=>{depthOn=!depthOn;$('stereo').setAttribute('aria-pressed',String(depthOn));requestDraw();};
$('markers').onclick=()=>{dotsOn=!dotsOn;$('markers').setAttribute('aria-pressed',String(dotsOn));requestDraw();};
const modes=$('modes').querySelectorAll('button');
for(const button of modes)button.onclick=()=>{
 mode=button.dataset.mode;
 for(const b of modes)b.setAttribute('aria-pressed',String(b===button));
 requestDraw();
};
const observer=new ResizeObserver(requestDraw);
observer.observe(space);observer.observe(photo);
window.addEventListener('resize',requestDraw);
reset3d();loadFrame(0);
</script></body></html>
'''
