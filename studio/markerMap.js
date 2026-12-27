// 两面图使用机体坐标，不依赖当前关键帧或相机。着色、遮挡和拾取都使用当前网格。
import * as T from 'three'
import {V,fmt} from './project.js'
import {physicalMaterial} from './optics.js'
import {$,button as btn,escape as esc} from './widgets.js'
import {dialog,guarded} from './dialog.js'

const pairs={
  vertical:{labels:['机背','机腹'],axis:[0,0,1],up:[1,0,0]},
  lateral:{labels:['左侧','右侧'],axis:[0,1,0],up:[0,0,1]},
  axial:{labels:['机头','机尾'],axis:[1,0,0],up:[0,0,1]}
}
function draw(body,direction,up,node){
  const {surface,renderer:r,report}=body,bb=surface.mesh.bb
  const right=up.clone().cross(direction)
  const length=axis=>Math.abs(axis.dot(V(bb.size)))
  const w=1220,h=1000,a=Math.max(length(right),length(up)*w/h)*.55,b=a*h/w
  const center=V(bb.center)
  const cam=new T.OrthographicCamera(-a,a,b,-b,.1*surface.span,4*surface.span)
  cam.position.copy(center).addScaledVector(direction,2*surface.span)
  cam.up.copy(up);cam.lookAt(center);cam.updateMatrixWorld()
  const world=new T.Scene(),mat=physicalMaterial()
  mat.uniforms.sun.value.copy(direction).addScaledVector(up,.4).addScaledVector(right,-.35).normalize()
  mat.uniforms.ambient.value=.68;mat.uniforms.body.value=.858
  const dots=new T.Mesh(body.dots.geometry,body.dots.material)
  dots.renderOrder=2
  world.add(new T.Mesh(surface.geo,mat),dots)
  const frame=new T.WebGLRenderTarget(w,h,{samples:Math.min(r.capabilities.maxSamples,4)})
  const bg=r.getClearColor(new T.Color()),alpha=r.getClearAlpha(),prev=r.getRenderTarget()
  const pixels=new Uint8Array(w*h*4),canvas=$('canvas',node)
  try{
    r.setRenderTarget(frame);r.setClearColor(new T.Color(.964,.976,.992),1)
    r.render(world,cam)
    r.readRenderTargetPixels(frame,0,0,w,h,pixels)
  }finally{
    r.setRenderTarget(prev);r.setClearColor(bg,alpha);frame.dispose();mat.dispose()
  }
  canvas.width=w;canvas.height=h
  const data=new Uint8ClampedArray(pixels.length),stride=w*4
  for(let y=0;y<h;y++)data.set(pixels.subarray(y*stride,(y+1)*stride),(h-1-y)*stride)
  canvas.getContext('2d').putImageData(new ImageData(data,w,h),0,0)
  const visible=new Map()
  for(const patch of report.patches){
    if(surface.exposed(patch.center,direction))visible.set(patch.m.id,patch.center.clone().project(cam))
  }
  $('b',node).textContent=visible.size+' 个中心可见'
  return {
    visible,
    pick(e){
      const box=canvas.getBoundingClientRect(),q=new T.Vector2(2*(e.clientX-box.left)/box.width-1,1-2*(e.clientY-box.top)/box.height)
      const caster=new T.Raycaster()
      caster.setFromCamera(q,cam)
      const hit=surface.hit(caster.ray)
      if(!hit)return null
      const p=surface.point(hit)
      return report.patches.find(m=>m.faces.has(hit.face)&&m.center.distanceTo(p)<=m.r)
    },
    focus(id){
      const pos=visible.get(id),ring=$('i',node)
      ring.hidden=!pos
      if(!pos)return
      ring.style.left=(pos.x+1)*50+'%'
      ring.style.top=(1-pos.y)*50+'%'
    }
  }
}

export function markerMap(ui,mode='vertical'){
  ui.timeline.stop()
  const pair=pairs[mode],items=ui.v.report.patches
  const selected=$('#mapPick')?.value??ui.selected??''
  const headings=pair.labels.map(n=>'<div><header>'+n+'<b></b></header><div class="mapBody"><canvas aria-label="'+n+'正投影"></canvas><i hidden></i></div></div>').join('')
  const buttons=Object.entries(pairs).map(([k,v])=>btn('map:'+k,v.labels.join(' / '),null,k===mode?'soft':'line')).join('')
  const options=items.map(a=>'<option value="'+esc(a.m.id)+'">'+esc(a.m.id)+'</option>').join('')
  dialog('机体标记图','<div class="mapBar">'+buttons+'<span>点号</span><select id="mapPick"><option value="">全部</option>'+options+'</select></div>'+
    '<div id="markViews">'+headings+'</div><div id="mapDetail"></div>',
    btn('marklist','坐标清单','list','line')+'<div class="push"></div>'+
    btn('mapEdit','定位到整机','focus','line','disabled')+btn('close','完成',null,'primary'),'mapWindow')
  const select=$('#mapPick'),edit=$('[data-action="mapEdit"]')
  const nodes=Array.from($('#markViews').children)
  const views=nodes.map((node,i)=>draw(ui.v,V(pair.axis).multiplyScalar(i?-1:1),V(pair.up),node))
  function focus(value){
    select.value=value
    const patch=items.find(p=>p.m.id===value)
    edit.disabled=!patch
    edit.dataset.action=patch?'inspect:'+value:'mapEdit'
    for(const view of views)view.focus(value)
    let detail=items.length+' 个标记。单击图中的圆点或选择点号，蓝圈只显示在中心可见的一面。'
    if(patch){
      const faces=views.flatMap((q,i)=>q.visible.has(value)?[pair.labels[i]]:[])
      const xyz=patch.center.toArray().map((x,i)=>'XYZ'[i]+' '+fmt(x*1000,3)).join('　')
      detail=value+'　'+xyz+' mm　·　'+(faces.length?'中心可见于'+faces.join('和'):'两面均看不到中心')+
        (ui.v.report.issues.has(value)?'　·　'+ui.v.report.issues.get(value).join('，'):'')
    }
    $('#mapDetail').textContent=detail
  }
  select.onchange=()=>focus(select.value)
  nodes.forEach((node,i)=>{$('canvas',node).onclick=guarded(e=>focus(views[i].pick(e)?.m.id||''))})
  focus(selected)
}
