// 不依赖网络。三维视图直接读桌面工程，四路画面共用一条视频时间轴。
import * as T from 'three'
import {TrackballControls} from 'three/examples/jsm/controls/TrackballControls.js'
import {unpack,bodyMesh,angles,poseAt,V,need} from './project.js'
import {perturb,difference,active} from './disturbance.js'
import {PreviewLamp} from './lighting.js'
import {trialControls,trialGrain,comparison} from './flight-trial.js'
import {Surface,audit} from './surface.js'
import {markGeometry,physicalMaterial} from './optics.js'

const $=id=>document.getElementById(id)
const film=$('film'),world=$('world'),settings=JSON.parse($('settings').textContent)
function fail(error){
  film.pause()
  $('failure').hidden=false
  $('failure').textContent=error.message
}
window.addEventListener('error',e=>fail(e.error||e))
window.addEventListener('unhandledrejection',e=>fail(e.reason))
function read(){
  const a=atob($('data').textContent),buf=new Uint8Array(a.length)
  for(let i=0;i<a.length;i++)buf[i]=a.charCodeAt(i)
  return unpack(buf.buffer)
}
const {p,mesh}=read()
let s=p.scene,trying=false
const {frames,fps,trajectory:keys}=s,last=frames-1
const surface=new Surface(bodyMesh(mesh,p.body))
// 录像时钟从开曝光算起，位姿与 CSV、可见性均在曝光中点求值。
const shift=s.cameras[0].exposure/2
const base=t=>poseAt(keys,t,s.interpolation)
const programmed=Array.from({length:frames},(_,i)=>base(i/fps+shift))
function capture(){
  return programmed.map((b,i)=>{
    const a=perturb(b,i/fps+shift,s.disturbance),[r,pitch,y]=angles(a.q)
    return {...a,angles:[r,-pitch,y],delta:difference(b,a)}
  })
}
let samples=capture()
document.title=$('title').textContent=p.name
$('desc').textContent=settings.description
$('origin').textContent=p.source.credit+'。'+p.source.origin
$('coords').textContent='世界坐标 Z 轴向上，机体 +X 指向机头，+Y 指向左翼。角度按 Z、Y、X 顺序组合。仰角以抬头为正，等于工程中绕 Y 轴角度的相反数。帧号从 0 开始，时间和位姿取曝光中点。'
for(const id of ['back','edit','file','csv','points','source'])$(id).href=settings[id]
$('info').onclick=()=>{$('about').showModal();film.pause()}
const summary=s.markers.length+' 个黑点 · 每机 '+frames+' 帧 · '+fps+' 帧/秒'
$('total').textContent='/ '+last
$('frame').max=$('seek').max=last
const renderer=new T.WebGLRenderer({canvas:world,antialias:true,alpha:true,powerPreference:'high-performance'})
renderer.setPixelRatio(Math.min(devicePixelRatio,2))
const scene=new T.Scene(),plane=new T.Group(),path=new T.Group()
const cam=new T.OrthographicCamera(-1,1,1,-1,.01,500)
cam.up.set(0,0,1)
cam.position.set(3,-5,6)
const controls=new TrackballControls(cam,world)
controls.staticMoving=true;controls.rotateSpeed=2.75;controls.zoomSpeed=1.12;controls.noPan=true
controls.minZoom=.35;controls.maxZoom=9
const pale=new T.HemisphereLight(0xf6fbff,0x9bb4d4,1.68)
const sun=new T.DirectionalLight(0xfffbf1,2.36);sun.position.set(.6,-.9,2.3)
const rim=new T.DirectionalLight(0xccdffb,1.42);rim.position.set(-1,1,.3)
scene.add(pale,sun,rim,plane,path)
surface.geo.computeVertexNormals()
const skin=new T.Mesh(surface.geo,new T.MeshStandardMaterial({color:0xc5d1dd,roughness:.55,metalness:.25,side:T.DoubleSide}))
const report=audit(surface,s.markers,p.layout.padding/1000)
need(report.issues.size===0,'工程的标记有冲突，不能播放。')
const marks=new T.Mesh(markGeometry(surface,report),physicalMaterial(true,true))
marks.renderOrder=2;plane.add(skin,marks)
const lamp=new PreviewLamp(renderer,scene,skin,[sun,rim,pale])
const grain=trialGrain([lamp.normalMaterial,lamp.surface])
const maxRadius=surface.mesh.pos.reduce((best,x,i,pos)=>i%3===0?Math.max(best,Math.hypot(x,pos[i+1],pos[i+2])):best,0)
const box=new T.Box3().setFromPoints(programmed.map(a=>V(a.p)))
for(const a of samples)box.expandByPoint(V(a.p))
const center=box.getCenter(new T.Vector3())
const zFloor=box.min.z-maxRadius*.95,step=surface.mesh.bb.size[1]/4
const grid=new T.GridHelper(step*96,96,0x85a8c7,0x85a8c7)
grid.rotation.x=Math.PI/2
grid.material.transparent=true;grid.material.opacity=.3;grid.material.depthWrite=false
grid.position.set(center.x,center.y,zFloor);scene.add(grid)
const color=code=>new T.Color(code)
const lineGeo=new T.BufferGeometry().setFromPoints(samples.map(a=>V(a.p)))
const future=new T.Line(lineGeo,new T.LineDashedMaterial({color:color(0x397096),dashSize:.042*maxRadius,gapSize:.036*maxRadius,transparent:true,opacity:.75}))
future.computeLineDistances()
const done=new T.Line(lineGeo.clone(),new T.LineBasicMaterial({color:0x004eae}))
path.add(future,done)
const baseline=new T.Line(new T.BufferGeometry().setFromPoints(programmed.map(x=>V(x.p))),
  new T.LineBasicMaterial({color:0x617c9a,transparent:true,opacity:.57}))
baseline.visible=active(s.disturbance);path.add(baseline)
const seconds=()=>samples.filter((x,i)=>i===Math.round(Math.round(i/fps)*fps)).map(x=>V(x.p))
const pins=new T.BufferGeometry().setFromPoints(seconds())
path.add(new T.Points(pins,new T.PointsMaterial({color:0x115496,size:4*renderer.getPixelRatio(),sizeAttenuation:false})))
let dirty=true,mode='follow',stamp=0,frame=0,relative=new T.Quaternion()
const follow=new T.Vector3()
function focusPoint(){return mode==='whole'?center:mode==='follow'?follow:plane.position}
const changed=()=>{dirty=true}
controls.addEventListener('change',changed)
function position(t){
  const b=base(t+shift),a=perturb(b,t+shift,s.disturbance)
  follow.fromArray(b.p)
  plane.position.fromArray(a.p);plane.quaternion.fromArray(a.q)
  lamp.apply(s.imaging,plane.position,maxRadius)
  grain(trying?s.imaging:null,frame)
  const focus=focusPoint()
  const delta=focus.clone().sub(controls.target)
  if(mode==='top'||mode==='bottom'){
    // 在机体坐标系内保留用户旋转的相对视角。
    const dq=plane.quaternion.clone().multiply(relative.clone().invert())
    cam.position.sub(controls.target).applyQuaternion(dq).add(focus)
    cam.up.applyQuaternion(dq)
    cam.quaternion.premultiply(dq)
  }else cam.position.add(delta)
  relative.copy(plane.quaternion)
  controls.target.copy(focus)
  cam.lookAt(focus)
  dirty=true
}
function size(){
  const w=world.clientWidth,h=world.clientHeight,a=w/h
  if(!w||!h)return
  const span=mode==='whole'?box.getSize(new T.Vector3()).length()+maxRadius*2:
    2*maxRadius+(mode==='follow'? .002*samples.reduce((m,x)=>Math.max(m,x.delta.mm),0):0)
  const height=Math.max(span/(1-Math.min(.34,106/h)),span/(a*.91))
  Object.assign(cam,{left:-height*a/2,right:height*a/2,bottom:-height/2,top:height/2})
  cam.updateProjectionMatrix()
  renderer.setSize(w,h,false)
  controls.handleResize()
  dirty=true
}
const buttons=name=>Array.from(document.querySelectorAll('[data-'+name+']'))
function setView(name){
  mode=name
  for(const b of buttons('view'))b.setAttribute('aria-pressed',String(b.dataset.view===mode))
  const focus=focusPoint()
  controls.target.copy(focus)
  const side=mode==='top'||mode==='bottom'
  const eye=side?V([0,0,mode==='top'?1:-1]).applyQuaternion(plane.quaternion):
        mode==='whole'?V([.94,-.37,.24]).normalize():V([.92,-1.34,1.95]).normalize()
  cam.up.copy(side?V([1,0,0]).applyQuaternion(plane.quaternion):V([0,0,1]))
  cam.position.copy(focus).addScaledVector(eye,25)
  cam.zoom=1;cam.lookAt(focus)
  relative.copy(plane.quaternion)
  controls.update()
  size()
}
for(const b of buttons('view'))b.onclick=()=>setView(b.dataset.view)
for(const [id,obj] of [['trail',path],['dots',marks]]){
  $(id).onclick=()=>{
    obj.visible=!obj.visible;$(id).setAttribute('aria-pressed',String(obj.visible))
    dirty=true
  }
}
world.ondblclick=$('reset').onclick=()=>setView(mode)
function scale(){
  const m=(cam.top-cam.bottom)/cam.zoom/world.clientHeight
  const x=m*Math.min(96,world.clientWidth*.19),f=10**Math.floor(Math.log10(x))
  const d=(x>=5*f?5:x>=2*f?2:1)*f
  $('rule').style.width=(d/m)+'px'
  $('ruleValue').textContent=d>=1?Number(d.toFixed(2))+' m':Math.round(d*1000)+' mm'
}
// 单画面跟拍只平移和放大视频视窗，保留原四个相机的帧号与投影。
let selectedCam=0,magnified=false
function cameraFrame(){
  const n=selectedCam,info=settings.monitor
  if(!n){
    film.style.transform='none'
    $('caption').textContent=summary
    return
  }
  const pick=info[frame][n-1]
  const k=magnified?2:1
  const x=(n-1)%2*k+T.MathUtils.clamp(pick[0]*k-.5,0,k-1)
  const y=Math.floor((n-1)/2)*k+T.MathUtils.clamp(pick[1]*k-.5,0,k-1)
  film.style.transform='translate('+(-100*x)+'%,'+(-100*y)+'%) scale('+(2*k)+')'
  $('caption').textContent='C0'+n+' · 此帧可见 '+pick[2]+' / '+s.markers.length+' 个点'
}
$('magnify').onclick=()=>{
  magnified=!magnified
  $('magnify').setAttribute('aria-pressed',String(magnified))
  $('magnify').textContent=magnified?'显示全幅':'跟随放大'
  cameraFrame()
}
function selectCamera(n){
  selectedCam=n
  $('magnify').hidden=!n
  const el=$('mosaic')
  el.classList.toggle('zoom',n!==0)
  cameraFrame()
  for(const b of buttons('pick'))b.hidden=!!n&&n!==Number(b.dataset.pick)
  for(const b of buttons('cam'))b.setAttribute('aria-pressed',String(n===Number(b.dataset.cam)))
  el.dataset.index=String(n)
}
for(const b of buttons('cam'))b.onclick=()=>selectCamera(Number(b.dataset.cam))
$('mosaic').onclick=e=>{
  const el=$('mosaic'),rect=el.getBoundingClientRect()
  selectCamera(el.classList.contains('zoom')?0:e.target.dataset.pick?Number(e.target.dataset.pick):
    1+Number(e.clientX>rect.left+rect.width/2)+2*Number(e.clientY>rect.top+rect.height/2))
}
function trace(){
  const el=$('chart'),dpi=Math.min(devicePixelRatio,2)
  const w=el.clientWidth,h=el.clientHeight
  el.width=Math.round(w*dpi);el.height=Math.round(h*dpi)
  const ctx=el.getContext('2d')
  ctx.scale(dpi,dpi)
  ctx.font='12px Segoe UI, sans-serif'
  const span=w-54,H=h-28
  const max=samples.reduce((v,a)=>Math.max(v,...a.angles.map(Math.abs)),10)
  const degrees=Math.ceil(max/10)*10
  const X=i=>39+i/last*span,Y=x=>4+(1-x/degrees)*H/2
  const line=(a,b,c,d,color)=>{
    ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(c,d);ctx.stroke()
  }
  ctx.textAlign='right';ctx.fillStyle='#59748c'
  for(const v of [degrees,0,-degrees]){
    const y=Y(v)
    ctx.fillText(v+'°',30,y+(v>0?6:3))
    line(39,y,w-15,y,v?'#e1eaf0':'#b4c6d6')
  }
  const step=Math.max(1,Math.ceil((frames/fps)/Math.max(2,Math.floor(span/84))))
  ctx.textAlign='center'
  for(let t=0;t<=last/fps;t+=step){
    const x=X(t*fps)
    ctx.fillText(t+' s',x,h-4)
    line(x,5,x,h-23,'#e2ebf3')
  }
  ctx.lineWidth=1.65
  ;['--a','--b','--c'].forEach((val,j)=>{
    ctx.strokeStyle=getComputedStyle(document.documentElement).getPropertyValue(val)
    ctx.beginPath()
    for(let i=0;i<frames;i++)ctx.lineTo(X(i),Y(samples[i].angles[j]))
    ctx.stroke()
  })
}
function show(i){
  frame=i
  if(selectedCam)cameraFrame()
  $('time').textContent=(i/fps+shift).toFixed(3)+' s'
  $('seek').value=i
  $('cursor').style.left=100*i/last+'%'
  if(document.activeElement!==$('frame'))$('frame').value=i
  $('prev').disabled=i===0;$('next').disabled=i===last
  const sample=samples[i]
  if(trying)$('delta').textContent='相对原轨迹  '+sample.delta.mm.toFixed(1)+' mm  ·  '+sample.delta.deg.toFixed(2)+'°'
  $('altitude').textContent='Z  '+sample.p[2].toFixed(3)+' m'
  const names=['roll','pitch','yaw']
  for(let j=0;j<3;j++)$(names[j]).textContent=(+sample.angles[j].toFixed(1)).toFixed(1)+'°'
  future.geometry.setDrawRange(i,frames-i);done.geometry.setDrawRange(0,i+1)
}
function seek(i){
  if(!Number.isInteger(i)||i<0||i>last)throw Error('帧号超出范围')
  film.pause()
  show(i)
  stamp=i/fps;position(stamp)
  // 在第 i 帧的显示区间内定位，避开容器时间基舍入后的帧边界。
  film.currentTime=(i+.25)/fps
}
async function toggle(){
  if(film.readyState<1)return
  if(film.paused){
    if(frame===last)seek(0)
    try{await film.play()}catch(e){if(e.name!=='AbortError')throw e}
  }else film.pause()
}
function state(){
  $('play').classList.toggle('playing',!film.paused)
  $('play').setAttribute('aria-label',film.paused?'播放':'暂停')
}
film.addEventListener('play',state)
film.addEventListener('pause',()=>{
  state()
  if(!film.seeking&&!film.ended){
    position(frame/fps);stamp=frame/fps
  }
})
film.addEventListener('ended',()=>{state();show(last);position(last/fps);stamp=last/fps})
film.addEventListener('error',()=>fail(new Error('无法读取四机视频，请保留整个回放目录，并使用支持 H.264 的浏览器。')))
film.addEventListener('loadedmetadata',()=>{
  need(Math.abs(film.duration-frames/fps)<.5/fps,'四机视频长度和工程不一致。')
  $('play').disabled=false
  seek(frame)
})
$('play').onclick=toggle
$('next').onclick=()=>seek(Math.min(last,frame+1))
$('prev').onclick=()=>seek(Math.max(0,frame-1))
$('speed').onchange=()=>{film.playbackRate=Number($('speed').value)}
$('seek').oninput=e=>seek(Number(e.target.value))
function locate(e){
  const rect=$('trace').getBoundingClientRect()
  seek(Math.round(T.MathUtils.clamp((e.clientX-rect.left)/rect.width,0,1)*last))
}
$('seek').onpointerdown=e=>{
  if(e.button!==0)return
  e.preventDefault();e.target.setPointerCapture(e.pointerId);locate(e)
}
$('seek').onpointermove=e=>{if(e.target.hasPointerCapture(e.pointerId))locate(e)}
$('frame').onfocus=()=>film.pause()
$('frame').onblur=()=>{$('frame').value=frame}
$('frame').onchange=e=>{
  const i=e.target.valueAsNumber
  if(e.target.validity.valid&&Number.isInteger(i))seek(i)
  e.target.value=frame
}
$('frame').onkeydown=e=>{if(e.key==='Enter')e.target.blur()}
document.addEventListener('keydown',e=>{
  if(document.querySelector('dialog[open]')||e.altKey||e.metaKey||e.ctrlKey||e.target.matches('input:not(#seek),select'))return
  if(e.key===' '&&e.target.matches('button,a'))return
  if(![' ','ArrowLeft','ArrowRight'].includes(e.key))return
  e.preventDefault()
  if(e.key===' '){if(!e.repeat)toggle()}
  else seek(T.MathUtils.clamp(frame+(e.key==='ArrowLeft'?-1:1),0,last))
})
document.addEventListener('visibilitychange',()=>{if(document.hidden)film.pause()})
// 连续姿态由视频时钟驱动。播放时不拆成多个单独的媒体时钟。
function animate(){
  if(!film.paused&&!film.seeking){
    const t=Math.min(last/fps,film.currentTime),i=Math.min(last,Math.floor(t*fps))
    if(frame!==i)show(i)
    if(stamp!==t){position(t);stamp=t}
  }
  controls.update()
  if(dirty){scale();renderer.render(scene,cam);dirty=false}
  requestAnimationFrame(animate)
}
function changeScene(scene,on,moved){
  s=scene;trying=on
  if(moved){
    samples=capture()
    const vertices=samples.map(a=>V(a.p))
    box.setFromPoints(vertices)
    for(const a of programmed)box.expandByPoint(V(a.p))
    box.getCenter(center)
    grid.position.set(center.x,center.y,box.min.z-maxRadius*.95)
    for(const [geometry,points] of [[lineGeo,vertices],[done.geometry,vertices],[pins,seconds()]]){
      geometry.setFromPoints(points)
      geometry.computeBoundingSphere()
    }
    future.computeLineDistances()
    baseline.visible=active(s.disturbance)
    size();trace()
  }
  position(stamp);show(frame)
}
const trial=trialControls(p,mesh,changeScene)
comparison(settings,p.scene,(index,n)=>{trial(false);seek(index);selectCamera(n)})
const params=new URLSearchParams(location.search)
const first=Number(params.get('frame')||0)
need(Number.isInteger(first)&&first>=0&&first<=last,'指定的帧号无效')
show(first);stamp=first/fps;position(stamp)
setView(buttons('view').find(b=>b.dataset.view===params.get('view'))?.dataset.view??'follow')
selectCamera(0)
if(params.get('tune')==='1')trial(true)
if(settings.compare&&params.get('compare')==='1')$('compare').click()
new ResizeObserver(()=>{size();trace()}).observe(document.body)
new ResizeObserver(trace).observe($('trace'))
world.addEventListener('webglcontextlost',()=>fail(new Error('三维显示已中断，请重新打开回放。')))
film.src=settings.video
trace()
animate()
