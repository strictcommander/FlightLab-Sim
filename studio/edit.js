import {need,blankPlate,newLamp,diskRadius,xyzEuler,angles,setSpeed,poseAt,tick,controlsCheck,bodyMesh} from './project.js'
import {Surface} from './surface.js'
import {newDisturbance} from './disturbance.js'

// 只记录工程参数。三角网格按引用共享，换机型在用户确认后另开工程。
export class History{
  constructor(ui,refresh){this.ui=ui;this.refresh=refresh;this.serial=0}
  open(p,raw,dirty=false){
    controlsCheck(p,raw)
    const mesh=bodyMesh(raw,p.body)
    const surface=new Surface(mesh),u=this.ui
    this.undo=[];this.redo=[]
    this.rev=++this.serial;this.saved=dirty?-1:this.rev
    Object.assign(u,{p,raw,ci:0,ki:0,selected:null,mode:null,time:0,frame:0})
    u.v.install(surface,p)
  }
  snapshot(){
    const {p,ci,ki,selected,time}=this.ui
    return {p:structuredClone(p),ci,ki,selected,time,rev:this.rev}
  }
  get dirty(){return this.saved!==this.rev}
  markSaved(v){if(v===this.rev)this.saved=v}
  update(old){
    const u=this.ui
    const changed=k=>JSON.stringify(old.p[k])!==JSON.stringify(u.p[k])
    controlsCheck(u.p,u.raw)
    if(changed('body'))u.v.install(new Surface(bodyMesh(u.raw,u.p.body)),u.p)
    else{
      u.v.project=u.p
      if(old.p.layout.padding!==u.p.layout.padding||JSON.stringify(old.p.scene.markers)!==JSON.stringify(u.p.scene.markers))u.v.showMarks()
    }
    if(u.selected&&!u.p.scene.markers.some(m=>m.id===u.selected))u.selected=null
    u.ci=Math.min(u.ci,u.p.scene.cameras.length-1);u.ki=Math.min(u.ki,u.p.scene.trajectory.length-1)
  }
  restore(old){
    const u=this.ui
    Object.assign(u,{p:old.p,ci:old.ci,ki:old.ki,selected:old.selected,time:old.time})
    this.rev=old.rev;u.v.project=u.p
  }
  record(old,mutate){
    const u=this.ui
    try{
      mutate()
      this.update(old)
      if(JSON.stringify(old.p)!==JSON.stringify(u.p)){
        this.undo.push(old)
        if(this.undo.length>64)this.undo.shift()
        this.redo=[];this.rev=++this.serial
      }
    } catch(e){
      this.restore(old)
      u.v.showMarks()
      throw e
    } finally{this.refresh()}
  }
  change(mutate){this.record(this.snapshot(),mutate)}
  travel(dir){
    const from=this[dir],to=dir==='undo'?this.redo:this.undo
    if(!from.length)return
    const old=this.snapshot()
    this.restore(from.at(-1))
    try{this.update(old)}
    catch(e){this.restore(old);throw e}
    to.push(old);from.pop();this.refresh()
  }
}

export function resizeCamera(c,w,h){
  need([w,h].every(t=>Number.isInteger(t)&&t>0&&t<=65535),'分辨率须为 1 到 65535 的整数')
  const x=w/c.width,y=h/c.height,[fx,fy,cx,cy]=c.K
  c.K=[fx*x,fy*y,(cx+.5)*x-.5,(cy+.5)*y-.5];c.width=w;c.height=h
}
export function editable(el){
  if(el.type==='checkbox')return el.checked
  if(el.type==='number'||el.type==='range'){
    need(el.value!==''&&Number.isFinite(el.valueAsNumber),'请填写有效的数字')
    return el.valueAsNumber
  }
  return el.value.trim()
}
export function changeField(u,key,value){
  const {p,ki,ci}=u,s=p.scene,keys=s.trajectory,k=keys[ki],c=s.cameras[ci]
  const [kind,id,ix]=key.split('.')
  switch(kind){
    case 'nose':case 'up':{
      const other=kind==='nose'?'up':'nose'
      need(value.slice(1)!==p.body[other].slice(1),'机头和机背不能指向同一根轴。请先修改另一个方向。')
      p.body[kind]=value;return
    }
    case 'interpolation':s.interpolation=value;return
    case 'ownRate':if(value)c.fps=s.fps;else delete c.fps;return
    case 'drops':{
      need(!value||/^\d+(?:[\s,，]+\d+)*$/.test(value),'丢帧序号请用逗号或空格分隔')
      c.drop=value?value.split(/[\s,，]+/).map(Number).sort((a,b)=>a-b):[];return
    }
    case 'angle':{
      const e=angles(k.q);e[+id]=value
      k.q=xyzEuler(e);u.time=k.t;return
    }
    case 'speed':setSpeed(keys,ki,value);u.time=k.t;return
    case 'markedStyle':case 'markedDiameter':case 'markedInner':{
      const m=s.markers.find(m=>m.id===u.selected),r=diskRadius(m)
      if(kind==='markedStyle'){
        m.style=value
        if(value==='black'){m.radius=r;delete m.outer_radius}
        else{m.outer_radius=r;m.radius=r*p.layout.inner}
      }else if(kind==='markedInner')m.radius=value/2000
      else if(m.style==='black')m.radius=value/2000
      else m.outer_radius=value/2000
      return
    }
  }
  if(kind==='plate'&&!p.plate)p.plate=blankPlate()
  if(kind==='disturbance'&&!s.disturbance)s.disturbance=newDisturbance()
  if(kind==='lamp'&&!s.imaging.lamp)s.imaging.lamp=newLamp()
  if(kind==='image'&&['shot_noise','falloff','backdrop'].includes(id)&&!Object.hasOwn(s.imaging,id))
    s.imaging[id]=id==='backdrop'?false:0
  const dst={plate:p.plate,body:p.body,layout:p.layout,key:k,scene:s,image:s.imaging,camera:c,disturbance:s.disturbance,lamp:s.imaging.lamp}[kind]
  need(dst&&Object.hasOwn(dst,id),'没有找到该属性')
  if(key==='camera.id')need(!s.cameras.some((a,i)=>i!==ci&&a.id.toLowerCase()===value.toLowerCase()),'机位名称不可重复，且不区分大小写。')
  if(key==='layout.whiteFraction'||key==='layout.inner'||key==='image.ambient'||key==='image.falloff')value/=100
  if(key==='plate.square'||key==='body.width'||key.startsWith('body.origin.')||key==='camera.exposure'||key==='camera.offset'||key==='camera.clock_offset')value/=1000
  if(ix!==undefined)dst[id][+ix]=value
  else dst[id]=value
  if(kind==='key')u.time=k.t
}

export function insertKey(u,t,copy=false){
  const keys=u.p.scene.trajectory
  need(Number.isFinite(t),'请填写有效的关键帧时刻')
  need(!keys.some(k=>Math.abs(k.t-t)<1e-10),'该时刻已有关键帧，请选中它再修改。')
  const a=copy?structuredClone(keys[u.ki]):poseAt(keys,t,u.p.scene.interpolation)
  let j=keys.findIndex(k=>k.t>t)
  if(j<0)j=keys.length
  keys.splice(j,0,{t,p:a.p,q:a.q});u.ki=j;u.time=t
}
export function extendKeys(u){
  const s=u.p.scene,k=s.trajectory
  need(k.length>1,'单关键帧已经覆盖所有时刻。')
  const start=Math.min(...s.cameras.map(c=>tick(s,c,0)))
  const end=Math.max(...s.cameras.map(c=>tick(s,c,s.frames-1)+c.exposure))
  need(start<k[0].t||end>k.at(-1).t,'没有需要延长的时段，请检查时间采样数。')
  if(start<k[0].t){k.unshift({...structuredClone(k[0]),t:start});u.ki++}
  if(end>k.at(-1).t)k.push({...structuredClone(k.at(-1)),t:end})
}
export function nextId(items,prefix,start=0,width=1){
  const ids=new Set(items.map(x=>x.id.toLowerCase()))
  for(let i=start;;i++){
    const name=prefix+String(i).padStart(width,'0')
    if(!ids.has(name.toLowerCase()))return name
  }
}
