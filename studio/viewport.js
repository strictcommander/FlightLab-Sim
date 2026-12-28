import * as T from 'three'
import {TrackballControls} from 'three/examples/jsm/controls/TrackballControls.js'
import {TransformControls} from 'three/examples/jsm/controls/TransformControls.js'
import {audit} from './surface.js'
import {fitTrajectory} from './framing.js'
import {PreviewLamp} from './lighting.js'
import {V,poseAt,motionAt,fmt,interval} from './project.js'
import {active,perturb,displacementBound} from './disturbance.js'
import {CameraStrip,markGeometry,physicalMaterial} from './optics.js'

const Z=new T.Vector3(0,0,1),colors=[0x2354ce,0x078278,0xb9651f,0x704ec3,0x448214,0xaf285f]
const presets={
  follow:[[.93,-1.55,2.08],[0,0,1]],iso:[[1.05,-1.48,1.2],[0,0,1]],top:[[0,0,1],[1,0,0]],bottom:[[0,0,-1],[1,0,0]],
  side:[[0,-1,0],[0,0,1]],front:[[1,0,0],[0,0,1]],rig:[[1,-.28,.23],[0,0,1]]}
function lines(points,color,opacity=1,segments=false){
  const G=new T.BufferGeometry().setFromPoints(points)
  const M=new T.LineBasicMaterial({color,transparent:true,opacity,depthWrite:false})
  return segments?new T.LineSegments(G,M):new T.Line(G,M)
}
function removeChildren(group){
  for(const x of [...group.children]){
    group.remove(x)
    x.traverse(o=>{o.geometry?.dispose();o.material?.dispose()})
  }
}
function grid(){
  const m=new T.ShaderMaterial({
    uniforms:{spacing:{value:.1},origin:{value:new T.Vector2()}},depthWrite:false,transparent:true,side:T.DoubleSide,
    vertexShader:'varying vec3 p;void main(){p=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);}',
    fragmentShader:String.raw`
      varying vec3 p;uniform float spacing;uniform vec2 origin;
      float bar(vec2 q){
        vec2 f=max(fwidth(q),vec2(1.e-5));
        vec2 d=abs(fract(q-.5)-.5)/f;
        return (1.-min(1.,min(d.x,d.y)))*(1.-smoothstep(.35,.95,max(f.x,f.y)));
      }
      void main(){
        vec2 x=p.xy/spacing;
        float v=(.31*bar(x)+.31*bar(x*.2))*(1.-smoothstep(5.,20.,length(x-origin/spacing)));
        gl_FragColor=vec4(.52,.62,.72,v);
      }`
  })
  return new T.Mesh(new T.PlaneGeometry(1,1),m)
}
function cameraSymbol(c,scale,selected,i){
  const g=new T.Group(),col=colors[i%colors.length]
  g.position.fromArray(c.eye);g.up.fromArray(c.up)
  g.lookAt(V(c.eye).multiplyScalar(2).sub(V(c.target)))
  const depth=Math.min(scale*.42,V(c.eye).distanceTo(V(c.target))*.4)
  const [fx,fy,cx,cy]=c.K
  const corners=[[0,0],[c.width,0],[c.width,c.height],[0,c.height]].map(([u,v])=>new T.Vector3(
    (u-.5-cx)*depth/fx,-(v-.5-cy)*depth/fy,-depth))
  const geometry=new T.BoxGeometry(scale*.087,scale*.058,scale*.05)
  const housing=new T.Mesh(geometry,new T.MeshStandardMaterial({color:col,roughness:.53}))
  const lens=new T.Mesh(new T.CylinderGeometry(.026*scale,.017*scale,.038*scale,18),new T.MeshStandardMaterial({color:0x243d56}))
  lens.rotation.x=-Math.PI/2;lens.position.z=-scale*.034
  const points=[]
  for(let k=0;k<4;k++)points.push(new T.Vector3(),corners[k],corners[k],corners[(k+1)%4])
  g.add(lines(points,col,selected?.95:.57,true),housing,lens)
  const geo=new T.BufferGeometry().setFromPoints(corners);geo.setIndex([0,1,2,0,2,3])
  g.add(new T.Mesh(geo,new T.MeshBasicMaterial({side:T.DoubleSide,color:col,transparent:true,opacity:selected?.16:.055,depthWrite:false})))
  return {g,housing,lens}
}
export class Viewport{
  constructor(node,callbacks){
    this.node=node;this.cb=callbacks
    const r=this.renderer=new T.WebGLRenderer({antialias:true,alpha:true,powerPreference:'low-power'})
    r.setClearColor(0,0);r.setPixelRatio(Math.min(2,window.devicePixelRatio||1))
    r.domElement.id='modelView';r.domElement.setAttribute('aria-label','按住左键旋转，右键平移，滚轮缩放')
    node.prepend(r.domElement)
    const camera=this.cam=new T.PerspectiveCamera(32,1,.005,500)
    camera.up.copy(Z);camera.position.set(1,-2,1)
    const world=this.world=new T.Scene()
    this.model=new T.Group()
    this.floor=grid()
    this.fleet=new T.Group();this.route=new T.Group()
    this.selection=new T.Group();this.handles=new T.Group()
    world.add(this.model,this.floor,this.fleet,this.route,this.selection,this.handles)
    const key=new T.DirectionalLight(0xfff9ec,2.3)
    key.position.set(.8,-1.4,3)
    const rim=new T.DirectionalLight(0xc3e0ff,1.35)
    rim.position.set(-2,1,.2)
    const sky=new T.HemisphereLight(0xf5fbff,0x96a5c2,1.72)
    world.add(sky,key,rim)
    this.air=new T.Mesh(undefined,new T.MeshStandardMaterial({color:0xe2e7ec,metalness:.2,roughness:.57,side:T.DoubleSide}))
    this.lamp=new PreviewLamp(r,world,this.air,[sky,key,rim])
    this.photo=new T.Mesh(undefined,physicalMaterial());this.photo.layers.set(1)
    this.dots=new T.Mesh(undefined,physicalMaterial(true,true));this.dots.renderOrder=2
    this.dotsPhoto=new T.Mesh(undefined,physicalMaterial(true));this.dotsPhoto.renderOrder=2;this.dotsPhoto.layers.set(1)
    this.model.add(this.air,this.photo,this.dots,this.dotsPhoto)
    this.markerRing=new T.Mesh(new T.RingGeometry(.77,1,48),new T.MeshBasicMaterial({color:0x1964ee,depthTest:false,depthWrite:false,transparent:true,opacity:.95,side:T.DoubleSide}))
    this.markerRing.visible=false;this.markerRing.renderOrder=4;this.selection.add(this.markerRing)
    this.tools=new TransformControls(camera,r.domElement)
    this.tools.setSize(.85);this.tools.setSpace('world')
    world.add(this.tools.getHelper())
    this.track=new TrackballControls(camera,r.domElement)
    this.track.staticMoving=true;this.track.rotateSpeed=3.1;this.track.zoomSpeed=1.1;this.track.panSpeed=.6
    this.track.keys=['','','']
    this.proxy=new T.Object3D();this.handles.add(this.proxy)
    this.tools.addEventListener('dragging-changed',e=>{
      this.track.enabled=!e.value
      if(e.value){this.press=null;this.cb.dragStart()}
    })
    this.tools.addEventListener('objectChange',()=>{
      if(!this.tools.dragging)return
      this.cb.drag(this.proxy.position.toArray(),this.proxy.quaternion.toArray(),this.dragKind)
    })
    this.tools.addEventListener('mouseUp',()=>this.cb.dragEnd())
    this.tools.addEventListener('change',()=>this.invalidate())
    this.track.addEventListener('change',()=>this.invalidate())
    this.track.addEventListener('start',()=>{this.fixedView=false})
    this.strip=new CameraStrip(r)
    this.options={grid:true,ids:false,cameras:false,path:false,points:true}
    this.camObjects=[];this.keyObjects=[];this.camTags=[]
    this.labels=node.querySelector('#labels')
    this.axis=node.querySelector('#axis')
    this.rule=node.querySelector('#ruler')
    this.ray=new T.Raycaster();this.view='iso';this.items=[]
    this.dirty=true;this.filmDirty=true;this.lastShot=-Infinity
    this.bind()
    this.size()
    new ResizeObserver(()=>this.size()).observe(node)
    this.loop=this.loop.bind(this)
    requestAnimationFrame(this.loop)
  }
  bind(){
    const dom=this.renderer.domElement
    dom.addEventListener('contextmenu',e=>e.preventDefault())
    dom.addEventListener('pointerdown',e=>{
      if(e.button===0&&!this.tools.dragging)this.press=[e.clientX,e.clientY]
    })
    dom.addEventListener('pointerup',e=>{
      if(!this.press||this.tools.dragging||e.button!==0)return
      const dif=Math.hypot(e.clientX-this.press[0],e.clientY-this.press[1])
      this.press=null
      if(dif>4||!this.surface)return
      const rect=dom.getBoundingClientRect()
      this.ray.setFromCamera({x:(e.clientX-rect.left)/rect.width*2-1,y:1-(e.clientY-rect.top)/rect.height*2},this.cam)
      const hit=this.ray.intersectObjects([...this.camObjects,...this.keyObjects],false)[0]
      if(hit){this.cb.pickHandle(hit.object.userData);return}
      if(!this.model.visible)return
      const local=this.ray.ray.clone().applyMatrix4(this.model.matrixWorld.clone().invert())
      const m=this.surface.hit(local)
      if(!m)return
      const p=this.surface.point(m)
      let found=this.report.patches.find(a=>a.faces.has(m.face)&&a.center.distanceTo(p)<=a.r)
      this.cb.pick(m,p.toArray(),found?.m.id)
    })
    dom.addEventListener('webglcontextlost',()=>this.cb.error('显卡上下文已中断，请保存工程并重新打开。'))
  }
  size(){
    const w=Math.max(this.node.clientWidth,1),h=Math.max(this.node.clientHeight,1)
    this.cam.aspect=w/h;this.cam.updateProjectionMatrix()
    this.renderer.setSize(w,h,false);this.track.handleResize();this.invalidate(true)
    if(this.fixedView&&this.project)this.preset(this.view,this.whole)
  }
  invalidate(film=false){this.dirty=true;if(film)this.filmDirty=true}
  install(surface,project){
    const before=this.surface
    this.surface=surface;this.project=project
    surface.geo.computeVertexNormals()
    this.air.geometry=surface.geo;this.photo.geometry=surface.geo
    if(before&&before!==surface)before.release()
    this.showMarks()
    this.pose(0);this.refreshHandles()
    this.invalidate(true)
  }
  showMarks(){
    const {project:p,surface:s}=this
    this.report=audit(s,p.scene.markers,p.layout.padding/1000)
    const geometry=markGeometry(s,this.report)
    this.dots.geometry.dispose()
    this.dots.geometry=this.dotsPhoto.geometry=geometry
    this.dots.visible=this.options.points&&p.scene.markers.length>0
    this.dotsPhoto.visible=p.scene.markers.length>0
    this.invalidate(true)
  }
  pose(time){
    this.time=time
    const s=this.project.scene
    if(s.trajectory.length>1&&(time<s.trajectory[0].t-1e-10||time>s.trajectory.at(-1).t+1e-10)){
      this.model.visible=false;this.markerRing.visible=false
    }else{
      const base=poseAt(s.trajectory,time,s.interpolation),x=perturb(base,time,s.disturbance)
      if(this.view==='follow'&&this.basePosition){
        // 跟随基准轨迹，保留扰动相对镜头的位移。
        const delta=V(base.p).sub(this.basePosition)
        this.cam.position.add(delta);this.track.target.add(delta)
      }
      this.basePosition=V(base.p)
      this.model.visible=true;this.model.position.fromArray(x.p);this.model.quaternion.fromArray(x.q)
      this.model.updateMatrixWorld()
    }
    this.invalidate(true)
  }
  refreshHandles(){
    const s=this.project.scene,a=this.surface.span
    removeChildren(this.fleet);removeChildren(this.route)
    this.camObjects=[];this.keyObjects=[];this.camTags=[]
    if(this.options.cameras){
      s.cameras.forEach((c,i)=>{
        const {g,housing,lens}=cameraSymbol(c,a,i===this.activeCamera,i)
        for(const o of [housing,lens]){
          o.userData={kind:'camera',index:i}
          this.camObjects.push(o)
        }
        this.fleet.add(g);this.camTags.push({p:g.position,label:'C'+String(i+1).padStart(2,'0'),color:colors[i%colors.length]})
        const dash=lines([V(c.eye),V(c.target)],colors[i%colors.length],i===this.activeCamera?.5:.18)
        this.fleet.add(dash)
      })
    }
    if(this.options.path){
      const points=s.trajectory.map(k=>V(k.p))
      const path=[points[0]]
      for(let j=1;j<points.length;j++){
        const a=s.trajectory[j-1].t,b=s.trajectory[j].t
        if(s.interpolation==='cubic'){
          for(let k=1;k<24;k++)path.push(V(poseAt(s.trajectory,a+(b-a)*k/24,s.interpolation).p))
        }
        path.push(points[j])
      }
      const disturbed=active(s.disturbance)
      if(path.length>1)this.route.add(lines(path,disturbed?0x71869c:0x1b60e0,disturbed?.62:.9))
      if(disturbed){
        const [lo,hi]=points.length>1?[s.trajectory[0].t,s.trajectory.at(-1).t]:interval(s)
        const n=Math.max(1,Math.min(16000,Math.ceil((hi-lo)*90)))
        const actual=Array.from({length:n+1},(_,j)=>V(motionAt(s,lo+(hi-lo)*(j/n)).p))
        this.route.add(lines(actual,0x0662da,1))
      }
      // 关键帧手柄只在编辑关键帧时显示，避免把它误当成机身标记。
      if(this.dragKind==='translate'||this.dragKind==='rotate')for(const [i,p] of points.entries()){
        const dot=new T.Mesh(new T.SphereGeometry(a*.011,16,10),new T.MeshBasicMaterial({
          color:i===this.activeKey?0xf17425:0x285bcc,depthTest:false,depthWrite:false,transparent:true,opacity:.94}))
        dot.userData={kind:'key',index:i};dot.position.copy(p);dot.renderOrder=6
        this.route.add(dot);this.keyObjects.push(dot)
      }
    }
    this.invalidate()
  }
  mode(kind,ci,ki,selectedId){
    this.activeCamera=ci;this.activeKey=ki;this.selected=selectedId
    const s=this.project.scene
    if(!this.tools.dragging){
      this.dragKind=kind;this.tools.detach()
      if(kind){
        const obj=this.proxy
        obj.quaternion.identity()
        if(kind==='eye'||kind==='target')obj.position.fromArray(s.cameras[ci][kind])
        else{
          const k=s.trajectory[ki]
          obj.position.fromArray(k.p);obj.quaternion.fromArray(k.q)
        }
        this.tools.setSize(kind==='eye'||kind==='target'?.65:.85)
        this.tools.setMode(kind==='rotate'?'rotate':'translate')
        this.tools.attach(obj)
      }
    }
    this.floor.visible=this.options.grid;this.dots.visible=this.options.points&&s.markers.length>0
    this.refreshHandles()
  }
  preset(key,whole=false){
    const {cam,track,surface}=this
    if(!surface)return
    this.view=key;this.whole=whole
    const cfg=presets[key],rig=key==='rig'||(!cfg&&this.options.cameras)
    const dir=cfg?V(cfg[0]).normalize():cam.position.clone().sub(track.target).normalize()
    const up=cfg?V(cfg[1]):cam.up.clone()
    if(['top','bottom','side','front'].includes(key)){
      dir.applyQuaternion(this.model.quaternion);up.applyQuaternion(this.model.quaternion)
    }
    const right=up.clone().cross(dir).normalize()
    up.crossVectors(dir,right).normalize()
    const h=this.node.clientHeight
    const tan=Math.tan(cam.fov*Math.PI/360)
    const fy=Math.min(.8,Math.max(rig?.41:.48,1-(rig?255:145)/h))
    const ty=tan*fy,tx=tan*cam.aspect*(rig?.78:.84)
    // 对每个真实顶点求水平、竖直四个半空间的支撑值，覆盖所有点且使其居中。
    let xp=-Infinity,xn=-Infinity,yp=-Infinity,yn=-Infinity,zMax=-Infinity
    const wx=Math.hypot(1,1/tx),wy=Math.hypot(1,1/ty)
    const include=(p,error=0)=>{
      const x=p.dot(right)/tx,y=p.dot(up)/ty,z=p.dot(dir)
      xp=Math.max(xp,z+x+wx*error);xn=Math.max(xn,z-x+wx*error)
      yp=Math.max(yp,z+y+wy*error);yn=Math.max(yn,z-y+wy*error);zMax=Math.max(zMax,z+error)
    }
    const point=new T.Vector3(),{pos}=surface.mesh
    const addMesh=(q,a)=>{
      for(let i=0;i<pos.length;i+=3)include(point.fromArray(pos,i).applyQuaternion(q).add(a))
    }
    if(key==='follow'){
      // 按机体原点的包围球确定固定倍率，不随姿态缩放。
      let maxR=0
      for(let i=0;i<pos.length;i+=3)maxR=Math.max(maxR,point.fromArray(pos,i).length())
      include(this.basePosition??this.model.position,maxR+displacementBound(this.project.scene.disturbance,0))
    }else if(whole||this.options.path&&!cfg||rig){
      const s=this.project.scene
      let maxR=0
      if(active(s.disturbance))for(let i=0;i<pos.length;i+=3)maxR=Math.max(maxR,point.fromArray(pos,i).length())
      const radius=displacementBound(s.disturbance,maxR)
      fitTrajectory(surface,s.trajectory,(p,e=0)=>include(p,e+radius),s.interpolation)
    }
    else addMesh(this.model.quaternion,this.model.position)
    if(rig){
      for(const c of this.project.scene.cameras){include(V(c.eye));include(V(c.target))}
    }
    const center=right.multiplyScalar((xp-xn)*tx/2).addScaledVector(up,(yp-yn)*ty/2).addScaledVector(dir,zMax-surface.span*.45)
    const d=Math.max((xp+xn)*.5,(yp+yn)*.5,zMax+surface.span*.04)-center.dot(dir)
    this.fixedView=true
    cam.position.copy(center).addScaledVector(dir,d)
    cam.up.copy(up);cam.lookAt(center);track.target.copy(center)
    track.minDistance=Math.max(surface.span*.015,1e-6);track.maxDistance=Math.max(500*surface.span,d*4)
    cam.near=Math.max(surface.span*.0003,1e-7);cam.far=track.maxDistance*6
    cam.updateProjectionMatrix();track.update()
    this.invalidate()
  }
  overlays(){
    const {cam,model,track}=this
    const w=this.node.clientWidth,h=this.node.clientHeight
    const d=cam.position.distanceTo(track.target),pixel=2*d*Math.tan(cam.fov*Math.PI/360)/h
    const step=nice(pixel*122)
    const gridUnit=nice(pixel*52)
    this.floor.scale.setScalar(gridUnit*48)
    this.floor.position.set(Math.round(track.target.x/gridUnit)*gridUnit,Math.round(track.target.y/gridUnit)*gridUnit,
      Math.min(...this.project.scene.trajectory.map(k=>k.p[2]))-this.surface.span*.24)
    this.floor.material.uniforms.spacing.value=gridUnit
    this.floor.material.uniforms.origin.value.copy(track.target)
    this.rule.style.width=(step/pixel)+'px'
    this.rule.textContent=step>=1?fmt(step,2)+' m':fmt(step*1000,2)+' mm'
    cam.updateMatrixWorld()
    const inv=cam.quaternion.clone().invert()
    const axes=[[1,0,0],[0,1,0],[0,0,1]].map((x,i)=>({p:V(x).applyQuaternion(inv),i})).sort((a,b)=>a.p.z-b.p.z)
    this.axis.innerHTML=axes.map(({p,i})=>{
      const x=42+27*p.x,y=42-27*p.y,c=['#ce5f46','#198575','#285cd5'][i]
      return '<g><path d="M42 42 L'+x+' '+y+'" stroke="'+c+'" stroke-width="2"/><circle cx="'+x+'" cy="'+y+'" fill="'+c+'" r="8"/><text x="'+x+'" y="'+(y+3.4)+'" font-size="10" fill="#fff" text-anchor="middle">'+['X','Y','Z'][i]+'</text></g>'
    }).join('')
    this.labels.replaceChildren()
    const put=(p,label,color,move=-19)=>{
      const q=p.clone().project(cam)
      if(q.z< -1||q.z>1||Math.abs(q.x)>1||Math.abs(q.y)>1)return
      const el=document.createElement('span')
      el.textContent=label;el.style.left=(q.x+1)*w/2+'px';el.style.top=((1-q.y)*h/2+move)+'px'
      el.style.background=color;this.labels.append(el)
    }
    for(const a of this.camTags)put(a.p,a.label,'#'+a.color.toString(16).padStart(6,'0'),-27)
    this.markerRing.visible=false
    if(model.visible&&this.options.points){
      const localView=cam.position.clone().applyMatrix4(model.matrixWorld.clone().invert())
      for(const pt of this.report.patches){
        if(!this.options.ids&&pt.m.id!==this.selected)continue
        const p=pt.center.clone().applyMatrix4(model.matrixWorld)
        const focus=pt.m.id===this.selected
        if(focus){
          const ring=this.markerRing
          ring.visible=true;ring.position.copy(p);ring.quaternion.copy(cam.quaternion);ring.scale.setScalar(Math.max(pt.r*1.5,8*pixel))
        }
        const visible=this.surface.exposed(pt.center,localView.clone().sub(pt.center).normalize())
        if(focus&&!visible){
          this.markerRing.visible=false
          put(p,pt.m.id+' · 中心被遮挡','#885322')
        }else if(visible)put(p,pt.m.id,focus?'#1e55c8':'rgba(29,50,77,.84)')
      }
    }
  }
  loop(t){
    requestAnimationFrame(this.loop)
    this.cb.tick(t)
    this.track.update()
    if(!this.project||!this.surface)return
    try{
      if(this.filmDirty&&!this.pendingStrip&&t-this.lastShot>=1000/30){
        this.filmDirty=false;this.lastShot=t
        this.pendingStrip=this.strip.draw(this.project.scene,this,this.items,this.frame??0)
          .catch(e=>this.cb.error(e.message)).finally(()=>{this.pendingStrip=null})
      }
      if(this.dirty){
        this.dirty=false
        const sphere=this.air.geometry.boundingSphere
        this.lamp.apply(this.project.scene.imaging,sphere.center.clone().applyQuaternion(this.model.quaternion).add(this.model.position),sphere.radius)
        this.overlays();this.renderer.render(this.world,this.cam)
      }
    }catch(e){this.dirty=false;this.filmDirty=false;this.cb.error(e.message)}
  }
}
function nice(n){
  const f=10**Math.floor(Math.log10(n)),k=n/f
  return (k>=5?5:k>=2?2:1)*f
}
