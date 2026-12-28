import * as T from 'three'
import {V,motionAt,tick} from './project.js'
import {lamps,lightingGL,StripLight} from './preview-optics.js'

// 同一份表面三角形用于三维窗口和四机小图。片元在机体系内按实际半径判断。
const vert=String.raw`
varying vec3 worldAt;
#ifdef MARK
attribute vec3 center;
attribute vec2 radius;
attribute float bad;
varying vec3 delta;
varying vec2 radii;
varying float problem;
#endif
void main(){
  worldAt=(modelMatrix*vec4(position,1.)).xyz;
  #ifdef MARK
  delta=position-center;radii=radius;problem=bad;
  #endif
  gl_Position=projectionMatrix*viewMatrix*vec4(worldAt,1.);
}`
const fragment=String.raw`
uniform vec3 sun;
uniform float body,ambient;
varying vec3 worldAt;
${lightingGL}
#ifdef MARK
varying vec3 delta;
varying vec2 radii;
varying float problem;
#endif
void main(){
  float albedo=body;
  vec3 n=normalize(cross(dFdx(worldAt),dFdy(worldAt)));
  #ifdef MARK
  float dist=length(delta);
  if(dist>radii.y)discard;
  albedo=(radii.x>0.&&dist<radii.x)?1.:0.;
  #ifdef DESIGN
  gl_FragColor=vec4(problem>.5?vec3(.89,.16,.08):mix(vec3(.028,.040,.065),vec3(1.),albedo),1.);
  return;
  #endif
  #endif
  gl_FragColor=vec4(vec3(lit(n,albedo)),1.);
}`
export function physicalMaterial(mark=false,design=false){
  return new T.ShaderMaterial({
    defines:{...(mark?{MARK:1}:{}),...(design?{DESIGN:1}:{})},side:T.DoubleSide,
    uniforms:{sun:{value:new T.Vector3()},ambient:{value:.68},body:{value:.86},...lamps()},
    vertexShader:vert,fragmentShader:fragment,depthWrite:!mark,polygonOffset:mark,polygonOffsetFactor:mark?-.5:0,polygonOffsetUnits:mark?-2:0
  })
}
export function markGeometry(surface,report){
  let count=0
  for(const p of report.patches)count+=p.faces.size*3
  const positions=new Float32Array(count*3),centers=new Float32Array(count*3),
    radii=new Float32Array(count*2),warnings=new Float32Array(count)
  const {idx,pos}=surface.mesh
  let i=0
  for(const p of report.patches){
    for(const f of p.faces)for(let j=0;j<3;j++,i++){
      const k=3*idx[3*f+j]
      positions[i*3]=pos[k];positions[i*3+1]=pos[k+1];positions[i*3+2]=pos[k+2]
      p.center.toArray(centers,i*3)
      radii[i*2]=p.m.style==='white_on_black'?p.m.radius:0
      radii[i*2+1]=p.r
      warnings[i]=report.issues.has(p.m.id)?1:0
    }
  }
  const g=new T.BufferGeometry()
  for(const [k,data,n] of [['position',positions,3],['center',centers,3],['radius',radii,2],['bad',warnings,1]])g.setAttribute(k,new T.BufferAttribute(data,n))
  return g
}
// 像素中心为 (0,0)。显示预览在原传感器外再保留一圈视场供反畸变采样。
export function calibrated(camera,c,near,far,pad=1){
  const [fx,fy,cx,cy]=c.K
  const l=(c.width*(1-pad)/2-cx-.5)*near/fx,r=(c.width*(1+pad)/2-cx-.5)*near/fx
  const top=(cy+.5-c.height*(1-pad)/2)*near/fy,bottom=(cy+.5-c.height*(1+pad)/2)*near/fy
  camera.position.fromArray(c.eye)
  camera.up.fromArray(c.up)
  camera.lookAt(V(c.target))
  camera.updateMatrixWorld()
  camera.near=near;camera.far=far
  camera.projectionMatrix.makePerspective(l,r,top,bottom,near,far)
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert()
}
// 反算 Brown 畸变。超出小图取样范围或没有收敛的像素用斜线标识。
const lens=String.raw`
varying vec2 tex;
uniform sampler2D image;
uniform vec4 K,D;
uniform vec2 dims;
uniform float k3,pad,shade;
uniform vec3 grain;
void main(){
  vec2 a=(tex*dims-vec2(.5)-K.zw)/K.xy;
  vec2 p=a;
  bool ok=true;
  for(int i=0;i<9;i++){
    float x=p.x,y=p.y, r=dot(p,p);
    float h=1.+r*(D.x+r*(D.y+r*k3));
    float g=2.*(D.x+r*(2.*D.y+3.*r*k3));
    vec2 e=h*p+vec2(2.*D.z*x*y+D.w*(r+2.*x*x),D.z*(r+2.*y*y)+2.*D.w*x*y)-a;
    float a11=h+x*x*g+2.*D.z*y+6.*D.w*x;
    float a22=h+y*y*g+6.*D.z*y+2.*D.w*x;
    float a12=x*y*g+2.*D.z*x+2.*D.w*y;
    float det=a11*a22-a12*a12;
    if(abs(det)<1.e-9){ok=false;break;}
    if(dot(e*K.xy,e*K.xy)<1.e-5)break;
    p-=vec2(a22*e.x-a12*e.y,-a12*e.x+a11*e.y)/det;
    if(i==8)ok=false;
  }
  vec2 u=(((p*K.xy+K.zw+vec2(.5))/dims)-.5)/pad+.5;
  if(!ok||!(min(u.x,u.y)>=0.&&max(u.x,u.y)<=1.)){
    float band=step(.5,fract((gl_FragCoord.x+gl_FragCoord.y)/9.));
    gl_FragColor=vec4(mix(vec3(.26,.31,.4),vec3(.72,.49,.31),band),1.);
  }else{
    float fall=1.+shade*dot(a,a);
    float y=texture2D(image,vec2(u.x,1.-u.y)).r*255./(fall*fall);
    if(grain.x>0.||grain.y>0.){
      vec2 cell=floor(gl_FragCoord.xy)+vec2(5.,11.)*grain.z;
      vec3 h=fract(vec3(cell.xyx)*vec3(.1031,.11369,.13787));
      h+=dot(h,h.yzx+19.19);
      vec2 r=fract((h.xx+h.yz)*h.zy);
      float z=sqrt(-2.*log(max(.0000001,r.x)))*cos(6.2831853*r.y);
      y+=z*sqrt(grain.x*grain.x+grain.y*grain.y*y/128.);
    }
    gl_FragColor=vec4(vec3(y/255.),1.);
  }
}`
export class CameraStrip {
  constructor(renderer){
    this.renderer=renderer
    this.light=new StripLight()
    this.sensor=new T.PerspectiveCamera()
    this.sensor.layers.set(1)
    this.pass=new T.Scene();this.composite=new T.OrthographicCamera(-1,1,1,-1,0,2)
    // 保留亮区超过传感器上限的光强，经过镜头衰减后再量化。
    this.obj=new T.WebGLRenderTarget(4,4,{depthBuffer:true,type:T.HalfFloatType})
    this.dest=new T.WebGLRenderTarget(4,4,{depthBuffer:false})
    this.uniforms={image:{value:this.obj.texture},K:{value:new T.Vector4()},D:{value:new T.Vector4()},
      k3:{value:0},dims:{value:new T.Vector2()},pad:{value:1.3},shade:{value:0},grain:{value:new T.Vector3()}}
    this.pass.add(new T.Mesh(new T.PlaneGeometry(2,2),new T.ShaderMaterial({
      uniforms:this.uniforms,
      vertexShader:'varying vec2 tex;void main(){tex=uv;gl_Position=vec4(position.xy,0.,1.);}',fragmentShader:lens,
      depthWrite:false,depthTest:false
    })))
    this.buffers=new WeakMap()
  }
  render(air,s,c,time,canvas,refresh){
    const {world,model}=air,scale=air.surface.span
    const r=this.renderer,u=this.uniforms,pad=c.dist.some(x=>x!==0)?1.4:1
    const width=Math.round(Math.min(600,Math.max(128,canvas.clientWidth*(window.devicePixelRatio||1)*1.3)))
    const height=Math.round(Math.max(1,Math.min(500,width*c.height/c.width)))
    const w=Math.max(1,Math.round(height*c.width/c.height)>600?width:Math.round(height*c.width/c.height)),h=height
    const px=w*h
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
    u.K.value.fromArray(c.K);u.D.value.fromArray(c.dist);u.k3.value=c.dist[4];u.dims.value.set(c.width,c.height);u.pad.value=pad
    const [fx,fy,cx,cy]=c.K,im=s.imaging
    const far=(Math.max(cx,c.width-1-cx)/fx)**2+(Math.max(cy,c.height-1-cy)/fy)**2
    u.shade.value=im.falloff&&far>0?(1/Math.sqrt(1-im.falloff)-1)/far:0
    // 小图显示像素均值的近似噪声；原图另按每个传感器像素进行泊松抽样。
    const factor=Math.min(1,Math.sqrt(px/(c.width*c.height)))
    let phase=(s.seed+Math.round(time*1e6))>>>0
    for(const ch of c.id)phase=(Math.imul(phase,31)+ch.charCodeAt(0))>>>0
    u.grain.value.set(im.noise*factor,(im.shot_noise||0)*factor,phase%65536)
    this.obj.setSize(Math.ceil(w*pad*1.35),Math.ceil(h*pad*1.35));this.dest.setSize(w,h)
    const pose=motionAt(s,time)
    model.position.fromArray(pose.p);model.quaternion.fromArray(pose.q)
    if(refresh)this.light.light(r,model,air.photo.material,air.dotsPhoto.material,im)
    // 沿视轴收紧深度范围，避免近裁剪面离相机太近时薄翼前后表面相互覆盖。
    const volume=air.surface.geo.boundingSphere
    const eye=V(c.eye)
    const dist=volume.center.clone().applyQuaternion(model.quaternion).add(model.position).sub(eye).dot(V(c.target).sub(eye).normalize())
    const near=Math.max(scale*1e-5,dist-volume.radius*1.01)
    calibrated(this.sensor,c,near,Math.max(near*2,dist+volume.radius*1.01),pad)
    const gray=s.imaging.background/255
    r.setRenderTarget(this.obj);r.setClearColor(new T.Color(gray,gray,gray),1)
    r.render(world,this.sensor)
    r.setRenderTarget(this.dest);r.render(this.pass,this.composite)
    // 每台相机独用一块读回区，四路都提交后再等待显卡，避免阻塞主画面。
    let pixels=this.buffers.get(canvas)
    if(pixels?.length!==px*4){
      pixels=new Uint8Array(px*4)
      this.buffers.set(canvas,pixels)
    }
    const read=r.readRenderTargetPixelsAsync(this.dest,0,0,w,h,pixels)
    r.setRenderTarget(null)
    return read.then(()=>{
      const data=new Uint8ClampedArray(pixels.buffer)
      return ()=>canvas.getContext('2d',{alpha:false}).putImageData(new ImageData(data,w,h),0,0)
    })
  }
  draw(s,air,items,i){
    const group=air.model,op=group.position.clone(),oq=group.quaternion.clone(),r=this.renderer
    const bg=r.getClearColor(new T.Color()),alpha=r.getClearAlpha()
    const visible=group.visible,shadow=r.shadowMap.enabled;r.shadowMap.enabled=false;group.visible=true
    let previous
    const pending=[]
    try{
      for(const [index,canvas] of items){
        const c=s.cameras[index],t=tick(s,c,i)+c.exposure/2
        const bad=s.trajectory.length>1&&(t<s.trajectory[0].t||t>s.trajectory.at(-1).t)
        const reason=c.drop.includes(i)?'本帧丢弃':bad?'超出轨迹':''
        canvas.closest('.monitor').classList.toggle('unseen',!!reason)
        canvas.nextElementSibling.textContent=reason
        if(!reason){
          pending.push(this.render(air,s,c,t,canvas,t!==previous))
          previous=t
        }
      }
    }finally{
      group.position.copy(op);group.quaternion.copy(oq);group.visible=visible;group.updateMatrixWorld()
      r.setRenderTarget(null);r.setClearColor(bg,alpha);r.shadowMap.enabled=shadow
    }
    // 拉齐同一时刻的机位再显示。工程切换后丢弃原工程的读回结果。
    return Promise.all(pending).then(paints=>{
      if(air.items===items&&air.project.scene===s)for(const paint of paints)paint()
    })
  }
}
