// 相机小图在曝光中点求一次照明。圆灯与正式成像器取相同的四个面元，
// 遮挡在显卡用深度图近似。需要可复现的逐像素强度时使用精确预览。
import * as T from 'three'

const side=768
const indices=[0,1,2,3]
export function lamps(){
  const values={emitters:{value:0},power:{value:0},a2:{value:0}}
  for(const i of indices){
    values['lampPos'+i]={value:new T.Vector3()}
    values['lampMap'+i]={value:null}
    values['lampMatrix'+i]={value:new T.Matrix4()}
    values['lampStep'+i]={value:0}
  }
  return values
}
export const lightingGL=String.raw`
uniform int emitters;
uniform float power,a2;
`+indices.map(i=>
   'uniform vec3 lampPos'+i+'; uniform sampler2D lampMap'+i+'; uniform mat4 lampMatrix'+i+'; uniform float lampStep'+i+';'
).join('\n')+String.raw`
float incident(sampler2D depths,mat4 projection,vec3 source,float cell,
               vec3 n,vec3 view,float color,float gv){
  vec3 d=source-worldAt;
  float d2=dot(d,d);
  vec3 l=d*inversesqrt(d2);
  float nl=dot(n,l),emit=dot(sun,l);
  if(nl<=0.0||emit<=0.0)return 0.0;
  // 以灯面视锥的像素大小计算法向偏移，避免物体把自身的离散深度误当遮挡。
  float z=(projection*vec4(worldAt,1.)).w;
  vec4 q=projection*vec4(worldAt+n*(cell*z),1.);
  vec3 uvz=.5*(q.xyz/q.w+1.);
  if(q.w>0.&&all(greaterThanEqual(uvz.xy,vec2(0.)))&&all(lessThanEqual(uvz.xy,vec2(1.)))
      &&uvz.z>texture2D(depths,uvz.xy).r+0.000001)return 0.;
  vec3 h=normalize(l+view);
  float nh=clamp(dot(n,h),0.,1.);
  float gl=2.*nl/(nl+sqrt(a2+(1.-a2)*nl*nl));
  float v=1.-clamp(dot(view,h),0.,1.);
  float F=.04+.96*v*v*v*v*v;
  float s=1.+nh*nh*(a2-1.);
  return ((1.-F)*color*nl+.25*F*gv*gl*a2/(s*s))*emit/d2;
}
float lit(vec3 normal,float color){
  if(emitters==0)return color*(ambient+(1.-ambient)*max(0.,dot(normal,sun)));
  vec3 view=normalize(cameraPosition-worldAt);
  float nv=clamp(dot(normal,view),0.,1.);
  float gv=2./(nv+sqrt(a2+(1.-a2)*nv*nv));
  float sum=0.;
`+indices.map(i=>'  if(emitters>'+i+')sum+=incident(lampMap'+i+',lampMatrix'+i+',lampPos'+i+',lampStep'+i+',normal,view,color,gv);').join('\n')+String.raw`
  return color*ambient+power*sum/float(emitters);
}
`

export class StripLight{
  constructor(){
    this.view=new T.PerspectiveCamera()
    this.scene=new T.Scene()
    this.caster=new T.Mesh(undefined,new T.MeshBasicMaterial({colorWrite:false,side:T.DoubleSide}))
    this.scene.add(this.caster)
    this.buffers=[]
  }
  light(renderer,group,material,dots,image){
    const {view,scene,caster,buffers}=this
    const cfg=image.lamp,u=material.uniforms
    const n=u.sun.value.fromArray(image.light).normalize()
    u.emitters.value=cfg?.enabled?(cfg.radius?4:1):0
    u.body.value=image.body/255
    u.ambient.value=image.ambient
    if(cfg?.enabled){
      const {radius,distance,strength,roughness}=cfg
      const center=new T.Vector3(...cfg.target).addScaledVector(n,distance)
      const components=n.toArray().map(Math.abs)
      const axis=new T.Vector3().setComponent(components.indexOf(Math.min(...components)),1)
      const a=n.clone().cross(axis).normalize(),b=n.clone().cross(a)
      const r=radius/Math.SQRT2
      u.power.value=(1-image.ambient)*strength*distance*distance
      u.a2.value=roughness**4
      caster.position.copy(group.position)
      caster.quaternion.copy(group.quaternion)
      caster.geometry=group.children[0].geometry
      const bounds=caster.geometry.boundingSphere
      const mid=bounds.center.clone().applyQuaternion(group.quaternion).add(group.position)
      const ball=bounds.radius*1.02
      for(let i=0;i<u.emitters.value;i++){
        if(!buffers[i]){
          const depth=new T.DepthTexture(side,side,T.UnsignedIntType)
          depth.minFilter=depth.magFilter=T.NearestFilter
          buffers[i]=new T.WebGLRenderTarget(side,side,{depthTexture:depth,depthBuffer:true})
        }
        const location=u['lampPos'+i].value.copy(center).addScaledVector(i<2?a:b,i%2?-r:r)
        const d=location.distanceTo(mid)
        const theta=d>ball?Math.asin(ball/d):Math.PI*.499
        view.position.copy(location)
        view.up.copy(axis)
        view.lookAt(d>ball?mid:location.clone().sub(n))
        view.near=Math.max(d-ball,ball*.0001)
        view.far=d+ball
        view.fov=T.MathUtils.radToDeg(2*theta)
        view.updateProjectionMatrix()
        renderer.setRenderTarget(buffers[i])
        renderer.render(scene,view)
        u['lampMatrix'+i].value.multiplyMatrices(view.projectionMatrix,view.matrixWorldInverse)
        u['lampMap'+i].value=buffers[i].depthTexture
        u['lampStep'+i].value=2*Math.tan(theta)/side
      }
    }
    // 圆点和机体使用同一套光照，黑色墨点也可以出现高光。
    for(const name of Object.keys(u))dots.uniforms[name].value=u[name].value
  }
}
