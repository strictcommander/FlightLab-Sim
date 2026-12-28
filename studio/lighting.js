// 交互视图用一张随模型范围收紧的阴影贴图。原片由成像器逐条追踪圆灯到表面的光线。
import * as T from 'three'

export class PreviewLamp{
  constructor(renderer,scene,skin,studioLights){
    this.renderer=renderer
    this.skin=skin
    this.studioLights=studioLights
    this.normalMaterial=skin.material
    this.surface=new T.MeshStandardMaterial({color:0xe5ebf2,side:T.DoubleSide,metalness:0})
    this.surface.shadowSide=T.DoubleSide
    const lamp=this.lamp=new T.SpotLight(0xfff8ec,0,0,Math.PI*.49,.95,2)
    this.ambient=new T.AmbientLight(0xe6f0ff,0)
    lamp.castShadow=true
    lamp.shadow.mapSize.set(1536,1536)
    lamp.shadow.bias=-.00008
    renderer.shadowMap.type=T.PCFShadowMap
    scene.add(lamp,lamp.target,this.ambient)
    this.enabled=false
    lamp.visible=this.ambient.visible=false
    this.exposure=new T.Vector3()
  }
  apply(image,center,radius){
    const cfg=image.lamp,on=!!cfg?.enabled
    const {lamp,renderer,skin}=this
    if(this.enabled!==on){
      this.enabled=on
      for(const l of this.studioLights)l.visible=!on
      lamp.visible=this.ambient.visible=on
      skin.material=on?this.surface:this.normalMaterial
      renderer.shadowMap.enabled=skin.castShadow=skin.receiveShadow=on
    }
    if(!on)return
    const n=this.exposure.fromArray(image.light).normalize()
    lamp.target.position.fromArray(cfg.target)
    lamp.position.copy(lamp.target.position).addScaledVector(n,cfg.distance)
    const d=lamp.position.distanceTo(center),f=cfg.distance
    const off=center.clone().sub(lamp.position)
    const axial=-off.dot(n)
    const lateral=off.addScaledVector(n,axial).length()
    const cone=Math.atan2(lateral+radius,axial-radius)
    lamp.shadow.focus=Math.min(1,cone/lamp.angle)
    lamp.shadow.camera.near=Math.max(f*.00005,axial-radius*1.1)
    lamp.shadow.camera.far=Math.max(lamp.shadow.camera.near*2,d+radius*1.1)
    lamp.shadow.camera.updateProjectionMatrix()
    lamp.shadow.normalBias=radius*.0015
    lamp.shadow.radius=1+14*cfg.radius/f
    lamp.intensity=Math.PI*(1-image.ambient)*cfg.strength*f*f
    this.ambient.intensity=Math.PI*image.ambient**1.65
    this.surface.color.setRGB(.96*image.body/255,.98*image.body/255,image.body/255)
    this.surface.roughness=cfg.roughness
  }
}
