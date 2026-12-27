import {Vector3,Quaternion,Box3} from 'three'
import {V} from './project.js'

// 每个小包围盒都包住分区内全部顶点。任一时刻只需检查盒角，
// 因为视锥的四个边界是线性不等式，三角形内部不会超过三个顶点的最大值。
function enclosure(mesh){
  const {pos,bb}=mesh,boxes=new Map(),v=new Vector3()
  for(let i=0;i<pos.length;i+=3){
    let key=0
    for(let d=0;d<3;d++){
      const u=bb.size[d]?(pos[i+d]-bb.lo[d])/bb.size[d]:0
      key=key*5+Math.min(4,Math.floor(5*u))
    }
    if(!boxes.has(key))boxes.set(key,new Box3())
    boxes.get(key).expandByPoint(v.fromArray(pos,i))
  }
  const points=[]
  for(const {min,max} of boxes.values()){
    for(const x of [min.x,max.x])for(const y of [min.y,max.y])for(const z of [min.z,max.z])
      points.push(new Vector3(x,y,z))
  }
  return points
}
export function fitTrajectory(surface,keys,include){
  if(!surface.enclosure)surface.enclosure=enclosure(surface.mesh)
  const points=surface.enclosure,v=new Vector3()
  const origin=new Vector3(),rot=new Quaternion()
  if(keys.length===1){
    origin.fromArray(keys[0].p);rot.fromArray(keys[0].q)
    for(const p of points)include(v.copy(p).applyQuaternion(rot).add(origin))
    include(origin);return
  }
  for(let j=1;j<keys.length;j++){
    const a=keys[j-1],b=keys[j],start=new Quaternion(...a.q),end=new Quaternion(...b.q)
    const base=V(a.p),tip=V(b.p),angle=start.angleTo(end)
    const n=Math.max(1,Math.ceil(angle/(Math.PI/12)))
    // 曲线与弦的偏差上界是最大二阶导数乘以步长平方除以 8。
    // 位移插值的二阶导数为零，转动项的上界是角度平方乘以该点到原点的距离。
    const factor=(angle/n)**2/8
    for(let i=0;i<=n;i++){
      origin.lerpVectors(base,tip,i/n);rot.slerpQuaternions(start,end,i/n)
      for(const p of points)include(v.copy(p).applyQuaternion(rot).add(origin),factor*p.length())
      include(origin)
    }
  }
}
