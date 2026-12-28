import {Vector3,Quaternion,Box3} from 'three'
import {spline,evaluate} from './motion.js'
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
// 曲线参数为每段的 0 到 1。用导数控制点限制最大弦差，包含关键帧之间的摆动。
function curvature({controls,lower}){
  const diff=(values,k)=>values.slice(1).map((b,i)=>b.map((x,j)=>k*(x-values[i][j])))
  const d=diff(controls,3),dd=diff(d,2)
  const max=(v,i,j)=>Math.max(...v.map(x=>Math.hypot(...x.slice(i,j))))
  const speed=max(d,3)/lower
  // 对单位化四元数 r，旋转点 r p r* 的二阶导数不超过
  // 2 |p| (|r''| + |r'|²)，其中 |r''| ≤ |q''|/min|q| + 3 speed²。
  return [max(dd,0,3),2*max(dd,3)/lower+8*speed*speed]
}
export function fitTrajectory(surface,keys,include,mode='linear'){
  if(!surface.enclosure)surface.enclosure=enclosure(surface.mesh)
  const points=surface.enclosure,v=new Vector3()
  const origin=new Vector3(),rot=new Quaternion()
  if(keys.length===1){
    origin.fromArray(keys[0].p);rot.fromArray(keys[0].q)
    for(const p of points)include(v.copy(p).applyQuaternion(rot).add(origin))
    include(origin);return
  }
  if(mode==='cubic'){
    const radii=points.map(p=>p.length())
    for(const part of spline(keys)){
      const [pos,angle]=curvature(part)
      // 限制取景计算量，误差界始终按实际分段数计算。
      const n=Math.min(96,Math.max(1,Math.ceil(Math.sqrt((pos/surface.span+angle)*50))))
      const k=1/(8*n*n)
      for(let i=0;i<=n;i++){
        const {p,q}=evaluate(part,i/n)
        origin.fromArray(p);rot.fromArray(q)
        for(let j=0;j<points.length;j++)
          include(v.copy(points[j]).applyQuaternion(rot).add(origin),k*(pos+angle*radii[j]))
        include(origin,k*pos)
      }
    }
    return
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
