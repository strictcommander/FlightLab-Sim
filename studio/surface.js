// 所有面编号都属于输入网格。空间索引仅间接访问，不允许为加速而重排面表。
import {BufferGeometry,BufferAttribute,Vector3,Triangle,Plane,Ray,DoubleSide} from 'three'
import {MeshBVH} from 'three-mesh-bvh'
import {diskRadius,need,V,checkLayout} from './project.js'
const vec=()=>new Vector3()
const clamp=x=>Math.min(1,Math.max(0,x))
function edgeKey(n,a,b){return a<b?a*n+b:b*n+a}
function segDistanceSq(p,a,b){
  const ab=vec().subVectors(b,a),t=clamp(vec().subVectors(p,a).dot(ab)/ab.lengthSq())
  return ab.multiplyScalar(t).add(a).distanceToSquared(p)
}
function inside(p,bb,zone){
  const x=(p.x-bb.lo[0])/bb.size[0],y=p.y
  return zone==='front'?x>=2/3:zone==='mid'?x>=1/3&&x<2/3:zone==='rear'?x<1/3:
    zone==='left'?y>0:zone==='right'?y<0:true
}
// 将球和三角面相交的圆盘与另一圆盘做精确可行性判断。
// 三角形某条边同时经过两圆盘，或两圆盘的公共部分完全位于三角形内。
function segmentInterval(a,b,center,r){
  const d=b.clone().sub(a),m=a.clone().sub(center),den=d.lengthSq()
  const dot=m.dot(d),delta=dot*dot-den*(m.lengthSq()-r*r)
  if(delta<0)return null
  const u=Math.sqrt(delta)
  return [Math.max(0,(-dot-u)/den),Math.min(1,(-dot+u)/den)]
}
function disksMeet(t,p,r,q,s){
  const plane=t.getPlane(new Plane()),a=plane.projectPoint(p,vec()),b=plane.projectPoint(q,vec())
  const x=r*r-p.distanceToSquared(a),y=s*s-q.distanceToSquared(b)
  if(x<=0||y<=0)return false
  const d=a.distanceTo(b),u=Math.sqrt(x),v=Math.sqrt(y)
  if(d>=u+v)return false
  if((d<=v&&t.containsPoint(a))||(d<=u&&t.containsPoint(b)))return true
  const ends=[t.a,t.b,t.c,t.a]
  for(let i=0;i<3;i++){
    const f=segmentInterval(ends[i],ends[i+1],p,r),g=segmentInterval(ends[i],ends[i+1],q,s)
    if(f&&g&&Math.max(f[0],g[0])<Math.min(f[1],g[1]))return true
  }
  if(d<=Math.abs(u-v))return false
  const e=b.clone().sub(a).normalize(),off=(x-y+d*d)/(2*d)
  const mid=a.clone().addScaledVector(e,off)
  const side=vec().crossVectors(plane.normal,e).multiplyScalar(Math.sqrt(Math.max(0,x-off*off)))
  return t.containsPoint(mid.clone().add(side))||t.containsPoint(mid.sub(side))
}
export function intersects(surface,a,b){
  if(a.center.distanceToSquared(b.center)>=(a.r+b.r)**2)return false
  if(a.faces.size>b.faces.size)[a,b]=[b,a]
  for(const k of a.faces)if(b.faces.has(k)&&disksMeet(surface.tri(k),a.center,a.r,b.center,b.r))return true
  return false
}
// 正向引擎要求有共同面片的两球内部不相交，即使交集位于该三角形之外。
export function sharesSupport(a,b){
  if(a.center.distanceToSquared(b.center)>=(a.r+b.r)**2)return false
  if(a.faces.size>b.faces.size)[a,b]=[b,a]
  for(const k of a.faces)if(b.faces.has(k))return true
  return false
}
export class Surface{
  constructor(mesh){
    this.mesh=mesh
    const {pos,idx,bb}=mesh
    this.N=pos.length/3;this.span=Math.hypot(...bb.size)
    need(Number.isSafeInteger(this.N*this.N),'顶点数量过多，无法可靠建立边索引')
    this.geo=new BufferGeometry()
    this.geo.setIndex(new BufferAttribute(idx,1))
    this.geo.setAttribute('position',new BufferAttribute(new Float32Array(pos),3))
    this.geo.computeBoundingBox();this.geo.computeBoundingSphere()
    this.tree=new MeshBVH(this.geo,{indirect:true,maxLeafTris:8})
    this.geo.boundsTree=this.tree
    this.edges=new Map()
    this.area=new Float64Array(idx.length/3)
    let sum=0
    for(let i=0;i<this.area.length;i++){
      const t=this.tri(i),a=t.getArea()
      need(Number.isFinite(a)&&a>0,'模型含零面积三角面')
      this.area[i]=sum+=a
      for(let j=0;j<3;j++){
        const key=edgeKey(this.N,idx[i*3+j],idx[i*3+(j+1)%3]),old=this.edges.get(key)
        if(old===undefined)this.edges.set(key,i)
        else if(typeof old==='number')this.edges.set(key,[old,i])
        else old.push(i)
      }
    }
    this.totalArea=sum
    this.axisCut=null
  }
  release(){this.geo.boundsTree=null;this.geo.dispose();this.edges.clear()}
  tri(i){
    const {pos,idx}=this.mesh
    return new Triangle(vec().fromArray(pos,3*idx[3*i]),vec().fromArray(pos,3*idx[3*i+1]),vec().fromArray(pos,3*idx[3*i+2]))
  }
  point(m){
    const t=this.tri(m.face),b=m.bary
    return vec().addScaledVector(t.a,b[0]).addScaledVector(t.b,b[1]).addScaledVector(t.c,b[2])
  }
  // 从点击射线重新用双精度顶点求交，消除显示缓冲区的单精度误差。
  hit(ray){
    const h=this.tree.raycastFirst(ray,DoubleSide)
    if(!h)return null
    return this.locate(h.faceIndex,h.point)
  }
  locate(face,point){
    const t=this.tri(face),p=t.closestPointToPoint(point,vec())
    const k=t.getBarycoord(p,vec())
    need(k,'选到退化三角面')
    const b=k.toArray().map(clamp),s=b.reduce((a,b)=>a+b,0)
    return {face,bary:b.map(x=>x/s)}
  }
  // 沿与半径球相交的公共边扩散；同一空间中分离的两层表面不能互相染色。
  patch(m){
    const {idx}=this.mesh,center=this.point(m),r=diskRadius(m),faces=new Set([m.face])
    let open=false
    for(const face of faces){
      const t=this.tri(face),v=[t.a,t.b,t.c,t.a]
      for(let j=0;j<3;j++){
        if(segDistanceSq(center,v[j],v[j+1])>r*r)continue
        const adjacent=this.edges.get(edgeKey(this.N,idx[3*face+j],idx[3*face+(j+1)%3]))
        if(typeof adjacent==='number'){open=true;continue}
        for(const other of adjacent)faces.add(other)
      }
    }
    return {m,faces,center,r,open}
  }
  exposed(center,direction){
    const ray=new Ray(center.clone().addScaledVector(direction,2*this.span),direction.clone().negate())
    const h=this.tree.raycastFirst(ray,DoubleSide)
    return !!h&&h.point.distanceTo(center)<this.span*1e-6
  }
  allowed(p,zone){
    if(!inside(p,this.mesh.bb,zone))return false
    const up=V([0,0,1])
    if(zone==='top')return this.exposed(p,up)
    if(zone==='bottom')return this.exposed(p,up.negate())
    return [[0,0,1],[0,0,-1],[0,1,0],[0,-1,0],[1,0,0],[-1,0,0]].some(d=>this.exposed(p,V(d)))
  }
  mirrored(m,tol){
    const p=this.point(m);p.y*=-1
    const h=this.tree.closestPointToPoint(p,{})
    if(!h)return null
    // 公共最近点接口已经返回原网格面号，和拾取射线的编号一致。
    const o=this.locate(h.faceIndex,p)
    if(this.point(o).distanceTo(p)>tol+this.span*1e-10)return null
    return o
  }
  sample(random){
    const a=this.area,s=random()*this.totalArea
    let lo=0,hi=a.length-1
    while(lo<hi){const k=(lo+hi)>>1;if(s<a[k])hi=k;else lo=k+1}
    const r=Math.sqrt(random()),t=random()
    return {face:lo,bary:[1-r,r*(1-t),r*t]}
  }
  centerSample(random){
    if(!this.axisCut){
      let total=0
      const segments=[]
      for(let f=0;f<this.area.length;f++){
        const tri=this.tri(f),v=[tri.a,tri.b,tri.c,tri.a],hit=[]
        for(let j=0;j<3;j++){
          const a=v[j],b=v[j+1]
          if(a.y===0)hit.push(a)
          if(a.y*b.y<0)hit.push(a.clone().lerp(b,-a.y/(b.y-a.y)))
        }
        if(hit.length===2){
          total+=hit[0].distanceTo(hit[1])
          segments.push({face:f,a:hit[0],b:hit[1],total})
        }
      }
      need(total>0,'原点所在的机体中面与模型没有交线，无法放置奇数个对称标记')
      this.axisCut={segments,total}
    }
    const {segments,total}=this.axisCut,u=random()*total
    let l=0,r=segments.length-1
    while(l<r){const m=(l+r)>>1;if(segments[m].total>u)r=m;else l=m+1}
    const line=segments[l]
    return this.locate(line.face,line.a.clone().lerp(line.b,random()))
  }
}
export function audit(surface,markers,spacing=0){
  const patches=markers.map(m=>surface.patch(m)),issues=new Map(),conflicts=new Set(),open=new Set()
  function warn(id,text){if(!issues.has(id))issues.set(id,[]);issues.get(id).push(text)}
  for(const [i,p] of patches.entries()){
    if(p.open){warn(p.m.id,'接触网格开放边');open.add(p.m.id)}
    for(let j=0;j<i;j++){
      const q=patches[j]
      const why=sharesSupport(p,q)?(intersects(surface,p,q)?'贴面重叠':'同面半径范围交叠'):p.center.distanceTo(q.center)<spacing-1e-10?'中心间距不足':''
      if(why){conflicts.add(p.m.id);conflicts.add(q.m.id);warn(q.m.id,why+' · '+p.m.id);warn(p.m.id,why+' · '+q.m.id)}
    }
  }
  return {patches,issues,conflicts,open}
}
function seeded(seed){
  let x=seed>>>0
  return ()=>{
    x=x+0x6D2B79F5|0
    let r=Math.imul(x^x>>>15,1|x)
    r^=r+Math.imul(r^r>>>7,61|r)
    return ((r^r>>>14)>>>0)/4294967296
  }
}
export function makeMarker(o,style,id,where){
  const m={id,face:where.face,bary:where.bary,style,radius:o.diameter/2000}
  if(m.style==='white_on_black'){m.outer_radius=m.radius;m.radius*=o.inner}
  return m
}
export function allocate(surface,o){
  checkLayout(o)
  need(!o.symmetric||!['left','right'].includes(o.zone),'左右对称不能与单侧区域同时使用')
  const rand=seeded(o.seed),patches=[],budget=Math.max(2000,320*o.count)
  const lists=[]
  let n=o.count
  if(o.symmetric&&n%2===1){lists.push(1);n--}
  while(n){const k=o.symmetric?2:1;lists.push(k);n-=k}
  let white=Math.round(o.whiteFraction*o.count)
  if(o.style==='mixed'&&o.symmetric&&o.count%2===0)white=2*Math.round(white/2)
  const groups=lists.map((size,i)=>({size,white:false,zone:o.zone==='both'?(i%2?'bottom':'top'):o.zone}))
  if(o.style==='mixed'){
    if(o.symmetric&&o.count%2===1&&white%2===1){groups[0].white=true;white--}
    const pool=groups.filter(g=>!o.symmetric||g.size===2)
    for(let i=pool.length-1;i>0;i--){const j=Math.floor(rand()*(i+1));[pool[i],pool[j]]=[pool[j],pool[i]]}
    for(const g of pool)if(white>=g.size){g.white=true;white-=g.size}
  }
  let tried=0
  const separated=(a,b)=>a.center.distanceTo(b.center)+1e-10>=o.padding/1000&&!sharesSupport(a,b)
  for(const g of groups){
    const style=o.style==='mixed'?(g.white?'white_on_black':'black'):o.style
    let found=false
    while(tried<budget){
      tried++
      const m=o.symmetric&&g.size===1?surface.centerSample(rand):surface.sample(rand)
      const pt=surface.point(m)
      if(g.size===2&&pt.y<=0)continue
      if(!surface.allowed(pt,g.zone))continue
      const pair=[m]
      if(g.size===2){
        const twin=surface.mirrored(m,o.tolerance/1000)
        if(!twin||surface.point(twin).y>=0||!surface.allowed(surface.point(twin),g.zone))continue
        pair.push(twin)
      }
      const cand=pair.map((a,j)=>surface.patch(makeMarker(o,style,'M'+String(patches.length+j+1).padStart(3,'0'),a)))
      if(cand.some((a,i)=>a.open||patches.some(b=>!separated(a,b))||i>0&&!separated(a,cand[0])))continue
      patches.push(...cand);found=true;break
    }
    need(found,'在 '+tried+' 次采样内只找到 '+patches.length+' / '+o.count+' 个满足条件的位置。请调整间距、分区或数量。原布局已保留。')
  }
  return patches.map(p=>p.m)
}
