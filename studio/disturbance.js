// 无状态的连续时间响应。与成像端的 harmonic/1 共用参数定义和随机序列。
import {Quaternion,Vector3} from 'three'

export const newDisturbance=()=>({model:'harmonic/1',enabled:false,seed:101,gust_mps:.45,attitude_deg:.3,position_mm:4})
export const limits={gust_mps:10,attitude_deg:30,position_mm:1000}
export const active=d=>!!d?.enabled&&!!(d.gust_mps||d.attitude_deg||d.position_mm)
export function checkDisturbance(d){
  if(!d||d.model!=='harmonic/1'||typeof d.enabled!=='boolean'||Object.keys(d).length!==6)
    throw Error('运动扰动字段或版本不正确')
  if(!Number.isInteger(d.seed)||d.seed<0||d.seed>4294967295)throw Error('运动种子须为 0 至 4294967295 的整数')
  for(const [key,limit] of Object.entries(limits))if(!Number.isFinite(d[key])||d[key]<0||d[key]>limit)
    throw Error('扰动强度超出范围，允许 0 至 '+limit)
}
function modes(seed,channel,lo,hi,corner,weights){
  let u=(seed+Math.imul(channel,2654435769))>>>0
  const draw=()=>((u=(Math.imul(1664525,u)+1013904223)>>>0)+.5)/4294967296
  const result=[]
  for(const [axis,weight] of weights.entries()){
    const waves=[]
    for(let i=0;i<12;i++){
      const f=lo+(hi-lo)*(i+draw())/12
      const phase=2*Math.PI*draw(),amp=(1+(f/corner)**2)**(-5/12)
      waves.push([f,phase,amp])
    }
    const norm=Math.sqrt(waves.reduce((s,w)=>s+w[2]**2,0)/2)*Math.hypot(...weights)
    for(const [f,phase,amp] of waves)result.push([axis,2*Math.PI*f,phase,amp*weight/norm])
  }
  return result
}
function response(waves,resonance,damping){
  return waves.map(([axis,omega,phase,amp])=>{
    const ratio=omega/(2*Math.PI*resonance),x=1-ratio*ratio,y=2*damping*ratio
    return [axis,omega,phase-Math.atan2(y,x),amp/Math.hypot(x,y)]
  })
}
const cache=new WeakMap()
function fields(d){
  const k=cache.get(d)
  if(k?.seed===d.seed)return k
  const air=modes(d.seed,1,.16,1.55,.52,[.78,1,.68])
  const v={seed:d.seed,air,drift:response(air,.78,.78),tilt:response(air,1.27,.65),
    vibration:modes(d.seed,2,5,10.5,8,[1,.8,.55]),shift:modes(d.seed,3,1.65,4.8,2.5,[.85,1,.72])}
  cache.set(d,v)
  return v
}
function sample(waves,t,scale){
  const a=[0,0,0]
  if(scale)for(const [axis,omega,phase,amp] of waves)a[axis]+=amp*Math.sin(omega*t+phase)
  return a.map(x=>x*scale)
}
function exponential(v){
  const a=Math.hypot(...v),k=a?Math.sin(a/2)/a:.5
  return new Quaternion(v[0]*k,v[1]*k,v[2]*k,Math.cos(a/2))
}
export function perturb(base,t,d){
  if(!active(d))return base
  const f=fields(d),flow=sample(f.drift,t,d.gust_mps),[x,y,z]=sample(f.tilt,t,d.gust_mps)
  const drift=flow.map((a,i)=>a*[.071,.095,.064][i])
  const tilt=[-.17*y,.09*x-.085*z,.08*y]
  const v=sample(f.vibration,t,d.attitude_deg*Math.PI/180)
  const shift=sample(f.shift,t,d.position_mm/1000)
  const p=base.p.map((a,i)=>a+drift[i]+shift[i])
  const q=d.gust_mps||d.attitude_deg?
    exponential(tilt).multiply(new Quaternion(...base.q)).multiply(exponential(v)).normalize().toArray():base.q
  return {p,q}
}
// 任一时刻各分量的绝对值不超过各谐波振幅绝对值之和。包络用于自动取景。
export function displacementBound(d,radius){
  if(!active(d))return 0
  const f=fields(d)
  function bound(waves,scale){
    const a=[0,0,0]
    for(const [i,,,amp] of waves)a[i]+=Math.abs(amp)*scale
    return a
  }
  const drift=bound(f.drift,d.gust_mps).map((a,i)=>a*[.071,.095,.064][i])
  const shift=bound(f.shift,d.position_mm/1000)
  const move=Math.hypot(...drift.map((x,i)=>x+shift[i]))
  const [x,y,z]=bound(f.tilt,d.gust_mps)
  const angle=Math.hypot(.17*y,.09*x+.085*z,.08*y)+Math.hypot(...bound(f.vibration,d.attitude_deg*Math.PI/180))
  return move+2*radius*Math.sin(Math.min(Math.PI,angle)/2)
}
export function difference(base,current){
  const mm=new Vector3(...base.p).distanceTo(new Vector3(...current.p))*1000
  const deg=new Quaternion(...base.q).angleTo(new Quaternion(...current.q))*180/Math.PI
  return {mm,deg}
}
