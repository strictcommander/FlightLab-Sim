// 平移和连续选向的单位四元数共享时间节点。归一化前先证明每段不穿过零。
const cache=new WeakMap()
const dot=(a,b)=>a.reduce((sum,x,i)=>sum+x*b[i],0)
function unit(v){
  const n=Math.hypot(...v)
  if(!(n>0&&Number.isFinite(n)))throw Error('姿态四元数无效')
  return v.map(x=>x/n)
}
function build(keys){
  const y=[],h=[]
  for(const [i,{p,q,t}] of keys.entries()){
    let r=unit(q)
    if(i){
      if(dot(r,y[i-1].slice(3))<0)r=r.map(x=>-x)
      h.push(t-keys[i-1].t)
    }
    y.push([...p,...r])
  }
  // 解非等距自然三次样条的带状方程，求各节点二阶导数。
  const n=y.length,d=y.map(()=>Array(7).fill(0)),upper=[0]
  for(let i=1;i<n-1;i++){
    const l=h[i-1],r=h[i],diag=2*(l+r)-l*upper[i-1]
    upper[i]=r/diag
    d[i]=y[i].map((v,j)=>(6*((y[i+1][j]-v)/r-(v-y[i-1][j])/l)-l*d[i-1][j])/diag)
  }
  for(let i=n-2;i>0;i--)for(let j=0;j<7;j++)d[i][j]-=upper[i]*d[i+1][j]
  // 换成贝塞尔形式，利用控制点凸包检查姿态并求整段取景边界。
  return h.map((dt,i)=>{
    const a=y[i],b=y[i+1],k=dt*dt/18
    const c=a.map((x,j)=>x+(b[j]-x)/3-k*(2*d[i][j]+d[i+1][j]))
    const e=b.map((x,j)=>x+(a[j]-x)/3-k*(2*d[i+1][j]+d[i][j]))
    const controls=[a,c,e,b]
    const axis=unit(a.slice(3).map((x,j)=>x+b[j+3]))
    const lower=Math.min(...controls.map(v=>dot(v.slice(3),axis)))
    if(!(lower>0)||!controls.every(v=>v.every(Number.isFinite)))
      throw Error('第 '+(i+1)+' 段无法保证连续转动，请调整关键帧间隔或增加中间姿态。')
    return {controls,lower}
  })
}
export function spline(keys){
  // 拖动或数值编辑会就地修改节点，按实际值失效，不能只比较数组引用。
  const known=cache.get(keys)
  if(known&&known.saved.length===keys.length&&keys.every(({t,p,q},i)=>{
    const a=known.saved[i]
    return t===a.t&&p.every((v,j)=>v===a.p[j])&&q.every((v,j)=>v===a.q[j])
  }))return known.pieces
  const pieces=build(keys)
  cache.set(keys,{pieces,saved:keys.map(({t,p,q})=>({t,p:[...p],q:[...q]}))})
  return pieces
}
export function evaluate({controls:[a,b,c,d]},u){
  const v=1-u
  const y=a.map((x,j)=>v*v*v*x+3*u*v*v*b[j]+3*u*u*v*c[j]+u*u*u*d[j])
  return {p:y.slice(0,3),q:unit(y.slice(3))}
}
