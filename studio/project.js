// 工程保存输入模型；送往成像器的快照保存已经变换到机体系的模型。
import {spline,evaluate} from './motion.js'
import {perturb,checkDisturbance} from './disturbance.js'
import {Euler,Quaternion,Vector3,Matrix4} from 'three'
const decoder=new TextDecoder('utf-8',{fatal:true}),encoder=new TextEncoder()
export const V=a=>new Vector3(...a),norm=a=>V(a).length(),deg=Math.PI/180
export const fmt=(x,n=3)=>Number(x.toFixed(n))
export function need(ok,reason){if(!ok)throw new Error(reason)}
export const vec=(v,n=3)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite)
export function xyzEuler(v){return new Quaternion().setFromEuler(new Euler(v[0]*deg,v[1]*deg,v[2]*deg,'ZYX')).toArray()}
export function angles(q){const a=new Euler().setFromQuaternion(new Quaternion(...q),'ZYX');return [a.x/deg,a.y/deg,a.z/deg]}
export function poseAt(keys,t,mode='linear'){
  need(keys.length>0,'请至少保留一个姿态关键帧')
  if(keys.length===1)return {p:[...keys[0].p],q:[...keys[0].q]}
  const end=keys.length-1
  need(t>=keys[0].t-1e-10&&t<=keys[end].t+1e-10,'所选时刻不在运动轨迹内')
  let l=0,r=end
  while(r-l>1){const m=(l+r)>>1;if(keys[m].t<t)l=m;else r=m}
  const a=keys[l],b=keys[r],u=Math.min(1,Math.max(0,(t-a.t)/(b.t-a.t)))
  if(mode==='cubic')return evaluate(spline(keys)[l],u)
  return {p:V(a.p).lerp(V(b.p),u).toArray(),q:new Quaternion(...a.q).slerp(new Quaternion(...b.q),u).normalize().toArray()}
}
// 关键帧始终编辑无扰动基准。所有观察视图和成像时间都由这条实际运动曲线取样。
export function motionAt(s,t){
  return perturb(poseAt(s.trajectory,t,s.interpolation),t,s.disturbance)
}
export function tick(s,c,i){return i/(c.fps??s.fps)+(c.offset??0)}
export function interval(s){
  const keys=s.trajectory
  return [Math.min(0,keys[0].t,...s.cameras.map(c=>tick(s,c,0))),
    Math.max((s.frames-1)/s.fps,keys.at(-1).t,...s.cameras.map(c=>tick(s,c,s.frames-1)+(c.exposure||0)))]
}
export function segmentSpeed(keys,i){
  const a=keys[i-1],b=keys[i];return V(a.p).distanceTo(V(b.p))/(b.t-a.t)
}
export function setSpeed(keys,i,speed){
  const a=keys[i-1],b=keys[i],distance=V(a.p).distanceTo(V(b.p))
  need(distance>0,'这一段位置不变，请直接修改时间')
  need(Number.isFinite(speed)&&speed>0,'速度必须大于 0')
  const change=distance/speed-(b.t-a.t)
  for(let j=i;j<keys.length;j++)keys[j].t+=change
}
export function defaultCamera(id,a=35,z=1.4,distance=2.4){
  return {id,width:960,height:720,K:[1280,1280,479.5,359.5],dist:[0,0,0,0,0],
    eye:[fmt(distance*Math.cos(a*deg),6),fmt(distance*Math.sin(a*deg),6),z],
    target:[0,0,0],up:[0,0,1],offset:0,exposure:0,clock_offset:0,clock_ppm:0,drop:[]}
}
export const blankPlate=()=>({enabled:false,square:.15,center:[0,0,0]})
export const newLamp=()=>({enabled:false,target:[0,0,0],distance:5,radius:.2,strength:1,roughness:.4})
export function blankProject(name='新建实验'){
  return {schema:'flightlab.studio/1',name,source:{name:'',credit:''},
    body:{nose:'+X',up:'+Z',width:1.2,origin:[0,0,0],trim:[0,0,0]},
    layout:{count:36,diameter:22,padding:32,style:'black',whiteFraction:0.4,inner:0.56,zone:'both',symmetric:false,tolerance:0.5,seed:36},
    scene:{schema:'flightlab.forward/1',mesh:'model.npz',format:'png',interpolation:'cubic',seed:1234,fps:24,frames:72,
      trajectory:[[0,[-.23,-.045,.03],[5,-5,-12]],[1,[0,.08,.09],[19,2,7]],[2,[.19,0,.015],[-12,8,19]],[3,[.27,-.12,-.03],[-4,-5,4]]].map(([t,p,a])=>({t,p,q:xyzEuler(a)})),
      cameras:[defaultCamera('cam0',-55,1.86),defaultCamera('cam1',50,1.42),defaultCamera('cam2',135,-1.55),defaultCamera('cam3',-140,-1.84)],
      imaging:{body:220,background:110,ambient:0.68,light:[1,-1,2],noise:0,blur:0,supersample:2,motion_samples:5},markers:[]}}
}
const basis={'+X':[1,0,0],'-X':[-1,0,0],'+Y':[0,1,0],'-Y':[0,-1,0],'+Z':[0,0,1],'-Z':[0,0,-1]}
export function bounds(pos){
  const lo=[Infinity,Infinity,Infinity],hi=lo.map(x=>-x)
  for(let i=0;i<pos.length;i+=3)for(let k=0;k<3;k++){
    const v=pos[i+k];if(v<lo[k])lo[k]=v;if(v>hi[k])hi[k]=v
  }
  return {lo,hi,size:lo.map((x,i)=>hi[i]-x),center:lo.map((x,i)=>(hi[i]+x)/2)}
}
export function bodyMesh(raw,b){
  need(b&&basis[b.nose]&&basis[b.up]&&vec(b.origin)&&vec(b.trim)&&Number.isFinite(b.width)&&b.width>0,'检查机头、机背、机体原点和翼展')
  const x=V(basis[b.nose]),z=V(basis[b.up])
  need(!x.dot(z),'机头和机背方向不能取同一根轴')
  const axis=new Matrix4().makeBasis(x,z.clone().cross(x),z).transpose()
  const rot=new Matrix4().makeRotationFromQuaternion(new Quaternion(...xyzEuler(b.trim))).multiply(axis)
  const u=new Vector3(),pos=new Float64Array(raw.pos.length)
  for(let i=0;i<pos.length;i+=3)u.fromArray(raw.pos,i).applyMatrix4(rot).toArray(pos,i)
  const bb=bounds(pos)
  need(bb.size[1]>0,'模型沿翼展方向没有宽度，请调整坐标轴')
  const scale=b.width/bb.size[1]
  for(let i=0;i<pos.length;i++)pos[i]=(pos[i]-bb.center[i%3])*scale-b.origin[i%3]
  need(pos.every(Number.isFinite),'模型坐标超出数值范围')
  return {pos,idx:raw.idx,bb:bounds(pos),scale}
}
export function checkMesh(m){
  need(m.pos instanceof Float64Array&&m.idx instanceof Uint32Array&&m.pos.length>=9&&m.pos.length%3===0&&m.idx.length>0&&m.idx.length%3===0,'三角网格为空或数据不完整')
  need(m.pos.every(Number.isFinite),'有顶点不是有效坐标')
  const n=m.pos.length/3,A=new Vector3(),B=A.clone(),C=A.clone()
  for(let i=0;i<m.idx.length;i+=3){
    const a=m.idx[i],b=m.idx[i+1],c=m.idx[i+2]
    if(Math.max(a,b,c)>=n)throw Error('存在越界三角面 '+(i/3))
    A.fromArray(m.pos,a*3);B.fromArray(m.pos,b*3);C.fromArray(m.pos,c*3)
    if(B.sub(A).cross(C.sub(A)).lengthSq()===0)throw Error('存在零面积三角面 '+(i/3))
  }
  return m
}
export function diskRadius(m){return m.style==='white_on_black'?m.outer_radius:m.radius}
export function checkLayout(l){
  need(l&&Number.isInteger(l.count)&&l.count>0&&l.count<=2000,'标记数量须为 1 至 2000 的整数')
  need([l.padding,l.diameter,l.inner,l.whiteFraction,l.tolerance].every(Number.isFinite)&&l.padding>=0&&l.diameter>0&&l.inner>0&&l.inner<1&&l.whiteFraction>=0&&l.whiteFraction<=1&&l.tolerance>=0,'请检查直径、间距、白芯比例和镜像容差')
  need(Number.isInteger(l.seed)&&l.seed>=0&&l.seed<=4294967295,'种子须为 0 至 4294967295 的整数')
  need(['black','white_on_black','mixed'].includes(l.style)&&typeof l.symmetric==='boolean'&&['both','all','top','bottom','left','right','front','mid','rear'].includes(l.zone),'标记类型或分区无效')
}
export function validCameraName(name){
  return typeof name==='string'&&/^[A-Za-z0-9_-]{1,100}$/.test(name)&&!/^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$/i.test(name)
}
export function controlsCheck(p,m){
  need(p?.schema==='flightlab.studio/1'&&typeof p.name==='string'&&p.name.trim()&&p.layout&&p.source,'工程头或版本无效')
  checkLayout(p.layout)
  if(p.plate!==undefined)need(typeof p.plate?.enabled==='boolean'&&Number.isFinite(p.plate.square)&&p.plate.square>0&&vec(p.plate.center),'标定板格长或台架中心无效')
  need(typeof p.source.name==='string'&&typeof p.source.credit==='string','模型来源字段无效')
  const s=p.scene
  need(s?.schema==='flightlab.forward/1'&&s.mesh==='model.npz','场景版本不兼容')
  need(Number.isSafeInteger(s.seed)&&s.seed>=0&&Number.isInteger(s.frames)&&s.frames>=1&&s.frames<=2147483647&&s.fps>0&&Number.isFinite(s.fps),'检查随机种子、帧数和帧率')
  need(['png','bmp'].includes(s.format)&&s.imaging&&vec(s.imaging.light)&&norm(s.imaging.light)>0,'检查图像格式与光照方向')
  const z=s.imaging
  need([z.body,z.background].every(x=>Number.isFinite(x)&&x>=0&&x<=255)&&z.ambient>=0&&z.ambient<=1&&Number.isFinite(z.ambient)&&[z.noise,z.blur].every(x=>Number.isFinite(x)&&x>=0),'检查灰度、环境光、噪声和模糊')
  need(Number.isInteger(z.supersample)&&z.supersample>=1&&z.supersample<=8&&Number.isInteger(z.motion_samples)&&z.motion_samples>=1&&z.motion_samples<=255,'检查空间与时间采样数')
  need(Array.isArray(s.trajectory)&&s.trajectory.length&&s.trajectory.every((k,i)=>Number.isFinite(k.t)&&vec(k.p)&&vec(k.q,4)&&Math.abs(Math.hypot(...k.q)-1)<1e-6&&(!i||k.t>s.trajectory[i-1].t)),'关键帧时间须严格递增，位姿须为有效数值')
  need(s.interpolation===undefined||['linear','cubic'].includes(s.interpolation),'未知的轨迹插值方式')
  if(s.interpolation==='cubic')spline(s.trajectory)
  if(Object.hasOwn(s,'disturbance'))checkDisturbance(s.disturbance)
  if(Object.hasOwn(z,'shot_noise'))need(z.shot_noise===0||Number.isFinite(z.shot_noise)&&z.shot_noise>=.01&&z.shot_noise<=128,'光子噪声取 0 或 0.01 至 128')
  if(Object.hasOwn(z,'falloff'))need(Number.isFinite(z.falloff)&&z.falloff>=0&&z.falloff<=.95,'暗角衰减需要在 0% 至 95% 之间')
  if(Object.hasOwn(z,'backdrop'))need(typeof z.backdrop==='boolean','实验布景开关必须是布尔值')
  if(Object.hasOwn(z,'lamp')){
    const l=z.lamp
    need(l&&Object.keys(l).length===6&&typeof l.enabled==='boolean'&&vec(l.target)
      &&[l.distance,l.radius,l.strength,l.roughness].every(Number.isFinite),'真实光影参数不完整')
    need(l.distance>0&&l.distance<=1e6&&l.radius>=0&&l.radius<=l.distance,'灯距须大于零，灯面半径不能超过灯距')
    need(l.strength>=0&&l.strength<=100&&l.roughness>=.05&&l.roughness<=1,'灯光强度应为 0 至 100，粗糙度应为 0.05 至 1')
  }
  need(Array.isArray(s.cameras)&&s.cameras.length&&new Set(s.cameras.map(c=>String(c.id).toLowerCase())).size===s.cameras.length,'至少要有一台相机，且编号不能重复')
  for(const c of s.cameras){
    const p=c.id+' 的'
    need(validCameraName(c.id)&&!('background_image' in c)&&[c.width,c.height].every(v=>Number.isInteger(v)&&v>0&&v<=65535),'相机编号或分辨率无效')
    need(vec(c.K,4)&&Math.min(...c.K.slice(0,2))>0&&vec(c.dist,5),p+'焦距、主点或畸变无效')
    need(vec(c.eye)&&vec(c.target)&&vec(c.up)&&V(c.target).sub(V(c.eye)).cross(V(c.up)).length()>1e-10,p+'位置、目标点和上方向不能共线')
    need([c.offset,c.exposure,c.fps??s.fps,c.clock_offset??0,c.clock_ppm??0].every(Number.isFinite)&&c.exposure>=0&&(c.fps??s.fps)>0&&(c.clock_ppm??0)>-1e6,p+'时间或曝光无效')
    need(Array.isArray(c.drop)&&c.drop.length<s.frames&&c.drop.every(i=>Number.isInteger(i)&&i>=0&&i<s.frames)&&new Set(c.drop).size===c.drop.length,p+'丢帧序号越界、重复或包含全部帧')
    need(s.frames-c.drop.length===1||(1+(c.clock_ppm??0)*1e-6)*1e9>=(c.fps??s.fps),p+'时间戳精度不足')
    need(Number.isFinite(tick(s,c,s.frames-1)+c.exposure),p+'拍摄时长超出数值范围')
  }
  need(Array.isArray(s.markers)&&new Set(s.markers.map(x=>x.id)).size===s.markers.length,'标记编号不能重复')
  for(const x of s.markers){
    need(typeof x.id==='string'&&/^[\w][\w.-]*$/.test(x.id)&&Number.isInteger(x.face)&&x.face>=0&&3*x.face<m.idx.length&&vec(x.bary)&&Math.abs(x.bary.reduce((a,b)=>a+b,0)-1)<1e-7&&Math.min(...x.bary)>=0,'标记的附着位置无效')
    need(Number.isFinite(x.radius)&&x.radius>0&&(x.style==='black'||x.style==='white_on_black'&&Number.isFinite(x.outer_radius)&&x.outer_radius>x.radius),'标记类型或半径无效')
  }
}
export function exposureIssues(s){
  let issues=[]
  if(s.imaging.motion_samples<2&&s.cameras.some(c=>c.exposure>0))issues.push('非零曝光至少需要 2 次时间采样')
  if(s.trajectory.length===1)return issues
  let first=s.trajectory[0].t,last=s.trajectory.at(-1).t
  for(const c of s.cameras){
    const a=tick(s,c,0),b=tick(s,c,s.frames-1)+c.exposure
    if(a<first||b>last)issues.push(c.id+' 需要轨迹覆盖 '+fmt(a,6)+' 至 '+fmt(b,6)+' 秒')
  }
  return issues
}
function bytesHeader(out,offset,name,a,b){
  out.set(encoder.encode(name),offset)
  const dv=new DataView(out.buffer,offset,16)
  dv.setUint32(4,a,true);dv.setUint32(8,b,true);dv.setUint32(12,0,true)
}
export function pack(p,m,capture=false){
  controlsCheck(p,m)
  const plan=p.plate?.enabled?{square:p.plate.square,center:p.plate.center}:undefined
  const meta=encoder.encode(JSON.stringify(capture?{schema:'flightlab.capture/1',scene:p.scene,plate:plan}:p))
  const off=16+Math.ceil(meta.byteLength/8)*8
  const bytes=new Uint8Array(off+16+m.pos.byteLength+m.idx.byteLength)
  bytesHeader(bytes,0,'FLS1',meta.byteLength,off)
  bytes.set(meta,16);bytesHeader(bytes,off,'FLM1',m.pos.length/3,m.idx.length/3)
  bytes.set(new Uint8Array(m.pos.buffer,m.pos.byteOffset,m.pos.byteLength),off+16)
  bytes.set(new Uint8Array(m.idx.buffer,m.idx.byteOffset,m.idx.byteLength),off+16+m.pos.byteLength)
  return bytes
}
export function unpackMesh(buf,off=0){
  need(off%8===0&&off>=0&&off+16<=buf.byteLength&&decoder.decode(new Uint8Array(buf,off,4))==='FLM1','网格头无效')
  const h=new DataView(buf,off,16),nv=h.getUint32(4,true),nf=h.getUint32(8,true)
  need(h.getUint32(12,true)===0&&off+16+24*nv+12*nf===buf.byteLength,'网格字节数不一致')
  return checkMesh({pos:new Float64Array(buf,off+16,nv*3),idx:new Uint32Array(buf,off+16+nv*24,nf*3)})
}
export function unpack(buf){
  need(buf.byteLength>32&&decoder.decode(new Uint8Array(buf,0,4))==='FLS1','请选择飞行工坊保存的 .fls 工程')
  const h=new DataView(buf,0,16),n=h.getUint32(4,true),off=h.getUint32(8,true)
  need(h.getUint32(12,true)===0&&n>0&&off===16+Math.ceil(n/8)*8&&off<buf.byteLength,'工程元数据长度错误')
  const p=JSON.parse(decoder.decode(new Uint8Array(buf,16,n))),mesh=unpackMesh(buf,off)
  controlsCheck(p,mesh)
  return {p,mesh}
}
