import {newDisturbance} from './disturbance.js'
import {newLamp,blankPlate,fmt,diskRadius,angles,segmentSpeed,exposureIssues,tick,V} from './project.js'
import {escape as esc,num,input,two,triple,check,select,section,info,pair,row,button as btn,state,icon,axes,formatBytes,estimates,cameraTag,order} from './widgets.js'

export const tools={
  model:['飞机','飞机模型'],marks:['布点','表面标记'],motion:['轨迹','运动轨迹'],
  camera:['相机','相机布置'],image:['成像','采集与成像'],output:['输出','数据输出']}
export const modes={black:'纯黑圆点',white_on_black:'黑底白圆',mixed:'混合'}
const zones={both:'机背与机腹',top:'仅机背',bottom:'仅机腹',all:'整个外表面',left:'左侧 · Y > 0',right:'右侧 · Y < 0',front:'前 1/3',mid:'中 1/3',rear:'后 1/3'}
export function styleIcon(key){return `<i aria-hidden="true" class="swatch ${key}"></i>`}
const sub=(text)=>'<div class="sub">'+text+'</div>'
const disable=b=>b?'disabled':''
const countTag=x=>`<span class="count">${esc(x)}</span>`
const hint=(msg)=>`<p class="hint">${esc(msg)}</p>`
function model({p,v,mode,hasExample}){
  const m=v.surface.mesh,b=p.body,size=m.bb.size
  return [section('当前模型',
    `<div class="model-name">${icon('box',22)}<div><b>${esc(p.source.name)}</b><span>${p.source.credit?esc(p.source.credit)+'　':''}${order(m.idx.length/3)} 个三角面</span></div></div>`+
    (p.source.origin?hint(p.source.origin):'')+
    pair('机长 × 翼展 × 高度',size.map(x=>fmt(x*1000,1)).join(' × ')+' mm')+
    (document.documentElement.dataset.primary?
      btn('import','导入模型','import','soft fill')+row(btn('demo','主示例','book','line grow'),btn('previousDemo','原始示例','book','line grow')):
      row(btn('import','导入模型','import','soft grow'),(hasExample?btn('demo','打开示例','book','line grow'):'')))+
    hint('支持 GLB、glTF、STL、OBJ、PLY。可直接拖入模型。'))+
    section('尺寸与方向',num('body.width','横向总宽',b.width*1000,'mm')+
      two(select('nose','机头指向',b.nose,axes),select('up','机背指向',b.up,axes))+
      sub('附加旋转 · °')+triple('body.trim',b.trim,['绕 X','绕 Y','绕 Z'])+
      hint('按横向总宽等比缩放。机头为 +X，左翼为 +Y，机背为 +Z。'))+
    section('机体原点',sub('相对包围盒中心的偏移 · mm')+
      triple('body.origin',b.origin,undefined,1000)+
      row(btn('origin','点选表面','focus','line grow'+state(mode,'origin')),btn('center','回到中心','reset','line grow'))+
      hint('改变原点会改变飞机相对运动路径的位置。')),
    btn('tab:marks','在表面布点','marks','primary fill')]
}
function marks({p,v,selected,mode}){
  const l=p.layout,all=p.scene.markers,W=all.filter(m=>m.style==='white_on_black').length
  const report=v.report,a=report.patches.find(a=>a.m.id===selected)
  let issue=report.issues.size
  const choices=Object.entries(modes).map(([k,n])=>btn('style:'+k,styleIcon(k)+n,null,'mark-mode'+state(l.style,k),'aria-pressed="'+(k===l.style)+'"')).join('')
  const both=l.style==='mixed'
  let detail=''
  if(a){
    const m=a.m,white=m.style==='white_on_black'
    detail=section('标记 '+esc(m.id),
      pair('中心 · mm',a.center.toArray().map(x=>fmt(x*1e3,2)).join(' / '))+
      two(select('markedStyle','类型',m.style,{black:modes.black,white_on_black:modes.white_on_black}),num('markedDiameter','外径',diskRadius(m)*2000,'mm'))+
      (white?num('markedInner','白芯直径',m.radius*2e3,'mm'):'')+
      (report.issues.has(m.id)?info(report.issues.get(m.id).join('，'),'warn'):'')+
      row(btn('moveMark','重新定位','focus','line grow'+state(mode,'relocate')),btn('deleteMark','移除','remove','line danger')),
      btn('clearSelect','','close','mini','title="取消选中"'),'selected')
  }
  return [`<div class="mark-count"><div>${styleIcon('black')}黑点 <b>${all.length-W}</b></div><div>${styleIcon('white_on_black')}白芯 <b>${W}</b></div>${btn('map:vertical','点位图','layout','text')}</div>`+
    detail+
    section('标记类型','<div class="segments">'+choices+'</div>'+
      (l.style!=='black'?`<div class="fields ${both?'duo':''}">${num('layout.inner','白芯 / 外径',l.inner*100,'%')}${both?num('layout.whiteFraction','白芯数量占比',l.whiteFraction*100,'%'):''}</div>`:'')
    )+
    section('随机布点',
      two(num('layout.count','总数量',l.count,'个',1,'min="1" max="2000"'),num('layout.diameter','外径',l.diameter,'mm'))+
      two(num('layout.padding','最小中心距',l.padding,'mm'),num('layout.seed','随机种子',l.seed,'',1,'min="0"'))+
      select('layout.zone','布点区域',l.zone,zones)+
      check('layout.symmetric','沿机身中面对称',l.symmetric)+
      (l.symmetric?num('layout.tolerance','镜像贴面容差',l.tolerance,'mm')+hint('对称面是机体的 Y = 0 平面。成对布局会将白芯数取到可行的整数对。'):'')+
      row(btn('layoutNew','换一个种子','random','text'),btn('layoutCheck','检查布局','checked','text'))+
      hint('上面的设置在重新布点时应用。中心距会立即参与检查。'))+
    section('手动贴点',row(btn('pickBlack',styleIcon('black')+'黑点',null,'line grow'+state(mode,'black')),btn('pickWhite',styleIcon('white_on_black')+'黑底白圆',null,'line grow'+state(mode,'white_on_black')))+
      hint('选择类型后，在飞机表面单击贴点。按 Esc 退出，单击已有标记可编辑。')),
    (issue?btn('marklist',issue+' 个标记需要检查','warning','warnbtn fill'):all.length?`<div class="pass">${icon('valid',15)}${all.length} 个标记通过边界与间距检查</div>`:'')+
    row(btn('layoutApply',all.length?'重新布点':'生成标记','generate','primary grow'),btn('marklist','逐点查看','list','line'))]
}

// 滑杆给出常用范围，数值输入框也能直接设置更大的合法值。
function adjust(key,label,value,unit,max,step,min=0){
  return '<div class="adjust"><span id="ctrl-'+key+'">'+label+'</span><input type="range" data-slide="'+key+
    '" aria-label="'+label+'滑杆" min="'+min+'" max="'+Math.max(max,value)+'" step="'+step+'" value="'+fmt(value,9)+'">'+
    num(key,'',value,unit,'any','aria-labelledby="ctrl-'+key+'"')+'</div>'
}
function movement(s){
  const d=s.disturbance??newDisturbance()
  const maxHz=d.attitude_deg?10.5:d.position_mm?4.8:d.gust_mps?1.55:0
  const alias=s.cameras.some(c=>(c.fps??s.fps)<=2*maxHz)
  return section('运动扰动',d.enabled?
    adjust('disturbance.gust_mps','随机气流',d.gust_mps,'m/s',1.5,.01)+
    adjust('disturbance.attitude_deg','姿态微振',d.attitude_deg,'°',2,.01)+
    adjust('disturbance.position_mm','位置扰动',d.position_mm,'mm',25,.1)+
    '<div class="row seed">'+num('disturbance.seed','运动种子',d.seed,'',1)+btn('rerollMotion','换一组','random','line')+'</div>'+
    '<div class="pair delta"><span>偏离基准</span><strong data-motion-delta></strong></div>'+
    hint('灰线和关键帧是基准，蓝线是实际轨迹。三项按长时均方根设置，填 0 可单独关闭。')+
    (alias?info('部分相机的帧率不足以分辨最高振动频率，画面可能出现混叠。','warn'):''):
    hint('开启后可分别调节气流、姿态微振和位置扰动，保留原关键帧。'),
    check('disturbance.enabled','启用',d.enabled),'motionSettings')
}
function illumination(x){
  const l=x.lamp??newLamp()
  return section('真实光影',l.enabled?
    adjust('lamp.strength','灯光强度',l.strength,'×',2.5,.01)+
    adjust('lamp.roughness','表面粗糙度',l.roughness,'',1,.01,.05)+
    two(num('lamp.distance','灯距',l.distance,'m'),num('lamp.radius','灯面半径',l.radius,'m'))+
    sub('灯照向的世界坐标 · m')+triple('lamp.target',l.target)+
    btn('lampAim','照向当前机体原点','target','line fill')+
    hint('圆灯固定在世界中。灯面越大，阴影边缘越柔和。粗糙度越小，高光越集中。'):
    hint('开启后，机翼和尾翼会投下阴影，反光随角度变化。'),
    check('lamp.enabled','启用',l.enabled),'lampSettings')
}
function motion({p,ki,mode}){
  const s=p.scene,k=s.trajectory,a=k[ki],issues=exposureIssues(s)
  const choices=Object.fromEntries(k.map((x,i)=>[i,'关键帧 '+(i+1)+'　·　'+fmt(x.t,5)+' s']))
  const delta=ki?V(k[ki-1].p).distanceTo(V(a.p)):0
  return [movement(s)+section('基准关键帧',row(select('keyIndex','',ki,choices),btn('delKey','','remove','line','title="移除当前关键帧" '+disable(k.length===1)))+
    num('key.t','时刻',a.t,'s')+
    row(btn('translate','平移','move','line grow'+state(mode,'translate')),btn('rotate','旋转','rotate','line grow'+state(mode,'rotate')))+
    sub('世界坐标 · m')+triple('key.p',a.p)+sub('姿态角 · °')+triple('angle',angles(a.q),['横滚','俯仰','偏航']),
    countTag((ki+1)+' / '+k.length))+
    section('分段运动',select('interpolation','关键帧过渡',s.interpolation??'linear',{cubic:'平滑 · 速度与加速度连续',linear:'直线 · 最短弧'})+(ki?pair('上一个关键帧',fmt(k[ki-1].t,6)+' s')+
      pair('位移',fmt(delta,5)+' m')+num('speed','位移 ÷ 时间',segmentSpeed(k,ki),'m/s','any',disable(delta===0))+
      hint('按两端直线距离设置时间，会一起移动后续关键帧。'):
      hint(k.length===1?'单个关键帧的基准位姿保持不变。':'这是第一个关键帧。选择后面的帧可调整分段速度。')))+
    section('时间覆盖',pair('采集',s.frames+' 帧 × '+s.fps+' fps')+
      (issues.length?info(issues[0],'warn')+btn('extend','延长关键帧范围','last','line fill'):info('轨迹覆盖了所有相机的曝光时段。','ok'))+
      hint((s.interpolation==='cubic'?'基准曲线经过每个关键帧，转弯可越过两端位置。调整一帧会影响整条曲线。':'位置分段直线插值，姿态沿最短圆弧转动。')+'姿态按 Z、Y、X 组合。拖动菱形可调整时间。')),
    row(btn('keyadd','在当前时刻插入','key','primary grow'),btn('copykey','复制到新时刻','copy','line'))]
}
function camera({p,ci,mode,frame}){
  const s=p.scene,c=s.cameras[ci],n=s.cameras.length
  const labels=Object.fromEntries(s.cameras.map((cam,i)=>[i,cameraTag(i)+'　·　'+cam.id+'　 '+cam.width+' × '+cam.height]))
  return [section('当前机位',row(select('cameraIndex','',ci,labels),btn('delCam','','remove','line','title="移除当前机位" '+disable(n===1)))+
    input('camera.id','机位文件夹名称',c.id,'maxlength="100"')+
    row(btn('addCam','添加相机','add','soft grow'),btn('copyCam','复制相机','copy','line grow')),
    countTag(n+' 台'))+
    section('位置与朝向',row(btn('eye','拖动机位','move','line grow'+state(mode,'eye')),btn('target','拖动目标','target','line grow'+state(mode,'target')))+
      sub('光心 · m')+triple('camera.eye',c.eye)+sub('目标点 · m')+triple('camera.target',c.target)+sub('上方向')+triple('camera.up',c.up)+
      pair('光心至目标距离',fmt(V(c.eye).distanceTo(V(c.target)),4)+' m'),
      btn('aim','对准飞机','focus','text'))+
    section('传感器与镜头',
      two(num('camera.width','宽',c.width,'px',1),num('camera.height','高',c.height,'px',1))+
      hint('修改宽高保留内参。等视场缩放会同时换算焦距和主点。')+
      btn('resize','等视场缩放','expand','line fill')+
      two(num('camera.K.0','焦距 fx',c.K[0],'px'),num('camera.K.1','焦距 fy',c.K[1],'px'))+
      two(num('camera.K.2','主点 cx',c.K[2],'px'),num('camera.K.3','主点 cy',c.K[3],'px'))+
      sub('径向与切向畸变')+
      '<div class="fields tri">'+[0,1,4].map((index,i)=>num('camera.dist.'+index,'k'+(i+1),c.dist[index])).join('')+'</div>'+
      two(num('camera.dist.2','p1',c.dist[2]),num('camera.dist.3','p2',c.dist[3]))+
      btn('intrinsicsAll','将分辨率和内参复制给所有相机','copy','text fill',''+disable(n===1)))+
    section('曝光与同步',check('ownRate','使用独立帧率',c.fps!==undefined)+
      (c.fps!==undefined?num('camera.fps','本机帧率',c.fps,'fps'):pair('全局帧率',s.fps+' fps'))+
      two(num('camera.exposure','曝光时长',c.exposure*1000,'ms'),num('camera.offset','开拍偏移',c.offset*1000,'ms'))+
      two(num('camera.clock_offset','时钟偏移',(c.clock_offset??0)*1000,'ms'),num('camera.clock_ppm','时钟漂移',c.clock_ppm??0,'ppm'))+
      input('drops','丢帧序号，从 0 开始',c.drop.join(', '),'placeholder="用逗号分开，如 3, 8"')+
      '<div class="pair"><span>本帧开曝光</span><strong data-open-time>'+fmt(tick(s,c,frame),7)+' s</strong></div>'+
      hint('开拍偏移决定曝光时刻。时钟偏移和漂移只改变记录的时间戳。')),
    btn('precision',cameraTag(ci)+' 精确预览','focus','primary fill')]
}
function image({p}){
  const s=p.scene,x=s.imaging,w=exposureIssues(s),board=p.plate??blankPlate()
  return [section('成像噪声',
    adjust('image.noise','读出噪声',x.noise,'灰度',12,.1)+
    adjust('image.shot_noise','光子噪声',x.shot_noise??0,'灰度',12,.1)+
    adjust('image.blur','光学模糊',x.blur,'px',3,.01)+
    adjust('image.falloff','暗角衰减',(x.falloff??0)*100,'%',95,1)+
    check('image.backdrop','实验背景布',x.backdrop??false)+
    hint('读出噪声是灰度标准差。光子噪声以灰度 128 为准，亮区波动更大。背景布为模拟纹理。'))+
    illumination(x)+
    section('光照与灰度',
      two(num('image.body','机体灰度',x.body),num('image.background','背景灰度',x.background))+
      adjust('image.ambient','环境光占比',x.ambient*100,'%',100,1)+
      sub('指向光源的世界向量')+triple('image.light',x.light))+
    section('采集设置',
    two(num('scene.frames','每机帧数',s.frames,'帧',1),num('scene.fps','全局帧率',s.fps,'fps'))+
    pair('全局首末帧间隔',fmt((s.frames-1)/s.fps,6)+' s')+
    two(select('scene.format','原图格式',s.format,{png:'PNG',bmp:'BMP'}),num('scene.seed','噪声种子',s.seed,'',1))+
    (w.length?info(w[0],'warn')+btn('tab:motion','查看轨迹','motion','text'):'')+
    btn('commonSize','统一设置相机分辨率','camera','line fill'))+
    section('曝光采样',two(num('image.supersample','单轴空间采样',x.supersample,'',1),num('image.motion_samples','曝光时间采样',x.motion_samples,'',1))+
      hint('小图近似显示曝光中点的光影、暗角与噪声。背景布、曝光积分和光学模糊请看精确预览。'))+
    section('独立标定板',check('plate.enabled','另拍标定板并估计相机',board.enabled)+
      (board.enabled?num('plate.square','棋盘单格边长',board.square*1000,'mm')+
        sub('台架中心 · 世界坐标 m')+triple('plate.center',board.center)+
        hint('独立均匀照明。每台相机拍 14 个拟合板位和 5 个检查板位。板位未覆盖或识别不足时会注明原因。'):
        hint('关闭时只输出飞行原图和隔离的真值。标定目录保留为空。'))),
    row(btn('precision','精确预览','focus','line grow'),btn('export','生成数据','render','primary grow'))]

}
export function jobStatus(job){
  const {action,done,total,phase,detail,path,ms}=job
  const name=phase==='running'&&job.stage?job.stage:{render:'生成原图',preview:'精确预览',prepare:'导出场景'}[action]
  if(!name)return hint('本次打开软件后还没有成像记录。')
  const ok=phase==='finished',run=phase==='running',problem=phase==='failed'||phase==='stopped'
  return `<div class="status ${problem?'bad':''}"><div class="row"><b>${name}</b><div class="push"></div>${run&&total?order(done)+' / '+order(total):run?'处理中':ok?'完成 · '+fmt(ms/1000,2)+' s':problem?'未完成':''}</div>${run?`<progress ${total?'max="'+total+'" value="'+done+'"':''}></progress>`:''}${detail?hint(detail):''}${path?'<div class="path">'+esc(path)+'</div>':''}${run?btn('cancel','停止本次成像','stop','line danger'):''}</div>`
}
export function stats(p){
  const s=p.scene,a=estimates(s)
  return pair('相机',s.cameras.length+' 台')+pair('实际输出',order(a.images)+' 张 '+s.format.toUpperCase())+
    pair('飞行像素总量',formatBytes(a.space))+pair('另拍标定板',p.plate?.enabled?19*s.cameras.length+' 张':'未开启')+hint('未计文件头、压缩和真值表。每次生成都会新建独立文件夹。')
}
export function folder(path){
  return `<div class="path" id="targetPath">${esc(path||'正在读取默认目录')}</div>`+btn('choose','选择保存位置','folder','line fill')
}
export function links(job){
  if(job.phase!=='finished'||job.action==='preview')return ''
  return (job.action==='render'?btn('viewCapture','回放本次原图','play','soft fill'):'')+
    row(btn('show:root','打开目录','folder','line grow'),btn('show:input','场景','scene','line'))+
    (job.action==='render'?row(btn('show:raw','原图','photo','line grow'),job.plate?btn('show:calibration','标定','camera','line grow'):'',btn('show:truth','真值','list','line grow')):'')
}
function output({p,job,folder:target,lastJob}){
  const s=p.scene,w=exposureIssues(s)
  const previous=lastJob!==job&&lastJob?.phase==='finished'?section('上次完成的导出',`<div class="path">${esc(lastJob.path)}</div>`+links(lastJob)):''
  return [section('本次采集',stats(p)+(w.length?info(w[0],'warn'):'')+btn('prepare','仅导出场景与网格','scene','line fill',disable(job.phase==='running')))+
    section('保存位置',folder(target)+btn('openCapture','打开已有采集清单','open','line fill'))+
    section('任务进度','<div id="outputProgress">'+jobStatus(job)+links(job)+'</div>')+previous+
    section('数据隔离',hint('raw 只含原图与采集清单。另拍标定板时，calibration 保存板图、估计参数和独立检查。input 含完整场景，truth 含答案，请与待测算法隔离。')),
    btn('export','生成数据','render','primary fill',disable(job.phase==='running'))]
}
export const inspect=ui=>({model,marks,motion,camera,image,output})[ui.tab](ui)
export function markRows(report){
  return `<div class="tablewrap"><table><thead><tr><th>编号</th><th>机体 X</th><th>Y</th><th>Z</th><th>外径</th><th>贴面检查</th></tr></thead><tbody>${report.patches.map(({m,center,r})=>`<tr><td>${btn('inspect:'+m.id,styleIcon(m.style)+esc(m.id),null,'text')}</td>${center.toArray().map(x=>'<td>'+fmt(1000*x,3)+'</td>').join('')}<td>${fmt(2e3*r,3)}</td><td>${report.issues.has(m.id)?'<span class="problem">'+esc(report.issues.get(m.id).join('，'))+'</span>':'通过'}</td></tr>`).join('')}</tbody></table></div>`
}
