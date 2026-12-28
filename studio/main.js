import {need,V,defaultCamera,motionAt,tick} from './project.js'
import {allocate,makeMarker} from './surface.js'
import {History,resizeCamera,editable,changeField,insertKey,extendKeys,nextId} from './edit.js'
import {Viewport} from './viewport.js'
import {Timeline} from './timeline.js'
import {Panels} from './panels.js'
import {Workspace} from './workspace.js'
import {Desktop} from './desktop.js'
import {markerMap} from './markerMap.js'
import {$,$$,icon,num,two,button as btn,row,input,info,escape as esc,cameraTag} from './widgets.js'
import {markRows,tools} from './inspector.js'
import {say,dialog,confirm,problem,guarded,close,cancel,modal,work,occupied} from './dialog.js'

const u={tab:'marks',mode:null,ci:0,ki:0,frame:0,time:0,selected:null,job:{},folder:''}
const project=()=>u.p.scene
const keys=()=>project().trajectory
const camera=()=>project().cameras[u.ci]
const marked=()=>project().markers.find(m=>m.id===u.selected)
const setMode=k=>{u.mode=u.mode===k?null:k;side()}
let drag=null
const current=field=>editable($('#modal [data-field="'+field+'"]'))
function header(){u.panels.header();u.desktop.dirty()}
function side(top=false){u.panels.panel(top);u.panels.mode();u.desktop.status()}
function refresh(top=false){
  header();u.timeline.paint();u.panels.cameras();side(top)
}
function change(fn){u.timeline.stop();u.h.change(fn)}
function preset(key,whole=false){
  const v=u.v
  v.options.cameras=key==='rig'||key==='fit'&&v.options.cameras
  if(!v.options.cameras&&u.tab==='camera')u.mode=null
  v.preset(key,whole);u.panels.mode()
}
function tab(key,reset=false){
  need(Object.hasOwn(tools,key),'未知面板')
  const old=u.tab
  if(old!==key||reset){
    u.timeline.stop()
    u.mode=null;u.tab=key;u.selected=null
    u.v.options.path=key==='motion';u.v.options.cameras=key==='camera'
    if(key==='camera')u.mode='eye'
    if(key==='motion'){
      let near=0
      for(const [i,k] of keys().entries())if(Math.abs(k.t-u.time)<Math.abs(keys()[near].t-u.time))near=i
      u.ki=near;u.time=keys()[near].t;u.mode=project().disturbance?.enabled?null:'translate'
    }
    if(key==='marks')u.v.options.points=true
    if(reset){
      u.v.options.grid=true;u.v.options.points=true;u.v.options.ids=false
      u.panels.signature=null
    }
    if(key==='camera')u.v.preset('rig')
    else if(old==='camera'||u.v.view==='rig'||reset)u.v.preset(reset&&project().interpolation==='cubic'?'follow':'iso')
    else if(key==='motion')u.v.preset('fit')
    refresh(true)
  }else side()
  $('#desktop').classList.remove('wide')
  $('[data-action="wide"]').innerHTML=icon('expand')
}
function selectKey(i){
  u.timeline.stop()
  u.ki=i;u.time=keys()[i].t
  if(u.tab!=='motion')tab('motion')
  else {if(!u.mode)u.mode='translate';refresh(true)}
}
function selectCam(i){
  need(i>=0&&i<project().cameras.length,'机位不存在')
  u.ci=i;u.panels.cameras()
  if(u.tab==='camera')side(true)
  else u.panels.mode()
}
function pick(where,point,id){
  if(!u.v.model.visible||u.timeline.playing)return
  if(u.mode==='origin'){
    change(()=>{u.p.body.origin=V(u.p.body.origin).add(V(point)).toArray();u.mode=null})
    return
  }
  if(u.mode==='relocate'){
    change(()=>{Object.assign(marked(),where);u.mode=null});return
  }
  if(u.mode==='black'||u.mode==='white_on_black'){
    change(()=>{
      const marks=project().markers
      const m=makeMarker(u.p.layout,u.mode,nextId(marks,'M',1,3),where)
      marks.push(m);u.selected=m.id
    })
    if(u.v.report.issues.has(u.selected))say(u.v.report.issues.get(u.selected).join('，')+'。可以撤销或重新定位。',true)
    return
  }
  if(id&&u.v.options.points){
    tab('marks');u.selected=id;side(true)
  }else if(u.selected){u.selected=null;side()}
}
function dragStart(){u.timeline.stop();drag=u.h.snapshot()}
function dragMove(position,q,kind){
  if(!drag)return
  if(kind==='eye'||kind==='target')camera()[kind]=position
  else{
    const k=keys()[u.ki]
    if(kind==='rotate')k.q=q
    else k.p=position
    u.time=k.t
  }
  u.v.pose(u.time)
  u.v.refreshHandles()
}
function dragEnd(){
  if(!drag)return
  const old=drag;drag=null
  queueMicrotask(guarded(()=>u.h.record(old,()=>{})))
}
function typed(el){
  if(el.id==='frame'){
    try{u.timeline.frame(editable(el))}finally{el.value=u.frame}
    return
  }
  if(el.id==='rate'){
    if(u.timeline.playing){u.timeline.stop();u.timeline.play()}
    return
  }
  const key=el.dataset.field||el.dataset.slide
  if(!key||el.closest('dialog'))return
  try{
    const value=editable(el)
    if(key==='cameraIndex')return selectCam(+value)
    if(key==='keyIndex')return selectKey(+value)
    change(()=>changeField(u,key,value))
    if(key==='body.width'||key==='nose'||key==='up')preset('fit')
    if(key.startsWith('disturbance.')&&u.v.fixedView)u.v.preset(u.v.view,u.v.whole)
  }catch(e){side();throw e}
}
function help(){
  dialog('飞行工坊使用说明',`<div class="guide">
    <h3>从示例开始</h3><p>打开示例后直接播放。按住左键可向任意方向转动视角，用右键平移，滚轮缩放。点上方的机腹或俯视查看两面。</p>
    <h3>飞机与标记</h3><p>在飞机页导入网格，确定机头、机背、翼展和原点。布点页可选纯黑、黑底白圆或混合，点击重新布点。随机种子固定时布局可重复。点位图并排显示两面。单击圆点可选点，清单列出机体毫米坐标。标记红色表示检查未通过。</p>
    <h3>轨迹和相机</h3><p>选择“跟随”可让飞机保持在画面中央，选择“整段轨迹入镜”可查看全部运动。新建工程默认平滑过渡，位置和转动在关键帧两侧保持速度、加速度连续。旧工程保留原插值，可在轨迹页切换。拖动时间轴，按 K 在两帧间插入位姿。选择菱形，拖动彩色轴或旋转环。拖动菱形可改时间。相机页能拖动光心和目标点，镜头主点以左上像素中心为 (0,0)。每台相机使用共同帧数，帧率和开拍时刻可以独立设置。</p>
    <h3>运动扰动与成像</h3><p>轨迹页可调随机气流、姿态微振和位置扰动。关闭总开关可回到基准运动。相同种子可重放相同扰动。成像页可调读出噪声、光子噪声、光学模糊和暗角，开启真实光影能看到机翼投影和高光。精确预览显示成像结果。</p>
    <h3>保存和输出</h3><p>Ctrl S 另存独立工程，Ctrl O 重开。小图显示曝光中点的几何预览，主视图区用实时阴影近似照明。精确预览与数据生成均使用同一套光线追踪程序。原图和标定可用于求解，含答案的真值和场景输入须单独保管。</p>
    <h3>快捷键</h3><p>空格 播放　← → 逐帧　F 适合窗口　I 点号　Tab 展开主视区　Esc 退出贴点　Ctrl Z 撤销　Ctrl Y 重做</p>
    <p class="hint">请在飞机页查看当前模型的来源。示例尺寸、灯光与扰动均为演示设定。</p></div>`,btn('close','知道了',null,'primary'),'guideBox')
}
function copyKey(){
  const k=keys()[u.ki],t=u.time
  const end=keys().at(-1).t
  const suggested=keys().some(a=>Math.abs(a.t-t)<1e-10)?end+1:t
  confirm('复制关键帧',num('newTime','目标时刻',suggested,'s','any','autofocus')+info('复制第 '+(u.ki+1)+' 个关键帧的位姿，原帧保留。'),'copyAt','插入')
}
function resize(all){
  const c=camera()
  confirm(all?'统一相机分辨率':'保持视场缩放',two(num('newWidth','宽度',c.width,'px',1,'autofocus'),num('newHeight','高度',c.height,'px',1))+
    row(...[[640,480],[960,720],[1920,1080],[4096,3000]].map(([a,b])=>btn('size:'+a+'x'+b,a+'×'+b,null,'mini line grow')))+
    info(all?'所有相机采用这一分辨率，分别缩放各自的内参。':'仅调整 '+cameraTag(u.ci)+' 的分辨率、焦距和主点，保持原相机视场。'),
    all?'resizeAll':'resizeActive','应用')
}
async function run(action){
  const [id,arg]=action.split(':')
  if(!u.p){
    if(id==='open'||id==='import')return u.workspace.ask(id)
    if(id==='importApply')return u.workspace.applyImport()
    if(id==='close')close()
    return
  }
  const s=project(),l=u.p.layout
  switch(id){
    case 'tab':tab(arg);break
    case 'close':close();break
    case 'help':help();break
    case 'rename':confirm('修改工程名称',input('name','工程名称',u.p.name,'maxlength="80" autofocus'),'renamed','确定');break
    case 'renamed':change(()=>{u.p.name=current('name')});close();break
    case 'open':case 'demo':case 'previousDemo':case 'import':return u.workspace.ask(id)
    case 'proceed':return u.workspace.proceed()
    case 'importApply':return u.workspace.applyImport()
    case 'save':return u.desktop.save()
    case 'undo':case 'redo':u.timeline.stop();u.h.travel(id);break
    case 'fit':preset('fit');break
    case 'allFrames':preset('fit',true);break
    case 'grid':case 'ids':case 'points':
      u.v.options[id]=!u.v.options[id];if(id==='ids'&&u.v.options.ids)u.v.options.points=true
      u.panels.mode();break
    case 'wide':{
      const full=$('#desktop').classList.toggle('wide')
      $('[data-action="wide"]').innerHTML=icon(full?'shrink':'expand');break
    }
    case 'collapse':{
      const hidden=$('#desktop').classList.toggle('folded')
      $('[data-action="collapse"]').innerHTML=icon(hidden?'up':'down');u.panels.cameras();break
    }
    case 'play':u.timeline.play();break
    case 'previous':if(u.frame>0)u.timeline.frame(u.frame-1);break
    case 'next':if(u.frame<s.frames-1)u.timeline.frame(u.frame+1);break
    case 'origin':setMode('origin');break
    case 'center':change(()=>{u.p.body.origin=[0,0,0]});break
    case 'style':change(()=>{l.style=arg});break
    case 'layoutNew':
      change(()=>{l.seed=crypto.getRandomValues(new Uint32Array(1))[0]})
      say('种子已更新，请点重新布点应用。');break
    case 'layoutCheck':
      u.v.showMarks();side()
      if(!u.v.report.issues.size)say('检查通过，共 '+s.markers.length+' 个标记。')
      else return run('marklist')
      break
    case 'layoutApply':{
      const marks=await work('正在检查贴面、间距与边界',()=>allocate(u.v.surface,l))
      change(()=>{s.markers=marks;u.selected=null;u.mode=null;u.v.options.points=true})
      say('已布置 '+marks.length+' 个标记。');break
    }
    case 'map':return markerMap(u,arg)
    case 'marklist':
      dialog('标记清单 · 机体坐标 / mm',
        (s.markers.length?markRows(u.v.report):info('当前工程尚未贴点。'))+
        info('编号点击后可在主视图定位。外径为黑色区域的最大直径。'),
        btn('clearMarks','清空当前布局','remove','danger line',!s.markers.length?'disabled':'')+
        '<div class="push"></div>'+btn('close','完成',null,'primary'),'listbox');break
    case 'clearMarks':confirm('清空当前布局','<p>这会从当前编辑中的工程移除所有标记。已保存的文件保持不变。</p>','confirmedClear','清空');break
    case 'confirmedClear':change(()=>{s.markers=[];u.selected=null;u.mode=null});close();break
    case 'pickBlack':case 'pickWhite':
      u.v.options.points=true;setMode(id==='pickBlack'?'black':'white_on_black');break
    case 'inspect':
      close();u.selected=arg;u.mode=null;u.v.options.points=true;side(true);break
    case 'clearSelect':u.selected=null;u.mode=null;side();break
    case 'moveMark':u.v.options.points=true;setMode('relocate');break
    case 'deleteMark':change(()=>{s.markers=s.markers.filter(m=>m.id!==u.selected);u.mode=null;u.selected=null});break
    case 'keyadd':
      change(()=>insertKey(u,u.time));selectKey(u.ki);break
    case 'copykey':copyKey();break
    case 'copyAt':change(()=>insertKey(u,current('newTime'),true));close();selectKey(u.ki);break
    case 'delKey':
      need(keys().length>1,'请保留一个关键帧')
      change(()=>{keys().splice(u.ki,1);u.ki=Math.min(u.ki,keys().length-1);u.time=keys()[u.ki].t});break
    case 'extend':change(()=>extendKeys(u));break
    case 'translate':case 'rotate':
      u.timeline.stop();u.timeline.seek(keys()[u.ki].t);setMode(id);break
    case 'monitorprev':selectCam((u.panels.page-1)*u.panels.size);break
    case 'monitornext':selectCam((u.panels.page+1)*u.panels.size);break
    case 'camera':selectCam(+arg);break
    case 'addCam':case 'copyCam':
      change(()=>{
        const name=nextId(s.cameras,'cam')
        const c=id==='addCam'?defaultCamera(name,s.cameras.length*360/(s.cameras.length+1)):{...structuredClone(camera()),id:name}
        u.ci=s.cameras.length;s.cameras.push(c);u.mode='eye'
      })
      preset('rig');break
    case 'delCam':
      need(s.cameras.length>1,'请至少保留一台相机。')
      change(()=>s.cameras.splice(u.ci,1));break
    case 'eye':case 'target':
      if(!u.v.options.cameras)preset('rig')
      setMode(id);break
    case 'aim':change(()=>{camera().target=motionAt(s,u.time).p});break
    case 'rerollMotion':
      change(()=>{s.disturbance.seed=(s.disturbance.seed+1)>>>0});break
    case 'lampAim':change(()=>{s.imaging.lamp.target=motionAt(s,u.time).p});break
    case 'intrinsicsAll':
      confirm('复制相机内参','<p>将 '+cameraTag(u.ci)+' 的分辨率、镜头内参与畸变系数应用到所有相机，保留各自位置、朝向和时钟。</p>','copyK','应用');break
    case 'copyK':{
      const {width,height,K,dist}=camera()
      change(()=>{for(const c of s.cameras)Object.assign(c,{width,height,K:K.slice(),dist:dist.slice()})})
      close();break
    }
    case 'commonSize':case 'resize':resize(id==='commonSize');break
    case 'size':{
      const [a,b]=arg.split('x')
      $('[data-field="newWidth"]').value=a;$('[data-field="newHeight"]').value=b;break
    }
    case 'resizeAll':case 'resizeActive':
      change(()=>{for(const c of id==='resizeAll'?s.cameras:[camera()])resizeCamera(c,current('newWidth'),current('newHeight'))})
      close();break
    case 'export':case 'prepare':u.timeline.stop();u.desktop.prompt(id==='export'?'render':'prepare');break
    case 'choose':u.desktop.choose();break
    case 'precision':u.timeline.stop();u.desktop.start('preview');break
    case 'previousPreview':u.desktop.showPreview();break
    case 'zoomImage':$('.preview').classList.toggle('pixels');break
    case 'start':u.desktop.start(arg);break
    case 'show':u.desktop.expose(arg);break
    case 'openCapture':u.desktop.viewFrames(false);break
    case 'viewCapture':u.desktop.viewFrames(true);break
    case 'clipPrev':case 'clipNext':case 'clipFocus':case 'clipPlay':case 'prevGroup':case 'nextGroup':
      u.desktop.replay.command(id,arg);break
    case 'cancel':u.desktop.stop();break
    default:throw Error('未配置的操作 '+id)
  }
}

function shortcuts(e){
  if(occupied()||!u.p||e.altKey)return
  if(modal.open){
    if(e.key==='Enter'&&e.target.matches('input')){
      e.preventDefault();$('#dialogFoot .primary')?.click()
    }
    return
  }
  if(e.target.matches('input,select,textarea')){
    if(e.key==='Enter'){e.preventDefault();e.target.blur()}
    if(e.key==='Escape'){e.preventDefault();refresh();e.target.blur()}
    return
  }
  if(e.key==='Escape'){
    u.mode=null;u.selected=null;side()
    if($('#desktop').classList.contains('wide'))return run('wide')
    return
  }
  const map=e.ctrlKey||e.metaKey?{s:'save',o:'open',z:e.shiftKey?'redo':'undo',y:'redo'}:
    {' ':'play',arrowleft:'previous',arrowright:'next',f:'fit',i:'ids',tab:'wide',k:'keyadd'}
  const action=map[e.key.toLowerCase()]
  if(action){
    e.preventDefault()
    if(!e.repeat||['previous','next'].includes(action))return run(action)
  }
}
function bind(){
  document.addEventListener('click',guarded(e=>{
    const el=e.target.closest('button')
    if(!el||occupied()||el.disabled)return
    if(el.dataset.action)return run(el.dataset.action)
    if(el.dataset.view)return preset(el.dataset.view)
  }))
  document.addEventListener('dblclick',guarded(e=>{
    if(e.target.closest('.monitor')&&!modal.open)return run('precision')
  }))
  document.addEventListener('input',e=>{
    const el=e.target
    if(el.dataset.slide)el.closest('.adjust').querySelector('input[type=number]').value=el.value
  })
  document.addEventListener('change',guarded(e=>{
    if(e.target.type==='file')return u.workspace.chosen(e.target.files)
    if(u.p)typed(e.target)
  }))
  document.addEventListener('keydown',guarded(shortcuts))
  document.addEventListener('dragover',e=>{
    e.preventDefault()
    if(u.p&&!occupied()&&!modal.open&&e.dataTransfer.types.includes('Files'))$('#dragZone').hidden=false
  })
  document.addEventListener('dragleave',e=>{if(!e.relatedTarget)$('#dragZone').hidden=true})
  document.addEventListener('drop',guarded(e=>{
    e.preventDefault();$('#dragZone').hidden=true
    if(u.p&&!modal.open&&!occupied())return u.workspace.ask('drop',Array.from(e.dataTransfer.files))
  }))
  document.addEventListener('visibilitychange',()=>{if(document.hidden)u.timeline.stop()})
  $('#toast').addEventListener('click',()=>{$('#toast').hidden=true})
}
async function startup(){
  u.h=new History(u,refresh)
  u.v=new Viewport($('#scene'),{
    tick:t=>u.timeline?.tick(t),error:problem,pick:guarded(pick),
    pickHandle:guarded(({kind,index})=>{
      if(kind==='key')selectKey(index)
      else{tab('camera');selectCam(index)}
    }),dragStart,drag:dragMove,dragEnd})
  u.panels=new Panels(u,u.h)
  u.timeline=new Timeline(u,{
    select:selectKey,error:problem,seek:i=>u.panels.stamp(i),
    move:guarded((i,t)=>change(()=>{keys()[i].t=t;u.time=t})),
    play:active=>{
      if(active&&u.tab==='motion')u.mode=null
      if(active&&u.v.view!=='follow'&&u.v.fixedView&&!u.v.whole&&!u.v.options.cameras)u.v.preset('fit',true)
      side()
    }
  })
  u.desktop=new Desktop(u,u.h,{header,refresh,open:buf=>u.workspace.open(buf)})
  u.workspace=new Workspace(u,u.h,key=>tab(key,true))
  bind()
  u.hasExample=document.documentElement.dataset.example==='yes'
  if(u.hasExample)await u.workspace.demo()
  else{
    $('#busy').hidden=true;$('#welcome').hidden=false
    $('header.top').inert=true;$('#desktop').inert=true
  }
  u.desktop.ready()
}
startup().catch(e=>{
  $('#busy').hidden=false;$('#busy').innerHTML='<strong>飞行工坊启动失败</strong><p>'+esc(e.message)+'</p>'
  console.error(e)
})
