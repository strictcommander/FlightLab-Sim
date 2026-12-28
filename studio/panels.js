import {$,$$,icon,escape as esc,button as btn,cameraColors,cameraTag} from './widgets.js'
import {inspect,tools} from './inspector.js'
import {fmt,tick,poseAt,motionAt} from './project.js'
import {difference} from './disturbance.js'

// 同一面板的每次输入只同步改变的属性。保留焦点、滚动位置和正在按下的按钮。
function syncTree(dst,src){
  if(dst.nodeType!==src.nodeType||dst.nodeName!==src.nodeName||dst.dataset?.field!==src.dataset?.field||dst.dataset?.action!==src.dataset?.action){
    dst.replaceWith(src);return
  }
  if(dst.nodeType===3){if(dst.data!==src.data)dst.data=src.data;return}
  // 先取出选定值。递归移动新增的选项节点会改变源下拉框的选择。
  const value=src.value
  for(const a of [...dst.attributes])if(!src.hasAttribute(a.name))dst.removeAttribute(a.name)
  for(const a of src.attributes)if(dst.getAttribute(a.name)!==a.value)dst.setAttribute(a.name,a.value)
  syncChildren(dst,src)
  if(dst.matches('input,select')&&dst.value!==value)dst.value=value
  if(dst.type==='checkbox')dst.checked=src.checked
}
function syncChildren(dst,src){
  const a=Array.from(dst.childNodes),b=Array.from(src.childNodes)
  for(let i=0;i<Math.max(a.length,b.length);i++){
    if(i>=a.length)dst.append(b[i])
    else if(i>=b.length)a[i].remove()
    else syncTree(a[i],b[i])
  }
}
function replace(el,html){
  const template=document.createElement('template')
  template.innerHTML=html
  syncChildren(el,template.content)
}
export class Panels{
  constructor(ui,history){
    this.u=ui;this.h=history
    this.page=0;this.size=4
    for(const el of $$('[data-icon]'))el.outerHTML=icon(el.dataset.icon)
    $('#rail').innerHTML=Object.entries(tools).map(([key,[label]])=>`<button data-action="tab:${key}" data-tab="${key}" title="${tools[key][1]}">${icon(key,21)}<span>${label}</span></button>`).join('')+
      '<div class="push"></div>'+btn('help','帮助','help','nav-help')
    new ResizeObserver(()=>{if(ui.p)this.cameras()}).observe($('#videoRow'))
  }
  header(){
    const {p}=this.u
    $('#title span').textContent=p.name
    $('#exampleBadge').hidden=!this.u.example
    $('#dirty').hidden=!this.h.dirty
    for(const dir of ['undo','redo'])$('[data-action="'+dir+'"]').disabled=!this.h[dir]?.length
  }
  panel(reset=false){
    const u=this.u,host=$('#panel')
    $('#heading').textContent=tools[u.tab][1]
    for(const b of $$('[data-tab]')){
      const on=u.tab===b.dataset.tab
      b.classList.toggle('active',on);b.setAttribute('aria-pressed',on)
    }
    const [html,tail]=inspect(u)
    replace(host,html);replace($('#panelBottom'),tail)
    this.motionDelta()
    if(reset)host.scrollTop=0
  }
  motionDelta(){
    const el=$('[data-motion-delta]')
    if(!el)return
    const t=this.u.time,s=this.u.p.scene
    if(!this.u.v.model.visible){el.textContent='超出轨迹';return}
    const d=difference(poseAt(s.trajectory,t,s.interpolation),motionAt(s,t))
    el.textContent=d.mm.toFixed(1)+' mm　'+d.deg.toFixed(2)+'°'
  }
  cameras(){
    const u=this.u,list=u.p.scene.cameras
    this.size=Math.min(4,Math.max(2,Math.floor($('#videoRow').clientWidth/155)))
    this.page=Math.floor(u.ci/this.size)
    const first=this.page*this.size,last=Math.min(first+this.size,list.length)
    const strip=$('#monitors')
    const signature=[first,last,...list.map(c=>c.id)].join(':')
    if(this.signature!==signature){
      this.signature=signature
      strip.style.setProperty('--columns',Math.min(this.size,list.length))
      strip.innerHTML=list.slice(first,last).map((c,j)=>{
        const i=first+j
        return `<button class="monitor" data-action="camera:${i}" style="--cam:${cameraColors[i%cameraColors.length]}" title="单击选择 ${esc(c.id)}，双击精确预览">
          <div class="lens"><canvas aria-label="${cameraTag(i)} 几何预览"></canvas><span class="reason"></span></div>
          <div class="caption"><strong>${cameraTag(i)}</strong><span></span></div></button>`
      }).join('')
    }
    const folded=$('#desktop').classList.contains('folded')
    const cards=$$('.monitor',strip)
    for(const [j,card] of cards.entries()){
      const i=j+first,c=list[i]
      card.classList.toggle('chosen',i===u.ci)
      card.setAttribute('aria-pressed',i===u.ci)
      $('.caption span',card).textContent=c.width+' × '+c.height
    }
    u.v.items=folded?[]:cards.map((node,j)=>[j+first,$('canvas',node)])
    for(const a of ['monitorprev','monitornext']){
      const b=$('[data-action="'+a+'"]')
      b.hidden=list.length<=this.size;b.disabled=a==='monitorprev'?first===0:last===list.length
    }
    $('[data-action="previousPreview"]').hidden=!u.desktop?.preview
    this.stamp(u.frame);u.v.invalidate(true)
  }
  stamp(i){
    this.motionDelta()
    const {p,ci}=this.u,s=p.scene,c=s.cameras[ci]
    const at=fmt(tick(s,c,i)+c.exposure/2,6)
    $('#camHint').textContent=cameraTag(ci)+'　#'+i+'　'+at+' s'+(c.drop.includes(i)?' · 丢帧':'')
    const val=$('#panel [data-open-time]')
    if(val)val.textContent=fmt(tick(s,c,i),7)+' s'
    $('[data-action="previous"]').disabled=i===0
    $('[data-action="next"]').disabled=i===s.frames-1
  }
  mode(){
    const {v,ci,ki,mode,tab,selected}=this.u
    const kind=['eye','target','translate','rotate'].includes(mode)&&!this.u.timeline.playing?mode:null
    v.mode(kind,ci,ki,selected)
    const prompt={origin:'单击表面指定机体原点',black:'单击飞机表面添加黑点',white_on_black:'单击飞机表面添加白芯标记',relocate:'单击新位置迁移选中的标记'}[mode]
    const el=$('#pickHelp')
    el.hidden=!prompt
    el.textContent=prompt?prompt+'　·　Esc 退出':''
    $('#scene').classList.toggle('picking',!!prompt)
    for(const name of ['grid','ids','points']){
      const b=$('[data-action="'+name+'"]')
      b.setAttribute('aria-pressed',v.options[name]);b.classList.toggle('on',v.options[name])
    }
    for(const b of $$('[data-view]'))b.classList.toggle('on',v.view===b.dataset.view)
    $('#viewHelp').textContent=tab==='motion'&&kind?'拖动坐标轴调整关键帧':tab==='camera'&&kind?'拖动彩色坐标轴调整'+(kind==='eye'?'机位':'目标点'):'拖动旋转　右键平移　滚轮缩放'
  }
}
