import {$,select,num,two,check,info,pair,button as btn,axes,order} from './widgets.js'
import {blankProject,unpack,need,fmt} from './project.js'
import {importModel,optimize,suffix} from './models.js'
import {dialog,confirm,cancel,close,work,loading,modal} from './dialog.js'
import {editable} from './edit.js'

export class Workspace{
  constructor(ui,history,reset){
    this.ui=ui;this.history=history;this.reset=reset
    modal.addEventListener('close',()=>{if(!modal.open)this.pending=null})
  }
  accept({p,mesh},dirty=false,example=false){
    this.history.open(p,mesh,dirty)
    this.ui.example=example
    $('#welcome').hidden=true
    $('header.top').inert=false;$('#desktop').inert=false
    this.reset(dirty?'model':p.scene.disturbance?.enabled?'motion':'marks')
  }
  async open(data){
    await work('正在读取工程',()=>this.accept(unpack(data)))
  }
  async demo(alt=false){
    await work('正在载入演示工程',async()=>{
      const source=alt?'demo.fls':(document.documentElement.dataset.primary??'demo.fls')
      const file=await fetch('./'+encodeURIComponent(source),{cache:'no-store'})
      need(file.ok,'未找到演示工程，请检查软件目录。')
      this.accept(unpack(await file.arrayBuffer()),false,true)
    })
  }
  ask(kind,files){
    this.kind=kind;this.files=files
    if(!this.history.dirty)return this.proceed()
    confirm('切换工程','<p>当前工程还有未保存的改动。继续会关闭当前工程。需要保留改动时，请先取消并保存。</p>','proceed','继续切换')
  }
  proceed(){
    if(modal.open)close()
    if(this.files?.length)return this.chosen(this.files)
    if(this.kind==='demo'||this.kind==='previousDemo')return this.demo(this.kind==='previousDemo')
    const el=this.kind==='open'?$('#openInput'):$('#modelInput')
    el.value='';el.click()
  }
  async chosen(files){
    const a=Array.from(files)
    if(!a.length)return
    if(a.length===1&&suffix(a[0].name)==='fls')return this.open(await a[0].arrayBuffer())
    const data=await work('正在读取模型',()=>importModel(a,loading))
    const m=data.mesh,B=m.bb.size,type=suffix(data.name),gltf=type==='glb'||type==='gltf'
    this.pending=data
    const html=pair('文件',data.name)+pair('可用三角面',order(m.idx.length/3))+pair('去除的零面积面',order(m.empty))+
      pair('原始范围 X / Y / Z',B.map(x=>fmt(x,5)).join(' / '))+
      '<h3>对齐原模型</h3>'+
      two(select('importNose','机头指向',gltf?'+Z':'+X',axes),select('importUp','机背指向',gltf?'+Y':'+Z',axes))+
      two(num('importWidth','设定横向总宽',1200,'mm'),num('importFaces','目标面数，0 保留全部',0,'',1))+
      (this.ui.p?check('importKeep','沿用当前相机、采集设置和路径',true):'')+
      info('以包围盒中心作为原点。新建工程只读取几何形状，不沿用当前标记。减面会改变采集网格，原文件保持不变。')+
      (m.idx.length>9e5?info('网格较大。若需要减面，可填写目标面数。受几何误差限制，实际面数可能高于目标。','warn'):'')
    dialog('导入飞机模型',html,cancel()+btn('importApply','新建工程','import','primary'))
  }
  async applyImport(){
    const {name,mesh}=this.pending
    const read=key=>editable($('#modal [data-field="import'+key+'"]'))
    const up=read('Up'),nose=read('Nose'),width=read('Width')/1000,t=read('Faces')
    need(up[1]!==nose[1]&&width>0,'请使用不同的轴向并填写正的横向总宽。')
    need(Number.isInteger(t)&&(t===0||t>=4),'目标面数须填 0 或不小于 4 的整数。')
    const p=blankProject(name.replace(/\.[^.]+$/,'')+' 实验')
    if(this.ui.p&&read('Keep')){p.scene=structuredClone(this.ui.p.scene);if(this.ui.p.plate)p.plate=structuredClone(this.ui.p.plate)}
    p.scene.markers=[]
    Object.assign(p.body,{nose,up,width})
    await work('正在整理三角网格',async()=>{
      const m=await optimize(mesh,t)
      p.source={name,credit:'',origin:m.reduced?`已减面，${order(m.original)} 面 → ${order(m.idx.length/3)} 面。`:'保留原始有效三角面。'}
      this.accept({p,mesh:{pos:m.pos,idx:m.idx}},true)
    })
    this.pending=null;close()
  }
}
