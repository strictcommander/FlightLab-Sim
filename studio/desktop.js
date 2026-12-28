// 窗口与成像进程只用 WebView2 消息通道和匿名管道通信。
import {Playback} from './playback.js'
import {pack,controlsCheck,tick,exposureIssues,fmt,need} from './project.js'
import {$,$$,button as btn,escape as esc,info,icon,estimates,pair,row,cameraTag,order} from './widgets.js'
import {folder,links,stats,jobStatus} from './inspector.js'
import {say,dialog,confirm,problem,guarded,close,cancel,modal} from './dialog.js'

const shell=window.chrome?.webview
function post(type,args={}){
  need(shell,'请从飞行工坊应用程序启动软件，桌面端才能保存和生成数据。')
  shell.postMessage({type,...args})
}
function transfer(bytes){
  need(bytes.length<1536*1024*1024,'工程过大，无法通过桌面通道传输。')
  let chunks=[]
  for(let i=0;i<bytes.length;i+=24576)chunks.push(btoa(String.fromCharCode(...bytes.subarray(i,i+24576))))
  return chunks.join('')
}
function decode(str){
  const decoded=atob(str),bytes=new Uint8Array(decoded.length)
  for(let i=0;i<bytes.length;i++)bytes[i]=decoded.charCodeAt(i)
  return bytes.buffer
}
export class Desktop{
  constructor(ui,h,events){
    this.u=ui;this.history=h;this.events=events
    this.u.job={phase:'idle'};this.u.folder=''
    shell?.addEventListener('message',guarded(e=>this.receive(e.data)))
  }
  ready(){if(shell)post('ready')}
  dirty(){if(shell&&this.previous!==this.history.dirty){this.previous=this.history.dirty;post('dirty',{value:this.previous})}}
  save(){
    const u=this.u
    post('save',{name:u.p.name,bytes:transfer(pack(u.p,u.raw)),rev:this.history.rev})
  }
  expose(what){post('show',{which:what})}
  stop(){post('cancel')}
  viewFrames(last){post('playback',{last})}
  choose(){post('choose')}
  validate(){
    const u=this.u,s=u.p.scene
    need(u.job.phase!=='running','请等待当前成像任务结束。')
    controlsCheck(u.p,u.v.surface.mesh)
    if(u.v.report.conflicts.size)throw Error('有 '+u.v.report.conflicts.size+' 个标记重叠或间距不足，请先在布点面板查看清单。')
    const a=exposureIssues(s)
    if(a.length)throw Error(a[0]+'。请在轨迹或成像面板调整。')
  }
  prompt(action){
    this.validate()
    const u=this.u,render=action==='render'
    const intro=render?stats(u.p):pair('导出内容','scene.json 和 model.npz')+info('场景含点位和运动轨迹，只能在生成端和独立评估端使用。')
    const count=u.v.report.open.size
    const warning=count?info(count+' 个标记接触网格开放边，可能无法成整圆。继续会保留现有几何和标记，只在实际连通的网格面上着色。','warn'):''
    const body=intro+warning+(render&&u.p.plate?.enabled?info('将另拍编码板。用整板留出法检查相机估计，检查结果保存在 calibration 目录。'):'')+'<h3>保存位置</h3>'+folder(u.folder)+(render?info('原图、标定与真值会分开保存。请只把实验允许的输入交给待测算法。'):'')
    confirm(render?'生成采集数据':'导出米制场景',body,'start:'+action,count?(render?'保留原布局生成':'保留原布局导出'):(render?'开始生成':'导出'))
  }
  start(action){
    this.validate()
    const u=this.u,s=u.p.scene,c=s.cameras[u.ci],i=u.frame,t=tick(s,c,i)
    const preview=action==='preview'
    if(preview)need(!c.drop.includes(i),'这台相机在该帧设置了丢帧，请切换到有效帧。')
    const summary=`${cameraTag(u.ci)} · ${c.id}　#${i}　${c.width} × ${c.height} px　曝光中点 ${fmt(t+c.exposure/2,7)} s`
    // 噪声由完整的开曝光时刻确定。保留可往返的十进制文本，不经中间层重新量化。
    const args={bytes:transfer(pack(u.p,u.v.surface.mesh,true)),cam:c.id,time:String(t)}
    post(action,args)
    const job=u.job={action,phase:'running',time:t,index:i,rev:this.history.rev,detail:preview?summary:'正在加载网格',summary,
      done:0,total:action==='render'?estimates(s).images:0,project:u.p.name,boundary:u.v.report.open.size}
    dialog(preview?'精确预览':action==='prepare'?'导出米制场景':'生成采集数据',
      '<div id="jobProgress">'+jobStatus(job)+'</div>',btn('close','后台查看进度',null,'line'),'task')
    this.events.refresh()
  }
  status(){
    const u=this.u,job=u.job,busy=job.phase==='running'
    for(const a of ['precision','export','prepare','choose'])for(const b of $$('[data-action="'+a+'"]'))b.disabled=busy
    const item=$('[data-tab="output"]')
    if(item)item.classList.toggle('working',busy)
    const flag=$('#export span')
    flag.textContent=busy?(job.total?Math.floor(100*job.done/job.total)+'%':'处理中'):'生成数据'
    if($('#jobProgress'))$('#jobProgress').innerHTML=jobStatus(job)
    if($('#outputProgress'))$('#outputProgress').innerHTML=jobStatus(job)+links(job)
  }
  receive(x){
    const u=this.u,job=u.job
    switch(x.type){
      case 'open':return this.events.open(decode(x.bytes))
      case 'folder':
        u.folder=x.path;$$('#targetPath').forEach(el=>el.textContent=x.path);return
      case 'saveCanceled':return
      case 'saved':
        this.history.markSaved(x.rev);this.events.header()
        say('已保存到 '+x.path);return
      case 'begin':job.path=x.path;this.status();return
      case 'plate':
        job.stage={board:'拍摄标定板',fit:'估计相机参数',check:'检查留出板位'}[x.stage]
        Object.assign(job,{done:x.done,total:x.total,detail:x.camera+'　'+job.stage+'　'+Math.floor(100*x.done/x.total)+'%'})
        this.status();return
      case 'progress':
        Object.assign(job,{done:x.done,total:x.total,detail:x.camera+'　帧号 '+x.index+'　'+Math.floor(100*x.done/x.total)+'%'})
        this.status();return
      case 'recorded':
        u.timeline.stop();this.replay=new Playback(x,()=>{post('releasePlayback');this.replay=null})
        return
      case 'error':problem(x.message);return
      case 'renderError':
        job.phase='failed';job.detail=x.message;break
      case 'stopped':
        job.phase='stopped';job.detail='已停止，部分结果保留在原目录。';break
      case 'previewed':
        Object.assign(job,{phase:'finished',ms:x.ms})
        this.preview={data:x.data,job}
        if($('#jobProgress')&&modal.open)this.showPreview()
        else say('精确预览已完成，可在相机预览栏查看。')
        break
      case 'finished':
        Object.assign(job,{phase:'finished',ms:x.ms,path:x.path,done:x.frames,
          detail:x.action==='render'?'已写入 '+order(x.frames)+' 张原图及对应清单':'米制网格和场景已保存'})
        if(x.plate){
          job.plate=x.plate
          job.detail+='。独立标定 '+x.plate.fitted+' / '+x.plate.total+' 台有解，'+x.plate.checkedCount+' 台有留出检查。'
          if(x.plate.checkedCount<x.plate.total)job.detail+='有机位未通过完整流程，详见 validation.json。'
        }
        u.lastJob=job;break
      default:throw Error('桌面端返回未知消息')
    }
    if(x.type!=='previewed'){
      const title=job.phase!=='finished'?'成像未完成':job.action==='render'?'采集完成':'场景已导出'
      if($('#jobProgress')&&modal.open){
        dialog(title,jobStatus(job)+links(job),btn('close','完成',null,'primary'))
      }else say(title+'，请查看输出面板。',job.phase!=='finished')
    }
    this.events.refresh()
  }
  showPreview(){
    const {data,job}=this.preview
    const changed=this.history.rev!==job.rev
    dialog('精确预览',`<div class="preview"><img alt="成像器输出的灰度原图"></div><div class="previewmeta">${esc(job.summary)} · ${fmt(job.ms/1e3,2)} s</div>`+
      (job.boundary?info(job.boundary+' 个标记接触开放边，图像保留真实网格边界。','warn'):'')+
      (changed?info('这是上一次预览。当前工程已变化。','warn'):''),
      btn('zoomImage','切换原始像素','zoom','line')+btn('close','完成',null,'primary'),'photo')
    $('.preview img').src='data:image/png;base64,'+data
  }
}
