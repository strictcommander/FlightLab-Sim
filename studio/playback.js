import {$,icon,button as btn,escape as esc,order,select} from './widgets.js'
import {dialog,modal,problem,guarded} from './dialog.js'

// 同一帧号并排，保留各机记录时钟。被丢弃的图像显示缺帧，绝不复用邻帧。
function stamp(ns){
  const ticks=BigInt(ns),n=ticks<0n?-ticks:ticks
  return (ticks<0n?'−':'')+(n/1000000000n)+'.'+String(n%1000000000n).padStart(9,'0')+' s'
}
export class Playback{
  constructor(item,release){
    this.views=item.views.map(c=>({...c,dict:new Map(c.frames.map(f=>[f.index,f]))}))
    const ids=new Set()
    for(const c of this.views)for(const f of c.frames)ids.add(f.index)
    this.list=Array.from(ids).sort((a,b)=>a-b);this.index=0
    this.version=0;this.page=-1;this.show=-1;this.rate=5
    this.choices={'all':'多机并排'}
    for(const [i,c] of this.views.entries())this.choices['c'+i]=c.id+' · '+c.width+' × '+c.height
    const head=`<div class="row clipHead">${select('playbackCamera','','all',this.choices)}<div class="push"></div>
       <span class="hint">同帧号并排 · 时钟分别显示</span>
       ${this.views.length>4?btn('prevGroup','','left','mini line','title="上一组"')+btn('nextGroup','','right','mini line','title="下一组"'):''}</div>`
    const foot=btn('clipPrev','','previous','line','title="上一帧"')+btn('clipPlay','','play','primary','title="播放 / 暂停"')+
      btn('clipNext','','next','line','title="下一帧"')+`<input id="clipSeek" aria-label="采集帧号" type="range" min="0" max="${this.list.length-1}" value="0"><strong id="clipNumber"></strong>`+
      select('clipRate','',this.rate,{1:'1 帧/秒',5:'5 帧/秒',10:'10 帧/秒',20:'20 帧/秒'})+btn('close','完成',null,'line')
    dialog('原图回放 · '+item.name,head+'<div class="clipGrid"></div>',foot,'clip')
    this.page=0
    this.slider=$('#clipSeek')
    this.slider.addEventListener('input',guarded(()=>this.seek(+this.slider.value)))
    $('[data-field="playbackCamera"]').addEventListener('change',guarded(e=>this.choose(e.target.value)))
    $('[data-field="clipRate"]').addEventListener('change',e=>{this.rate=+e.target.value})
    this.keys=e=>{
      if(e.target.matches('input,select'))return
      const action={ArrowLeft:'clipPrev',ArrowRight:'clipNext',' ':'clipPlay'}[e.key]
      if(action){e.preventDefault();this.command(action)}
    }
    modal.addEventListener('keydown',this.keys)
    modal.addEventListener('close',()=>{
      this.version++;this.stop();modal.removeEventListener('keydown',this.keys);release()
    },{once:true})
    this.draw()
  }
  stop(){
    this.playing=false;clearTimeout(this.timer)
    const b=$('[data-action="clipPlay"]')
    if(b)b.innerHTML=icon('play')
  }
  command(id,arg){
    if(id==='clipPrev')this.seek(this.index-1)
    if(id==='clipNext')this.seek(this.index+1)
    if(id==='clipFocus')this.choose(this.show===-1?'c'+arg:'all')
    if(id==='prevGroup'||id==='nextGroup'){this.page+=id==='prevGroup'?-1:1;this.choose('all')}
    if(id==='clipPlay'){
      if(this.playing){this.stop();return}
      if(this.index===this.list.length-1)this.index=0
      this.playing=true
      $('[data-action="clipPlay"]').innerHTML=icon('pause')
      this.draw()
    }
  }
  choose(k){
    this.stop()
    this.show=k==='all'?-1:+k.slice(1)
    if(this.show!==-1)this.page=Math.floor(this.show/4)
    $('[data-field="playbackCamera"]').value=k
    this.draw()
  }
  seek(index){
    this.stop();this.index=Math.min(this.list.length-1,Math.max(0,index));this.draw()
  }
  async draw(){
    const version=++this.version,start=performance.now()
    const strip=$('.clipGrid'),index=this.list[this.index],first=this.show<0?this.page*4:this.show
    const cams=this.views.slice(first,first+(this.show<0?4:1))
    const pending=[]
    const body=cams.map((c,i)=>{
      const f=c.dict.get(index)
      const frame=`<div class="clipTitle"><strong>${esc(c.id)} · #${index}</strong><span>${f?stamp(f.ns):'本机缺帧'}</span></div>`
      const cell=document.createElement('button')
      cell.className='clipPhoto';cell.dataset.action='clipFocus:'+(first+i)
      cell.title=this.show<0?'单击放大这一机位':'返回多机并排'
      cell.innerHTML=frame
      if(f){
        const img=new Image()
        img.alt=c.id+' 原图 '+index;img.src=f.url
        pending.push(img.decode().then(()=>{
          if(img.naturalWidth!==c.width||img.naturalHeight!==c.height)
            throw Error('原图与清单尺寸不一致。')
        }))
        cell.append(img)
      }else cell.insertAdjacentHTML('beforeend','<div class="missing">'+icon('lost',28)+'该序号没有采集图像</div>')
      return cell
    })
    try{await Promise.all(pending)}
    catch(e){
      if(version===this.version){this.stop();strip.replaceChildren();problem('第 '+index+' 帧无法读取。'+e.message)}
      return
    }
    if(version!==this.version||!modal.open)return
    strip.dataset.count=cams.length;strip.replaceChildren(...body)
    this.slider.value=this.index
    $('#clipNumber').textContent='#'+index+' / '+this.list.at(-1)
    $('[data-action="clipPrev"]').disabled=this.index===0
    $('[data-action="clipNext"]').disabled=this.index===this.list.length-1
    if(this.views.length>4){
      $('[data-action="prevGroup"]').disabled=this.show>=0||this.page===0
      $('[data-action="nextGroup"]').disabled=this.show>=0||first+4>=this.views.length
    }
    if(!this.playing||this.index===this.list.length-1){this.stop();return}
    this.timer=setTimeout(()=>{this.index++;this.draw()},Math.max(0,1000/this.rate-(performance.now()-start)))
  }
}
