import {interval,fmt,need} from './project.js'
import {$,icon} from './widgets.js'

// 主时间轴用真实的秒数排列关键帧。下方机位小图以最近的全局帧号分别取各机曝光中心。
export class Timeline{
  constructor(ui,events){
    this.ui=ui;this.events=events
    this.bar=$('#scrub');this.ink=$('#cursor');this.labels=$('.scale',this.bar)
    this.keys=$('#keys');this.playButton=$('[data-action="play"]')
    const bar=this.bar
    new ResizeObserver(()=>{if(ui.p)this.paint()}).observe(bar)
    bar.addEventListener('pointerdown',e=>{
      if(e.button!==0||!ui.p)return
      this.stop()
      const key=e.target.closest('[data-key]')
      bar.setPointerCapture(e.pointerId);bar.focus({preventScroll:true})
      this.down={id:e.pointerId,x:e.clientX,base:this.range.slice(),start:ui.time,index:key?+key.dataset.key:-1}
      if(key)events.select(this.down.index)
      else this.seekX(e.clientX)
    })
    bar.addEventListener('pointermove',e=>{
      const d=this.down
      if(!d||d.id!==e.pointerId)return
      if(d.index===-1)this.seekX(e.clientX)
      else if(Math.abs(e.clientX-d.x)>3||d.moved){
        const s=ui.p.scene,k=s.trajectory
        const t=this.seconds(e.clientX,d.base)
        d.newTime=e.altKey?t:Math.round(t*s.fps)/s.fps
        d.moved=true
        d.invalid=d.index>0&&d.newTime<=k[d.index-1].t||d.index+1<k.length&&d.newTime>=k[d.index+1].t
        const diamond=this.keys.children[d.index]
        diamond.style.left=this.place(d.newTime);diamond.classList.toggle('invalid',!!d.invalid)
        this.seek(d.newTime)
      }
    })
    const finish=(abort,e)=>{
      const d=this.down
      if(!d||d.id!==e.pointerId)return
      this.down=null
      if(d.moved&&!abort&&!d.invalid)events.move(d.index,d.newTime)
      else if(d.moved||abort){
        this.paint();this.seek(d.index<0?d.start:ui.p.scene.trajectory[d.index].t)
        if(!abort&&d.invalid)events.error('关键帧不能重叠或跨过相邻关键帧。')
      }
    }
    bar.addEventListener('pointerup',e=>finish(false,e))
    bar.addEventListener('lostpointercapture',e=>finish(true,e))
  }
  seconds(x,[lo,hi]){
    const r=this.bar.getBoundingClientRect()
    return lo+Math.min(1,Math.max(0,(x-r.left)/r.width))*(hi-lo)
  }
  seekX(x){
    const a=this.seconds(x,this.range),s=this.ui.p.scene
    this.seek(Math.round(a*s.fps)/s.fps)
  }
  place(t){const [lo,hi]=this.range;return 100*(t-lo)/(hi-lo)+'%'}
  paint(){
    const {p:{scene:s},ki,tab}=this.ui
    let [lo,hi]=interval(s)
    if(hi===lo)hi=lo+1/s.fps
    this.range=[lo,hi]
    const span=hi-lo,m=span/Math.max(2,Math.floor(this.bar.clientWidth/78))
    const exp=10**Math.floor(Math.log10(m)),step=[1,2,2.5,5,10].find(k=>k*exp>=m)*exp
    const labels=[]
    const first=Math.ceil(lo/step-1e-9)
    for(let i=first;i<first+100&&i*step<=hi+step*1e-9;i++){
      const t=i*step
      labels.push(`<span style="left:${this.place(t)}">${fmt(t,6)} s</span>`)
    }
    this.labels.innerHTML=labels.join('')
    this.bar.style.setProperty('--tick',(step*20/span)+'%')
    this.keys.innerHTML=s.trajectory.map((k,i)=>`<button data-key="${i}" class="diamond${i===ki&&tab==='motion'?' chosen':''}" style="left:${this.place(k.t)}" title="关键帧 ${i+1} · ${fmt(k.t,7)} s，拖动修改时间，Alt 自由拖动" aria-label="关键帧 ${i+1}"></button>`).join('')
    this.bar.setAttribute('aria-valuemin',lo);this.bar.setAttribute('aria-valuemax',hi)
    $('#frame').min=0;$('#frame').max=s.frames-1;$('#frameCount').textContent='/ '+(s.frames-1)
    this.seek(Math.max(lo,Math.min(hi,this.ui.time)))
  }
  seek(time){
    const u=this.ui,s=u.p.scene
    const i=Math.min(s.frames-1,Math.max(0,Math.round(time*s.fps)))
    u.time=time;u.frame=i;u.v.frame=i;u.v.pose(time)
    $('#noPose').hidden=u.v.model.visible
    const label=fmt(time,5)+' 秒'
    $('#timeText').textContent=time.toFixed(3)+' s'
    $('#frame').value=i;$('#frame').title='采集帧 #'+i+'　全局时刻 '+fmt(i/s.fps,7)+' 秒'
    this.ink.style.left=this.place(time)
    this.bar.setAttribute('aria-valuenow',time);this.bar.setAttribute('aria-valuetext',label)
    this.events.seek(i)
  }
  frame(i){
    const s=this.ui.p.scene
    this.stop()
    need(Number.isInteger(i)&&i>=0&&i<s.frames,'帧号应为 0 至 '+(s.frames-1)+' 的整数')
    this.seek(i/s.fps)
  }
  stop(){
    if(!this.playing)return
    this.playing=false;this.playButton.innerHTML=icon('play',16)
    this.events.play(false)
  }
  play(){
    if(this.playing){this.stop();return}
    const s=this.ui.p.scene
    if(this.ui.frame===s.frames-1||this.ui.time<0)this.frame(0)
    this.playing=true;this.playButton.innerHTML=icon('pause',16)
    this.events.play(true)
    this.begin=performance.now();this.base=this.ui.time
  }
  tick(now){
    if(!this.playing)return
    const s=this.ui.p.scene
    // 视口按真实时间连续求值，采集帧号和取景图仍使用各机的离散时刻。
    const end=(s.frames-1)/s.fps
    const t=Math.min(end,this.base+Math.max(0,now-this.begin)*Number($('#rate').value)/1000)
    if(t!==this.ui.time)this.seek(t)
    if(t===end)this.stop()
  }
}
