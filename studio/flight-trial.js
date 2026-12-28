// 离线试调使用工程副本，不修改内嵌的正式场景。录像只对应正式场景。
import {pack,newLamp,need} from './project.js'
import {newDisturbance} from './disturbance.js'

const $=id=>document.getElementById(id)
const record=$('film')

export function trialControls(project,mesh,update){
  const original=project.scene
  let draft,noise,trying=false
  const fields=[
    ['motion','gust_mps','随机气流',1.6,.01,'m/s'],
    ['motion','attitude_deg','姿态微振',2,.01,'°'],
    ['motion','position_mm','位置扰动',30,.1,'mm'],
    ['lamp','strength','灯光强度',3,.01,'×'],
    ['lamp','roughness','表面粗糙度',1,.01,'',.05],
    ['noise','noise','读出噪声',15,.1,'灰度'],
    ['noise','shot_noise','光子噪声',15,.1,'灰度']
  ]
  function group(name){
    return name==='motion'?draft.disturbance:name==='lamp'?draft.imaging.lamp:noise
  }
  function reset(){
    draft=structuredClone(original)
    draft.imaging.lamp??=newLamp()
    draft.disturbance??=newDisturbance()
    const {noise:read,shot_noise:shot=0}=draft.imaging
    noise={enabled:!!(read||shot),noise:read,shot_noise:shot}
    for(const name of ['motion','lamp','noise'])$(name+'On').checked=group(name).enabled
    for(const [name,key,,range] of fields){
      const input=$(key)
      input.max=Math.max(range,group(name)[key])
      input.value=group(name)[key]
    }
  }
  function apply(moved=true){
    for(const [name,key,,,,unit] of fields){
      const values=group(name)
      $(key).disabled=!values.enabled
      $(key+'Value').textContent=values[key]+(unit?' '+unit:'')
    }
    draft.imaging.noise=noise.enabled?noise.noise:0
    draft.imaging.shot_noise=noise.enabled?noise.shot_noise:0
    update(trying?draft:original,trying,moved)
  }
  for(const [name,key,text,range,step,,min=0] of fields){
    const label=document.createElement('label')
    const input=document.createElement('input'),out=document.createElement('output')
    label.className='adjust'
    input.id=key
    input.setAttribute('aria-label',text)
    input.type='range';input.min=min;input.max=range;input.step=step
    out.id=key+'Value';out.htmlFor.add(key)
    label.append(text,input,out)
    $(name+'Fields').append(label)
    input.oninput=()=>{
      group(name)[key]=input.valueAsNumber
      apply(name==='motion')
    }
  }
  for(const name of ['motion','lamp','noise']){
    $(name+'On').onchange=e=>{
      group(name).enabled=e.target.checked
      apply(name==='motion')
    }
  }
  function select(on){
    if(trying===on)return
    record.pause()
    trying=on
    $('tune').setAttribute('aria-pressed',String(on))
    $('tune').querySelector('span').textContent=on?'返回录像':'试调参数'
    $('tag').textContent=on?'试调预览':'仿真回放'
    $('trial').hidden=$('delta').hidden=!on
    document.body.classList.toggle('trying',on)
    apply()
  }
  reset()
  $('tune').onclick=()=>select(!trying)
  $('restore').onclick=()=>{reset();apply()}
  $('resume').onclick=()=>select(false)
  $('saveDraft').onclick=()=>{
    const name=project.name+' · 试调'
    const data=pack({...project,scene:draft,name},mesh)
    const a=document.createElement('a')
    const url=URL.createObjectURL(new Blob([data],{type:'application/octet-stream'}))
    a.href=url;a.download=name+'.fls'
    document.body.append(a);a.click();a.remove()
    setTimeout(()=>URL.revokeObjectURL(url),60000)
  }
  return select
}

// 仅用于实时演示。片元噪声使用读出与光子噪声相加后的方差，正式采集按光子计数抽样。
export function trialGrain(materials){
  const uniforms={flRead:{value:0},flShot:{value:0},flFrame:{value:0}}
  for(const material of materials){
    material.onBeforeCompile=shader=>{
      const end='#include <colorspace_fragment>'
      need(shader.fragmentShader.includes(end),'机身着色器缺少输出颜色阶段')
      Object.assign(shader.uniforms,uniforms)
      shader.fragmentShader='uniform float flRead, flShot, flFrame;\n'+shader.fragmentShader.replace(end,end+'\n'+
        'if(flRead>0.0||flShot>0.0){\n'+
        ' vec2 cell=floor(gl_FragCoord.xy)+vec2(5.0,11.0)*flFrame;\n'+
        ' vec3 h=fract(vec3(cell.xyx)*vec3(.1031,.11369,.13787));\n'+
        ' h+=dot(h,h.yzx+19.19);\n'+
        ' vec2 u=fract((h.xx+h.yz)*h.zy);\n'+
        ' float z=sqrt(-2.0*log(max(.0000001,u.x)))*cos(6.2831853*u.y);\n'+
        ' float level=dot(gl_FragColor.rgb,vec3(.2126,.7152,.0722))*255.;\n'+
        ' float sigma=sqrt(flRead*flRead+flShot*flShot*level/128.);\n'+
        ' gl_FragColor.rgb+=vec3(z*sigma/255.);\n'+
        '}')
    }
  }
  return (image,frame)=>{
    uniforms.flRead.value=image?.noise||0
    uniforms.flShot.value=image?.shot_noise||0
    uniforms.flFrame.value=frame
  }
}

export function comparison(settings,scene,go){
  const data=settings.compare
  if(!data)return
  const root=$('compareDialog'),pair=$('pair')
  let selected=0
  const resize=()=>{
    if(!root.open)return
    const [x,y,X,Y]=data.rows[selected].region
    const ratio=(X-x)/(Y-y)
    const width=Math.min($('split').clientWidth,window.innerHeight*.56*ratio)
    pair.style.width=width+'px';pair.style.height=width/ratio+'px'
  }
  const source=(item,light)=>data.directory+'/'+item.code+'_'+Number(light)+'_'+Number($('sensorOn').checked)+'.png'
  function show(index){
    selected=index
    const item=data.rows[index],n=scene.cameras.findIndex(c=>c.id===item.cam)
    $('compareFrame').textContent='C0'+(n+1)+'  ·  第 '+item.frame+' 帧  ·  原图局部'
    $('normalSample').src=source(item,false)
    $('litSample').src=source(item,true)
    $('original').href=data.directory+'/'+item.code+'.png'
    for(const [i,b] of Array.from($('picks').children).entries())b.setAttribute('aria-pressed',String(index===i))
    resize()
  }
  $('compare').hidden=false
  for(const [i,item] of data.rows.entries()){
    const b=document.createElement('button')
    b.textContent=item.label;b.onclick=()=>show(i)
    $('picks').append(b)
  }
  $('compare').onclick=()=>{
    record.pause()
    root.showModal()
    show(selected)
  }
  for(const id of ['normalSample','litSample'])$(id).onerror=()=>{throw Error('请保留工程的光影样帧目录。')}
  $('toFrame').onclick=()=>{
    const item=data.rows[selected]
    root.close()
    go(item.frame,scene.cameras.findIndex(c=>c.id===item.cam)+1)
  }
  $('sensorOn').onchange=()=>show(selected)
  $('balance').oninput=e=>pair.style.setProperty('--division',e.target.value+'%')
  new ResizeObserver(resize).observe($('split'))
  window.addEventListener('resize',resize)
}
