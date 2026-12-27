// 所有来自工程的文本在写入界面之前转义，事件统一在主窗口分发。
import {Plane,Focus,Route,Camera,SlidersHorizontal,FolderOpen,Box,Scan,Grid2x2,Tags,Eye,EyeOff,Expand,Shrink,
  Save,Undo2,Redo2,Pencil,StepBack,StepForward,Play,Pause,DiamondPlus,ChevronDown,ChevronUp,ChevronLeft,ChevronRight,
  Plus,Minus,MousePointer2,Rotate3d,Move3d,Check,CheckCheck,FileUp,X,FolderOutput,Trash2,Network,Shuffle,Copy,
  CircleHelp,Settings2,RefreshCw,Target,ScanLine,Image,TriangleAlert,Square,FileBox,Folder,Info,SendToBack,
  CircleCheck,Download,Album,ChevronLast,RotateCcw,CameraOff,Crosshair,FileCode2,LayoutList,Clock3,Maximize2} from 'lucide'
import {fmt} from './project.js'
export const $=(q,root=document)=>root.querySelector(q)
export const $$=(q,root=document)=>Array.from(root.querySelectorAll(q))
export const escape=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
export const axes={'+X':'+X','-X':'−X','+Y':'+Y','-Y':'−Y','+Z':'+Z','-Z':'−Z'}
const ic={model:Plane,marks:Focus,motion:Route,camera:Camera,image:SlidersHorizontal,output:FolderOutput,open:FolderOpen,
  box:Box,fit:Scan,grid:Grid2x2,label:Tags,eye:Eye,hide:EyeOff,expand:Expand,shrink:Shrink,save:Save,undo:Undo2,redo:Redo2,
  pencil:Pencil,previous:StepBack,next:StepForward,play:Play,pause:Pause,key:DiamondPlus,down:ChevronDown,up:ChevronUp,left:ChevronLeft,
  right:ChevronRight,add:Plus,minus:Minus,pick:MousePointer2,rotate:Rotate3d,move:Move3d,check:Check,checked:CheckCheck,
  import:FileUp,close:X,remove:Trash2,layout:Network,random:Shuffle,copy:Copy,help:CircleHelp,render:ScanLine,reset:RotateCcw,
  options:Settings2,generate:RefreshCw,target:Target,focus:Crosshair,photo:Image,warning:TriangleAlert,stop:Square,scene:FileBox,
  folder:Folder,info:Info,stack:SendToBack,valid:CircleCheck,download:Download,book:Album,last:ChevronLast,lost:CameraOff,
  data:FileCode2,list:LayoutList,clock:Clock3,zoom:Maximize2}
export const icon=(name,size=17)=>`<svg width="${size}" height="${size}" class="icon" viewBox="0 0 24 24" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" stroke="currentColor" fill="none" aria-hidden="true">${ic[name].map(([tag,a])=>`<${tag} ${Object.entries(a).map(([k,v])=>k+'="'+v+'"').join(' ')}/>`).join('')}</svg>`
export const button=(action,label,glyph,cls='',extra='')=>`<button data-action="${action}" class="${cls}" ${extra}>${glyph?icon(glyph):''}${label||''}</button>`
export const state=(a,k)=>a===k?' active':''
export const num=(field,label,value,unit='',step='any',attrs='')=>`<label class="inputfield">${label?`<span>${label}</span>`:''}<div class="field"><input type="number" step="${step}" data-field="${field}" aria-label="${label||field}" value="${Number.isFinite(value)?fmt(value,10):''}" ${attrs}>${unit?`<em>${unit}</em>`:''}</div></label>`
export const input=(field,label,value,attrs='')=>`<label class="inputfield">${label?`<span>${label}</span>`:''}<div class="field"><input type="text" data-field="${field}" value="${escape(value)}" ${attrs}></div></label>`
export const two=(a,b)=>`<div class="fields duo">${a}${b}</div>`
export const triple=(key,data,names=['X','Y','Z'],scale=1)=>`<div class="fields tri">${data.map((x,i)=>num(key+'.'+i,names[i],x*scale)).join('')}</div>`
export const check=(field,label,value)=>`<label class="switch"><span>${label}</span><input type="checkbox" data-field="${field}" ${value?'checked':''}><b></b></label>`
export const select=(field,label,value,choices,attrs='')=>`<label class="inputfield">${label?`<span>${label}</span>`:''}<select data-field="${field}" aria-label="${label||field}" ${attrs}>${Object.entries(choices).map(([id,name])=>`<option value="${escape(id)}"${String(value)===id?' selected':''}>${escape(name)}</option>`).join('')}</select></label>`
export const section=(title,content,extra='',cls='')=>`<section class="group ${cls}"><div class="grouphead"><h3>${title}</h3>${extra}</div>${content}</section>`
export const info=(message,kind='note')=>`<div class="msg ${kind}">${icon(kind==='warn'?'warning':kind==='ok'?'valid':'info',15)}<span>${escape(message)}</span></div>`
export const pair=(k,v)=>`<div class="pair"><span>${k}</span><strong>${escape(v)}</strong></div>`
export const row=(...items)=>`<div class="row actions">${items.join('')}</div>`
export function formatBytes(n){
  if(!Number.isFinite(n))return '超出可计算范围'
  return n>=1073741824?fmt(n/1073741824,2)+' GiB':n>=1048576?fmt(n/1048576,1)+' MiB':fmt(n/1024,1)+' KiB'
}
export function estimates(s){
  let images=0,space=0
  for(const c of s.cameras){
    const n=s.frames-c.drop.length
    space+=n*c.width*c.height;images+=n
  }
  return {images,space}
}
export const cameraTag=i=>'C'+String(i+1).padStart(2,'0')
export const order=n=>Number(n).toLocaleString('en-US')
export const cameraColors=['#2354ce','#078278','#b9651f','#704ec3','#448214','#af285f']
