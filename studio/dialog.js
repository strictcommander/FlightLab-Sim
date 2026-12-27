import {$,$$,icon,escape,button as btn} from './widgets.js'

let previous=null,timer,lock=false
export const modal=$('#modal')
export function say(message,danger=false){
  const toast=$('#toast')
  toast.hidden=false
  toast.classList.toggle('trouble',danger)
  toast.innerHTML=icon(danger?'warning':'valid')+'<span>'+escape(message)+'</span>'
  clearTimeout(timer);timer=setTimeout(()=>{toast.hidden=true},danger?8500:3000)
}
export function problem(e){
  const msg=e instanceof Error?e.message:String(e)
  if(modal.open){
    let root=$('#dialogError')
    if(!root){root=document.createElement('div');root.id='dialogError';$('#dialogFoot').before(root)}
    root.textContent=msg
  }else say(msg,true)
}
export function guarded(fn){
  return (...args)=>{
    try{const value=fn(...args);if(value?.catch)value.catch(problem);return value}
    catch(e){problem(e)}
  }
}
export const close=()=>modal.close()
export function dialog(title,body,foot,kind=''){
  $('#dialogError')?.remove()
  modal.className=kind
  $('.dialogtitle h2').textContent=title
  $('#dialogBody').innerHTML=body
  $('#dialogFoot').innerHTML=foot
  if(!modal.open){previous=document.activeElement;modal.showModal()}
  $('#dialogBody').scrollTop=0
  const target=$('[autofocus]',modal)
  if(target){target.focus();target.select?.()}
}
export const cancel=()=>btn('close','取消',null,'line')
export function confirm(title,body,action,label){
  dialog(title,body,cancel()+btn(action,label,null,'primary'))
}
modal.addEventListener('close',()=>{
  if(!modal.open){
    $('#dialogBody').replaceChildren();$('#dialogFoot').replaceChildren()
    $('#dialogError')?.remove()
    if(previous&&previous.isConnected)previous.focus({preventScroll:true})
  }
})
export function loading(message){$('#busyText').textContent=message}
export async function work(message,func){
  if(lock)throw Error('请等待当前操作结束。')
  lock=true
  const curtain=$('#busy')
  curtain.hidden=false;loading(message)
  if(modal.open)modal.inert=true
  try{
    // 先让窗口显示操作状态，再进行同步几何计算。
    await new Promise(r=>setTimeout(r,30))
    return await func()
  }finally{lock=false;curtain.hidden=true;modal.inert=false}
}
export const occupied=()=>lock
