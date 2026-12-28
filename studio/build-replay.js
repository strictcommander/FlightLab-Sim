// 只把用户选择的工程和本地代码装入网页，视频保留为独立的本地文件。
import fs from 'node:fs'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import {createRequire} from 'node:module'
const src=path.dirname(fileURLToPath(import.meta.url))
const [fls,config,dest,modules=path.join(src,'node_modules')]=process.argv.slice(2)
if(!dest)throw Error('用法 node build-replay.js 工程.fls 页面配置.json 输出.html [依赖目录]')
const read=file=>fs.readFileSync(path.join(src,file),'utf8')
const esbuild=createRequire(import.meta.url)(path.resolve(modules,'esbuild'))
const data=fs.readFileSync(fls)
if(data.toString('ascii',0,4)!=='FLS1')throw Error('需要飞行工坊工程')
const p=JSON.parse(data.toString('utf8',16,16+data.readUInt32LE(4)))
const s=p.scene
if(p.schema!=='flightlab.studio/1'||s.frames<2||s.fps<1||s.cameras.length!==4||
    s.cameras.some(c=>(c.fps??s.fps)!==s.fps||c.drop.length||c.offset||
      c.exposure!==s.cameras[0].exposure||!Number.isFinite(c.exposure)||c.exposure<0)||
    s.markers.some(m=>m.style!=='black'))
  throw Error('当前回放用于四机同步、无丢帧、曝光时长一致的纯黑点工程。')
const settings=JSON.parse(fs.readFileSync(config,'utf8'))
if(settings.compare){
  const {directory,rows}=settings.compare
  if(typeof directory!=='string'||!/^[\p{L}\p{N}_ -]+(?:\/[\p{L}\p{N}_ -]+)*$/u.test(directory)||
     !Array.isArray(rows)||!rows.length)throw Error('光影对照需要独立的样帧目录和清单')
  for(const row of rows){
    const c=s.cameras.find(c=>c.id===row.cam)
    if(!c||typeof row.code!=='string'||!/^[A-Za-z0-9_-]+$/.test(row.code)||!Number.isInteger(row.frame)||
       row.frame<0||row.frame>=s.frames||typeof row.label!=='string'||!row.label.trim()||
       !Array.isArray(row.region)||row.region.length!==4||!row.region.every(Number.isInteger))
      throw Error('光影对照的机位、帧号、标识和区域必须有效')
    const [x,y,X,Y]=row.region
    if(x<0||y<0||X<=x||Y<=y||X>c.width||Y>c.height)throw Error('光影对照超出原图')
    for(const suffix of ['','_0_0','_1_0','_0_1','_1_1']){
      const name=path.resolve(path.dirname(dest),directory,row.code+suffix+'.png')
      if(!fs.statSync(name).isFile())throw Error('光影样帧缺失 '+name)
    }
  }
}
// 每帧四个机位依次提供归一化的机体原点投影和实际可见点数。
const valid=c=>Array.isArray(c)&&c.length===3&&c.every(Number.isFinite)&&Number.isInteger(c[2])&&c[2]>=0&&c[2]<=s.markers.length
if(!Array.isArray(settings.monitor)||settings.monitor.length!==s.frames||
   !settings.monitor.every(a=>Array.isArray(a)&&a.length===4&&a.every(valid)))throw Error('相机投影和可见性记录不完整')
for(const key of ['description','back','edit','file','csv','points','source','video']){
  const value=settings[key]
  if(typeof value!=='string'||!value.trim())throw Error('配置缺少 '+key)
  if(key==='description')continue
  if(key==='source'){
    if(new URL(value).protocol!=='https:')throw Error('模型来源需为 HTTPS')
  }else if(/^[\s/\\]|[:\\]/.test(value))throw Error('资源必须是本机相对路径')
}
const js=esbuild.buildSync({entryPoints:[path.join(src,'flight-page.js')],bundle:true,platform:'browser',
    target:['chrome120'],format:'iife',write:false,minify:true,nodePaths:[path.resolve(modules)],
    legalComments:'inline'}).outputFiles[0].text
const html=read('flight-page.html').replace('/* 样式 */',()=>read('flight-page.css'))
  .replace('id="settings">{}',()=>'id="settings">'+JSON.stringify(settings).replaceAll('<','\\u003c'))
  .replace('id="data">',()=>'id="data">'+data.toString('base64'))
  .replace('/* 回放 */',()=>js.replace(/<\/script/gi,'<\\/script'))
fs.writeFileSync(dest,html,{flag:'wx'})
