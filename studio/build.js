// 离线构建。只允许向尚不存在的界面目录写入，模型不进入源码仓库。
import fs from 'node:fs'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import {createRequire} from 'node:module'
const src=path.dirname(fileURLToPath(import.meta.url))
const [target,modules=path.join(src,'node_modules'),demo,primary]=process.argv.slice(2)
if(!target)throw Error('用法 node build.js 新界面目录 [依赖目录 [本机示例工程]]')
const packages=path.resolve(modules)
const esbuild=createRequire(import.meta.url)(path.join(packages,'esbuild'))
const copy=(source,dest)=>fs.copyFileSync(source,dest,fs.constants.COPYFILE_EXCL)
const info=JSON.parse(fs.readFileSync(path.join(src,'package.json'),'utf8'))
for(const [name,version] of Object.entries({...info.dependencies,...info.devDependencies})){
  const actual=JSON.parse(fs.readFileSync(path.join(packages,name,'package.json'),'utf8')).version
  if(actual!==version)throw Error(name+' 需要版本 '+version+'，已找到 '+actual)
}
if(primary&&(!demo||!/^[-_ .\p{L}\p{N}]+\.fls$/iu.test(path.basename(primary))||path.basename(primary).toLowerCase()==='demo.fls'))
  throw Error('主示例需要同时提供原示例，文件名请使用文字、数字、空格、横线或下划线。')
for(const item of [demo,primary].filter(Boolean)){
  const fd=fs.openSync(item,'r')
  try{
    const head=Buffer.alloc(4)
    if(fs.readSync(fd,head,0,4,0)!==4||head.toString('ascii')!=='FLS1')throw Error('本地示例须为 FLS 工程')
  }finally{fs.closeSync(fd)}
}
const out=path.resolve(target)
fs.mkdirSync(out)
fs.mkdirSync(path.join(out,'draco'))
esbuild.buildSync({entryPoints:[path.join(src,'main.js')],bundle:true,platform:'browser',target:['chrome120'],
  format:'iife',minify:true,outfile:path.join(out,'studio.js'),nodePaths:[packages],legalComments:'inline'})
let page=fs.readFileSync(path.join(src,'index.html'),'utf8')
if(primary){
  const name=path.basename(primary)
  page=page.replace('data-example="yes"','data-example="yes" data-primary="'+name+'"')
  copy(primary,path.join(out,name))
}
if(!page.includes('data-example="yes"'))throw Error('入口缺少示例配置')
fs.writeFileSync(path.join(out,'index.html'),demo?page:page.replace('data-example="yes"','data-example="no"'),{flag:'wx'})
copy(path.join(src,'studio.css'),path.join(out,'studio.css'))
for(const file of ['draco_decoder.wasm','draco_wasm_wrapper.js'])
  copy(path.join(packages,'three/examples/jsm/libs/draco/gltf',file),path.join(out,'draco',file))
if(demo)copy(demo,path.join(out,'demo.fls'))
