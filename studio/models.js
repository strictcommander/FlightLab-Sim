// 模型只提供局部几何。纹理、外部程序与导入动画不进入成像真值。
import {LoadingManager,Vector3,Mesh,Matrix4} from 'three'
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js'
import {DRACOLoader} from 'three/examples/jsm/loaders/DRACOLoader.js'
import {STLLoader} from 'three/examples/jsm/loaders/STLLoader.js'
import {PLYLoader} from 'three/examples/jsm/loaders/PLYLoader.js'
import {OBJLoader} from 'three/examples/jsm/loaders/OBJLoader.js'
import {MeshoptSimplifier,MeshoptDecoder} from 'meshoptimizer'
import {bounds,checkMesh,need} from './project.js'

const draco=new DRACOLoader().setDecoderPath('./draco/').setWorkerLimit(2)
export const MODEL_TYPES=['glb','gltf','stl','obj','ply']
export const suffix=name=>name.toLowerCase().split('.').at(-1)
function filesManager(files){
  const lookup=new Map(),urls=[]
  for(const f of files){
    need(!lookup.has(f.name),'存在重复文件名，请分开导入')
    lookup.set(f.name,f)
  }
  const mgr=new LoadingManager()
  mgr.setURLModifier(url=>{
    if(url.startsWith('data:')||url.startsWith('blob:'))return url
    const name=decodeURIComponent(url.split('/').at(-1))
    need(lookup.has(name),'模型引用了 '+name+'，请同时选择它及主文件。只读取你指定的本地文件。')
    const local=URL.createObjectURL(lookup.get(name));urls.push(local);return local
  })
  return {mgr,done:()=>urls.forEach(u=>URL.revokeObjectURL(u))}
}
function meshInstances(root){
  const list=[]
  root.updateMatrixWorld(true)
  root.traverseVisible(node=>{
    if(!node.isMesh)return
    need(!node.isSkinnedMesh,'骨骼网格请先烘焙为静态三角网')
    need(!node.morphTargetInfluences?.some(x=>x!==0),'请先固定形变并烘焙网格')
    if(node.isInstancedMesh){
      for(let i=0;i<node.count;i++){
        const mat=new Matrix4()
        node.getMatrixAt(i,mat)
        list.push({g:node.geometry,w:mat.premultiply(node.matrixWorld)})
      }
    }else list.push({g:node.geometry,w:node.matrixWorld})
  })
  need(list.length,'没有可见的三角网格，请检查文件格式和模型可见性')
  return list
}
const freeUI=()=>new Promise(r=>setTimeout(r,0))
async function bake(list,onProgress){
  let n=0,f=0
  for(const {g} of list){
    const p=g.getAttribute('position')
    need(p?.itemSize===3,'缺少三维顶点')
    const length=g.index?.count??p.count
    need(length%3===0,'索引不能组成三角面')
    n+=p.count;f+=length/3
  }
  need(n<=12000000&&f<=4000000,'模型太大，请先在建模软件中将面数控制在 400 万以内')
  const xyz=new Float64Array(n*3),idx=new Uint32Array(f*3),unique=new Map()
  const u=new Vector3(),a=new Vector3(),b=a.clone(),c=a.clone()
  // 保存焊接顶点的原始坐标索引。减面生成的新三角形也按原节点坐标判定是否共线。
  const localIndex=new Uint32Array(n),nodeIndex=new Uint32Array(n)
  const attributes=list.map(({g})=>g.getAttribute('position'))
  let nv=0,k=0,empty=0,read=0
  for(const [node,{g,w}] of list.entries()){
    const det=w.determinant()
    need(Number.isFinite(det)&&det!==0,'模型节点变换不可逆')
    const reversed=det<0,attribute=g.getAttribute('position')
    const vert=new Uint32Array(attribute.count)
    for(let i=0;i<attribute.count;i++){
      u.fromBufferAttribute(attribute,i).applyMatrix4(w)
      need(Number.isFinite(u.x+u.y+u.z),'顶点中有无效数值')
      const key=u.x+','+u.y+','+u.z
      let vi=unique.get(key)
      if(vi===undefined){vi=nv++;unique.set(key,vi);u.toArray(xyz,vi*3);localIndex[vi]=i;nodeIndex[vi]=node}
      vert[i]=vi
      if((++read&131071)===0){onProgress('对齐顶点 '+Math.round(read/n*100)+'%');await freeUI()}
    }
    const index=g.index?.array,length=index?.length??vert.length
    for(let i=0;i<length;i+=3){
      const x=vert[index?index[i]:i],y=vert[index?index[i+1]:i+1],z=vert[index?index[i+2]:i+2]
      need(x!==undefined&&y!==undefined&&z!==undefined,'模型索引越界')
      // 非奇异仿射变换不能使共线的原始顶点产生面积。在矩阵乘法舍入前验原始面。
      a.fromBufferAttribute(attribute,index?index[i]:i)
      b.fromBufferAttribute(attribute,index?index[i+1]:i+1)
      c.fromBufferAttribute(attribute,index?index[i+2]:i+2)
      if(b.sub(a).cross(c.sub(a)).lengthSq()===0){empty++;continue}
      a.fromArray(xyz,x*3);b.fromArray(xyz,y*3);c.fromArray(xyz,z*3)
      if(b.sub(a).cross(c.sub(a)).lengthSq()===0){empty++;continue}
      idx[k++]=x;idx[k++]=reversed?z:y;idx[k++]=reversed?y:z
    }
  }
  unique.clear()
  need(k>0,'所有三角面均无面积')
  const pos=xyz.slice(0,nv*3)
  return {pos,idx:idx.slice(0,k),bb:bounds(pos),original:f,empty,welded:n-nv,
    origin:{attributes,localIndex:localIndex.slice(0,nv),nodeIndex:nodeIndex.slice(0,nv)}}
}
export async function importModel(files,onProgress){
  const items=Array.from(files),main=items.filter(f=>MODEL_TYPES.includes(suffix(f.name)))
  need(main.length===1,'请选择一个 GLB、glTF、OBJ、STL 或 PLY 模型')
  const file=main[0],ext=suffix(file.name)
  need(file.size>0&&file.size<=512*1024*1024,'文件为空或超过 512 MB')
  onProgress('正在读取 '+file.name)
  const data=await file.arrayBuffer()
  const {mgr,done}=filesManager(items)
  let obj
  try{
    if(ext==='obj')obj=new OBJLoader(mgr).parse(new TextDecoder().decode(data))
    else if(ext==='stl')obj=new Mesh(new STLLoader(mgr).parse(data))
    else if(ext==='ply'){
      const g=new PLYLoader(mgr).parse(data)
      need(g.index,'PLY 文件只有点云，请提供带面的模型')
      obj=new Mesh(g)
    }else{
      const gltf=await new GLTFLoader(mgr).setDRACOLoader(draco).setMeshoptDecoder(MeshoptDecoder).parseAsync(data,'')
      obj=gltf.scene
    }
    const m=await bake(meshInstances(obj),onProgress)
    return {name:file.name,mesh:m}
  }finally{
    done()
    obj?.traverse(x=>{if(x.isMesh){x.geometry.dispose();for(const m of [x.material].flat())m?.dispose()}})
  }
}
export async function optimize(mesh,faces){
  const raw=mesh.idx.length/3
  if(!faces||faces>=raw)return {...mesh,reduced:false}
  need(Number.isInteger(faces)&&faces>=4,'目标面数须为不小于 4 的整数')
  await MeshoptSimplifier.ready
  const {pos,idx,bb}=mesh
  const local=new Float32Array(pos.length)
  for(let i=0;i<pos.length;i++)local[i]=pos[i]-bb.center[i%3]
  const [out,error]=MeshoptSimplifier.simplify(idx,local,3,faces*3,0.00055)
  const [remap,n]=MeshoptSimplifier.compactMesh(out),xyz=new Float64Array(n*3)
  const before=new Uint32Array(n)
  for(let i=0;i<remap.length;i++)if(remap[i]!==4294967295){
    xyz.set(pos.subarray(i*3,i*3+3),remap[i]*3);before[remap[i]]=i
  }
  // 边折叠可能把原来有面积的面变成严格共线的三点。只计入有面积的三角面。
  const a=new Vector3(),b=a.clone(),c=a.clone()
  let used=0
  for(let i=0;i<out.length;i+=3){
    const {attributes,localIndex,nodeIndex}=mesh.origin
    const x=before[out[i]],y=before[out[i+1]],z=before[out[i+2]]
    if(nodeIndex[x]===nodeIndex[y]&&nodeIndex[y]===nodeIndex[z]){
      const attrib=attributes[nodeIndex[x]]
      a.fromBufferAttribute(attrib,localIndex[x])
      b.fromBufferAttribute(attrib,localIndex[y])
      c.fromBufferAttribute(attrib,localIndex[z])
      if(b.sub(a).cross(c.sub(a)).lengthSq()===0)continue
    }
    a.fromArray(xyz,out[i]*3);b.fromArray(xyz,out[i+1]*3);c.fromArray(xyz,out[i+2]*3)
    if(b.sub(a).cross(c.sub(a)).lengthSq()===0)continue
    out[used++]=out[i];out[used++]=out[i+1];out[used++]=out[i+2]
  }
  return checkMesh({pos:xyz,idx:out.slice(0,used),bb:bounds(xyz),reduced:true,error,original:raw,collapsed:(out.length-used)/3})
}
