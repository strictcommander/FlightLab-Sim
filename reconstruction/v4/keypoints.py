"""利用原片的局部纹理建立跨时刻与跨相机约束。特征本身没有黑点身份。"""
import sys
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from clips import manifest, image, workers, write_json


def atomic_png(path, im):
    if path.exists():
        raise FileExistsError(path)
    if not cv2.imwrite(str(path), im, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise IOError(path)


def backgrounds(root, cameras):
    res = []
    for c in cameras:
        bg, sigma = (cv2.imread(str(Path(root)/f'{k}{c}.png'), 0) for k in ('bg', 'sigma'))
        if bg is None or sigma is None or bg.shape != sigma.shape:
            raise ValueError('背景统计量缺失')
        res.append((bg, sigma))
    return res


def feature(g, bg, noise):
    # 在像素中心约定下将局部特征还原到原片分辨率。候选只用于估计几何。
    h,w = g.shape
    d = max(1, round(max(h, w)/2048))
    shape = (w//d,h//d)
    f = cv2.resize(g, shape, interpolation=cv2.INTER_AREA)
    b = cv2.resize(bg, shape, interpolation=cv2.INTER_AREA)
    n = cv2.resize(noise, shape, interpolation=cv2.INTER_AREA)
    diff = cv2.absdiff(f,b)
    active = cv2.compare(diff, cv2.addWeighted(n,3.,n,0.,4), cv2.CMP_GT)
    # 在有显著变化的邻域内取尺度极值，静止背景特征留给静态标定。
    roi = cv2.dilate(active, np.ones((7,7),np.uint8))
    sift = cv2.SIFT_create(0,3,0.035,10,1.6)
    pts, desc = sift.detectAndCompute(f,roi)
    if not pts:
        return np.empty((0,5),np.float32),np.empty((0,128),np.uint8),float(active.mean()/255)
    x = np.array([[*k.pt,k.size,k.angle,k.response] for k in pts],np.float32)
    x[:,:2] = (x[:,:2]+0.5)*[w/shape[0],h/shape[1]]-0.5
    x[:,2] *= np.sqrt(w*h/np.prod(shape))
    return x,desc.astype(np.uint8),float(active.mean()/255)


def root(desc):
    a=desc.astype(np.float32)
    a/=np.maximum(1,a.sum(axis=1,keepdims=True))
    return np.sqrt(a,out=a)


def match(a,b,ratio=.8):
    if min(len(a),len(b))<2:
        return np.empty((0,2),np.int32)
    d1,d2 = root(a),root(b)
    matcher=cv2.BFMatcher()
    m1 = {x.queryIdx:x.trainIdx for x,y in matcher.knnMatch(d1,d2,k=2) if x.distance<ratio*y.distance}
    m2 = {x.queryIdx:x.trainIdx for x,y in matcher.knnMatch(d2,d1,k=2) if x.distance<ratio*y.distance}
    return np.array([(i,j) for i,j in m1.items() if m2.get(j)==i],np.int32).reshape(-1,2)


def load(rootdir,c,i):
    with np.load(Path(rootdir)/f'{c}_{i}.npz',allow_pickle=False) as d:
        return d['key'],d['desc']


def tasks(m,phase,stride):
    if phase not in ('train','eval','full'):
        raise ValueError('运行阶段未指定')
    if phase=='eval':
        return [(c,i) for c in range(4) for i in m['test'][::stride]]
    cams=range(4) if phase=='full' else range(m['blind'])
    seq=range(len(m['frames'])) if phase=='full' else m['train']
    return [(c,i) for i in seq[::stride] for c in cams]


def extract(bgdir,out,phase,stride):
    start=time.monotonic()
    m=manifest()
    todo=tasks(m,phase,stride)
    bgs=backgrounds(bgdir,range(max(c for c,_ in todo)+1))
    def one(job):
        c,i=job
        g=image(c,i,m)
        x,d,a=feature(g,*bgs[c])
        with (out/f'{c}_{i}.npz').open('xb') as fp:
            np.savez(fp,key=x,desc=d)
        return [c,i,len(x),a]
    stats=[]
    with ThreadPoolExecutor(max_workers=workers()) as pool:
        for record in pool.map(one,todo):
            stats.append(record)
            if len(stats)%60==0 or len(stats)==len(todo):
                print(len(stats),'/',len(todo),round(time.monotonic()-start,2),'s',flush=True)
    for c in range(len(bgs)):
        print('相机',c,'关键点与变化面积',np.percentile([r[2:] for r in stats if r[0]==c],[0,25,50,75,100],axis=0).round(4).tolist())
    write_json(out/'features.json',dict(records=stats,phase=phase,stride=stride,elapsed_s=time.monotonic()-start))


if __name__=='__main__':
    extract(sys.argv[1],Path(os.environ.get('OUTPUT','/out')),os.environ['PHASE'],int(sys.argv[2]))
