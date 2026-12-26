"""按既定分区提取所有暗点，不以数量和布局筛除观测。"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from clips import image, manifest, workers, write_json
from keypoints import atomic_png, backgrounds, tasks
from observations import detect_detail


def run(bgdir,out,phase,stride=1,seq=None):
    m=manifest()
    work=tasks(m,phase,stride) if seq is None else list(seq)
    bg=backgrounds(bgdir,range(max(c for c,i in work)+1))
    start=time.monotonic()

    def one(job):
        c,i=job
        gray=image(c,i,m)
        mask,sp=detect_detail(gray,*bg[c])
        stem=f'{c}_{i}'
        with (out/f'{stem}.npz').open('xb') as fp:
            np.savez(fp,spots=sp)
        atomic_png(out/f'{stem}.png',mask)
        counts=cv2.calcHist([mask],[0],None,[256],[0,256]).ravel()
        return [c,i,len(sp),int(counts[255]),int(counts[127])]

    rows=[]
    with ThreadPoolExecutor(max_workers=workers()) as ex:
        for entry in ex.map(one,work):
            rows.append(entry)
            if len(rows)%30==0 or len(rows)==len(work):
                print('已提取',len(rows),'/',len(work),'耗时',round(time.monotonic()-start,1),flush=True)
    for c in sorted(set(row[0] for row in rows)):
        a=np.array([row[2:] for row in rows if row[0]==c])
        print('相机',c,'候选和掩码面积分位数',np.percentile(a,[0,25,50,75,100],axis=0).astype(int).tolist())
    write_json(out/'detections.json',dict(phase=phase,stride=stride,records=rows,elapsed_s=time.monotonic()-start))


def read(path,c,i):
    with np.load(Path(path)/f'{c}_{i}.npz',allow_pickle=False) as d:
        return d['spots']


if __name__=='__main__':
    run(sys.argv[1],Path(os.environ.get('OUTPUT','/out')),os.environ['PHASE'],int(sys.argv[2]))
