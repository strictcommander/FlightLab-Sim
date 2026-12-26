"""将隔离影像转为逐帧、无身份的观测。提取时不可读取任何训练点表或姿态。"""
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from clips import manifest, image, workers, write_json
from keypoints import feature, backgrounds
from observations import detect_detail


def remaining(bgdir,out):
    m=manifest()
    train=set(m['train'])
    if os.environ['PHASE']=='train':
        jobs=[(c,i) for i in m['train'] for c in range(m['blind'])]
    elif os.environ['PHASE']=='reserved':
        jobs=[(c,i) for i in range(len(m['frames'])) for c in range(len(m['streams']))
              if c==m['blind'] or i not in train]
    else:
        raise ValueError('提取分区不合法')
    bg=backgrounds(bgdir, sorted({c for c,i in jobs}))
    (out/'texture').mkdir()
    (out/'dark').mkdir()
    start=time.monotonic()
    def one(pair):
        c,i=pair
        g=image(c,i,m)
        _,spots=detect_detail(g,*bg[c])
        key,desc,_=feature(g,*bg[c])
        name=f'{c}_{i}.npz'
        with (out/'dark'/name).open('xb') as fp:
            np.savez(fp,spots=spots)
        with (out/'texture'/name).open('xb') as fp:
            np.savez(fp,key=key,desc=desc)
    with ThreadPoolExecutor(max_workers=workers()) as pool:
        for k,_ in enumerate(pool.map(one,jobs)):
            if (k+1)%80==0 or k+1==len(jobs):
                print('隔离原片单帧观测',k+1,len(jobs),round(time.monotonic()-start,2),flush=True)
    write_json(out/'partition.json',dict(images=len(jobs),source='raw',anonymous=True,seconds=time.monotonic()-start))


def organize(out,tex,dark,remaining_dir):
    # 按预先冻结的分区表建只读引用，不复制影像，不把验证指标或训练答案带入四机求解。
    m=manifest()
    train=set(m['train'])
    for kind,train_dir in [('texture',tex),('dark',dark)]:
        folder=out/kind
        folder.mkdir()
        for i in range(len(m['frames'])):
            for c in range(len(m['streams'])):
                name=f'{c}_{i}.npz'
                src=(Path(train_dir) if c!=m['blind'] and i in train else Path(remaining_dir)/kind)/name
                if not src.is_file() or src.is_symlink():
                    raise FileNotFoundError(src)
                (folder/name).symlink_to(src.absolute())
    print('合并匿名观测索引',len(m['frames'])*len(m['streams']))


if __name__=='__main__':
    out=Path(os.environ.get('OUTPUT','/out'))
    if os.environ['PHASE']=='reserved':
        if Path('/train').exists() or Path('/eval').exists():
            raise RuntimeError('匿名观测提取进程不允许挂载答案')
        remaining(sys.argv[1],out)
    elif os.environ['PHASE']=='train':
        remaining(sys.argv[1],out)
    elif os.environ['PHASE']=='full':
        organize(out,*sys.argv[1:])
    else:
        raise ValueError('运行分区错误')
