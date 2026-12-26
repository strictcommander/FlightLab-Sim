"""先冻结训练相机、刚体解和评估分区，然后才可运行留机留时测量。"""
import os
import sys
from pathlib import Path
import numpy as np
from clips import manifest,write_json
from movrig import cameras


def lock_model(path,updated,out):
    meta=manifest()
    last=meta['blind']
    with np.load(path,allow_pickle=False) as f:
        dataset=dict(f)
    r=cameras(updated)
    if not set(dataset['times'].tolist()).issubset(meta['train']) or np.any(dataset['rows'][:,1]>=last):
        raise ValueError('求解表含留出观测')
    for name,a in r.items():
        if not np.array_equal(a[:last],dataset[name][:last]):
            raise ValueError('静态定位修改了训练相机')
        dataset[name]=a
    with (out/'model.npz').open('xb') as fp:
        np.savez(fp,**dataset)
    write_json(out/'lock.json',dict(stages=['background','train','evaluation','four_view'],
               train_times=len(meta['train']),held_times=len(meta['test']),blind=last,
               solved=len(dataset['times']),rows=len(dataset['rows']),points=len(dataset['xyz']),
               scale='relative',pose_landmark_condition='id % 3 != 0',evaluation_landmark_condition='id % 3 == 0',
               outlines_per_group=24,calibration='static images only for the last camera',
               masks='rigid measurements, motion and background, unknown areas retained',
               held_time_pose='direct measurements only, no interpolation'))
    print('已封存',len(dataset['rows']),'个图像测量',len(dataset['times']),'个姿态')


if __name__=='__main__':
    lock_model(*sys.argv[1:],Path(os.environ.get('OUTPUT','/out')))
