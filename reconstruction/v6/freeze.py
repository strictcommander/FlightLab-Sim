"""先冻结训练相机、刚体解和评估分区，然后才可运行留机留时测量。"""
import os
import sys
from pathlib import Path
import numpy as np
from clips import manifest,write_json


def lock_model(path,out):
    meta=manifest()
    last=meta['blind']
    with np.load(path,allow_pickle=False) as f:
        dataset=dict(f)
    rows=dataset['rows']
    ts=dataset['times']
    if len(dataset["R"])!=len(meta["streams"]) or last!=len(meta["streams"])-1:
        raise ValueError('背景相机数或留出机位定义不符')
    if (not set(ts.tolist()).issubset(meta['train']) or set(rows[:,0])!=set(ts)
            or not set(rows[:,1]).issubset(range(last))):
        raise ValueError('求解表含非训练时刻、留出机位或未定位观测')
    if not all(np.isfinite(dataset[k]).all() for k in ("K","dist","R","t","xyz","pos","rot")):
        raise ValueError('存在不可用的数值')
    with (out/'model.npz').open('xb') as fp:
        np.savez(fp,**dataset)
    write_json(out/'lock.json',dict(stages=['background','train','evaluation','four_view'],
               train_times=len(meta['train']),held_times=len(meta['test']),blind=last,
               solved=len(dataset['times']),rows=len(dataset['rows']),points=len(dataset['xyz']),
               scale='relative',pose_landmark_condition='id % 3 != 0',evaluation_landmark_condition='id % 3 == 0',
               outlines_per_group=24,calibration='joint static background for all cameras, motion only from training cameras',
               masks='rigid measurements, motion and background, unknown areas retained',
               held_time_pose='direct measurements only, no interpolation'))
    print('已封存',len(dataset['rows']),'个图像测量',len(dataset['times']),'个姿态')


if __name__=='__main__':
    lock_model(*sys.argv[1:],Path(os.environ.get('OUTPUT','/out')))
