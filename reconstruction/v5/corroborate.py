"""独立多视图深度与包络的交叉检验，不修改任何原始网格或点坐标。"""
from pathlib import Path
import os
import sys
import numpy as np
from fusion import read_views
from stereo_depth import measure,training_sigma


def corroborate(path,views_root,geometry,out):
    views=read_views(views_root)
    with np.load(path,allow_pickle=False) as m:
        sig=training_sigma(m['residual'])
    for v in views:
        v['reprojection_sigma_px']=sig
    geometry=Path(geometry)
    report=measure(views,geometry/'mesh.npz',geometry/'surface_evidence.npz',out)
    with np.load(out/'stereo_depth.npz',allow_pickle=False) as d:
        keep=d['valid']
        points=d['xyz'][keep]
        uncertainty=d['sigma'][keep]
        ids=np.flatnonzero(keep)
        ncc=d['min_ncc'][keep]
    with (out/'depth_points.ply').open('xb') as fp:
        fp.write(('ply\nformat binary_little_endian 1.0\n'
                  f'element vertex {len(points)}\nproperty double x\nproperty double y\nproperty double z\n'
                  'property double conditional_sigma\nproperty double min_ncc\nproperty int vertex_id\nend_header\n').encode('ascii'))
        rows=np.empty(len(points),dtype=[('xyz','<f8',(3,)),('sigma','<f8'),('ncc','<f8'),('id','<i4')])
        rows['xyz'],rows['sigma'],rows['ncc'],rows['id']=points,uncertainty,ncc,ids
        fp.write(rows.tobytes())
    print('独立纹理深度',report['valid'],'/',report['vertices'],'跨机',report['multiple_physical_cameras'],'条件误差',report['sigma_p05_median_p95'])


if __name__=='__main__':
    corroborate(*sys.argv[1:],Path(os.environ.get('OUTPUT','/out')))
