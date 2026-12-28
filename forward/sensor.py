"""独立相机的固定布景、镜头衰减和像素采样。"""
from dataclasses import replace

import cv2
import numpy as np


def _cloth(cam, level, seed):
    # 每个机位使用固定的二维漫反射背景。纹理只用于成像，不提供可三角化的场地基准。
    h, w = cam.height, cam.width
    rng = np.random.default_rng(np.random.SeedSequence([seed, *cam.name.encode("ascii")], spawn_key=(2,)))
    x = (np.arange(w, dtype=np.float32)[None, :]+.5)/w
    y = (np.arange(h, dtype=np.float32)[:, None]+.5)/h

    def texture(nx, ny):
        lattice = rng.standard_normal((ny,nx),dtype=np.float32)
        return cv2.resize(lattice,(w,h),interpolation=cv2.INTER_CUBIC)

    height = .95 + .10*texture(5,4) + .045*texture(11,7) + .018*texture(27,19)
    # 以不均匀的褶皱法线近似从一侧照向背景布形成的明暗对。
    warp = .011*texture(6,5) + .003*texture(18,12)
    for i in range(9):
        x0 = (i+rng.uniform(.1,.9))/9
        width = rng.uniform(.005,.018)
        slope = rng.uniform(-.26,.26)
        center = rng.uniform(0,1)
        z = (x-x0 + warp + (y-center)*slope)/width
        height += rng.uniform(.09,.22)*z*np.exp(-.5*z*z-8*(y-center)**2)
    height += .008*texture(max(1,w//4),max(1,h//4))
    return np.rint(np.clip(height*level,0,255)).astype(np.uint8)


def prepare(cam, light, seed):
    if light.backdrop:
        if cam.background is not None:
            raise ValueError("不能同时指定背景图和实验布景")
        cam = replace(cam,background=_cloth(cam, light.background, seed))
    gain = None
    if light.falloff:
        # 主点处增益为一，最远像素的亮度降低指定比例。固定图样不会逐帧闪烁。
        fx,fy,cx,cy = cam.lens[:4]
        dx = (np.arange(cam.width,dtype=np.float64)-cx)/fx
        dy = (np.arange(cam.height,dtype=np.float64)-cy)/fy
        r2 = dx[None,:]**2 + dy[:,None]**2
        far = r2.max()
        if not np.isfinite(far):
            raise ValueError("相机成像范围超出暗角模型数值范围")
        if far > 0:
            r2 /= far
        gain = ((1+(1/np.sqrt(1-light.falloff)-1)*r2)**-2).astype(np.float32)
    return cam, gain


def readout(view, params, shading, key):
    """输入为曝光平均后的浮点灰度，输出为量化到 8 位的原片。"""
    if params.blur > 0:
        cv2.GaussianBlur(view,(0,0),params.blur,dst=view,borderType=cv2.BORDER_REFLECT_101)
    if params.falloff:
        view *= shading
    if params.shot_noise > 0:
        # 用灰度 128 处的标准差指定增益。光电子计数服从泊松分布，读出噪声独立。
        photons = np.random.Generator(np.random.PCG64(np.random.SeedSequence(key,spawn_key=(1,))))
        gain = 128/(params.shot_noise**2)
        np.maximum(view, 0, out=view)
        view[:] = photons.poisson(view*gain)/gain
    if params.noise > 0:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))
        view += params.noise*rng.standard_normal(view.shape,dtype=np.float32)
    np.clip(view,0.,255.,out=view)
    np.rint(view,out=view)
    return view.astype(np.uint8)
