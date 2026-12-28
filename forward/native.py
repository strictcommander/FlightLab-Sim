"""三角网格成像库的边界检查与内存管理。"""
import ctypes as ct
from functools import lru_cache
from itertools import product
import math
import os
from pathlib import Path
import threading
import weakref

import numpy as np


@lru_cache(maxsize=1)
def library():
    name = "raycore.dll" if os.name == "nt" else "raycore.so"
    dll = ct.CDLL(str(Path(__file__).resolve().with_name(name)))
    addr, number = ct.c_void_p, ct.c_int
    dll.fl_version.argtypes = []
    dll.fl_version.restype = number
    if dll.fl_version() != 2:
        raise RuntimeError("成像库接口版本不同")
    dll.fl_message.argtypes = []
    dll.fl_message.restype = ct.c_char_p
    dll.fl_create.argtypes = [addr,number,addr,number,addr,addr,number]
    dll.fl_create.restype = addr
    dll.fl_delete.argtypes = [addr]
    dll.fl_delete.restype = None
    dll.fl_frame.argtypes = [addr]*8
    dll.fl_frame.restype = number
    dll.fl_occlusion.argtypes = [addr,addr,addr]
    dll.fl_occlusion.restype = None
    return dll


def roi(box, origin, axes, camera):
    """从包围盒的透视极值和畸变项的绝对上界得到保守像素范围。"""
    w,h = camera.width,camera.height
    p = (box-origin) @ axes.T
    if np.max(p[:,2]) <= 0:
        return (0,0,0,0)
    if np.min(p[:,2]) <= 0:
        return (0,0,w,h)
    uv = p[:,:2]/p[:,2,None]
    x,y = np.max(np.abs(uv),axis=0)
    fx,fy,cx,cy,k1,k2,p1,p2,k3 = camera.lens
    r = x*x+y*y
    a = r*(abs(k1)+r*(abs(k2)+r*abs(k3)))
    dx = a*x+2*abs(p1)*x*y+abs(p2)*(r+2*x*x)
    dy = a*y+2*abs(p2)*x*y+abs(p1)*(r+2*y*y)
    u0,v0 = (uv.min(axis=0)-[dx,dy])*[fx,fy]+[cx,cy]
    u1,v1 = (uv.max(axis=0)+[dx,dy])*[fx,fy]+[cx,cy]
    return (max(0,min(w,math.floor(u0-.5))), max(0,min(h,math.floor(v0-.5))),
            min(w,max(0,math.ceil(u1+.5))), min(h,max(0,math.ceil(v1+.5))))


def buffer(x, shape, dtype=np.float64):
    if x.dtype != dtype or x.shape != shape or not x.flags.c_contiguous or not x.flags.aligned:
        raise ValueError("成像库数组类型、形状或内存布局不符")
    return x.ctypes.data


class Geometry:
    def __init__(self,vertices,faces,anchors,marks):
        self.dll = library()
        n = len(anchors)
        self.count = n
        self.box = np.array(list(product(*zip(vertices.min(axis=0),vertices.max(axis=0)))))
        self.lock = threading.RLock()
        self.handle = self.dll.fl_create(buffer(vertices,(len(vertices),3)),len(vertices),
                                         buffer(faces,(len(faces),3),np.int32),len(faces),
                                         buffer(anchors,(n,),np.int32),buffer(marks,(n,6)),n)
        if not self.handle:
            raise ValueError(self.dll.fl_message().decode("utf8"))
        self.release = weakref.finalize(self,self.dll.fl_delete,self.handle)

    def close(self):
        with self.lock:
            self.release()
            self.handle = None

    def trace(self, image, stats, camera, imaging, p, rotation, weight):
        origin = (camera.eye-p) @ rotation
        axes = camera.R @ rotation
        tr = np.r_[origin,axes.ravel()]
        photo = np.zeros(20)
        photo[:3] = imaging.light@rotation
        photo[3:7] = imaging.ambient,imaging.body,weight,imaging.background
        lamp = imaging.lamp
        if lamp and lamp.enabled:
            # 圆灯固定在世界系。四个等权位置匹配灯面一阶和二阶面积矩。
            n = imaging.light
            u = np.cross(n,np.eye(3)[np.argmin(np.abs(n))])
            u /= np.linalg.norm(u)
            v = np.cross(n,u)
            photo[7] = 4 if lamp.radius else 1
            photo[8:11] = (lamp.target+n*lamp.distance-p)@rotation
            photo[11:14] = (u*(lamp.radius/math.sqrt(2)))@rotation
            photo[14:17] = (v*(lamp.radius/math.sqrt(2)))@rotation
            photo[17:] = lamp.distance**2,lamp.roughness**4,lamp.strength
            if not np.isfinite(photo).all():
                raise ValueError("灯光变换超出数值范围")
        w,h = camera.width,camera.height
        area = np.array([w,h,*roi(self.box,origin,axes,camera),imaging.supersample],np.int32)
        bg = camera.background
        background = None if bg is None else buffer(bg,(h,w),np.uint8)
        with self.lock:
            if self.handle is None:
                raise RuntimeError("网格已经释放")
            if not image.flags.writeable or not stats.flags.writeable:
                raise ValueError("成像目标只读")
            code = self.dll.fl_frame(self.handle,buffer(tr,(12,)),buffer(camera.lens,(9,)),buffer(photo,(20,)),
                                     buffer(area,(7,),np.int32),buffer(image,(h,w),np.float32),background,
                                     buffer(stats,(self.count,3)))
            if code:
                raise ArithmeticError(self.dll.fl_message().decode("utf8"))

    def occluded(self, origin):
        with self.lock:
            if self.handle is None:
                raise RuntimeError("网格已经释放")
            result = np.empty(self.count,np.uint8)
            self.dll.fl_occlusion(self.handle,buffer(origin,(3,)),buffer(result,(self.count,),np.uint8))
        return result.astype(bool)
