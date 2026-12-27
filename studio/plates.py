"""在平面印刷标靶上对相机像素反向求交。只在生成端读取镜头设定。"""
import math

import cv2
import numpy as np

from targets import COLS, ROWS, SIDES, SCHEMA, plate, pose, survey, validate_names, write_new

# 每格 150 印刷像素，编码边长 108，词典中每一小格恰为 18 个像素。
DENSITY = 150


def artwork(side):
    pattern = plate(side).generateImage(((COLS+2)*DENSITY, (ROWS+2)*DENSITY), marginSize=DENSITY)
    return np.where(pattern > 0, 234, 16).astype(np.uint8)


def uv_grid(cam, first, last, sampling):
    yy, xx = np.mgrid[first*sampling:last*sampling, :cam.width*sampling].astype(np.float64)
    xx = (xx+.5)/sampling-.5
    yy = (yy+.5)/sampling-.5
    fx, fy, cx, cy = cam.lens[:4]
    if not np.any(cam.lens[4:]):
        return np.stack(((xx-cx)/fx, (yy-cy)/fy), axis=-1)
    intrinsic = np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
    points = np.stack((xx, yy), axis=-1).reshape(-1,1,2)
    ab = cv2.undistortPointsIter(points, intrinsic, cam.lens[4:], None, None,
                                 (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1.e-8))
    # 不使用未收敛的射线。误差检查在原传感器的像素坐标内进行。
    x, y = ab.reshape(-1,2).T
    k1, k2, p1, p2, k3 = cam.lens[4:]
    r = x*x+y*y
    scale = 1.+r*(k1+r*(k2+k3*r))
    u = fx*(x*scale+2*p1*x*y+p2*(r+2*x*x))+cx
    v = fy*(y*scale+p1*(r+2*y*y)+2*p2*x*y)+cy
    err = np.max(np.hypot(u-xx.ravel(),v-yy.ravel()))
    if not math.isfinite(err) or err > 1.e-5:
        raise ValueError(f"{cam.name} 的标定板射线反畸变未收敛，最大偏差 {err:.6g} px")
    return ab.reshape((last-first)*sampling,cam.width*sampling,2)


def mapping(cam, board, square):
    basis, center = pose(board, "front")
    side = "front" if (cam.eye-center)@basis[:,2] < 0 else "back"
    axes, origin = pose(board, side)
    matrix = cam.R @ np.column_stack([square*axes[:,:2],origin-cam.eye])
    # 用反投影的齐次第三分量判别正深度，图像第一个像素的中心为 (0,0)。
    inverse = np.linalg.inv(matrix)
    tex = np.array([[DENSITY,0.,(1+COLS/2)*DENSITY-.5],
                    [0.,DENSITY,(1+ROWS/2)*DENSITY-.5], [0.,0.,1.]])
    return side, tex@inverse


def sample(board, rays, transform, factor):
    coords = cv2.perspectiveTransform(rays, transform)
    ahead = transform[2,0]*rays[:,:,0]+transform[2,1]*rays[:,:,1]+transform[2,2] > 0
    coords[~ahead] = -10.
    # 目标印刷是方块常值。归一到每个传感器像素后才施加模糊和噪声。
    data = cv2.remap(board, coords.astype(np.float32), None, cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=82)
    return cv2.resize(data, (data.shape[1]//factor,data.shape[0]//factor), interpolation=cv2.INTER_AREA)


def acquire(scene, directory, options, notify):
    """这是一组另拍的静态标定照片，使用独立照明、固定台架和原有镜头。"""
    from forward.output import write_image
    square = float(options["square"])
    center = np.asarray(options["center"], np.float64)
    if square <= 0 or not math.isfinite(square) or center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("标定台中心或格长无效")
    records = survey(square, center)
    names = list(scene.cameras)
    validate_names(names)
    table = dict(schema=SCHEMA, cameras=names, square_m=square, center_m=center.tolist(),
                 coordinates="右手世界坐标，板正面坐标向右向下，背面按 Y 轴翻转",
                 grid=[COLS, ROWS], dictionary="DICT_4X4_100", marker_fraction=.72, views=records)
    write_new(directory/"targets.json", table)
    pattern = {side:artwork(side) for side in SIDES}
    done, total = 0, len(records)*len(names)
    images = directory/"images"
    images.mkdir()
    for name, c in scene.cameras.items():
        dest = images/name
        dest.mkdir()
        # 分条反算传感器射线，每条在该相机的全部独立板位间共享。
        factor = scene.light.supersample
        if c.width*factor >= 32767 or c.height*c.width*len(records) > 1024**3:
            raise ValueError("标定板子像素网格过宽或同时缓冲的板图超过 1 GiB")
        step = min(32000//factor, max(1, 420000 // (factor*factor*c.width)))
        frames = np.empty((len(records), c.height, c.width), np.uint8)
        mappings = [mapping(c,b,square) for b in records]
        for i in range(0,c.height,step):
            j = min(c.height,i+step)
            rays = uv_grid(c,i,j,factor)
            for frame, (side, transform) in zip(frames, mappings):
                frame[i:j] = sample(pattern[side], rays, transform, factor)
        for i,(board,frame) in enumerate(zip(records,frames)):
            if scene.light.blur or scene.light.noise:
                fp = frame.astype(np.float32)
                if scene.light.blur:
                    cv2.GaussianBlur(fp, (0,0), scene.light.blur, dst=fp, borderType=cv2.BORDER_REFLECT_101)
                if scene.light.noise:
                    key = [scene.seed,0x504C4154,i,*name.encode("ascii")]
                    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))
                    fp += scene.light.noise*rng.standard_normal(fp.shape,dtype=np.float32)
                frame = np.rint(np.clip(fp,0,255)).astype(np.uint8)
            write_image(dest/(board["label"]+".png"),frame)
            done += 1
            notify("board",name,done,total)
        del frame, frames
