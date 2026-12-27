"""仅用另拍板图和台架测量表估计固定相机。独立进程不传入场景或工程。"""
import argparse
from pathlib import Path
import math
import json

import cv2
import numpy as np

from targets import SIDES, CORNER_COUNT, SCHEMA, plate, world, validate_names, write_new


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inside(root, path):
    # 对板图和台架清单均拒绝跳出独立输入目录的链接。
    file = path.resolve(strict=True)
    require(file.is_file() and file == path and root in file.parents, "标定输入路径异常")
    return file


def normalize(points):
    center = points.mean(0)
    dim = len(center)
    distance = np.linalg.norm(points-center,axis=1).mean()
    require(distance > 0., "标定点没有空间跨度")
    scale = math.sqrt(dim)/distance
    t = np.eye(dim+1)
    t[:dim,:dim] *= scale
    t[:dim,-1] = -scale*center
    return (points-center)*scale, t


def projection_start(xyz, uv):
    """归一化三维直接线性变换。拟合输入不含任何相机先验初值。"""
    require(len(xyz) >= 8, "角点数不足以求解 15 个参数")
    X, B = normalize(xyz)
    v, A = normalize(uv)
    x = np.column_stack((X, np.ones(len(X))))
    o = np.zeros_like(x)
    mat = np.vstack([np.column_stack([x, o, -v[:,[0]]*x]),
                     np.column_stack([o, x, -v[:,[1]]*x])])
    _, singular, vt = np.linalg.svd(mat, full_matrices=False)
    require(singular[-2] > singular[0]*np.finfo(float).eps*max(mat.shape),
            "三维台架坐标退化，无法唯一初始化投影矩阵")
    P = np.linalg.solve(A, vt[-1].reshape(3,4))@B
    if np.linalg.det(P[:,:3]) < 0:
        P = -P
    k = cv2.decomposeProjectionMatrix(P)[0]
    k /= k[2,2]
    k[0,1] = 0.
    return k


def residuals(result, obj, image):
    world_xyz = np.array(obj, np.float64)
    K = np.array(result["K"])
    R, t = np.array(result["R"]), np.array(result["t"])
    d = np.array(result["distortion_opencv"])
    r = cv2.Rodrigues(R)[0]
    pos = world_xyz@R.T + t
    require(np.min(pos[:,2])>0, "已识别角点出现负深度")
    view, jac = cv2.projectPoints(world_xyz,r,t,K,d)
    delta = view.reshape(-1,2)-image
    require(np.isfinite(delta).all(), "投影无效")
    err = np.linalg.norm(delta,axis=1)
    return dict(count=len(err), median_px=float(np.median(err)),
                p95_px=float(np.percentile(err,95)), rms_px=float(np.sqrt(np.mean(err**2))),
                max_px=float(np.max(err))), jac


def estimate(obj, image, size):
    w,h = size
    k = projection_start(obj, image)
    require(0<=k[0,2]<w and 0<=k[1,2]<h and k[0,0]>0 and k[1,1]>0,
            "投影初值的主点或焦距不在有效域内")
    # 各板位已在同一米制世界系表达，整组只允许一套六自由度外参。
    result = cv2.calibrateCameraExtended(
        [obj.astype(np.float32)], [image.astype(np.float32)], size, k.copy(),
        np.zeros(5), flags=cv2.CALIB_USE_INTRINSIC_GUESS,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 200, 1.e-12))
    _, K, dist, rotations, translations, sk, se, _ = result
    R = cv2.Rodrigues(rotations[0])[0]
    t = translations[0].ravel()
    sigma = np.r_[sk.ravel()[:9], se.ravel()[:6]]
    require(np.isfinite(sigma).all(), "标定参数标准差非有限")
    require(np.isfinite(K).all() and K[0,0]>0 and K[1,1]>0 and np.isfinite(dist).all(),
            "非线性优化未给出有效相机")
    model = dict(width=w,height=h,K=K.tolist(),R=R.tolist(),t=t.tolist(),
                 distortion_opencv=dist.ravel().tolist())
    summary,j = residuals(model,obj,image)
    scale = np.linalg.norm(j,axis=0)
    require(np.all(scale>0) and j.shape[1]==15, "标定雅可比存在不可观测的参数")
    singular = np.linalg.svd(j/scale,compute_uv=False)
    require(singular[-1]>singular[0]*np.finfo(float).eps*max(j.shape),
            "标定雅可比数值秩不足")
    summary["normalized_condition"] = float(singular[0]/singular[-1])
    summary["local_std"] = dict(zip("fx fy cx cy k1 k2 p1 p2 k3 rx ry rz tx ty tz".split(),sigma.tolist()))
    summary["hull_fraction"] = float(cv2.contourArea(cv2.convexHull(image.astype(np.float32)))/(w*h))
    return model,summary


def detect(root, spec, camera, split):
    detectors = {k:cv2.aruco.CharucoDetector(plate(k)) for k in SIDES}
    points, measured, records = [], [], []
    size = None
    for i,entry in enumerate(spec["views"]):
        if entry["split"]!=split:
            continue
        require(entry["label"]==f"view_{i:02d}", "板位序号无效")
        file = inside(root,root/"images"/camera/(entry["label"]+".png"))
        gray = cv2.imdecode(np.fromfile(file,np.uint8),cv2.IMREAD_UNCHANGED)
        require(gray is not None and gray.ndim==2 and gray.dtype==np.uint8,"标定板图像无效")
        require(size is None or size==gray.shape[::-1],"同一机位的图像尺寸不统一")
        size = gray.shape[::-1]
        faces = []
        for side,detector in detectors.items():
            xy,ids,_,_ = detector.detectBoard(gray)
            if ids is not None and len(ids):
                faces.append((side,xy.reshape(-1,2),ids.ravel()))
        require(len(faces)<2, "同一时刻解出标靶正反两面，身份不唯一")
        record = dict(label=entry["label"],decoded=0)
        if faces:
            side,xy,ids = faces[0]
            require(len(ids)==len(np.unique(ids)) and np.all((ids>=0)&(ids<CORNER_COUNT)),
                    "角点编号重复或越界")
            coords = world(entry,side,spec["square_m"],ids)
            points.extend(coords)
            measured.extend(xy)
            record.update(side=side,decoded=len(ids),ids=ids.tolist(),uv=xy.tolist())
        records.append(record)
    return np.asarray(points,np.float64), np.asarray(measured,np.float64), size, records


def report(split, records):
    return dict(split=split,views=len(records),detected_views=sum(r["decoded"]>0 for r in records),
                possible_corners=len(records)*CORNER_COUNT,decoded=sum(r["decoded"] for r in records),
                board_observations=records)


def fit(root, notify):
    root = root.resolve(strict=True)
    spec = json.loads(inside(root,root/"targets.json").read_text(encoding="utf8"))
    require(spec["schema"]==SCHEMA, "标定台架版本不兼容")
    names = spec["cameras"]
    validate_names(names)
    summary = dict(schema=SCHEMA, total=len(names), fitted=0, checked=0, cameras={},
                   metric="每幅识别出的全部棋盘角点，原图欧氏像素距离，世界坐标为米",
                   held="整张独立板位，参数冻结后读取。可解性不代表精度。")
    fitted = {}
    # 先冻结全套相机。拟合期间不解码任一留出板图。
    for i,name in enumerate(names):
        row = summary["cameras"][name] = {}
        try:
            obj,im,size,logs = detect(root,spec,name,"fit")
            row["fit"] = report("fit",logs)
            model,metrics = estimate(obj,im,size)
            row["fit"].update(metrics)
            fitted[name] = model
            summary["fitted"] += 1
        except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
            row["fit_error"] = str(exc)
        notify("fit",name,i+1,2*len(names))
    write_new(root/"estimates.json",dict(schema=SCHEMA, complete=len(fitted)==len(names),
              world_to_camera="Xc = R Xw + t", camera="right_down_forward",
              unit="m", lens="k1 k2 p1 p2 k3", cameras=fitted))
    for i,name in enumerate(names):
        row = summary["cameras"][name]
        try:
            obj,im,size,logs = detect(root,spec,name,"check")
            row["check"] = report("check",logs)
            require(name in fitted,"没有独立解，不计算留出误差")
            model = fitted[name]
            require((model["width"],model["height"])==size,"留出图像分辨率不一致")
            require(len(im)>0,"留出板位没有识别到角点")
            metrics,_ = residuals(model,obj,im)
            row["check"].update(metrics)
            summary["checked"] += 1
        except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
            row["check_error"] = str(exc)
        notify("check",name,len(names)+i+1,2*len(names))
    write_new(root/"validation.json",summary)
    return summary


def main(folder):
    cv2.setNumThreads(1)
    def notify(kind,name,i,total):
        print(json.dumps(dict(event="plate",stage=kind,camera=name,done=i,total=total)),flush=True)
    report = fit(Path(folder),notify)
    print(json.dumps(dict(event="calibrated",fitted=report["fitted"],checked=report["checked"],
                          total=report["total"])),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    main(parser.parse_args().directory)
