"""双面编码标定板的印刷尺寸和独立台架坐标。无相机、机体或运动输入。"""
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np

COLS, ROWS = 8, 6
COUNT = COLS*ROWS // 2
CORNER_COUNT = (COLS-1)*(ROWS-1)
SCHEMA = "flightlab.plate/1"
SIDES = ("front", "back")


def plate(side):
    """两面使用不重叠的编码。坐标按面向印刷正面的观察者定义，向右、向下为正。"""
    first = SIDES.index(side)*COUNT
    tag_ids = np.arange(first, first+COUNT, dtype=np.int32)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    return cv2.aruco.CharucoBoard((COLS, ROWS), 1., .72, dictionary, tag_ids)


def pose(board, side):
    axes = np.array(board["basis"], np.float64)
    if side == "back":
        axes = axes@np.diag([-1., 1., -1.])
    return axes, np.array(board["center_m"], np.float64)


def world(board, side, square, ids):
    axes, origin = pose(board, side)
    xy = np.asarray(plate(side).getChessboardCorners(), np.float64)[ids]
    return ((xy - [COLS/2., ROWS/2., 0.])*square)@axes.T + origin


def turn(axis, angle):
    return cv2.Rodrigues(np.asarray(axis, np.float64)*math.radians(angle))[0]


def survey(square, center):
    """两圈固定方位作为拟合板位，另外五次独立摆放留作整板检查。"""
    poses = []
    for mode, rings in [("fit", [(4, 23, 15), (10, 67, 0)]),
                        ("check", [(5, 50, 21)])]:
        for count, tilt, start in rings:
            for i in range(count):
                a = 360*i/count + start
                phi = math.radians(a)
                roll = 29*len(poses)
                basis = turn([0,0,1], a) @ turn([0,1,0], tilt) @ turn([0,0,1], roll)
                shift = [2.2*math.cos(2*phi), 2.2*math.sin(3*phi), 1.6*math.sin(phi)]
                poses.append(dict(label=f"view_{len(poses):02d}", split=mode,
                                  center_m=(center+square*np.array(shift)).tolist(),
                                  basis=basis.tolist()))
    return poses


def write_new(path, obj):
    with Path(path).open("x", encoding="utf-8") as dst:
        json.dump(obj, dst, indent=2, ensure_ascii=False, allow_nan=False)


def validate_names(names):
    if (not isinstance(names, list) or not names or
            not all(isinstance(n, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,100}", n)
                    and not re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", n, re.I)
                    for n in names) or len(set(n.lower() for n in names)) != len(names)):
        raise ValueError("标定图像目录名不合法")
