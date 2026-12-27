"""核对一次冻结提交。只读公开标定、采集清单及交付表，不导入任何被测程序。"""
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation


def require(ok, why):
    if not ok:
        raise ValueError(why)


def numbers(a, shape):
    x = np.asarray(a, dtype=float)
    require(x.shape == shape and np.isfinite(x).all(), f"需要形状为 {shape} 的有限数数组")
    return x


def vector(row, fields, present=True):
    v = [row[k] for k in fields.split()]
    if not present:
        require(all(s == "" for s in v), f"缺测字段必须为空 {fields}")
        return np.full(len(v), np.nan)
    return numbers(v, (len(v),))


def flag(s):
    require(s in ("0", "1"), "布尔值必须为 0 或 1")
    return s == "1"


def close(x, y, reason, tol=1e-9):
    require(np.shape(x) == np.shape(y) and
            np.allclose(x, y, rtol=0, atol=tol, equal_nan=False), reason)


def rotation(x):
    r = numbers(x, (3, 3))
    close(r @ r.T, np.eye(3), "旋转矩阵不正交", 1e-7)
    require(np.linalg.det(r) > 0, "不接受镜像")
    return r


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        keys = reader.fieldnames
        require(keys and len(set(keys)) == len(keys), f"缺表头或表头重复 {path.name}")
        for row in reader:
            require(None not in row and None not in row.values(), f"列数不符 {path.name}")
            yield row


def unique_index(values):
    out = {k: i for i, k in enumerate(values)}
    require(len(out) == len(values) and all(out), "标识为空或重复")
    return out


def unique_dict(items):
    d = dict(items)
    require(len(d) == len(items), "JSON 字段重复")
    return d


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_dict)


class Seal:
    """先验证封存状态。记录文件身份、大小与时间，拒绝越界、跨批和运行期间变更。"""
    def __init__(self, folder):
        self.root = Path(folder).absolute()
        require(self.root.resolve(strict=True) == self.root, "请提供实际的本次采集根目录")
        self.files = {}
        path = self.root / "frozen.json"
        require(path.is_file() and not path.is_symlink(), "尚未封存，禁止访问本次答案")
        self.deadline = path.stat().st_mtime_ns
        self.meta = read(self.file("frozen.json"))
        self.status = self.meta["status"]
        require(self.status in ("complete", "failed"), "提交尚无终态")
        for k in ("version", "reference_camera"):
            require(isinstance(self.meta[k], str) and self.meta[k].strip(), "缺少正式版本或参考机")
        if self.status == "failed":
            require(isinstance(self.meta["reason"], str) and self.meta["reason"].strip(),
                    "失败封存必须有原因")
        self.result = Path(self.meta["result"])
        require(not self.result.is_absolute() and ".." not in self.result.parts
                and self.result.parts and self.result.parts[0] not in ("capture", "calibration"),
                "结果目录不在本次允许范围")
        self.ready = False

    def file(self, name):
        name = Path(name)
        require(not name.is_absolute() and ".." not in name.parts, "输入文件不在本次目录")
        if "truth" in name.parts:
            require(self.ready, "必须先核对本轮封存与采集清单")
        p = self.root / name
        require(p.resolve(strict=True) == p and p.is_file(), f"不是本次普通文件 {name}")
        s = p.stat()
        require(s.st_mtime_ns <= self.deadline and s.st_size > 0, f"文件为空或晚于封存 {name}")
        key = s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns
        require(self.files.setdefault(name, key) == key, f"评分期间文件改变 {name}")
        return p

    def verify(self):
        for name in list(self.files):
            self.file(name)


@dataclass
class Cameras:
    names: list
    sizes: np.ndarray
    matrices: np.ndarray
    params: np.ndarray

    @property
    def centers(self):
        return -np.einsum("cji,cj->ci", self.matrices[:, :, :3], self.matrices[:, :, 3])


def cameras(data, calibrated, names=None):
    keys = list(data) if names is None else list(names)
    require(len(keys) >= 2 and set(keys) == set(data), "机位列表不一致或不足")
    sizes, matrices, params = [], [], []
    for name in keys:
        require(name and name not in (".", "..") and Path(name).name == name, "机位标识无效")
        item = data[name]
        w, h = item["width"], item["height"]
        require(type(w) is int and type(h) is int and w > 0 and h > 0, "图像大小无效")
        k = numbers(item["K"], (3, 3))
        require(k[0, 0] > 0 and k[1, 1] > 0, "焦距无效")
        close(k[[0, 1, 2, 2, 2], [1, 0, 0, 1, 2]], [0, 0, 0, 0, 1], "不支持该内参")
        meter = float(item["meters_per_unit"]) if calibrated else 1.0
        require(np.isfinite(meter) and meter > 0, "机位单位无效")
        t = meter * numbers(item["t"], (3,))
        d = numbers(item["distortion_opencv"], (4 if calibrated else 5,))
        if calibrated:
            d = np.r_[d, 0.]
        sizes.append([w, h])
        matrices.append(np.column_stack((rotation(item["R"]), t)))
        params.append([k[0, 0], k[1, 1], k[0, 2], k[1, 2], *d])
    return Cameras(keys, np.array(sizes), np.array(matrices), np.array(params))


def capture(seal):
    cal = cameras(read(seal.file("calibration/cameras_raw4096.json")), True)
    require(seal.meta["reference_camera"] in cal.names, "参考机不在标定中")
    manifest = read(seal.file("capture/manifest.json"))
    require(manifest["complete"] is True and manifest["schema"] == "flightlab.forward/1"
            and manifest["format"] == "bmp" and manifest["capture"] == "global_shutter"
            and manifest["clock"] == "ns" and manifest["image_axes"] == "right_down",
            "采集清单未完成或格式不支持")
    specs = {v["id"]: v for v in manifest["cameras"]}
    require(len(specs) == len(manifest["cameras"]) and set(specs) == set(cal.names),
            "采集与标定的相机清单不一致")
    stamps = []
    for k, name in enumerate(cal.names):
        base = Path("capture/raw") / name
        table = list(rows(seal.file(base / "frames.csv")))
        require(table and [int(x["index"]) for x in table] == list(range(len(table))),
                "只接受从 0 起连续的同步图像")
        spec = specs[name]
        w, h = spec["width"], spec["height"]
        require([w, h] == cal.sizes[k].tolist() and spec["frames"] == len(table), "采集清单大小或帧数不符")
        for i, x in enumerate(table):
            require(x["file"] == f"frame_{i:06d}.bmp", "清单与原图文件名不符")
            path = seal.file(base / x["file"])
            with path.open("rb") as f:
                header = f.read(54)
            size = 1078 + ((w + 3) // 4) * 4 * h
            require(len(header) == 54 and struct.unpack_from("<2sI4xIIiiHHI", header)
                    == (b"BM", size, 1078, 40, w, h, 1, 8, 0) and path.stat().st_size == size,
                    "原图尺寸、格式或字节数错误")
        stamps.append([int(x["timestamp"]) for x in table])
    ticks = np.array(stamps, np.int64).T
    require(ticks.size == manifest["frame_count"], "原图数量和总清单不符")
    require(np.all(np.diff(ticks, axis=0) > 0) and np.all(ticks == ticks[:, :1]),
            "原始时钟必须严格递增、各机同步")
    return cal, ticks


@dataclass
class Estimates:
    names: list
    body: np.ndarray
    held: np.ndarray
    solved: np.ndarray
    r: np.ndarray
    t: np.ndarray
    pix: np.ndarray
    peak: np.ndarray
    disputed: np.ndarray
    tri: np.ndarray
    rigid: np.ndarray
    status: np.ndarray
    transform: np.ndarray
    delivered: bool


def empty(n, c, ids):
    m = len(ids)
    def missing(*dims):
        return np.full(dims, np.nan)
    return Estimates(ids, missing(m, 3), np.zeros(n, bool), np.zeros(n, bool),
                     missing(n, 3, 3), missing(n, 3), missing(n, c, m, 2),
                     np.full((n, c, m), -1, int), np.zeros((n, c, m), bool),
                     missing(n, m, 3), missing(n, m, 3), np.full((n, m), "", object),
                     missing(4, 4), False)


def take(mask, *indices):
    require(all(0 <= i < s for i, s in zip(indices, mask.shape)) and not mask[indices],
            "帧、相机或身份越界或重复")
    mask[indices] = True


def check_anchor(seal, cal, black, model, ticks):
    with np.load(seal.file(black / "原图/anchor/cameras.npz"), allow_pickle=False) as a:
        ref = seal.meta["reference_camera"]
        require(str(a["coordinate_system"]) == "reference_camera" and
                str(a["reference_camera"]) == ref, "参考坐标系不一致")
        names = a["cameras"].tolist()
        require(len(names) == len(cal.names) and set(names) == set(cal.names), "标定机位不一致")
        order = [cal.names.index(name) for name in names]
        transform = numbers(a["external_from_reference"], (4, 4))
        rotation(transform[:3, :3])
        close(transform[3], [0, 0, 0, 1], "齐次变换无效")
        close(a["T"], cal.matrices[order] @ transform, "参考变换和输入标定不一致")
        close(a["T"][names.index(ref)], np.eye(3, 4), "参考机不在原点")
        close(a["P"], cal.params[order], "镜头与输入标定不一致")
        path = black / "纯黑点成果/全段世界坐标.npz"
        with np.load(seal.file(path), allow_pickle=False) as f:
            require(f["cameras"].tolist() == names and f["ids"].tolist() == model.names,
                    "正式结果和逐点表的机位或编号不一致")
            close(f["T"], a["T"], "冻结外参发生变化")
            close(f["P"], a["P"], "冻结内参发生变化")
            close(f["body"], model.body, "冻结机体构型与导出不符")
            require(np.array_equal(f["frames"], np.arange(len(ticks))) and
                    np.array_equal(f["holdout"], model.held) and
                    np.array_equal(f["solved"], model.solved), "冻结分段或解算状态不符")
            require(np.array_equal(f["obs"], model.pix[:, order], equal_nan=True),
                    "冻结像点与逐点表不一致")
            require(np.array_equal(f["associations"], model.peak[:, order]) and
                    np.array_equal(f["ambiguous"], model.disputed[:, order]), "冻结峰号或争议标记与交付不符")
            expected = np.concatenate([model.r, model.t[..., None]], axis=2)
            require(np.array_equal(f["pose"], expected, equal_nan=True), "冻结位姿与逐帧表不符")
    return transform


def estimates(seal, cal, ticks):
    n, c = ticks.shape
    if seal.status == "failed":
        return empty(n, c, [])
    black = seal.result / "black"
    folder = black / "纯黑点成果/逐点回放"
    meta = read(seal.file(folder / "export_complete.json"))
    require(meta["scope"] == "frozen" and meta["version"] == seal.meta["version"]
            and meta["unit"] == "m" and meta["clock_hz"] == 1e9, "结果版本、单位或用途错误")
    structure = list(rows(seal.file(folder / "黑点三维构型.csv")))
    ids = [r["身份"] for r in structure]
    point = unique_index(ids)
    cam = unique_index(cal.names)
    m = len(ids)
    require(m > 0, "成功封存却无结构点")
    b = empty(n, c, ids)
    b.body[:] = [vector(r, "结构x 结构y 结构z") for r in structure]
    pose_rows = np.zeros(n, bool)
    counts = np.zeros((n, 3), int)
    for row in rows(seal.file(folder / "黑点位姿.csv")):
        i = int(row["帧号"])
        take(pose_rows, i)
        close(float(row["相对秒"]), (ticks[i, 0] - ticks[0, 0]) / 1e9, "相对时间错位")
        b.held[i] = flag(row["留出"])
        valid = b.solved[i] = flag(row["有解"])
        b.t[i] = vector(row, "X Y Z", valid)
        b.r[i] = vector(row, "R11 R12 R13 R21 R22 R23 R31 R32 R33", valid).reshape(3, 3)
        quat = vector(row, "qx qy qz qw", valid)
        if valid:
            rotation(b.r[i])
            close(np.linalg.norm(quat), 1., "输出四元数未归一化")
            close(Rotation.from_quat(quat).as_matrix(), b.r[i], "文件内的姿态约定不一致", 1e-7)
        counts[i] = [int(row[k]) for k in ("有效点", "直接三维点", "争议观测数")]
    require(pose_rows.all() and meta["solved"] == int(b.solved.sum()), "位姿表缺帧或解算数不符")
    xyz_rows = np.zeros((n, m), bool)
    views = np.zeros((n, m), int)
    for row in rows(seal.file(folder / "黑点坐标.csv")):
        i, j = int(row["帧号"]), point[row["身份"]]
        take(xyz_rows, i, j)
        views[i, j] = int(row["可见机数"])
        b.status[i, j] = row["三角测量状态"]
        require(b.status[i, j] != "", "缺少交会状态")
        b.tri[i, j] = vector(row, "实测X 实测Y 实测Z", b.status[i, j] == "ok")
        b.rigid[i, j] = vector(row, "结构推算X 结构推算Y 结构推算Z", b.solved[i])
    require(xyz_rows.all(), "三维表缺帧或缺编号")
    good = b.solved
    calc = b.body @ b.r[good].transpose(0, 2, 1) + b.t[good, None, :]
    close(calc, b.rigid[good], "刚体推算与同一位姿和构型不符")
    px_rows = np.zeros((n, c, m), bool)
    for row in rows(seal.file(folder / "各机像素.csv")):
        i, k, j = int(row["帧号"]), cam[row["相机"]], point[row["身份"]]
        take(px_rows, i, k, j)
        require(int(row["原始时钟"]) == ticks[i, k] and
                row["原图文件"] == f"{cal.names[k]}/frame_{i:06d}.bmp", "像点与采集时间或图名不符")
        seen = flag(row["已测"])
        b.pix[i, k, j] = vector(row, "x左上 y左上", seen)
        b.disputed[i, k, j] = flag(row["身份争议"])
        peak = row["原始暗峰编号"]
        if seen:
            b.peak[i, k, j] = int(peak)
            require(b.peak[i, k, j] >= 0, "实测像点无有效峰号")
        else:
            require(peak == "", "缺测像点却有峰号")
    require(px_rows.all(), "像点表缺帧、缺机位或缺编号")
    seen = b.peak >= 0
    direct = b.status == "ok"
    require(np.array_equal(seen.sum(1), views) and (views[direct] >= 2).all(), "同帧视角数量不符")
    totals = np.column_stack((seen.sum((1, 2)), direct.sum(1), (seen & b.disputed).sum((1, 2))))
    require(np.array_equal(totals, counts), "逐帧统计与交付表不符")
    b.transform = check_anchor(seal, cal, black, b, ticks)
    b.delivered = True
    return b
