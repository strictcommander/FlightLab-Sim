"""生成原始采集，封存真值。只检查生成端，不包含测量求解。"""
import argparse
import copy
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import platform
import re
import shlex
import sys
import time

import cv2
import numpy as np
import scipy

from engine import Engine
from integrity import Auditor, require


HERE = Path(__file__).resolve().parent
ZONE = timezone(timedelta(hours=8))
SCHEMA = "flightlab.sim.v1"
CAL_KEYS = ("camera_id", "width", "height", "K", "dist", "R_cw", "t_cw_m", "exposure_ns")


def now():
    return datetime.now(ZONE)


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), ensure_ascii=False)


def save(path, value):
    with path.open("x", encoding="utf-8") as f:
        f.write(encode(value) + "\n")


def load(path):
    def unique(pairs):
        d = dict(pairs)
        require(len(d) == len(pairs), "JSON 中存在同名字段")
        return d
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def readonly(root):
    # 文件权限用来防误写。评测时仍必须分别挂载目录。
    for file in root.rglob("*"):
        file.chmod(0o500 if file.is_dir() else 0o400)
    root.chmod(0o500)


def prepare(cfg):
    def fields(obj, required, optional=()):
        extra = set(obj) - set(required) - set(optional)
        missing = set(required) - set(obj)
        require(not extra and not missing, f"配置字段不符，多出 {sorted(extra)}，缺少 {sorted(missing)}")

    fields(cfg, ("seed", "frame_count", "period_ns", "start_ns", "trajectory", "aircraft", "cameras"))
    fields(cfg["aircraft"], ("surfaces", "markers", "symmetric"))
    for face in cfg["aircraft"]["surfaces"]:
        fields(face, ("name", "vertices_m", "dn"), ("paint",))
    for marker in cfg["aircraft"]["markers"]:
        fields(marker, ("surface", "point_id", "xyz_b_m", "radius_m"))
    for knot in cfg["trajectory"]:
        fields(knot, ("t_ns", "xyz_m", "rpy_rad", "v_m_s", "rpy_rate_rad_s"))
    for cam in cfg["cameras"]:
        fields(cam, (*CAL_KEYS, "samples", "offset_ns", "jitter_ns", "noise_dn", "drop_probability",
                     "drop_frames", "occluders", "glare"))
        require(all(0 <= f < cfg["frame_count"] for f in cam["drop_frames"]), "指定的丢帧序号越界")
        require(re.fullmatch(r"[A-Za-z0-9_-]+", cam["camera_id"]), "相机编号不是合法目录名")
    engine = Engine(cfg)
    expected = [{k: c[k] for k in CAL_KEYS} for c in cfg["cameras"]]
    require(engine.calibration == expected, "标定输入字段不匹配")
    return engine


def entries(engine):
    for public, truth, image in engine.frames():
        require(set(public) == {"camera_id", "frame_id", "timestamp_ns", "dropped"}, "采集字段不匹配")
        require(public["dropped"] == (image is None), "丢帧状态不匹配")
        name = "images/{camera_id}/{frame_id:06d}.png".format(**public)
        yield {**public, "image": None if image is None else name}, truth, image


def paths(case):
    return case / "public", case / "truth", case / "private"


def generate(case, cfg):
    engine = prepare(cfg)
    public, truth, private = paths(case)
    case.mkdir()
    for directory in (public, truth, private):
        directory.mkdir()
    for cam in engine.calibration:
        (public / "images" / cam["camera_id"]).mkdir(parents=True)
    save(private / "config.json", cfg)
    save(public / "calibration.json", {"schema": SCHEMA, "cameras": engine.calibration})
    save(truth / "markers.json", {"schema": SCHEMA, "markers": engine.markers})
    audit = Auditor(cfg, engine.markers)
    with (public / "frames.jsonl").open("x", encoding="utf-8") as acq, \
            (truth / "frames.jsonl").open("x", encoding="utf-8") as ref:
        for row, state, pixels in entries(engine):
            if pixels is not None:
                require(pixels.dtype == np.uint8 and pixels.ndim == 2, "必须生成单通道 8 位图")
                ok, encoded = cv2.imencode(".png", pixels)
                require(ok, "PNG 编码失败")
                path = public / row["image"]
                with path.open("xb") as f:
                    f.write(encoded.tobytes())
                require(np.array_equal(cv2.imread(str(path), -1), pixels), "原图回读不一致")
            acq.write(encode(row) + "\n")
            ref.write(encode(state) + "\n")
            audit.frame(row, state, pixels)
    result = audit.finish()
    save(private / "checks.json", result)
    return result


def replay(case):
    public, truth, private = paths(case)
    cfg = load(private / "config.json")
    engine = prepare(cfg)
    require(load(public / "calibration.json") == {"schema": SCHEMA, "cameras": engine.calibration},
            "标定文件不一致")
    require(load(truth / "markers.json") == {"schema": SCHEMA, "markers": engine.markers},
            "机体点不一致")
    audit = Auditor(cfg, engine.markers)
    images = set()
    with (public / "frames.jsonl").open(encoding="utf-8") as acq, \
            (truth / "frames.jsonl").open(encoding="utf-8") as ref:
        for a, b, (row, state, pixels) in zip(acq, ref, entries(engine), strict=True):
            require(json.loads(a) == row and json.loads(b) == state, "采集或真值回放不一致")
            if pixels is not None:
                images.add(public / row["image"])
                require(np.array_equal(cv2.imread(str(public / row["image"]), -1), pixels),
                        "回放原图不一致")
            audit.frame(row, state, pixels)
    expected = images | {public / "calibration.json", public / "frames.jsonl"}
    require({p for p in public.rglob("*") if p.is_file()} == expected, "公开区包含额外文件或缺少文件")
    result = audit.finish()
    require(result == load(private / "checks.json"), "自检统计改变")
    return result


def scenarios(args):
    cfg = load(args.config)
    if args.cameras is not None:
        require(2 <= args.cameras <= len(cfg["cameras"]), "相机数量超出配置范围")
        cfg["cameras"] = cfg["cameras"][:args.cameras]
    if args.command == "generate":
        yield "capture", cfg
        return

    # 使用同一几何、标定、轨迹和拍摄计划，便于单独检查时钟与成像扰动。
    require(cfg["frame_count"] >= 3, "示例要求至少三帧")
    for c in cfg["cameras"]:
        c.update(exposure_ns=0, samples=1, offset_ns=0, jitter_ns=0, drop_frames=[],
                 drop_probability=0, noise_dn=0, occluders=[], glare=[])
    yield "clean", cfg
    perturbed = copy.deepcopy(cfg)
    for i, c in enumerate(perturbed["cameras"]):
        w, h = c["width"], c["height"]
        c.update(exposure_ns=8_000_000, samples=5, offset_ns=(i+1)*1_000_000,
                 jitter_ns=0 if i == 0 else 120_000, noise_dn=2.0)
        if i == 0:
            c["occluders"] = [[w//2-6, h//2-6, w//2+6, h//2+6]]
            c["glare"] = [[w/2, h/3, 12, 220]]
        if i == 1:
            c["drop_frames"] = [1]
    yield "perturbed", perturbed


def main():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("demo", "generate"):
        p = sub.add_parser(command)
        p.add_argument("--config", type=Path, default=HERE / "example.json")
        p.add_argument("--cameras", type=int)
        p.add_argument("--output", type=Path, default=Path(os.getenv("SIM_OUTPUT", HERE / "runs")))
    p = sub.add_parser("preview")
    p.add_argument("clean", type=Path)
    p.add_argument("perturbed", type=Path)
    p.add_argument("--output", type=Path, default=Path(os.getenv("SIM_OUTPUT", HERE / "runs")))
    sub.add_parser("verify").add_argument("directory", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "verify":
        root = args.directory.resolve(strict=True)
        record = load(root / "READY.json")
        require(record["schema"] == SCHEMA, "版本不符")
        require(record["cases"] in (["capture"], ["clean", "perturbed"]), "场景清单无效")
        for name in record["cases"]:
            result = replay(root / name)
            print(name, result["images"], "张原图回放一致")
        print(now().isoformat(), "PID", os.getpid())
        return

    started = now()
    timer = time.perf_counter()
    if "SIM_OUTPUT" in os.environ:
        require(args.output.resolve() == Path(os.environ["SIM_OUTPUT"]).resolve(), "输出目录与队列设置冲突")
    root = args.output.resolve() / started.strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True, exist_ok=False)
    print("输出目录", root, flush=True)
    entry = shlex.split(os.environ["SIM_ENTRY"]) if "SIM_ENTRY" in os.environ else ["python", sys.argv[0]]
    record = dict(schema=SCHEMA, action=args.command, started_bjt=started.isoformat(), pid=os.getpid(),
                  command=shlex.join(entry + sys.argv[1:]), cwd=str(Path.cwd()),
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  opencv=cv2.__version__, cases=[])
    save(root / "START.json", record)
    if args.command == "preview":
        from preview import compare
        compare(args.clean, args.perturbed, root / "compare.html", SCHEMA)
        print("离线演示", root / "compare.html")
    else:
        for name, cfg in scenarios(args):
            result = generate(root / name, cfg)
            record["cases"].append(name)
            print(name, result["images"], "张原图，", result["dropped"], "次丢帧", flush=True)
    record.update(completed_bjt=now().isoformat(), elapsed_s=time.perf_counter()-timer)
    save(root / "READY.json", record)
    readonly(root)


if __name__ == "__main__":
    main()
