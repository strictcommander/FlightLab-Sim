"""从四路原片执行完整的冷启动重建，在封存三机结果后运行核验与四机独立求解。"""
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

SOURCE = Path(__file__).resolve().parent
BEIJING = timezone(timedelta(hours=8))


def algorithm(stage):
    """训练、验证、四机批次共用的确定性命令表。stage 必须返回阶段输出目录。"""
    split = stage("init", "split", ["clips.py", "init"], 1, 600)
    bg = stage("bg", "background", ["clips.py", "bg"], 4, 5600)
    rig = stage("train", "background_rig", ["background_rig.py", bg], 2, 6000) / "rig"
    texture = stage("train", "texture", ["keypoints.py", bg, 1], 8, 7400)
    dark = stage("train", "dark", ["detect_all.py", bg, 1], 10, 8000)

    def solve(phase, tex, spots):
        def block(tag, cmd, cores, memory):
            return stage(phase, phase + "_" + tag, cmd, cores, memory)

        links = block("links", ["links.py", tex, spots], 8, 4350)
        motion = block("motion", ["movrig.py", links, spots, rig], 1, 2300)
        seed = block("seed", ["grow.py", motion, links, spots], 1, 3000)
        first = block("first", ["expand.py", seed / "seed.npz", links, spots, 1, 1], 1, 4800)
        second = block("second", ["expand.py", first / "map.npz", links, spots, 2, 1], 1, 5000)
        recovered = block("recover", ["relocalize.py", second / "map.npz", links, spots, tex], 6, 3500)
        final = block("map", ["expand.py", recovered / "recovered.npz", links, spots, 3, 1], 1, 6300)
        model = final / "map.npz"
        fixed = model
        if phase == "train":
            update = block("localize", ["background_rig.py", bg, model, rig], 3, 6200)
            frozen = block("freeze", ["freeze.py", model, update], 1, 1050)
            fixed = frozen / "model.npz"
        masks = block("masks", ["fusion.py", "masks", model, spots, bg, 36], 6, 4850)
        evidence = block("material", ["fusion.py", "motion", model, masks], 3, 3100)
        geometry = block("surface", ["fusion.py", "surface", model, evidence, 456], 1, 4900)
        depth = block("depth", ["corroborate.py", fixed, evidence, geometry], 1, 2600)
        release = block("release", ["release.py", fixed, spots, geometry, depth], 1, 3050)
        camera_info = block("condition", ["observability.py", model], 1, 3150)
        shape = block("geometry_audit", ["geometry_audit.py", geometry, depth, release], 1, 1600)
        tracks = block("track_audit", ["track_audit.py", model, release / "identity.npz", links], 1, 2600)
        return dict(model=fixed, geometry=geometry, release=release, depth=depth, links=links,
                    camera_info=camera_info, shape_check=shape, track_check=tracks)

    blind = solve("train", texture, dark)
    anon = stage("reserved", "held", ["partition.py", bg], 6, 6300)
    trial = stage("eval", "held_validation", [
        "validation.py", blind["model"], blind["release"] / "identity.npz", blind["geometry"] / "mesh.npz",
        texture, dark, anon, bg], 4, 4100)
    diagnosis = stage("eval", "diagnosis", [
        "diagnose.py", blind["model"], trial / "validation.npz"], 1, 800)
    combined = stage("full", "index", ["partition.py", texture, dark, anon], 1, 600)
    # 四机阶段只复用静态背景和单帧特征，不读取三机模型、身份、网格和核验报告。
    full = solve("full", combined / "texture", combined / "dark")
    return dict(manifest=split / "split" / "manifest.json", training=blind,
                held=trial, diagnosis=diagnosis, reconstruction=full)


class StopAfterStage(Exception):
    """用户指定只运行到某个阶段。"""


def execute(stage, through=None):
    timeline = []

    def dispatch(phase, name, args, cores, memory):
        start = monotonic()
        record = dict(name=name, phase=phase, started=datetime.now(BEIJING).isoformat(),
                      command=list(map(str, args)), cpu_limit=cores, memory_mib=memory)
        target = stage(phase, name, record["command"], cores, memory)
        record.update(output=str(target), seconds=monotonic() - start)
        timeline.append(record)
        if through == name:
            raise StopAfterStage
        return Path(target)

    try:
        result = algorithm(dispatch)
    except StopAfterStage:
        return dict(through=through, stages=timeline)
    if through:
        raise ValueError("未知阶段")
    return dict(stages=timeline, results=result)


def names():
    def record(phase, name, args, cores, memory):
        labels.append(name)
        return Path(phase, name)
    labels = []
    algorithm(record)
    return labels


def run(source, root, jobs, video, through):
    if jobs < 1:
        raise ValueError("并行数须为正数")
    source = source.resolve(strict=True)
    root = root.resolve()
    if not source.is_dir() or root.is_relative_to(source):
        raise ValueError("输出目录必须与输入目录分离")
    root.mkdir(parents=True, exist_ok=False)
    raw = source
    split = root / "init" / "split" / "split" / "manifest.json"

    def stage(phase, name, args, cores, memory):
        folder = root / phase / name
        folder.mkdir(parents=True, exist_ok=False)
        executable = (SOURCE / args[0]).resolve(strict=True)
        if executable.parent != SOURCE:
            raise ValueError("阶段入口不在源码目录")
        cmd = [sys.executable, "-B", "-u", str(executable), *map(str, args[1:])]
        limit = min(cores, jobs)
        env = dict(os.environ, PHASE=phase, THREAD_LIMIT=str(limit), RAW=str(raw), OUTPUT=str(folder),
                   SPLIT=str(split), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", TZ="Asia/Shanghai",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                   OPENCV_OPENCL_RUNTIME="disabled", OPENCV_FFMPEG_THREADS="1", CUDA_VISIBLE_DEVICES="")
        print(datetime.now(BEIJING).isoformat(), name, str(folder), flush=True)
        with (folder / "console.log").open("x", encoding="utf-8") as fp:
            subprocess.run(cmd, env=env, cwd=SOURCE, check=True, stdout=fp, stderr=subprocess.STDOUT)
        return folder

    if video:
        raw = stage("decode", "videos", ["videos.py", source], 4, 5000) / "frames"
    report = execute(stage, through)
    with (root / "run.json").open("x", encoding="utf-8") as fp:
        json.dump(report, fp, default=str, allow_nan=False, indent=2, ensure_ascii=False)
    if "results" in report:
        print("离线查看器", report["results"]["reconstruction"]["release"] / "viewer.html")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--frames", type=Path)
    group.add_argument("--videos", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--through", choices=names())
    opts = parser.parse_args()
    run(opts.frames or opts.videos, opts.out, opts.jobs, opts.videos is not None, opts.through)
