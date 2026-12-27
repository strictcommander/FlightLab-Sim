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


def algorithm(stage, hold_camera=3):
    """训练、验证、四机批次共用的确定性命令表。stage 必须返回阶段输出目录。"""
    if hold_camera not in range(4):
        raise ValueError("留机序号超出输入机位范围")
    init = ["clips.py", "init"]
    if hold_camera != 3:
        init.append(str(hold_camera))
    split = stage("init", "split", init, 1, 600)
    bg = stage("bg", "background", ["clips.py", "bg"], 4, 5600)
    rig = stage("train", "background_rig", ["background_rig.py", bg], 2, 6000) / "rig"
    bank = stage("train", "features", ["partition.py", bg], 8, 8150)
    texture, dark = bank / "texture", bank / "dark"

    def solve(phase, tex, spots):
        def block(tag, cmd, cores, memory):
            return stage(phase, phase + "_" + tag, cmd, cores, memory)

        links = block("links", ["links.py", tex, spots], 8, 4350)
        clock = None if phase == "fold" else block("timing_raw", ["correspond.py", tex, rig, 2, 1], 4, 1800)
        pairset = block("groups", ["pairs.py", links, rig], 1, 1550)
        maps = []
        for part in range(1 if phase == "train" else 2):
            sub = pairset / f"part{part}"
            label = f"pair{part}_"
            motion = block(label+"motion", ["movrig.py", sub, spots, rig], 1, 1800)
            seed = block(label+"seed", ["grow.py", motion, sub, spots], 1, 2800)
            start = block(label+"start", ["expand.py", seed / "seed.npz", sub, spots, 3, 1], 1, 3950)
            rec = block(label+"locate", ["relocalize.py", start / "map.npz", sub, spots, tex], 4, 2750)
            part_map = block(label+"map", ["expand.py", rec / "recovered.npz", sub, spots, 3, 1], 1, 4600)
            maps.append(part_map / "map.npz")
        joint = block("join", ["combine.py", rig, links, spots, *maps], 1, 6450)
        if len(maps) == 2:
            joint = block("submap_identity", ["submap_identity.py", joint / "joint.npz", *maps,
                                             rig, spots], 1, 6450)
        ext = block("attach", ["expand.py", joint / "joint.npz", links, spots, 3, 1, rig], 1, 6450)
        recovered = block("locate", ["relocalize.py", ext / "map.npz", links, spots, tex], 5, 3500)
        final = block("map", ["expand.py", recovered / "recovered.npz", links, spots, 2, 1, rig], 1, 6850)
        resolved = block("identified", ["resolve_ids.py", final / "map.npz", spots, links], 1, 4200)
        # 一旦统一点号，原来分开的三维变量已合成一个约束，需重新联合求解。
        refit = block("resolved", ["joint_refine.py", resolved / "map.npz", rig], 1, 6850)
        model = refit / "map.npz"
        fixed = model
        if phase == "train":
            frozen = block("freeze", ["freeze.py", model], 1, 1050)
            fixed = frozen / "model.npz"
        block("background_check", ["background_check.py", fixed, rig], 1, 1200)
        masks = block("masks", ["fusion.py", "masks", model, spots, bg, 36], 6, 4850)
        material = block("material", ["fusion.py", "motion", model, masks], 3, 3100)
        evidence = block("photometric", ["photometric.py", material, model], 1, 3300)
        # 所有实验共用同一物体网格分辨率。只限制包络网格，原片检测和投影核验用原始分辨率。
        geometry = block("surface", ["fusion.py", "surface", model, evidence, 256], 1, 5900)
        depth = block("depth", ["corroborate.py", fixed, evidence, geometry], 1, 4500)
        ids = block("identity", ["identity.py", fixed, spots, geometry], 1, 2650)
        local = block("local_surface", [
            "local_surface.py", fixed, spots, ids / "identity.npz", evidence], 1, 3250)
        release = block("release", ["release.py", fixed, ids, geometry, depth, local, material], 1, 4000)
        if phase == "fold":
            return dict(model=fixed, geometry=geometry, local_surface=local, release=release, depth=depth,
                        links=links, identities=resolved)
        camera_info = block("condition", ["observability.py", model], 1, 3150)
        shape = block("geometry_audit", ["geometry_audit.py", geometry, depth, release], 1, 5050)
        tracks = block("track_audit", ["track_audit.py", model, release / "identity.npz", links], 1, 2600)
        return dict(model=fixed, geometry=geometry, release=release, depth=depth, links=links,
                    camera_info=camera_info, clock_check=clock, shape_check=shape, track_check=tracks,
                    identities=resolved, local_surface=local, group_selection=pairset)

    blind = solve("train", texture, dark)
    # 保留三机解与点号冻结后的背景对照。校验结果不再进入建图。
    blind["radial_check"] = stage("train", "radial_check", [
        "radial_pairs.py", rig / "canonical"], 1, 1700)
    anon = stage("reserved", "held", ["partition.py", bg], 6, 6300)
    trial = stage("eval", "held_validation", [
        "validation.py", blind["model"], blind["release"] / "identity.npz", blind["geometry"] / "mesh.npz",
        texture, dark, anon, bg], 4, 5300)
    # 同机轨迹提名只接触外观表及直接光流，原始留机检验不受影响。
    paths = stage("eval", "track_proposals", [
        "track_comparison.py", "propose", trial / "appearance.npz", trial / "camera_tracks.npy"], 1, 1000)
    track_trial = stage("eval", "track_comparison", [
        "track_comparison.py", "evaluate", paths / "paths.npz", blind["model"],
        blind["release"] / "identity.npz", trial / "validation.npz"], 1, 1000)
    diagnosis = stage("eval", "diagnosis", [
        "diagnose.py", blind["model"], trial / "validation.npz"], 1, 800)
    transfer = stage("eval", "crossview", ["crossview.py", blind["model"],
                      blind["release"] / "identity.npz", texture, dark, anon, trial], 4, 1600)
    combined = stage("full", "index", ["partition.py", texture, dark, anon], 1, 600)
    # 四机阶段只复用静态背景和单帧特征，不读取三机模型、身份、网格和核验报告。
    full = solve("full", combined / "texture", combined / "dark")
    # 第三次完全独立地拟合。四机都可用，仅时序与三机训练相同。
    stage("train", "fold_allow", ["fourfold.py", "allow"], 1, 500)
    limited = stage("fold", "fold_index", ["fourfold.py", "prepare", texture, dark, anon], 1, 600)
    four = solve("fold", limited / "texture", limited / "dark")
    independent = stage("eval", "fold_validation", [
        "fourfold.py", "check", four["model"], four["release"] / "identity.npz",
        four["geometry"] / "mesh.npz", limited, anon, bg], 4, 5300)
    for phase, group in (("train", blind), ("full", full), ("fold", four)):
        group["sightlines"] = stage(phase, phase + "_sightlines", [
            "sightlines.py", group["model"], group["geometry"], group["release"] / "identity.npz"], 1, 4500)
    full["trajectory"] = stage("full", "full_trajectory", [
        "trajectory_view.py", full["model"], full["release"] / "identity.npz", bg], 1, 1600)
    comparisons = stage("eval", "held_views", ["held_view.py", independent], 1, 1150)
    full["rigid_clock"] = stage("full", "full_rigid_clock", [
        "rigid_clock.py", full["model"]], 1, 3450)
    # 两个时差诊断只写条件复核，不回写任何图像测量或已经冻结的三维解。
    for scope, group in (("fold", four), ("full", full)):
        group["clock_transfer"] = stage(scope, scope+"_clock_transfer", [
            "clock_transfer.py", group["model"], "--scope", scope], 1, 3450)
    full["camera_replay"] = stage("full", "full_camera_replay", [
        "camera_replay.py", full["model"], full["release"] / "identity.npz", bg], 1, 1570)
    full["pair_pose"] = stage("full", "full_pair_pose", [
        "pair_pose.py", full["model"], full["group_selection"] / "selection.json"], 1, 1460)
    return dict(manifest=split / "split" / "manifest.json", training=blind,
                held=trial, track_labels=paths, track_comparison=track_trial, diagnosis=diagnosis,
                simultaneous=transfer, reconstruction=full,
                temporal_training=four, temporal_validation=independent, comparisons=comparisons)


class StopAfterStage(Exception):
    """用户指定只运行到某个阶段。"""


def execute(stage, through=None, hold_camera=3):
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
        result = algorithm(dispatch, hold_camera)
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


def link_views(release, trajectory, review):
    """在本轮输出目录用硬链接关联离线页面，保留单独打开和下载的能力。"""
    for source, folder in ((release/"viewer.html", trajectory), (release/"viewer.html", review),
                           (trajectory/"trajectory.html", review)):
        if source.is_symlink() or not source.is_file() or not folder.is_dir():
            raise ValueError("查看器输出不完整")
        os.link(source, folder/source.name)


def run(source, root, jobs, video, through, hold_camera=3):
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
        table = root / "fold" / "fold_index" / "manifest.json" if phase == "fold" and name != "fold_index" else split
        runtime_phase = "full" if phase == "fold" else phase
        env = dict(os.environ, PHASE=runtime_phase, THREAD_LIMIT=str(limit), RAW=str(raw), OUTPUT=str(folder),
                   SPLIT=str(table), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", TZ="Asia/Shanghai",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                   OPENCV_OPENCL_RUNTIME="disabled", OPENCV_FFMPEG_THREADS="1", CUDA_VISIBLE_DEVICES="")
        print(datetime.now(BEIJING).isoformat(), name, str(folder), flush=True)
        with (folder / "console.log").open("x", encoding="utf-8") as fp:
            subprocess.run(cmd, env=env, cwd=SOURCE, check=True, stdout=fp, stderr=subprocess.STDOUT)
        return folder

    if video:
        raw = stage("decode", "videos", ["videos.py", source], 4, 5000) / "frames"
    report = execute(stage, through, hold_camera)
    with (root / "run.json").open("x", encoding="utf-8") as fp:
        json.dump(report, fp, default=str, allow_nan=False, indent=2, ensure_ascii=False)
    if "results" in report:
        full = report["results"]["reconstruction"]
        link_views(full["release"], full["trajectory"], full["camera_replay"])
        print("离线查看器", full["release"] / "viewer.html")
        print("四路同步回放", full["camera_replay"] / "camera_replay.html")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, epilog="目录按名称排序。每路帧目录含 frames.csv，列为 index、timestamp（纳秒）、file。输出须为新路径。")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--frames", type=Path, help="只含四个原始相机帧目录的根目录")
    group.add_argument("--videos", type=Path, help="只含四个原始视频的目录")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--through", choices=names())
    parser.add_argument("--hold-camera", type=int, default=3, choices=range(4),
                        help="留出按原始文件名排序的第几路相机，从 0 开始计数")
    opts = parser.parse_args()
    run(opts.frames or opts.videos, opts.out, opts.jobs, opts.videos is not None, opts.through, opts.hold_camera)
