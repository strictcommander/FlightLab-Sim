"""核对提交来源、输入隔离和两步调用的接续关系，不执行调用记录中的命令。"""
from pathlib import Path

import numpy as np

from contracts import read, require


def check_mounts(seal, mapping):
    """只核对记录中的路径，不读取挂载清单指向的程序和环境。"""
    raw = seal.root / "capture/raw"
    camera = seal.root / "calibration/cameras_raw4096.json"
    answers = seal.root / "capture/truth"
    writable, sources, targets = [], [], set()
    for entry in mapping:
        src, dst = Path(entry["source"]), Path(entry["target"])
        require(src.is_absolute() and dst.is_absolute() and ".." not in src.parts
                and ".." not in dst.parts and dst not in targets, "挂载方向或路径异常")
        require(not (src.is_relative_to(answers) or answers.is_relative_to(src)),
                "提交的挂载清单包含答案目录或其上层目录")
        require(type(entry["write"]) is bool, "缺少挂载读写权限")
        targets.add(dst)
        if entry["write"]:
            writable.append(src)
        if dst.name == "input":
            require(src == raw and not entry["write"], "调用记录中的原图不属于该批次")
        if dst.parts[-2:] == ("survey", "cameras_raw4096.json"):
            require(src == camera and not entry["write"], "调用记录中的标定不属于该批次")
        if src == raw:
            require(dst.name == "input", "原图挂载目标有误")
        if src == camera:
            require(dst.parts[-2:] == ("survey", "cameras_raw4096.json"), "标定挂载目标有误")
        sources.append(src)
    require(sources.count(raw) == 1 and sources.count(camera) == 1 and
            writable == [seal.root / seal.result], "必须只读本次原图和标定，且只写本次结果")


def provenance(seal, cal, ticks, b):
    root, result = seal.root, seal.result

    def load(name):
        return read(seal.file(result / name))

    def exists(name):
        return (root / result / name).is_file()

    if not b.delivered and not exists("invocation.json"):
        require(not exists("status.json") and not exists("measurement_status.json"),
                "有完成记录却缺少调用记录")
        return dict(state="no_invocation_record", phases=[])

    first = load("invocation.json")
    fold = first["fold"]
    require(type(fold) is int and 0 <= fold < 5, "留段折号异常")
    require(first["stage"] in ("all", "measure") and first["check"] is False,
            "只接受正式原图调用")
    require(first["version"] == seal.meta["version"] and
            first["reference_camera"] == seal.meta["reference_camera"] and
            first["frame_span"] == [0, len(ticks) - 1] and
            len(first["cameras"]) == len(cal.names) and set(first["cameras"]) == set(cal.names),
            "正式调用版本、时段或相机与采集不符")
    check_mounts(seal, first["mounts"])
    phases = []

    def phase(stage, filename):
        if not b.delivered and not exists(filename):
            phases.append(dict(stage=stage, complete=None))
            return False
        rec = load(filename)
        require(rec["stage"] == stage and rec["fold"] == fold and type(rec["complete"]) is bool,
                "阶段记录与正式调用不符")
        require(not rec["complete"] or rec["returncode"] == 0, "阶段完成状态矛盾")
        seconds = float(rec["phase_seconds"])
        require(np.isfinite(seconds) and seconds >= 0, "阶段运行时间无效")
        phases.append(dict(stage=stage, complete=rec["complete"], seconds=seconds))
        return rec["complete"]

    if first["stage"] == "measure":
        measured = phase("measure", "measurement_status.json")
        if exists("reconstruction_invocation.json"):
            second = load("reconstruction_invocation.json")
            keys = ("version", "cameras", "fold", "reference_camera", "frame_span", "mounts", "check")
            require(measured and second["stage"] == "reconstruct"
                    and all(first[k] == second[k] for k in keys), "解算与本次原图测量的来源不一致")
            success = phase("reconstruct", "status.json")
        else:
            require(not exists("status.json"), "缺少解算调用记录")
            success = False
    else:
        success = phase("all", "status.json")
    require(b.delivered == success, "外层封存与正式运行状态不一致")
    if success:
        meta = load("black/封存.json")
        require(meta["version"] == first["version"] and meta["fold"] == fold
                and meta["images"] == ticks.size, "正式封存中的版本、时段或原片数不符")
        require(np.array_equal(b.held, ((np.arange(len(ticks)) // 16) % 5) == fold),
                "逐点表与正式留出段不符")
    return dict(state="verified" if success else "incomplete", fold=fold, phases=phases,
                raw_and_calibration_read_only=True, truth_mount=False)
