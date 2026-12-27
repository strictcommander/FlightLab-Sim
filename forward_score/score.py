"""对一次已封存的同步采集做独立核验。输入目录只读，输出目录必须全新。"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time

import numpy as np

from contracts import Seal, capture, estimates, require
from matching import BLOCK, PIXEL_LIMIT, associate, camera_errors, position, split
from metrics import group, per_frame
from reference import reference
from provenance import provenance


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def status(b, m, p, groups):
    if not b.delivered:
        return "no_submission"
    if not groups["evaluation"].any():
        return "no_evaluation_frames"
    if not (m.locked >= 0).any():
        return "no_identity"
    if not p.fit["solved"]:
        return "no_body_transform"
    if not b.solved[groups["evaluation"]].any():
        return "no_evaluation_pose"
    return "scored"


def score(folder, out):
    start, started = time.monotonic(), now()
    seal = Seal(folder)
    out = Path(out).absolute()
    require(not out.exists() and not out.is_symlink(), "输出目录已存在")
    require(out.parent.resolve(strict=True) == out.parent and not out.is_relative_to(seal.root),
            "评分输出必须与采集隔离")
    cal, ticks = capture(seal)
    b = estimates(seal, cal, ticks)
    origin = provenance(seal, cal, ticks, b)
    groups = split(b)
    seal.ready = True
    t = reference(seal, cal, ticks)
    m = associate(t, b, groups["reference"])
    p = position(t, b, m)
    report = dict(
        format_version=1, started_bjt=started, pid=os.getpid(), batch=seal.root.name,
        provenance=origin, solver_version=seal.meta["version"], sealed_status=seal.status,
        reason=seal.meta.get("reason") if not b.delivered else None,
        reference_camera=seal.meta["reference_camera"], status=status(b, m, p, groups),
        clock="synchronous_mid_exposure", cameras=cal.names, frame_count=len(ticks),
        rules=dict(radius_px=PIXEL_LIMIT, block_frames=BLOCK, votes_min=2,
                   scale=1., world_transform="input_calibration_only", fit_per_frame=False,
                   body_transform="one_rigid_fit_on_reference_identities",
                   pixel_metric="all_visible_locked_observations_without_distance_cut",
                   center_visibility="front_and_in_frame_and_not_occluded",
                   percentile="linear"),
        ids=dict(truth=len(t.names), output=len(b.names), locked=int((m.locked >= 0).sum()),
                 missing_truth=len(t.names) - int((m.locked >= 0).sum()),
                 unlocked_output=int((m.locked < 0).sum()), reference_conflicts=m.conflicts),
        alignment={k: v for k, v in p.fit.items() if k not in ("rotation", "translation_m")},
        calibration=camera_errors(cal, t.cameras),
        sets={name: group(t, b, m, p, selected) for name, selected in groups.items()})
    frames = list(per_frame(t, b, m, p, groups))
    seal.verify()
    report.update(input_files_checked=len(seal.files), checked_bjt=now(),
                  scoring_seconds=time.monotonic() - start)
    # 证据包含真实对应关系，必须和求解器、开发区、发布目录隔离。
    out.mkdir(mode=0o700)
    with (out / "private_evidence.npz").open("xb") as f:
        np.savez_compressed(
            f, truth_ids=np.array(t.names, str), output_ids=np.array(b.names, str),
            cameras=np.array(cal.names), frame=np.arange(len(ticks)), ticks=ticks,
            reference=groups["reference"], held=groups["held"], visible=t.visible,
            observable=t.observable, output_solved=b.solved, projection_owner=m.owners,
            raw_peaks=b.peak, disputed=b.disputed, votes=m.votes, margin=m.margin, mapping=m.locked,
            external_from_reference=b.transform, body_rotation=p.fit.get("rotation", np.empty((0, 3))),
            body_translation=p.fit.get("translation_m", np.empty(0)), pixel_xy_px=m.delta,
            pixel_px=m.pixel, centroid_px=m.centroid, triangulation_state=b.status.astype(str),
            mapped_observable=p.possible, direct_mm=p.direct, rigid_mm=p.rigid,
            trajectory_mm=p.translation, rotation_deg=p.attitude)
    with (out / "frames.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(frames[0]))
        writer.writeheader()
        writer.writerows(frames)
    with (out / "report.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, default=encode, ensure_ascii=False, indent=2)
        f.write("\n")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="含 frozen.json 的单批次目录")
    cli.add_argument("out", type=Path, help="新建的独立评分目录")
    args = cli.parse_args()
    os.umask(0o077)
    result = score(args.folder, args.out)
    print(result["checked_bjt"], result["status"], args.out / "report.json", flush=True)


if __name__ == "__main__":
    main()
