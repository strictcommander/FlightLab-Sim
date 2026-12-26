"""封存后用互不相交的时段和身份做归因实验。此处不写回任何位置或模型。"""
from pathlib import Path
import os
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from clips import manifest, write_json
from grow import load_map
from identity import summary


def audit(frozen, check, out):
    if os.environ["PHASE"] != "eval":
        raise PermissionError("此实验只能在独立评测区运行")
    r, points, poses, q, ref, base = load_map(frozen)
    meta = manifest()
    cam = meta["blind"]
    if np.any(q[:, 1] == cam):
        raise ValueError("建图含检验机数据")
    with np.load(check, allow_pickle=False) as data:
        a = data["camera"]
    if len(a) == 0 or np.any(a[:, 1] != cam):
        raise ValueError("没有可用的留机外观对应")
    ti = a[:, 0].astype(int)
    ids = a[:, 2].astype(int)
    radius = a[:, 8]
    seen = a[:, 11].astype(bool) & a[:, 12].astype(bool)
    timeblock = (ti >= len(meta["frames"]) / 2).astype(int)
    group = ids % 2
    world = np.vstack([poses[t][0] @ points[j] + poses[t][1] for t, j in zip(ti, ids, strict=True)])
    uv = np.ascontiguousarray(a[:, 6:8])
    original = a[:, 9]
    estimates = np.full(len(ti), np.nan)
    status = []
    # 每个区域都只用时间半段和点号分组同时相反的对应诊断固定外参偏差。
    # 只保存聚合结果，不向建图进程提供新相机解或匹配表。
    for h in range(2):
        for g in range(2):
            train = (timeblock != h) & (group != g)
            test = (timeblock == h) & (group == g)
            record = dict(time_half=h, id_group=g, training=int(train.sum()), checked=int(test.sum()))
            status.append(record)
            if train.sum() < 6 or not test.any():
                record["status"] = "insufficient"
                continue
            cv2.setRNGSeed(0)
            R = r["R"][cam]
            T = r["t"][cam]
            K = r["K"][cam]
            dist = r["dist"][cam]
            gate = float(np.median(radius[train]))
            valid, rot, t, hit = cv2.solvePnPRansac(
                world[train], uv[train], K, dist, flags=cv2.SOLVEPNP_AP3P,
                iterationsCount=5000, reprojectionError=gate, confidence=.999)
            if not valid or len(hit) < 6:
                record["status"] = "not_observable"
                continue
            A = cv2.Rodrigues(rot)[0]
            pos = -A.T @ t.ravel()
            pred = cv2.projectPoints(world[test], rot, t, K, dist)[0].reshape(-1, 2)
            residual = np.linalg.norm(pred - uv[test], axis=1)
            estimates[test] = residual
            record.update(status="posthoc_only", consensus=len(hit), radius_px=gate,
                          rotation_difference_deg=float(np.degrees(Rotation.from_matrix(A @ R.T).magnitude())),
                          center_difference_rel=float(np.linalg.norm(pos + R.T @ T)),
                          before_px=summary(original[test]), after_px=summary(residual),
                          negative_depth=int(((world[test] @ A.T + t.ravel())[:, 2] <= 0).sum()))

    def describe(mask):
        ok = mask & np.isfinite(estimates)
        return dict(total=int(mask.sum()), checked=int(ok.sum()), frozen=summary(original[ok]),
                    alternate=summary(estimates[ok]), within_before=int((original[ok] <= radius[ok]).sum()),
                    within_after=int((estimates[ok] <= radius[ok]).sum()),
                    improved=int((original[ok] > estimates[ok]).sum()),
                    worsened=int((original[ok] < estimates[ok]).sum()))

    report = dict(folds=status, all_rows=describe(np.ones(len(ti), bool)), repeat_supported=describe(seen),
                  purpose="事后诊断，使用了留出机观测。禁止用作原盲测、整段重建或相机参数输入。")
    write_json(out / "diagnosis.json", report)
    print("固定外参敏感性", report["all_rows"])
    print("高支持组", report["repeat_supported"])


if __name__ == "__main__":
    audit(*sys.argv[1:], Path(os.environ.get("OUTPUT", "/out")))
