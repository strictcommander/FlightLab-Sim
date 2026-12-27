"""冻结模型的独立评估入口。评估端可读真值，求解器不得挂载本程序的输入真值与输出。"""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time

import numpy as np

import audit_effects
from audit_geometry import Aligned
from audit_identity import LABELS, Match
from audit_input import Frozen, GROUPS, Truth, check


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


def convert(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def evidence(t, m, match, a):
    return dict(truth_ids=np.asarray(t.ids), stream_ids=np.asarray(t.names),
       group_names=np.asarray(GROUPS), state_names=np.asarray(LABELS), camera_slots=m.slots,
       manifest_frames=t.frames, ticks_ns=t.ticks, row_original=m.rows, row_detection_xy=m.xy,
       row_group=m.groups, row_state=match.state, row_owner=match.owner, row_opportunity=match.hit,
       row_center_error_px=match.centroid, row_surface_radius_m=match.radial,
       row_detection_multiplicity=match.det_mult, row_model_multiplicity=match.point_mult,
       row_truth_multiplicity=match.mult, row_unique=match.unique, row_correct=match.correct,
       opportunity_index=t.opportunities, opportunity_group=match.opp_group,
       opportunity_eligible=match.eligible, opportunity_hit_count=match.hits, opportunity_credited=match.credited,
       model_to_truth=match.map, truth_to_model=match.inverse, fit_votes=match.votes,
       assignment_margin=match.margin, all_support_counts=match.incidence,
       aligned_point_error_m=a.error, body_fit_mask=a.fit, body_hold_truth_mask=a.body_hold,
       solved_times=m.times, pose_angle_deg_origin_m=a.pose_error,
       center_error_m=a.center_error, orientation_error_deg=a.axis_error)


NOTES = dict(
    visibility="真值中心在画内且未被遮挡才是一次可见机会。连续检测中心射线必须首先落在该圆盘上，非最近邻认领。",
    coverage="只评估模型文件交付的检测行，不推断未交付候选。漏检为应观测机会中没有归属命中的次数。重复命中只计一次覆盖，身份不给重复行加分。",
    denominator="几何检测和传感器分区的分母分别列出。无可用位姿或相机时不填补。预测的缺失原因可重叠，unavailable_union 仅计一次。",
    relabel="精确率分母为全部提交行，召回率分母为本模式应观测的全部可见机会。事后同分区重排只给解释性上界，不替换冻结配对。",
    model="真值各机分别用 fx、fy、主点与 k1，模型按 K 和 OpenCV 五项顺序；等焦距且仅前两项非零时等价于 v4 投影。",
    split="association 为训练时刻偶位的非留机观测，其余组不用于编号匹配。other_train 与之仅在评估对齐上独立，求解器可见性由 mode 决定。",
    statuses="ok 表示能够完成全套计算，非精度认证。partial 为部分指标不可得。failed 为模型、分区、编号或证据无法支持本次评估。",
    array_keys="evidence.npz 保持原行次序。真值下标指向 truth_ids，-1 为未确定。opportunity_index 为公共时刻、清单机位、真值下标。",
    errors="forecast_index 索引可见机会，measured_index 索引检测行。pixel_delta 的轴为替换掩码、样本、横纵像素。NaN 为不可计算，禁止按零误差计。",
    clock="逐帧核对共同帧号和时钟。此同步采集不估计潜在时间偏移，不对缺帧插值。")


def evaluate(truth, model, manifest, out, mode="auto"):
    check(mode in ("auto", "train", "fold", "full"), "模式无效")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out/"report.json", out/"evidence.npz"]
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("评估输出已有文件，不能覆盖")
    start = time.monotonic()
    report = dict(status="failed", version=1, started_bjt=now(), process=os.getpid(),
                  requested_mode=mode, notes=NOTES, stage="truth")
    # 先固定真值分母。模型缺失、结果非法或无关联时，仍写出该批可见机会数和失败阶段。
    try:
        t = Truth(truth, manifest)
        report["census"] = t.census()
        report["stage"] = "model"
        m = Frozen(model, t, mode, report)
        report["stage"] = "association"
        match = Match(t, m, report)
        report["stage"] = "alignment"
        aligned = Aligned(t, m, match, report)
        arrays = evidence(t, m, match, aligned)
        report["stage"] = "projection"
        audit_effects.audit(t, m, match, aligned, report, arrays)
        report["stage"] = "evidence"
        with paths[1].open("xb") as fp:
            np.savez(fp, **arrays)
        report["evidence_bytes"] = paths[1].stat().st_size
        report["stage"] = "complete"
        issues = []
        if aligned.world is None:
            issues.append("非留机光心无法确定唯一世界对齐")
        if aligned.body is None:
            issues.append("无法确定唯一机体系对齐")
        if np.any(m.camera < 0):
            issues.append("模型未提供全部机位参数")
        if np.any((m.pose < 0) & np.any(m.eligible, axis=1)):
            issues.append("应求解时段存在缺失位姿")
        if np.any(match.inverse < 0):
            issues.append("部分真值点缺少唯一编号")
        if np.any(match.map < 0):
            issues.append("部分模型编号未锁定")
        if report["predictions"]["all"]["invalid_depth_or_projection"]:
            issues.append("存在非正深度或无效预测")
        report["limitations"] = issues
        if np.any(match.map >= 0):
            report["status"] = "partial" if issues else "ok"
        else:
            report["reason"] = "没有可锁定的跨帧匹配，保留全部分母"
    except (ValueError, KeyError, TypeError, IndexError, OSError, ArithmeticError, np.linalg.LinAlgError) as exc:
        report["status"] = "failed"
        report["reason"] = f"{type(exc).__name__} {exc}"
    report.update(finished_bjt=now(), elapsed_seconds=time.monotonic()-start)
    with paths[0].open("x", encoding="utf-8") as fp:
        json.dump(report, fp, allow_nan=False, ensure_ascii=False, default=convert, indent=2)
        fp.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=["train", "full", "fold"], default="auto")
    args = parser.parse_args()
    os.umask(0o077)
    data = evaluate(**vars(args))
    print(data["finished_bjt"], data["status"], data["stage"], data.get("reason", ""),
          "可见机会", data.get("census", {}).get("visible_opportunities"),
          "锁定编号", data.get("identity", {}).get("locked"), flush=True)
    if data["status"] == "failed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
