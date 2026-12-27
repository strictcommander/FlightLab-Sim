"""用独立线性指派核对最大匹配，并复核冻结、后验和逐行记录的一致性。"""
from pathlib import Path
import csv
from time import monotonic
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from held_camera import check, rounds, table, rate, setup, metadata


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as fp:
        yield from csv.DictReader(fp)


def indexed(path):
    return {int(r["physical_camera"]):r for r in rows(path)}


def match(a):
    # 允许边代价 0，其它边代价 1，正方形指派最小代价等于最少无法命中的行数。
    cost = ((cdist(a[:,4:6],a[:,6:8])>a[None,:,8]) | (a[:,13:14]==0)).astype(np.int8)
    l,r = linear_sum_assignment(cost)
    return len(a)-int(cost[l,r].sum())


def audit(delivery,workspace,base,cv):
    tic = monotonic()
    root,out = setup(delivery,workspace,"verified")
    first, second = Path(base).resolve(strict=True), Path(cv).resolve(strict=True)
    for path in (first,second):
        check(path.parent==out.parent and (path/"audit.json").exists(), "输入不在独立诊断工作区或尚未完整")
    mix = indexed(first/"camera_summary.csv")
    extra = indexed(second/"posterior_camera.csv")
    originals = rows(first/"observations.csv")
    later = rows(second/"posterior_rows.csv")
    frames = {(int(r["physical_camera"]),int(r["index"])):r for r in rows(first/"frames.csv")}
    points = list(rows(first/"points.csv"))
    intervals = list(rows(first/"failure_runs.csv"))
    folds = list(rows(second/"posterior_folds.csv"))
    results, breakdown, periods = [], [], []
    count = tests = checked = 0
    for spec in rounds(root):
        c, m, folder = spec[:3]
        stats, cross = mix[c], extra[c]
        with np.load(folder/"validation.npz",allow_pickle=False) as q:
            a = q["camera"]
        nt = len(m["train"])
        frame0 = m["frames"]
        stream = m["streams"][m["blind"]]
        n = len(a)
        pt = [r for r in points if int(r["physical_camera"])==c]
        fk = [r for r in folds if int(r["physical_camera"])==c]
        check(sum(int(x["pairs"]) for x in pt)==n and len(pt)==int(stats["total_ids"]), "点表数量不符")
        check(len(fk)==4 and not any(int(r["common_ids"])+int(r["common_frames"]) for r in fk), "双重隔离不成立")
        post_hit = total = 0
        is_checked = np.zeros(n,bool)
        for j,raw in enumerate(a):
            r,q = next(originals), next(later)
            i = int(raw[0])
            for z in (r,q):
                check((int(z["physical_camera"]),z["stream"],int(z["source_row"]),int(z["index"]),int(z["frame"]),
                       int(z["id"]),int(z["raw_detection"]))==(c,stream["id"],j,i,frame0[i],int(raw[2]),int(raw[3])),
                      "检测或原始行号丢失")
            check(int(r["tick_ns"])==stream["ticks"][i] and float(r["distance"])==raw[9]
                  and float(q["original_error_px"])==raw[9] and int(q["original_hit"])==raw[10]
                  and int(q["half"])==int(i>=len(frame0)/2) and int(q["id_parity"])==int(raw[2])%2,
                  "时间或误差追溯失败")
            is_checked[j]=bool(int(q["checked"]))
            if is_checked[j]:
                actual = int(float(q["post_error_px"])<=raw[8] and int(q["post_front"])==1)
                check(actual==int(q["post_hit"]), "后验半径命中错误")
                post_hit += actual
        check(post_hit==int(cross["post_hits"]) and int(is_checked.sum())==int(cross["checked"]), "后验分母未保留")
        upper, assigned, no_pose, no_pair, no_hit = 0,0,0,0,0
        for i in m["train"]:
            r = frames[c,i]
            sub = a[a[:,0]==i]
            expected = match(sub)
            check(expected==int(r["max_relabel"]) and len(sub)==int(r["pairs"])
                  and sum(sub[:,10])==int(r["within_radius"]), "独立线性指派与最大基数不一致")
            assigned += len(sub)
            upper += expected
            no_pose += not int(r["located"])
            no_pair += int(r["located"]) and not len(sub)
            no_hit += bool(len(sub)) and not int(r["within_radius"])
            tests += 1
        check(upper==int(stats["max_relabel"]) and assigned==n and n==int(cross["total"]), "全量分母或上限不符")
        total = int(a[:,10].sum())
        check(total==int(stats["within_radius"]), "初始命中数不符")
        for reason, length in (("no_pose",no_pose),("pose_no_assignment",no_pair),("assigned_no_hit",no_hit),
                               ("no_hit_any_cause",no_pose+no_pair+no_hit)):
            items = [x for x in intervals if int(x["physical_camera"])==c and x["reason"]==reason]
            check(sum(int(x["count"]) for x in items)==length and
                  all(int(x["stop_frame"])-int(x["start_frame"])+1==int(x["count"]) for x in items),
                  "连续失败段与逐帧记录不符")
            longest=max((int(x["count"]) for x in items),default=0)
            periods.append(dict(机位=c,相机=stream["id"],原因=reason,帧数=length,连续段数=len(items),
                           最长连续帧=longest,最长段起止="|".join(x["start_frame"]+"-"+x["stop_frame"]
                                                       for x in items if int(x["count"])==longest)))
        count += n
        checked += int(is_checked.sum())
        errs=a[:,9]
        results.append(dict(机位=c,相机=stream["id"],应验帧=nt,无姿态=no_pose,已定位无配对=no_pair,
                       已配对零命中=no_hit,有命中帧=nt-no_pose-no_pair-no_hit,
                       全部配对=n,画外=int(stats["fixed_offsensor"]),重复点号行=int(stats["duplicate_id_rows"]),
                       重复检测行=int(stats["duplicate_detection_rows"]),冻结命中=total,冻结比率=rate(total,n),
                       换号上限=upper,换号上限比例=rate(upper,n),仅换号仍失败=n-upper,
                       投影无候选=int(stats["no_admissible_detection"]),一对一竞争损失=int(stats["competing_projection_loss"]),
                       中位像素=float(np.median(errs)),平均像素=float(np.mean(errs)),
                       P95像素=float(np.percentile(errs,95)),最大像素=float(np.max(errs)),
                       后验可算=int(is_checked.sum()),后验命中=post_hit,后验中位像素=cross["post_px_median"],
                       同组冻结换号上限=cross["frozen_strict_max_relabel"],同组后验换号上限=cross["post_strict_max_relabel"],
                       后验混组宽松上限=cross["post_mixed_max_relabel"]))
        for label, num, den in (("冻结外观","hits","pairs"),
                                ("同帧同集合身份重排上限","max_relabel","pairs"),
                                ("全画幅配对覆盖","on_sensor_assigned","field_on_sensor"),
                                ("全画幅冻结命中覆盖","on_sensor_hit","field_on_sensor"),
                                ("全画幅全暗点空间上限","field_one_to_one","field_on_sensor"),
                                ("全画幅错时空间上限","field_shifted_one_to_one","field_shifted_on_sensor"),
                                ("有支持点画幅空间上限","supported_field_one_to_one","supported_field_on_sensor"),
                                ("有支持点错时空间上限","supported_field_shifted_one_to_one","supported_field_shifted_on_sensor")):
            x,y = int(stats[num]),int(stats[den])
            breakdown.append(dict(机位=c,相机=stream["id"],口径=label,分子=x,分母=y,比例=rate(x,y)))
    check(next(originals,None) is None and next(later,None) is None, "存在无法追溯的剩余观测")
    table(out,"four_cameras",results)
    table(out,"denominators",breakdown)
    table(out,"longest_failures",periods)
    print("独立最大指派核验",tests,"帧，追溯",count,"配对，后验可算",checked,
          "无可用候选",sum(r["投影无候选"] for r in results),
          "竞争损失",sum(r["一对一竞争损失"] for r in results))
    metadata([str(root),str(first),str(second)],out,tic,dict(
        scope="逐行验证两份表的原始编号、时刻、距离和命中。用欧氏距离矩阵和线性指派独立复算每帧冻结上限。未改变任何匹配。",
        counts=dict(tested_frames=tests,original_rows=count,posterior_checked=checked),
        ratios="所有比例以 0 至 1 表示。画幅内分母是全图预测机会，非实际可见点。后验混组允许在同帧使用两套不同外参，不具备可实现性承诺。"))


if __name__=="__main__":
    if len(sys.argv)!=5:
        raise SystemExit("held_verify.py <冻结交付> <工作目录> <冻结统计目录> <后验目录>")
    audit(*sys.argv[1:])
