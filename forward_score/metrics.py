"""按时段、相机及可观测范围统计。每个计数均来自原始集合，未解和零误差分开。"""
from collections import Counter

import numpy as np

from contracts import require
from matching import events
from audit_input import div, stats


def measure(array, select, denominator, model, cameras):
    """误差过大或争议不会移出样本。空集合没有均值。极值保留原帧号和提交编号。"""
    use = np.asarray(select, bool) & np.isfinite(array)
    require(not np.any(np.isinf(array)), "误差溢出")
    values = array[use]
    require(len(values) <= denominator, "可比较数超过分母")
    info = dict(n=len(values), denominator=denominator, coverage=div(len(values), denominator),
                mean=None, median=None, p95=None, max=None, worst=None)
    if len(values):
        info.update(stats(values))
        loc = np.unravel_index(np.where(use, array, -np.inf).argmax(), array.shape)
        worst = dict(frame=int(loc[0]))
        if array.ndim == 3:
            worst["camera"] = cameras[loc[1]]
        if array.ndim > 1:
            worst["output_id"] = model.names[loc[-1]]
        info["worst"] = worst
    return info


def images(t, b, match, sel, camera=None):
    mask = np.repeat(sel[:, None], len(t.cameras.names), axis=1)
    if camera is not None:
        mask &= np.arange(mask.shape[1]) == camera
    visible = int(t.visible[mask].sum())
    rows = (b.peak >= 0) & mask[..., None]
    raw = int(match.raw[mask].sum())
    found = int(match.pairs[mask].sum())
    unique = (match.owners >= 0) & rows
    named = unique & (match.locked >= 0)
    correct = int((named & (match.owners == match.locked)).sum())
    wrong = int(named.sum()) - correct
    unknown = int(unique.sum() - named.sum())
    ambiguous = found - int(unique.sum())
    require(0 <= int(unique.sum()) <= found <= min(raw, visible), "检测配对数量错误")
    group = dict(frames=int(sel.sum()), images=int(mask.sum()), visible=visible,
                 visible_without_area=int((t.visible[mask] & (t.area[mask] == 0)).sum()),
                 area_without_visible=int((~t.visible[mask] & (t.area[mask] > 0)).sum()),
                 measured=int(rows.sum()), raw_peaks=raw, repeated_rows=int(rows.sum()) - raw,
                 disputed=int((rows & b.disputed).sum()), matched=found,
                 missed=visible - found if b.delivered else None,
                 false_positive=raw - found if b.delivered else None,
                 recall=div(found, visible) if b.delivered else None,
                 precision=div(found, raw), unique=int(unique.sum()),
                 identity_correct=correct, identity_wrong=wrong, identity_unlocked=unknown,
                 ambiguous_pairs=ambiguous, identity_judged=correct + wrong,
                 identity_not_judged=int(rows.sum()) - correct - wrong,
                 identity_accuracy=div(correct, correct + wrong),
                 identity_precision=div(correct, int(rows.sum())),
                 identity_coverage=div(correct, visible),
                 identity_missing=visible - correct if b.delivered else None)
    group["pixel_px"] = measure(match.pixel, rows, visible, b, t.cameras.names)
    group["centroid_px"] = measure(match.centroid, rows, visible, b, t.cameras.names)
    use = rows & np.isfinite(match.pixel)
    group["signed_xy_px"] = match.delta[use].mean(0) if use.any() else None
    group["over_1px"] = int((use & (match.pixel > 1.)).sum())
    group["mapped_invisible"] = int((rows & (match.locked >= 0) & ~use).sum())
    group["unmapped_rows"] = int((rows & (match.locked < 0)).sum())
    require(group["measured"] == group["unmapped_rows"] + group["mapped_invisible"]
            + group["pixel_px"]["n"], "实测行计数不守恒")
    return group


def spatial(t, b, m, p, sel):
    views = t.visible[sel].sum(axis=1)
    total = views.size
    possible = int(t.observable[sel].sum())
    multi = int((views >= 2).sum())
    attempted = sel[:, None]
    direct = np.isfinite(b.tri[..., 0]) & attempted
    predicted = np.isfinite(b.rigid[..., 0]) & attempted
    only = predicted & ~direct
    mapped = m.locked >= 0

    def metric(a, use, denom):
        return measure(a, use, denom, b, t.cameras.names)

    hit = int((direct & p.possible).sum())
    hyp = int((only & p.possible).sum())
    extra = int((direct & ~p.possible & mapped).sum())
    measured = int(direct.sum())
    missed = possible - hit - hyp
    unknown = total - int((direct & mapped).sum()) - int((only & mapped).sum())
    require(missed >= 0 and unknown >= 0, "三维覆盖计数错误")
    return dict(total_point_times=total, invisible=int((views == 0).sum()), single=int((views == 1).sum()),
                multi=multi, degenerate=multi - possible, observable=possible, unobservable=total - possible,
                direct_submitted=measured, direct_unmapped=int((direct & ~mapped).sum()),
                direct_on_unobservable=extra, direct_on_observable=hit,
                observable_without_direct=possible - hit, observable_rigid_only=hyp,
                observable_neither=missed, unmapped_truth_times=int(sel.sum()) * (len(t.names) - int(mapped.sum())),
                rigid_only_submitted=int(only.sum()), rigid_only_unmapped=int((only & ~mapped).sum()),
                neither_or_unmapped=unknown,
                submitted_status=dict(Counter(b.status[sel].ravel().tolist())),
                direct_mm=metric(p.direct, direct & p.possible, possible),
                direct_all_mapped_mm=metric(p.direct, direct, total),
                rigid_only_mm=metric(p.rigid, only, total),
                rigid_on_observable_without_direct_mm=metric(p.rigid, only & p.possible, possible - hit),
                rigid_only_unobservable_mm=metric(p.rigid, only & ~p.possible, total - possible),
                rigid_all_mm=metric(p.rigid, predicted, total))


def group(t, b, m, p, sel):
    count = int(sel.sum())
    solved = int(b.solved[sel].sum())
    by_camera = {name: images(t, b, m, sel, k) for k, name in enumerate(t.cameras.names)}
    img = images(t, b, m, sel)
    require(all(img[key] == sum(row[key] for row in by_camera.values())
                for key in ("visible", "measured", "matched", "identity_correct", "identity_wrong")),
            "各机合计与总表不一致")
    return dict(frames=np.flatnonzero(sel), count=count, solved=solved, missing=count - solved,
                solve_rate=div(solved, count), image=img, cameras=by_camera,
                track_events=events(m, sel), points=spatial(t, b, m, p, sel),
                trajectory_mm=measure(p.translation, sel, count, b, t.cameras.names),
                rotation_deg=measure(p.attitude, sel, count, b, t.cameras.names))


def per_frame(t, b, m, p, groups):
    """逐帧保留覆盖和异常。只给误差，省去真值坐标和编号映射。"""
    def mean(a):
        good = np.isfinite(a)
        return float(a[good].mean()) if good.any() else None

    for i in range(len(t.times)):
        direct = p.direct[i, p.possible[i]]
        only = ~np.isfinite(b.tri[i, :, 0])
        named = (m.owners[i] >= 0) & (m.locked >= 0)
        hit = int(m.pairs[i].sum())
        seen = int(t.visible[i].sum())
        yield dict(frame=i, reference=int(groups["reference"][i]),
                   held=int(groups["held"][i]) if b.delivered else None,
                   pose_solved=int(b.solved[i]), visible=seen, measured=int((b.peak[i] >= 0).sum()),
                   geometric_hits=hit, unique_peaks=int(m.raw[i].sum()),
                   correct=int((named & (m.owners[i] == m.locked)).sum()),
                   wrong=int((named & (m.owners[i] != m.locked)).sum()),
                   pixel_n=int(np.isfinite(m.pixel[i]).sum()), pixel_mean_px=mean(m.pixel[i]),
                   observable=int(t.observable[i].sum()), direct_n=int(np.isfinite(direct).sum()),
                   direct_mean_mm=mean(direct), rigid_only_n=int(np.isfinite(p.rigid[i, only]).sum()),
                   rigid_only_mean_mm=mean(p.rigid[i, only]),
                   trajectory_mm=mean(p.translation[i:i+1]), rotation_deg=mean(p.attitude[i:i+1]))
