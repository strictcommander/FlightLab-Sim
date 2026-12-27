"""保留原始分母。按真实可见机会、检测行分别计算固定参数替换和非线性耦合。"""
import numpy as np

from audit_input import act, check, div, group_masks, project, stats


FACTORS = ("intrinsics", "extrinsics", "body_points", "poses", "identity")


def valid_pixel(uv, size):
    return np.all((uv >= -.5) & (uv < size - .5), axis=1)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def frozen_pixel(m, i, c, j):
    p, a = m.pose[i], m.camera[c]
    world = act(m.rot[p], m.xyz[j], m.pos[p])
    return project(act(m.R[a], world, m.t[a]), m.K[a], m.dist[a])


def cuboid(tr, m, match, align, indices, model_id):
    """置位用估计量，清位用真值。身份替换改为查询同一份冻结地图中的正确编号。"""
    i, c, h = indices.T
    a, p = m.camera[c], m.pose[i]
    correct = match.inverse[h]
    n = 4 if model_id is None else 5
    errors = np.empty((2**n, len(i), 2))
    for bits in range(2**n):
        j = model_id if bits & 16 else correct
        X = align.xyz[j] if bits & 4 else tr.xyz[match.map[j]]
        world = act(align.rot[p], X, align.pos[p]) if bits & 8 else act(tr.rot[i], X, tr.pos[i])
        local = act(align.R[a], world, align.t[a]) if bits & 2 else act(tr.R[c], world, tr.t[c])
        uv = project(local, m.K[a], m.dist[a]) if bits & 1 else project(local, tr.K[c], tr.dist[c])
        errors[bits] = uv - tr.uv[i, c, h]
    check(np.all(np.abs(errors[0]) < 1e-7), "全真值替换无法复现真实像点")
    raw = frozen_pixel(m, i, c, correct if model_id is None else model_id)
    check(np.allclose(errors[-1], raw-tr.uv[i, c, h], equal_nan=True, atol=1e-8, rtol=1e-10),
          "全估计量替换无法复现冻结结果")
    return errors


def mobius(x):
    """子集差分。每项都是在更低阶影响之外的剩余量，包括高阶交互。"""
    out = x.copy()
    step = 1
    while step < len(out):
        for begin in range(0, len(out), 2*step):
            out[begin+step:begin+2*step] -= out[begin:begin+step]
        step *= 2
    return out


def summary(errors, indices, groups, scope, arrays, tag):
    masks = len(errors)
    total = masks - 1
    factors = FACTORS[:total.bit_length()]
    result = dict(factors=factors, all_estimated_mask=total, groups={})
    pixel = norm(errors)
    terms = mobius(errors)
    upper = norm(terms).sum(axis=0)
    arrays[tag+"_index"] = indices
    arrays[tag+"_pixel_delta"] = errors
    arrays[tag+"_upper_px"] = upper
    for name, possible in group_masks(groups):
        selected = possible[indices]
        all_count = int(possible.sum())
        available = int(selected.sum())
        record = result["groups"][name] = dict(denominator=all_count, matched=available,
            unassessable=all_count-available, coverage=div(available, all_count))
        if not available:
            continue
        value = pixel[:, selected]
        record["invalid_per_mask"] = np.sum(~np.isfinite(value), axis=1)
        record["frozen_error_px"] = stats(value[total])
        record["one_factor_replaced_px"] = {
            k: stats(value[total ^ (1 << q)]) for q,k in enumerate(factors)}
        if not np.isfinite(value).all():
            record["reason"] = "有替换组合不产生有限正深度投影，本组不报告耦合或上界"
            continue
        mse = np.mean(value**2, axis=1)
        interaction = mobius(mse)
        bound = upper[selected]
        check(np.isclose(interaction.sum(), mse[total], atol=1e-8, rtol=1.e-10), "误差分解未闭合")
        check(np.all(bound + 1e-8 >= value[total]), "向量分解上界错误")
        record.update(mse_px2_by_mask=mse, signed_interactions_px2=interaction,
                      vector_upper_px=stats(bound),
                      rms_gain_from_replacement_px={k: np.sqrt(mse[total])-np.sqrt(mse[total ^ (1 << q)])
                                                    for q, k in enumerate(factors)})
    result["scope"] = scope
    return result


def audit(tr, m, match, align, report, arrays):
    i, c, h = tr.opportunities.T
    owner = match.inverse[h]
    enough = (owner >= 0) & (m.camera[c] >= 0) & (m.pose[i] >= 0)
    expected = tr.uv[i, c, h]
    forecast = np.full_like(expected, np.nan)
    forecast[enough] = frozen_pixel(m, i[enough], c[enough], owner[enough])
    good = np.isfinite(forecast).all(axis=1)
    inside = valid_pixel(forecast, tr.size[c])
    error = norm(forecast - expected)
    # 即使没有求解姿态，也可在全真值机体运动上单独测试相机。未提供相机时没有预测。
    isolated = np.full_like(expected, np.nan)
    camera = m.camera[c]
    use_cam = camera >= 0
    if align.world is not None:
        a = camera[use_cam]
        world = act(tr.rot[i], tr.xyz[h], tr.pos[i])
        isolated[use_cam] = project(act(align.R[a], world[use_cam], align.t[a]), m.K[a], m.dist[a])
    regions = list(group_masks(match.opp_group))
    regions += [("camera_"+name, c == a) for a, name in enumerate(tr.names)]
    report["predictions"] = {}
    for name, mask in regions:
        n = int(mask.sum())
        record = report["predictions"][name] = dict(
            opportunities=n, mapped=int((mask & (owner >= 0)).sum()),
            no_model_id=int((mask & (owner < 0)).sum()), no_camera=int((mask & ~use_cam).sum()),
            no_pose=int((mask & (m.pose[i] < 0)).sum()), parameter_complete=int((mask & enough).sum()),
            finite_projection=int((mask & good).sum()), invalid_depth_or_projection=int((mask & enough & ~good).sum()),
            outside=int((mask & good & ~inside).sum()), in_frame=int((mask & inside).sum()),
            finite_coverage=div(int((mask & good).sum()), n), frozen_px=stats(error[mask]),
            camera_only_px=stats(norm(isolated[mask]-expected[mask])))
        record["unavailable_union"] = n - record["finite_projection"]
    arrays.update(opportunity_model_id=owner, opportunity_frozen_uv=forecast,
                  opportunity_truth_uv=expected, opportunity_camera_only_uv=isolated,
                  opportunity_in_frame=inside)
    ii, cc, jj, _ = m.rows.T
    hh = match.owner
    raw = frozen_pixel(m, ii, cc, jj)
    support = hh >= 0
    pixel = np.full_like(raw, np.nan)
    pixel[support] = tr.uv[ii[support], cc[support], hh[support]]
    arrays.update(row_frozen_uv=raw, row_truth_uv=pixel)
    report["map_residual"] = dict(self_reprojection_px=stats(norm(raw-m.xy)),
         true_owner_all_rows_px=stats(norm(raw-pixel)),
         true_owner_supported_px=stats(norm(raw[support]-pixel[support])))
    if align.body is None:
        report["replacements"] = dict(available=False, reason="缺少统一规范，不能混合替换估计与真值")
        return
    # 预测不要求在该视图检测到点。身份误差只有检测实际归属唯一、且两端均有锁定编号时才可替换。
    r = np.flatnonzero(enough)
    obs = np.flatnonzero(match.unique & (match.map[jj] >= 0) & (match.inverse[hh] >= 0))
    effects = report["replacements"] = dict(available=True,
        mask_order="从最低位起，1 为冻结估计，0 为评估器提供的对应真值。身份清位仅改查正确的冻结地图点。",
        interpretation="一个固定分母上的反事实分解，不重新拟合。误差为对真实投影中心的欧氏像素距离。负增益代表补偿。",
        coupling="按位掩码给平均平方误差及其子集差分。交互可有符号，包含所有阶数，求和恢复全估计均方误差。",
        upper="只对可分解样本逐项取像素差向量的子集差分并按三角不等式求和。上界不外推至缺失点、其他运动或机型。")
    effects["forecast"] = summary(cuboid(tr, m, match, align, tr.opportunities[r], None),
         r, match.opp_group, "全部真值可见机会为分母。替换统计限相机、姿态和唯一映射齐全的机会。", arrays, "forecast")
    observed = np.column_stack((ii[obs], cc[obs], hh[obs]))
    effects["measured"] = summary(cuboid(tr, m, match, align, observed, jj[obs]),
         obs, m.groups, "全部原始地图行为分母。替换统计限几何归属唯一且原编号、正确编号均已独立锁定的行。", arrays, "measured")
    effects["measured"]["incorrect_id_rows"] = int(np.sum(match.map[jj[obs]] != hh[obs]))
