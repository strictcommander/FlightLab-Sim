"""按不同点号比较描述子，保存外观阶段的判定分母，不使用三维投影纠错。"""
import numpy as np


def neighbors(lookup, desc, diagnostics):
    labels, bank, tree = lookup
    # 稀疏查询用同一个近似近邻索引。若前 k 个都属于一个点，就扩大查询，
    # 直到找到另一点的实测描述子。另一点不存在时，不构造无穷大的比较距离。
    if not len(labels) or np.min(labels) == np.max(labels):
        raise ValueError("外观库需包含至少两个点号")
    n = len(desc)
    todo = np.arange(n)
    best = np.full((n, 2), -1, np.int64)
    dist = np.empty((n, 2), np.float64)
    k = min(8, len(bank))
    while len(todo):
        pending = []
        # 只限制中间数组的尺寸，所有查询采用同一判定。
        step = max(1, 1048576 // k)
        for start in range(0, len(todo), step):
            part = todo[start:start+step]
            ix, score = tree.knnSearch(np.ascontiguousarray(desc[part]), k, params={"checks": max(80, k)})
            if np.any((ix < 0) | (ix >= len(labels))) or not np.all(np.isfinite(score)) or np.any(score < 0):
                raise ValueError("近邻索引或距离异常")
            if np.any(score[:, 1:] < score[:, :-1]):
                raise ValueError("近邻返回顺序异常")
            hits = labels[ix]
            other = hits != hits[:, :1]
            j = np.argmax(other, axis=1)
            ok = j > 0
            row = np.flatnonzero(ok)
            asked = part[row]
            best[asked, 0] = hits[row, 0]
            best[asked, 1] = hits[row, j[row]]
            dist[asked, 0] = score[row, 0]
            dist[asked, 1] = score[row, j[row]]
            pending.append(part[~ok])
        todo = np.concatenate(pending)
        if k == min(8, len(bank)):
            diagnostics["without_alternative_initially"] = int(len(todo))
        if k == len(bank) and len(todo):
            raise ValueError("已检查完整库，仍缺少对应的竞争点")
        diagnostics["greatest_k"] = int(k)
        k = min(k*2, len(bank))
    if np.any(best < 0) or np.any(best[:, 0] == best[:, 1]):
        raise ValueError("点号或负例错误")
    return best, dist


def assignments(lookup, raw_ids, descriptors, diagnostics=None):
    # 统计每个层级的分母。一个原始检测的多个方向共享一次决策。
    doc = {} if diagnostics is None else diagnostics
    raw_ids = np.asarray(raw_ids, dtype=np.int64)
    if raw_ids.shape != (len(descriptors),) or np.any(raw_ids < 0):
        raise ValueError("检测号与描述子不对应")
    doc.update(descriptors=len(raw_ids), with_feature=0, without_alternative_initially=0, greatest_k=0,
               tied=0, ratio_failed=0, distance_failed=0, competing=0, contested_tie=0, assigned=0)
    if not len(raw_ids):
        return np.empty((0, 2), np.int64)
    ids, distance = neighbors(lookup, descriptors, doc)
    raw = np.repeat(raw_ids, 2)
    score = distance.ravel()
    alternatives = ids.ravel()
    # 同一原始检测内，跨方向以点号为单位取最短距离。
    order = np.lexsort((score, alternatives, raw))
    sorted_raw, sorted_id = raw[order], alternatives[order]
    distinct = order[np.r_[True, (np.diff(sorted_raw) != 0) | (np.diff(sorted_id) != 0)]]
    ordered = distinct[np.lexsort((alternatives[distinct], score[distinct], raw[distinct]))]
    start = np.flatnonzero(np.r_[True, np.diff(raw[ordered]) != 0])
    if np.any(np.diff(np.r_[start, len(ordered)]) < 2):
        raise ValueError("原始检测的竞争点不完整")
    j, j2 = ordered[start], ordered[start+1]
    doc["with_feature"] = len(j)
    same = score[j] == score[j2]
    test = score[j] < .84**2 * score[j2]
    close = score[j] < .38
    doc["tied"] = int(same.sum())
    doc["ratio_failed"] = int((~test & ~same).sum())
    doc["distance_failed"] = int((test & ~close).sum())
    good = test & close
    j, j2 = j[good], j2[good]
    # 一点只保留距离比严格最小的那次检测。完全并列时判为无法区分。
    ratio = score[j] / score[j2]
    ranked = np.lexsort((ratio, alternatives[j]))
    candidates = alternatives[j][ranked]
    first = np.flatnonzero(np.r_[True, np.diff(candidates) != 0]) if len(ranked) else np.empty(0, int)
    ties = np.zeros(len(first), dtype=bool)
    shared = np.flatnonzero(np.diff(np.r_[first, len(ranked)]) > 1)
    ix = first[shared]
    ties[shared] = ratio[ranked[ix]] == ratio[ranked[ix+1]]
    accepted = j[ranked[first[~ties]]]
    doc["competing"] = len(j) - len(first)
    doc["contested_tie"] = int(ties.sum())
    doc["assigned"] = len(accepted)
    if sum(doc[k] for k in ("tied", "ratio_failed", "distance_failed", "competing", "contested_tie", "assigned")) != doc["with_feature"]:
        raise ValueError("外观判定计数不闭合")
    return np.column_stack((alternatives[accepted], raw[accepted]))
