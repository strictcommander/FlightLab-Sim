"""仅凭同一台相机的实测外观与往返光流，检验一段轨迹是否支持同一编号。

不读位姿、三维点或预测像素。不填补未指认的检测，并保留全部原始指认。
最优性只针对图像证据之间的整数冲突数，不代表真实点号已被证实。
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

import numpy as np


def _components(graph, vertices):
    left = set(vertices)
    while left:
        node = left.pop()
        block = {node}
        pending = [node]
        while pending:
            neighbors = graph[pending.pop()].intersection(left)
            left.difference_update(neighbors)
            block.update(neighbors)
            pending.extend(neighbors)
        yield block


def _solve(graph, weight, ids):
    """对每个独立分量做精确分支，返回所有最大权独立集的交、并及共同目标值。"""
    order = sorted(ids)
    local = {v:i for i,v in enumerate(order)}
    cost = [weight[v] for v in order]
    adjacency = [sum(1 << local[u] for u in graph[v]) for v in order]
    size = len(order)

    def bits(mask):
        while mask:
            b = mask & -mask
            yield b.bit_length()-1
            mask ^= b

    @lru_cache(maxsize=None)
    def solve(mask):
        if not mask:
            return 0, 0, 0
        reached = 0
        pending = mask & -mask
        while pending:
            b = pending & -pending
            reached |= b
            pending = (pending ^ b) | (adjacency[b.bit_length()-1] & mask & ~reached)
        if reached != mask:
            w, must, may = solve(reached)
            q, fixed, choices = solve(mask ^ reached)
            return w+q, must|fixed, may|choices
        vertex = max(bits(mask), key=lambda i: (adjacency[i]&mask).bit_count())
        flag = 1 << vertex
        # 完全图只容一个编号选择，直接给出所有同分解。
        if all((adjacency[i]&mask) == (mask^(1<<i)) for i in bits(mask)):
            value = max(cost[i] for i in bits(mask))
            tied = sum((1<<i) for i in bits(mask) if cost[i] == value)
            return value, (tied if tied.bit_count()==1 else 0), tied
        w, must, may = solve((mask ^ flag)&~adjacency[vertex])
        w += cost[vertex]
        must |= flag
        may |= flag
        q, fixed, choices = solve(mask ^ flag)
        if w > q:
            return w, must, may
        if w < q:
            return q, fixed, choices
        return w, must&fixed, may|choices

    w, must, may = solve((1<<size)-1)
    states = solve.cache_info().currsize
    solve.cache_clear()
    return w, {order[i] for i in bits(must)}, {order[i] for i in bits(may)}, states


def _labels(tracks, votes):
    # 每个候选是整段直接轨迹的一个外观编号。每个直接观测每次最多一票。
    graph = {key:set() for key in votes}
    conflicts = defaultdict(list)
    for g, j in graph:
        conflicts[(-1,g)].append((g,j))
        for i,_ in tracks[g]:
            conflicts[(i,j)].append((g,j))
    for keys in conflicts.values():
        for a,b in combinations(keys,2):
            graph[a].add(b)
            graph[b].add(a)
    value = states = biggest = parts = 0
    required, possible = set(), set()
    for block in _components(graph, graph):
        parts += 1
        biggest = max(biggest, len(block))
        if len(block) == 1:
            value += votes[next(iter(block))]
            required.update(block)
            possible.update(block)
            states += 1
            continue
        score, locked, feasible, count = _solve(graph, votes, block)
        states += count
        value += score
        required.update(locked)
        possible.update(feasible)
    if any(graph[v]&required for v in required):
        raise ArithmeticError("必选编号存在冲突")
    if sum(votes[v] for v in required)>value or value>sum(votes[v] for v in possible):
        raise ArithmeticError("编号最优性核验失败")
    summary = dict(nodes=len(graph), edges=sum(map(len,graph.values()))//2, components=parts,
                   largest_component=biggest, solved_states=states, maximum_votes=value,
                   minimum_disagreements=int(sum(votes.values())-value),
                   required_hypotheses=len(required), possible_hypotheses=len(possible))
    return dict(required), {g for g,_ in possible}, summary


def reconcile(m, camera, seq, pairs, edges):
    """轨迹只跨原始时钟上相邻的画面。跨空档光流单列，不按连续跟踪计。"""
    frame = np.asarray(m["frames"],np.int64)
    source = np.asarray(m.get("source_indices",np.arange(len(frame))),np.int64)
    if frame.shape != source.shape or np.any(np.diff(frame)<=0) or np.any(np.diff(source)<=0):
        raise ValueError("原片帧号或采集下标不一致")
    keep = set(map(int,seq))
    if len(keep)!=len(seq) or not keep or min(keep)<0 or max(keep)>=len(frame):
        raise ValueError("时间分区错误")
    labels = {}
    for i in seq:
        items = pairs[camera,i]
        if items.ndim!=2 or items.shape[1]!=2 or items.dtype.kind not in "iu" or np.any(items<0):
            raise ValueError("原始指认表格式错误")
        if len(np.unique(items[:,0]))!=len(items) or len(np.unique(items[:,1]))!=len(items):
            raise ValueError("同一原图存在重复指认")
        for j,k in items:
            labels[int(i),int(k)] = int(j)
    parent, child = {}, {}
    gap = 0
    edges = np.asarray(edges)
    if edges.ndim!=2 or edges.shape[1]!=6 or edges.dtype.kind not in "iu":
        raise ValueError("时间联系表格式错误")
    for v in edges:
        i,h,k,l,j,t = map(int,v)
        if i not in keep or h not in keep or i>=h or min(k,l)<0:
            raise ValueError("时间边超出本机分区")
        a,b = (i,k),(h,l)
        if labels.get(a,-1)!=j or labels.get(b,-1)!=t:
            raise ValueError("时间边与原始指认不一致")
        if not (h==i+1 and frame[h]==frame[i]+1 and source[h]==source[i]+1):
            gap += 1
            continue
        if a in child or b in parent:
            raise ValueError("往返光流在同一对时刻不互斥")
        child[a],parent[b] = b,a
    seen = set(labels)|set(child)|set(parent)
    tracks = []
    votes = Counter()
    # 完全没有外观配对的光流路径也保留分母，但不由它推断点号。
    for start in sorted(seen-set(parent)):
        g = len(tracks)
        track = [start]
        while track[-1] in child:
            track.append(child[track[-1]])
        tracks.append(track)
        for v in track:
            if v in labels:
                votes[g,labels[v]] += 1
    if sum(map(len,tracks))!=len(seen) or sum(votes.values())!=len(labels):
        raise ValueError("时间路径与原始投票分母不闭合")
    fixed, possible, stats = _labels(tracks, votes)
    count = Counter()
    output = []
    witnesses = defaultdict(list)
    for g,track in enumerate(tracks):
        selected = fixed.get(g,-1)
        n = sum(v in labels for v in track)
        supporting = votes[g,selected]
        for i,k in track:
            if (i,k) not in labels:
                continue
            j = labels[i,k]
            if selected>=0:
                key = "retained" if selected==j else "changed"
                witnesses[i].append((selected,k))
            else:
                key = "ambiguous" if g in possible else "unassigned"
            count[key] += 1
            additional = supporting-int(selected==j)
            if additional>0:
                count["another_time_same_proposal"] += 1
            output.append((i,camera,g,k,j,selected,n,supporting,additional))
    for i in seq:
        s=witnesses[i]
        if len(set(j for j,_ in s))!=len(s):
            raise ArithmeticError("同一画面内编号竞争未解")
    if sum(count[k] for k in ("retained","changed","ambiguous","unassigned"))!=len(labels):
        raise ArithmeticError("逐观测判定分母不闭合")
    stats.update(tracks=len(tracks), tracks_with_appearance=len({k for k,_ in votes}),
                 assigned=len(labels), continuous_links=len(child), gap_links=gap, links=len(edges),
                 retained=count["retained"], changed=count["changed"],
                 ambiguous=count["ambiguous"], unassigned=count["unassigned"],
                 another_time_same_proposal=count["another_time_same_proposal"],
                 scope="仅使用同机外观和相邻原片的直接往返光流。无原始指认的画面不产生新测点。",
                 objective="每段轨迹可取一个实测点号或未决，同帧同号互斥。最大化保留的原始指认数，只报告所有最优解必选的编号。")
    rows = np.asarray(output,np.int64).reshape(-1,9)
    return {(camera,i):np.asarray(witnesses[i],np.int64).reshape(-1,2) for i in seq}, rows, stats


def compare(raw, alternative):
    """按相机、原时刻和实测检测号对齐两份结果，保留所有失败行及覆盖数。"""
    def summary(r):
        return dict(n=len(r), hits=int(r[:,10].sum()),
                    median_px=float(np.median(r[:,9])) if len(r) else None,
                    p95_px=float(np.percentile(r[:,9],95)) if len(r) else None)
    def index(k):
        return int(k[0]),int(k[1]),int(k[3])
    lookup = {index(row):n for n,row in enumerate(raw)}
    matched = np.array([lookup[index(row)] for row in alternative],int)
    if len(lookup)!=len(raw) or len(np.unique(matched))!=len(matched):
        raise ValueError("存在原始检测重复使用")
    paired = raw[matched]
    if not np.array_equal(paired[:,6:9],alternative[:,6:9]):
        raise ValueError("两组结果未保持同一检测和半径")
    common = np.zeros(len(raw),bool)
    common[matched] = True
    return dict(primary=summary(raw), primary_on_common=summary(paired),
                track_on_common=summary(alternative), unresolved_primary=summary(raw[~common]),
                reassignments=int(np.sum(paired[:,2]!=alternative[:,2])),
                net_hits_with_unresolved_as_misses=int(alternative[:,10].sum()-raw[:,10].sum()))
