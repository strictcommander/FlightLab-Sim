"""对齐相同的实测像点，分开统计改号、保留、未决和无位姿。"""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
from math import isclose
from pathlib import Path

import numpy as np

COLUMNS = ("index camera id raw_detection projection_x projection_y measured_x measured_y "
           "radius distance inside supported repeated front").split()
PATHS = "index camera track detection primary proposed assigned_votes winning_votes other_votes".split()
GROUPS = {"kept": "编号保留", "changed": "换了编号", "pending": "未能定号", "no_pose": "没有位姿"}


def require(test, note):
    if not test:
        raise ValueError(note)


def read(file):
    return json.loads(file.read_text("utf8"))


def bounded(before, after, unchanged, changed, pending):
    """在同一锁定映射和同一实测像素下，仅用边际计数给出保证范围。"""
    good, bad, unsupported, doubled, unnamed = (
        "same", "different", "no_unique_visible_support", "duplicate_support", "no_frozen_name"
    )
    for counts, size in ((before, unchanged+changed+pending), (after, unchanged+changed)):
        fields = [counts[k] for k in (good, bad, unsupported, doubled, unnamed)]
        require(all(type(x) is int and x >= 0 for x in fields)
                and sum(fields) == counts["assigned"] == size, "独立核验分母不符")
    # 物理归属按同一实测像素决定，未保留的检测不能改变其余像素的可见归属。
    # 若同一实体原有多个检测，删去其余检测后才可能从重复变成唯一。
    missing = before[unsupported] - after[unsupported]
    removed_duplicates = before[doubled] - after[doubled]
    require(0 <= missing <= pending and removed_duplicates >= 0, "同一检测的支持集合不一致")
    uncertain = removed_duplicates + before[unnamed]

    def interval(lo, hi):
        require(0 <= lo <= hi, "边际计数与固定一一映射矛盾")
        return [lo, hi]

    def transition(source, destination):
        # 改号后两个不同编号不能在同一锁定的一一映射中都指向同一实体。
        # 未改号且原本可核验的行保持原判定。先给所有不确定行最有利的解释。
        # 换成另一个错号仍然是错号，只有两次都正确才要求编号未变。
        cap = min(unchanged, before[good]) if destination == good else before[bad]
        lo = max(0, after[destination]-cap-uncertain)
        hi = min(changed, before[source], after[destination])
        return interval(lo, hi)

    # 原先可核验的错号如未撤回或改号，在子集内一定仍是错号。
    dropped = interval(max(0, before[bad]-after[bad]-changed), min(before[bad], pending-missing))
    return dict(corrected=transition(bad, good), spoiled=transition(good, bad), pending_wrong=dropped,
                changed_to_correct=interval(max(0, after[good]-unchanged), min(after[good], changed)),
                unsupported_removed=missing, possible_reclassifications=uncertain,
                kept_correct_cap=min(unchanged, before[good]),
                old_correct=before[good], new_correct=after[good],
                old_wrong=before[bad], new_wrong=after[bad])


def verify_array(rows, meta, model_size):
    require(rows.ndim == 2 and rows.shape[1] == len(COLUMNS) and rows.dtype.kind == "f"
            and np.isfinite(rows).all(), "检测列数、数值或类型不符")
    integers = rows[:, [0, 1, 2, 3]]
    require(np.equal(integers, np.floor(integers)).all() and (integers >= 0).all()
            and np.isin(rows[:, 0], meta["train"]).all() and (rows[:, 1] == meta["blind"]).all()
            and (rows[:, 2] < model_size).all(), "帧、机位或点号越界")
    require(all(len(np.unique(rows[:, [0, j]], axis=0)) == len(rows) for j in (2, 3)),
            "同一帧重复使用点号或检测")
    err = np.hypot(rows[:, 4]-rows[:, 6], rows[:, 5]-rows[:, 7])
    require(np.isin(rows[:, 10:14], (0, 1)).all() and (rows[:, 8] > 0).all()
            and np.allclose(rows[:, 9], err, rtol=1e-10, atol=1e-7)
            and np.array_equal(rows[:, 10], (rows[:, 9] <= rows[:, 8]) & (rows[:, 13] == 1)),
            "复投距离或半径口径不同")


def stats(obs):
    if not len(obs):
        return dict(n=0, hits=0, median_px=None, p95_px=None)
    return dict(n=len(obs), hits=int(obs[:, 10].sum()),
                median_px=float(np.median(obs[:, 9])), p95_px=float(np.percentile(obs[:, 9], 95)))


def verify_summary(values, expected):
    for k, v in values.items():
        if v is not None:
            require(k in expected and isclose(v, expected[k], rel_tol=1e-10, abs_tol=1e-7), "投影汇总不同 "+k)


def aligned(root, scored):
    run = root/"运行"
    meta = read(run/"manifest.json")
    tag = read(run/"input.json")["label"]
    with (root/"三机建图"/"trajectory.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f, strict=True))
    require([int(r["index"]) for r in table] == list(range(len(meta["frames"]))) and
            [int(r["frame"]) for r in table] == meta["frames"], "位姿与帧号表未逐行对应")
    solved = {int(r["index"]) for r in table if r["state"] == "solved"}
    require(solved <= set(meta["train"]), "留出时刻有建图位姿")
    with (root/"三机建图"/"points_3d.csv").open(encoding="utf-8-sig", newline="") as f:
        n = len(list(csv.DictReader(f, strict=True)))
    base = root/"独立验证"
    paired = read(base/"轨迹核验"/"paired.json")
    with np.load(base/"validation.npz", allow_pickle=False) as z:
        require(z["columns"].tolist() == COLUMNS, "原检测列名不同")
        a = z["camera"]
    with np.load(base/"轨迹核验"/"validation.npz", allow_pickle=False) as z:
        require(z["columns"].tolist() == COLUMNS, "轨迹核验列名不同")
        b, order, deferred = z["camera"], z["original_index"], z["unresolved_index"]
    with np.load(base/"沿轨迹提名"/"paths.npz", allow_pickle=False) as z:
        require(z["columns"].tolist() == PATHS, "提名列名不同")
        paths = z["rows"]
    for data in (a, b):
        verify_array(data, meta, n)
    require(paths.ndim == 2 and paths.shape[1] == len(PATHS) and paths.dtype.kind in "iu"
            and np.isin(paths[:, 0], meta["train"]).all() and (paths[:, 1] == meta["blind"]).all()
            and ((paths[:, 4] >= 0) & (paths[:, 4] < n)).all()
            and len(np.unique(paths[:, [0, 3]], axis=0)) == len(paths), "提名来源不符")
    require(all(v.ndim == 1 and v.dtype.kind in "iu" for v in (order, deferred)) and
            len(order) == len(b) and np.array_equal(np.sort(np.r_[order, deferred]), np.arange(len(a))),
            "共同与未决索引没有完整覆盖原始检测")
    shared = a[order]
    require(np.array_equal(shared[:, [0, 1, 3, 6, 7, 8]], b[:, [0, 1, 3, 6, 7, 8]]),
            "前后时刻、机位、检测、实测坐标或半径变化")
    same = shared[:, 2] == b[:, 2]
    require(np.allclose(shared[same, 4:6], b[same, 4:6], rtol=1e-10, atol=1e-7)
            and np.array_equal(shared[same, 13], b[same, 13]), "相同编号投影变化")
    keep = int(same.sum())
    changed = len(b)-keep
    stats_by_group = {"primary": a, "primary_on_common": shared, "track_on_common": b,
                      "unresolved_primary": a[deferred]}
    for k, values in stats_by_group.items():
        verify_summary(stats(values), paired[k])
    totals = dict(assigned=len(paths), unsolved=len(paths)-len(a), pending=len(deferred),
                  verified=len(b), reassignments=changed)
    require(all(paired[k] == v for k, v in totals.items()), "复投与改号总数不同")
    keys = {(int(y[0]), int(y[3])): i for i, y in enumerate(a)}
    aligned_indices = {int(v): idx for idx, v in enumerate(order)}
    pending = set(deferred.tolist())
    records, counts = [], Counter()
    for i, camera, track, det, old, proposed, votes, wins, others in paths.tolist():
        key = (i, det)
        frame = meta["frames"][i]
        record = dict(index=i, frame=frame, camera=camera, track=track, detection=det, before=old,
                      proposed=proposed if proposed >= 0 else None, status=None, x=None, y=None,
                      radius=None, old_px=None, new_px=None, old_inside=None, new_inside=None)
        if i not in solved:
            require(key not in keys, "没有位姿的帧出现投影")
            group = "no_pose"
        else:
            require(key in keys, "提名在原检测表中缺失")
            j = keys.pop(key)
            x = a[j]
            require(x[2] == old and (proposed < 0) == (j in pending), "原指认或未决决策不一致")
            record.update(x=x[6], y=x[7], radius=x[8], old_px=x[9], old_inside=int(x[10]))
            if j in pending:
                group = "pending"
            else:
                y = b[aligned_indices[j]]
                require(y[2] == proposed, "沿轨迹换号与核验表不一致")
                group = "kept" if old == proposed else "changed"
                record.update(new_px=y[9], new_inside=int(y[10]))
        record["status"] = group
        counts[group] += 1
        records.append(record)
    require(not keys and [counts[k] for k in GROUPS] == [keep, changed, len(deferred), totals["unsolved"]],
            "存在未计入的检测")
    summary = dict(job=tag, camera=meta["streams"][meta["blind"]]["id"], counts=totals,
                   kept=keep, tracks=len(set(paths[:, 2])), times=len(set(paths[:, 0])),
                   primary=stats(a), common_before=stats(shared), common_after=stats(b),
                   deferred_before=stats(a[deferred]), net_hits=int(b[:, 10].sum()-a[:, 10].sum()))
    require(summary["net_hits"] == paired["net_hits_with_unresolved_as_misses"], "未决计入后的差数不符")
    groups = {}
    for k, mask in [("kept", same), ("changed", ~same)]:
        xx, yy = shared[mask], b[mask]
        groups[k] = dict(rows=len(xx), frames=len(np.unique(xx[:, 0])), before=stats(xx), after=stats(yy),
                         entered=int(((xx[:, 10] == 0) & (yy[:, 10] == 1)).sum()),
                         left=int(((xx[:, 10] == 1) & (yy[:, 10] == 0)).sum()),
                         smaller=int((yy[:, 9] < xx[:, 9]).sum()), larger=int((yy[:, 9] > xx[:, 9]).sum()))
    require(sum(r["entered"]-r["left"] for r in groups.values())-summary["deferred_before"]["hits"]
            == summary["net_hits"], "进入、离开与撤回不守恒")
    summary["pairs"] = groups
    if scored:
        report = read(root/"独立评分"/"summary.json")
        require(report["job"] == tag and report["stamp"] == read(root/"服务器清单.json")["stamp"],
                "核验来自不同运行")
        result = report["held"]
        before, after = [result[k]["counts"] for k in ("appearance", "trajectory")]
        require(before["seen_times"] == len(np.unique(a[:, 0])) and
                after["seen_times"] == len(np.unique(b[:, 0])), "独立评分帧数不同")
        summary["identity"] = bounded(before, after, keep, changed, len(deferred))
        summary["stage"] = report["stage"]
    return summary, records


def table(records):
    groups = {}
    for r in records:
        g = groups.setdefault((r["index"], r["frame"]), Counter())
        g["total"] += 1
        g[r["status"]] += 1
        if r["status"] in ("changed", "kept"):
            g["before"] += r["old_inside"]
            g["after"] += r["new_inside"]
            g["entered"] += int(r["new_inside"] == 1 and r["old_inside"] == 0)
            g["left"] += int(r["new_inside"] == 0 and r["old_inside"] == 1)
    fields = ["total", *GROUPS, "before", "after", "entered", "left"]
    rows = []
    for (i, frame), v in sorted(groups.items()):
        require(v["total"] == sum(v[k] for k in GROUPS) and
                v["after"]-v["before"] == v["entered"]-v["left"], "分帧数量不符")
        rows.append(dict(index=i, frame=frame, **{k:v[k] for k in fields}))
    return rows


def render(s, per_frame):
    from html import escape
    def num(v):
        return f"{v:,}"
    def px(v):
        return "无" if v is None else f"{v:,.3f}"
    n = s["counts"]
    branch = "实拍留机对照"
    identity = "<p>实拍原片没有独立实体编号，投影更接近实测位置仍可能认错点。</p>"
    if "identity" in s:
        r = s["identity"]
        branch = {"development":"合成开发检查", "reserved":"封存合成核验"}[s["stage"]]
        identity = f"""
<section><h2>多少次真的改对了？</h2>
<p>独立评分中，编号相符从 {num(r["old_correct"])} 次变为 {num(r["new_correct"])} 次，错配从 {num(r["old_wrong"])} 次变为 {num(r["new_wrong"])} 次。未能认定归属的提名另计。</p>
<div class="scroll"><table><thead><tr><th>计数项目</th><th>下限</th><th>上限</th></tr></thead><tbody>"""
        for label, name in (("错号改对","corrected"),("对号改错","spoiled"),("未定号中原先为错号","pending_wrong")):
            p = r[name]
            identity += f'<tr><td>{label}</td><td>{num(p[0])}</td><td>{num(p[1])}</td></tr>'
        identity += f"""</tbody></table></div>
<p class="note">上下限来自计数约束，各行不能直接相加。两次评分在同一个三机模型上锁定同一套一对一编号。按同一帧、机位、检测号和实测像素配对，未改号且原本判对的最多有 {num(r["kept_correct_cap"])} 次。另给原先重复或未锁定而可能重新判定的 {num(r["possible_reclassifications"])} 次留足余量。</p>
<p class="note">因此，至少有 {num(r["corrected"][0])} 次由错号改对。这个范围只对本次固定对应和可核验的检测成立，不能据此逐一标出哪次改对。“未定号”里有 {num(r["unsupported_removed"])} 次无法在参考画面上确认唯一可见点。</p></section>"""
    pairs = ""
    for key, title in (("changed", "换了编号"), ("kept", "编号保留")):
        v = s["pairs"][key]
        a, b = v["before"], v["after"]
        cells = [title, num(v["frames"]), num(v["rows"]), num(v["entered"]), num(v["left"]),
                 px(a["median_px"]), px(b["median_px"]), px(a["p95_px"]), px(b["p95_px"])]
        pairs += "<tr>"+"".join("<td>"+val+"</td>" for val in cells)+"</tr>"
    frame_table = "".join(
        '<tr data-change="'+str(row["changed"])+'" data-pending="'+str(row["pending"])+'">'+
        "".join(f"<td>{num(row[k])}</td>" for k in
                ("frame","total","kept","changed","pending","no_pose","before","after","entered","left"))+
        "</tr>" for row in per_frame)
    label = escape(s["camera"])
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{label} · 留机改号核查</title>
<style>
*{{box-sizing:border-box}}body{{font:16px/1.68 system-ui,"Microsoft YaHei",sans-serif;margin:0 auto;padding:24px clamp(14px,3vw,40px);max-width:1190px;color:#15303c;background:#f5f7f5}}
h1,h2,p{{margin:0 0 10px}}h1{{font-size:clamp(26px,4vw,40px);line-height:1.29}}h2{{font-size:21px}}
small,.note,footer{{color:#47616a;font-size:14px}}small{{letter-spacing:.08em;color:#14635a;font-weight:700}}
section{{margin:16px 0;padding:clamp(14px,2.1vw,24px);background:white;border:1px solid #d4dfdf;border-radius:6px}}
.scroll{{overflow:auto;max-height:480px;margin:12px 0}}table{{border-collapse:separate;border-spacing:0;width:100%;text-align:right;white-space:nowrap;font-size:15px;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid #d9e3e3;padding:8px 10px}}td:first-child,th:first-child{{text-align:left;font-weight:640}}
th{{position:sticky;top:0;background:#e6f0ef;color:#185c5b}}tr[data-change]:not([data-change="0"]) td:nth-child(4){{background:#dcf0ec;font-weight:700;color:#01564d}}
a{{color:#065f5d;text-underline-offset:.2em}}select{{font:inherit;max-width:100%;background:white;color:inherit;padding:4px 9px;border-radius:4px}}.lead{{padding:12px 16px;border-left:4px solid #16615b;background:#e3eeeb}}
:focus-visible{{outline:3px solid #197aab;outline-offset:3px}}@media print{{.scroll{{overflow:visible;max-height:none}}table{{font-size:11px}}td,th{{padding:4px}}th{{position:static}}}}
</style></head><body>
<header><small>{branch}　·　{label}</small><h1>留出机位上，轨迹核对改了哪些编号？</h1>
<p class="lead">原来有 {num(n["assigned"])} 次提名。沿同一相机的轨迹核对后，{num(s["kept"])} 次保留点号，{num(n["reassignments"])} 次改号，{num(n["pending"])} 次未定号。另有 {num(n["unsolved"])} 次缺少位姿，无法复投。</p></header>
<section><h2>同一检测改号前后的投影</h2>
<div class="scroll" tabindex="0" aria-label="复投偏差比较"><table><thead><tr><th>处置</th><th>涉及帧数</th><th>检测数</th><th>进入斑内</th><th>移出斑外</th><th>原中位数</th><th>新中位数</th><th>原 P95</th><th>新 P95</th></tr></thead>
<tbody>{pairs}</tbody></table></div>
<p class="note">偏差为投影到实测中心的距离，单位为像素。P95 是第 95 百分位数。投影在相机前且偏差不超过实测半径才计入斑内。同一帧可同时出现改号和保留。</p>
<p>未定号的原提名中有 {num(s["deferred_before"]["hits"])} 次原本落在斑内。把撤回也算进去，斑内总数由 {num(s["primary"]["hits"])} 次变为 {num(s["common_after"]["hits"])} 次，净变化 {s["net_hits"]:+,} 次。</p></section>
{identity}
<section><h2>逐帧复核</h2>
<label>查看 <select id="scope"><option value="all">有提名的帧</option><option value="change">发生改号的帧</option><option value="pending">存在未定号的帧</option></select></label>　<output id="visible" aria-live="polite"></output>
<div class="scroll" tabindex="0" aria-label="按原始帧号核对"><table><thead><tr><th>原帧号</th><th>原提名</th><th>保留</th><th>改号</th><th>未定</th><th>无位姿</th><th>原斑内</th><th>新斑内</th><th>进入</th><th>移出</th></tr></thead><tbody id="frames">{frame_table}</tbody></table></div>
<p class="note">逐帧斑内计数只使用两次都有投影的同一批检测。检测表中空白表示无法核实，点号按模型内部顺序从 0 开始。</p></section>
<footer><a href="observations.csv">逐项检测</a>　<a href="frames.csv">分帧计数</a>　<a href="summary.json">统计明细</a></footer>
<script>
const select=document.getElementById('scope');
function filter(){{
 let n=0;
 for(const row of document.querySelectorAll('#frames tr')){{
  row.hidden=select.value!=='all'&&Number(row.dataset[select.value])===0;
  if(!row.hidden)n++;
 }}
 document.getElementById('visible').textContent=n+' 帧';
}}
select.addEventListener('change',filter);filter();
</script></body></html>"""


def export(root, scored):
    summary, rows = aligned(root, scored)
    per_frame = table(rows)
    doc = render(summary, per_frame)
    payload = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    target = root/"改号复核"
    require(not target.exists() and not target.is_symlink(), "已有输出")
    target.mkdir()
    for name, data, columns in (
            ("observations", rows, "index frame camera track detection before proposed status x y radius old_px new_px old_inside new_inside"),
            ("frames", per_frame, "index frame total kept changed pending no_pose before after entered left")):
        with (target/(name+".csv")).open("x", encoding="utf-8-sig", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=columns.split())
            writer.writeheader()
            writer.writerows(data)
    for name, content in (("summary.json", payload), ("index.html", doc)):
        with (target/name).open("x", encoding="utf8") as fp:
            fp.write(content)
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--scored", action="store_true", help="以同一冻结映射得到的合成身份汇总计算计数范围")
    args = parser.parse_args()
    print(export(args.root, args.scored)["counts"])
