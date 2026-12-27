"""把同一批像素的两次合成表面评价排成离线对照页。只读取配对汇总。"""
from argparse import ArgumentParser
from pathlib import Path
from math import isclose, isfinite
from html import escape
import json

MODES = {"full": "四机建图", "train": "三机建图"}
NAMES = {
    "all": "全部视图", "background": "背景时刻", "association": "关联时刻",
    "blind_train": "留出机位的建图时刻", "other_train": "其余建图视图",
    "test_blind": "留出机位的留段时刻", "test_seen_camera": "另外三机的留段时刻"
}
FIELDS = ("views", "rays", "truth", "old_hit", "new_hit", "old_outside", "new_outside",
          "common", "neither", "better", "worse", "equal")
CDF = ("old", "new", "old_paired", "new_paired")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def count(n):
    return type(n) is int and n >= 0


def validate(row):
    """逐段核对增减数量、共同样本和每档累计数，含空段。"""
    check(all(count(row[k]) for k in FIELDS), "计数不是非负整数")
    n, p, a, b = (row[k] for k in ("truth", "common", "old_hit", "new_hit"))
    check(0 <= p <= min(a, b) and n == a + b - p + row["neither"], "视线分母不一致")
    check(p == row["better"] + row["worse"] + row["equal"], "配对分母不一致")
    check(n + max(row["old_outside"], row["new_outside"]) <= row["rays"], "背景计数越界")
    for field, size in [("old_m", p), ("new_m", p), ("paired_change_m", p),
                        ("gained_m", b-p), ("lost_m", a-p)]:
        s = row[field]
        check(count(s["n"]) and s["n"] == size, "分位数分母不一致")
        if size:
            v = [s[k] for k in ("median", "p95", "maximum", "mean")]
            check(all(type(t) in (int, float) and isfinite(t) for t in v), "非有限分位数")
            check(v[0] <= v[1] <= v[2] and v[3] <= v[2]+1e-12, "分位数次序错误")
            check(field == "paired_change_m" or min(v) >= 0, "绝对偏差为负")
    if p:
        check(isclose(row["new_m"]["mean"]-row["old_m"]["mean"],
                      row["paired_change_m"]["mean"], abs_tol=1e-12), "配对均差不等")
    curve = row["cdf"]
    check(curve["target"] == n and curve["paired"] == p, "曲线分母不一致")
    check((curve["minimum_m"], curve["maximum_m"], curve["step_m"]) == (0, 1, .001),
          "只支持每毫米一档、0 至 1000 毫米的测量表")
    d = curve["counts"]
    check(set(d) == set(CDF), "曲线种类不一致")
    for key, cap in zip(CDF, (a, b, p, p)):
        seq = d[key]
        check(len(seq) == 1001 and all(count(x) for x in seq), "累计数缺失")
        check(all(x <= y for x, y in zip(seq, seq[1:])) and seq[-1] <= cap, "累计数越界")
    for key, total in [("old", a), ("new", b)]:
        extra = [v-u for v, u in zip(d[key], d[key+"_paired"])]
        check(0 <= min(extra) <= max(extra) <= total-p and
              all(x <= y for x, y in zip(extra, extra[1:])), "独有命中计数异常")


def collect(root):
    data, reference = {}, None
    for mode in MODES:
        doc = json.loads((root/(mode+".json")).read_text("utf8"))
        g = doc["groups"]
        check(doc["mode"] == mode and "all" in g and set(g) <= set(NAMES), "未知分组")
        sub = sorted(set(g)-{"all"})
        check(len(sub) > 0, "缺分组")
        for row in g.values():
            validate(row)
        for k in FIELDS:
            check(g["all"][k] == sum(g[s][k] for s in sub), "各组之和与总体不同")
        for k in CDF:
            all_counts = g["all"]["cdf"]["counts"][k]
            parts = [g[s]["cdf"]["counts"][k] for s in sub]
            check(all(x == sum(v) for x, v in zip(all_counts, zip(*parts))), "各档计数和不符")
        population = {s: [r[k] for k in ("views", "rays", "truth")] for s, r in g.items()}
        if reference is None:
            reference = (doc["samples"], population)
        check((doc["samples"], population) == reference, "两组的测量范围不同")
        data[mode] = g
    return data


def render(root, title, before, after):
    data = collect(root)
    check(all(isinstance(x, str) and x.strip() for x in [title,before,after]) and before != after,
          "需提供两次试验的不同名称")
    def options(names):
        return "".join(f'<option value="{k}">{escape(n)}</option>' for k,n in names.items())
    groups = {k:n for k,n in NAMES.items() if k in data["full"]}
    embedded = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return (PAGE.replace("@DATA@", embedded).replace("@G@", options(groups))
            .replace("@M@", options(MODES)).replace("@A@", escape(before))
            .replace("@B@", escape(after)).replace("@TITLE@", escape(title)))


def export(root, title, before, after):
    view = render(root, title, before, after)
    path = root/"index.html"
    with path.open("x", encoding="utf8") as out:
        out.write(view)
    return path

PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>@TITLE@</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f6f3;color:#142d37;font:16px/1.56 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1180px;padding:30px clamp(14px,3vw,40px) 50px;margin:auto}
h1,h2,p{margin:0}h1{margin:5px 0 10px;font:700 clamp(26px,4vw,42px)/1.25 system-ui,sans-serif;letter-spacing:-.025em}
h2{font-size:21px;line-height:1.4;margin-bottom:8px}
small,.note,footer,.caption{font-size:14px;color:#465e66}
small{font-weight:700;letter-spacing:.11em;color:#176762}strong,output{font-variant-numeric:tabular-nums}
p{max-width:80ch}.intro{padding:0 0 20px}.intro p{max-width:72ch}
.filters{display:flex;align-items:end;gap:12px;flex-wrap:wrap;margin:0 0 12px}
label{font-size:14px;font-weight:600;display:block;min-width:0}
select,input{font:inherit;accent-color:#166462}
select{display:block;height:42px;border:1px solid #a9b9b9;border-radius:5px;background:#fff;color:inherit;padding:0 14px;margin-top:4px;max-width:100%}
select:focus-visible,input:focus-visible,a:focus-visible{outline:3px solid #2586bb;outline-offset:3px}
input{width:100%;cursor:pointer}
section{background:white;border:1px solid #d7e0e0;border-radius:7px;padding:clamp(14px,2.2vw,25px);margin-top:18px;min-width:0}
.summary{font-size:17px;line-height:1.7;background:#e4eeeb;border-left:4px solid #166462;padding:14px 18px}
.plot{display:grid;grid-template-columns:minmax(0,1fr) 288px;gap:26px;align-items:center}
.graph{min-width:0}svg{display:block;width:100%;overflow:visible}
.values{border-left:1px solid #d6e0e0;padding-left:21px;min-width:0}
.values div{padding:9px 0}.values span{display:block;font-size:14px;color:#465e66}
.values strong{display:block;font-size:25px;line-height:1.4}.line{display:inline-block;width:28px;vertical-align:middle;margin:0 6px 2px 0}
.a{color:#894e18}.b{color:#026761}.a .line{border-top:3px dashed currentColor}.b .line{border-top:3px solid currentColor}
.range{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;margin-top:10px}
.range output{font-size:19px;color:#0b5e58;white-space:nowrap}
.scroll{overflow:auto}table{width:100%;font-size:15px;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{white-space:nowrap;text-align:right;border-bottom:1px solid #dbe2e2;padding:10px 9px}
th{background:#eef3f2;color:#264b50}th:first-child,td:first-child{text-align:left}td:first-child{font-weight:600}
.summary,.note{max-width:none}.note{margin-top:12px}.tight{margin-top:5px}
footer{margin-top:19px}a{color:#085e61;text-underline-offset:.22em}
@media(max-width:800px){.plot{grid-template-columns:1fr;gap:4px}.values{border:none;border-top:1px solid #d6e0e0;display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:8px 0 0}.values strong{font-size:20px}.values div{padding:2px 0}.caption{grid-column:1/-1}.summary{font-size:16px}.filters label{flex-grow:1}.filters select{width:100%}}
@media print{body{background:white}main{padding:0}.scroll{overflow:visible}table{font-size:12px}th,td{padding:6px}section{break-inside:avoid}.values{border:0}.plot{grid-template-columns:1fr 220px}}
</style></head>
<body><main>
<header class="intro"><small>合成影像 · 开发对照</small>
<h1>@TITLE@</h1>
<p>同一像素分别投向两次重建的外表面，量出第一交点沿相机光轴的绝对深度偏差。下方将能测到的范围和共同位置的偏差分开列出。</p></header>
<div class="filters"><label>动态建图<select id="mode">@M@</select></label>
<label>视图范围<select id="group">@G@</select></label>
<label>曲线分母<select id="scope"><option value="all">参考表面覆盖的视线</option><option value="pair">两次都命中的视线</option></select></label></div>
<p class="summary" id="summary"></p>
<section>
<h2>把容许偏差调大，能覆盖多少位置？</h2>
<p class="caption" id="expl"></p>
<div class="plot">
<div class="graph">
<svg id="plot" role="img" aria-label="两次建图的累计覆盖比例，横轴为容许偏差，纵轴为百分比"></svg>
<label class="range" for="limit">读取任意容许偏差 <output for="limit" id="limitText"></output></label>
<input type="range" min="0" max="1000" value="50" step="1" id="limit"></div>
<div class="values" aria-live="polite">
<div class="a"><b><i class="line"></i>@A@</b><strong id="rateA"></strong><span id="countA"></span></div>
<div class="b"><b><i class="line"></i>@B@</b><strong id="rateB"></strong><span id="countB"></span></div>
<p class="caption" id="delta"></p></div>
</div>
<p class="note">每一档计入偏差不超过当前读数的视线。默认读数只方便观察，没有设定合格线。漏掉的视线不会随容许偏差增大而变为命中。</p>
</section>
<section>
<h2>覆盖和误差分别看</h2>
<p class="caption" id="sample"></p>
<div class="scroll" tabindex="0" aria-label="覆盖与共同位置误差表，窄屏可横向滚动">
<table><thead><tr><th>试验</th><th>命中</th><th>漏掉</th><th>多出</th><th>轮廓重合</th><th>共同中位数</th><th>共同 P95</th></tr></thead>
<tbody><tr id="a"><td class="a">@A@</td></tr><tr id="b"><td class="b">@B@</td></tr></tbody></table></div>
<p class="note" id="same"></p>
<p class="note tight" id="outside"></p>
<p class="note">“多出”指射线击中重建表面，却未击中参考表面。轮廓重合用交集除以并集。共同位置按两次和参考都命中的视线配对，P95 为第 95 百分位数，深度单位为毫米。</p>
</section>
<footer>分组沿用三机试验的时刻和机位。四机全片拟合用到了所有动态时刻。每个像素算一次，同一物体表面的多次观测可能相关。
<br>原始配对汇总　<a href="train.json">三机组</a>　<a href="full.json">四机组</a></footer>
</main>
<script type="application/json" id="records">@DATA@</script>
<script>
'use strict';
const el=id=>document.getElementById(id);
const data=JSON.parse(el('records').textContent);
const fmt=v=>v.toLocaleString('zh-CN');
const pct=(a,n)=>n?(100*a/n).toFixed(2)+'%':'无分母';
const mm=(a,k)=>a.n?(1000*a[k]).toFixed(2)+' mm':'无共同值';
function sel(){return data[el('mode').value][el('group').value]}
function plot(row,paired,n,t){
 const svg=el('plot'),w=Math.max(238,Math.floor(svg.getBoundingClientRect().width)),h=w<420?220:266;
 const l=43,r=w-17,b=h-41,top=19,x=v=>l+(r-l)*v/1000,y=v=>b-(b-top)*v;
 svg.setAttribute('viewBox','0 0 '+w+' '+h);
 const parts=[];
 for(let step of [0,25,50,75,100]){
  const yy=y(step/100);
  parts.push('<path stroke="#dce3e2" d="M'+l+' '+yy+'H'+r+'"/><text x="'+(l-6)+'" y="'+(yy+4)+'" text-anchor="end">'+step+'%</text>');
 }
 for(let step of (w<420?[0,250,500,750,1000]:[0,200,400,600,800,1000])){
  parts.push('<text x="'+x(step)+'" y="'+(b+17)+'" text-anchor="middle">'+step+'</text>');
 }
 parts.push('<text x="'+((l+r)/2)+'" y="'+(b+37)+'" text-anchor="middle">容许偏差（毫米）</text>');
 const series=paired?['old_paired','new_paired']:['old','new'], colors=['#894e18','#026761'];
 const curves=series.map(k=>row.cdf.counts[k]);
 if(n){
  curves.forEach((a,i)=>{
   let d='M'+l+' '+y(a[0]/n);
   for(let v=1;v<=1000;v++){
    if(a[v]!==a[v-1])d+='H'+x(v).toFixed(2)+'V'+y(a[v]/n).toFixed(2);
   }
   d+='H'+r;
   parts.push('<path stroke="'+colors[i]+'" stroke-width="2.3" fill="none" '+(i===0?'stroke-dasharray="6 3"':'')+' d="'+d+'"/>');
  });
  parts.push('<path stroke="#455a64" stroke-dasharray="2 2" d="M'+x(t)+' '+top+'V'+b+'"/>');
  curves.forEach((a,i)=>parts.push('<circle r="'+(i?3.7:5.5)+'" fill="'+colors[i]+'" stroke="white" cx="'+x(t)+'" cy="'+y(a[t]/n)+'"/>'));
 }else{
  parts.push('<text x="'+((l+r)/2)+'" y="'+y(.54)+'" text-anchor="middle">此范围无可用视线</text>');
 }
 svg.innerHTML='<g font-size="12" fill="#435962">'+parts.join('')+'</g>';
 return curves.map(a=>a[t]);
}
function read(){
 const row=sel(),paired=el('scope').value==='pair',n=paired?row.common:row.truth,t=+el('limit').value;
 const [a,b]=plot(row,paired,n,t);
 el('expl').textContent=paired?'只比较两次都能测量的参考位置。':'分母包含所有击中参考表面的视线，漏测位置也在内。';
 el('limitText').textContent=t+' mm';
 for(let [name,k] of [['A',a],['B',b]]){
  el('rate'+name).textContent=pct(k,n);
  el('count'+name).textContent=fmt(k)+' / '+fmt(n);
 }
 const dif=b-a;
 el('delta').textContent=n?'后一次'+(dif===0?'数量相同':(dif>0?'多':'少')+fmt(Math.abs(dif))+' 条，差 '+(100*Math.abs(dif)/n).toFixed(2)+' 个百分点'):'当前分母为零，未计算比例。';
}
function refresh(){
 const o=sel();
 const p=o.old_m,q=o.new_m;
 const common='共同位置 '+fmt(o.common)+' 条';
 el('summary').textContent='参考表面覆盖 '+fmt(o.truth)+' 条视线。两次分别命中 '+fmt(o.old_hit)+' 和 '+fmt(o.new_hit)+' 条。'+common+'。'+(o.common?'光轴深度偏差中位数分别为 '+mm(p,'median')+' 和 '+mm(q,'median')+'。':'');
 el('sample').textContent=fmt(o.views)+' 幅视图，抽取 '+fmt(o.rays)+' 条视线。';
 for(let [id,k,s] of [['a','old',p],['b','new',q]]){
  const row=el(id),hit=o[k+'_hit'],extra=o[k+'_outside'];
  while(row.cells.length>1)row.deleteCell(-1);
  for(let val of [fmt(hit),fmt(o.truth-hit),fmt(extra),pct(hit,o.truth+extra),mm(s,'median'),mm(s,'p95')]){
   row.insertCell().textContent=val;
  }
 }
 el('same').textContent=common+'，后一次偏差变小 '+fmt(o.better)+' 条，变大 '+fmt(o.worse)+' 条，相同 '+fmt(o.equal)+' 条。';
 el('outside').textContent='后一次新增 '+fmt(o.gained_m.n)+' 条，失去 '+fmt(o.lost_m.n)+' 条。两次都漏掉 '+fmt(o.neither)+' 条。';
 read();
}
el('limit').addEventListener('input',read);
el('scope').addEventListener('change',read);
for(let key of ['mode','group'])el(key).addEventListener('change',refresh);
window.addEventListener('resize',read);
refresh();
</script></body></html>"""


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    print(export(args.folder, args.title, args.before, args.after))
