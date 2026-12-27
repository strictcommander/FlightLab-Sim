"""独立评估的数据契约。只读指定真值、冻结模型和清单，不导入求解器。"""
import json
from pathlib import Path

import numpy as np


GROUPS = ("association", "other_train", "blind_train", "test_nonblind", "test_blind", "background")
PARAMS = ("K", "dist", "R", "t")
FIELDS = PARAMS + ("xyz", "rot", "pos", "times", "rows", "xy")


def check(value, text):
    if not value:
        raise ValueError(text)


def read(path):
    with Path(path).open(encoding="utf-8") as fp:
        return json.load(fp)


def stats(x):
    x = np.asarray(x, float).ravel()
    v = x[np.isfinite(x)]
    result = dict(n=len(x), finite=len(v), invalid=len(x)-len(v))
    if len(v):
        result.update(mean=v.mean(), median=np.median(v), p90=np.percentile(v, 90),
                      p95=np.percentile(v, 95), rms=np.sqrt(np.mean(v*v)), max=v.max())
    return result


def div(a, b):
    return float(a / b) if b else None


def group_masks(groups):
    yield "all", np.ones(len(groups), bool)
    for i, name in enumerate(GROUPS):
        yield name, groups == i


def rotations(R):
    check(np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-7, rtol=0)
          and np.all(np.linalg.det(R) > 0), "旋转不在 SO(3) 上")


def numbers(values, label):
    x = np.asarray(values)
    check(x.ndim == 1 and (not len(x) or x.dtype.kind in "iu"), f"{label} 需要整数序列")
    check(len(np.unique(x)) == len(x), f"{label} 含重复项")
    return x.astype(np.int64)


def project(local, K, dist):
    """支持独立焦距及 OpenCV 顺序的五项畸变，像素中心坐标从零开始。"""
    uv = np.full((len(local), 2), np.nan)
    ok = (local[:, 2] > 0.) & np.isfinite(local).all(axis=1)
    if not np.any(ok):
        return uv
    xy = local[ok, :2] / local[ok, 2:]
    a = K[ok]
    k1, k2, p1, p2, k3 = dist[ok].T
    x, y = xy.T
    r2 = x*x + y*y
    rd = 1. + r2 * (k1 + r2 * (k2 + r2*k3))
    dx = x * rd + 2*p1*x*y + p2*(r2 + 2*x*x)
    dy = y * rd + p1*(r2 + 2*y*y) + 2*p2*x*y
    uv[ok, 0] = a[:, 0, 0]*dx + a[:, 0, 1]*dy + a[:, 0, 2]
    uv[ok, 1] = a[:, 1, 1]*dy + a[:, 1, 2]
    return uv


def act(R, x, t):
    return np.einsum("nij,nj->ni", R, x) + t


def centers(model):
    return -np.einsum("nji,nj->ni", model.R, model.t)


class Truth:
    def __init__(self, path, manifest):
        root = Path(path)
        meta = read(manifest)
        cams, points = read(root/"cameras.json"), read(root/"points.json")
        self.mesh = read(root/"mesh.json")
        self.ids = sorted(points, key=int)
        self.number = {p: j for j, p in enumerate(self.ids)}
        self.xyz = np.asarray([points[p] for p in self.ids], float)
        self.names = [s["id"] for s in meta["streams"]]
        self.blind = meta["blind"]
        self.nc = len(self.names)
        check(len(set(self.names)) == self.nc and set(self.names) == set(cams), "物理机位与清单不一致")
        check(self.blind in range(self.nc), "留机下标越界")
        self.active = np.array([i for i in range(self.nc) if i != self.blind])
        self.frames = numbers(meta["frames"], "公共原始帧号")
        self.nt = len(self.frames)
        check(meta["time_unit"] == "ns", "要求纳秒时钟")
        self.train, self.test, self.bg = (np.sort(numbers(meta[k], k)) for k in ("train", "test", "background"))
        check(np.array_equal(np.sort(np.r_[self.train, self.test, self.bg]), np.arange(self.nt)),
              "分区重叠或存在未分类的公共时刻")
        # 按训练时刻的固定次序分半，绝不使用求解成功与否选定对齐样本。
        self.assoc = self.train[::2]
        self.groups = np.full((self.nt, self.nc), 5, int)
        self.groups[self.train] = 1
        self.groups[self.assoc] = 0
        self.groups[self.train, self.blind] = 2
        self.groups[self.test] = 3
        self.groups[self.test, self.blind] = 4
        cameras = [cams[p] for p in self.names]
        self.size = np.array([[c["width"], c["height"]] for c in cameras], int)
        self.K, self.R, self.t = (np.array([c[k] for c in cameras], float) for k in ("K", "R", "t"))
        self.dist = np.zeros((self.nc, 5))
        self.dist[:, 0] = [c["k1"] for c in cameras]
        self.visible = np.zeros((self.nt, self.nc, len(self.ids)), bool)
        self.uv = np.empty(self.visible.shape + (2,))
        self.rot = np.empty((self.nt, 3, 3))
        self.pos = np.empty((self.nt, 3))
        self.ticks = np.empty(self.nt, np.int64)
        lookup = {frame: i for i, frame in enumerate(self.frames)}
        seen = set()
        with (root/"frames.jsonl").open(encoding="utf-8") as fp:
            for line in fp:
                record = json.loads(line)
                f = record["index"]
                check(f not in seen, "真值帧号重复")
                seen.add(f)
                if f not in lookup:
                    continue
                i = lookup[f]
                self.rot[i], self.pos[i], self.ticks[i] = record["R"], record["t"], record["timestamp"]
                for c, name in enumerate(self.names):
                    items = record["cameras"][name]
                    check(len(items) == len(self.ids) and {p["id"] for p in items} == set(self.ids),
                          "逐帧真值点编号缺损")
                    for item in items:
                        j = self.number[item["id"]]
                        self.visible[i, c, j], self.uv[i, c, j] = item["visible"], item["uv"]
        check(set(self.frames) <= seen, "真值缺少清单中的时刻")
        self.extra_truth_frames = len(seen) - self.nt
        check(all(np.array_equal(s["ticks"], self.ticks) for s in meta["streams"]),
              "时钟与同步真值不一致，禁止自动平移、插值或重排")
        rotations(self.R)
        rotations(self.rot)
        check(np.isfinite(self.uv).all() and np.isfinite(self.xyz).all(), "真值含非有限数")
        self.opportunities = np.argwhere(self.visible)
        # 额外独立复核相机重排和两个刚性变换的方向，不能用像点误差来选方向。
        i, c, j = self.opportunities.T
        local = act(self.R[c], act(self.rot[i], self.xyz[j], self.pos[i]), self.t[c])
        diff = project(local, self.K[c], self.dist[c]) - self.uv[i, c, j]
        check(np.all(np.abs(diff) < 1e-7), "真值相机次序或投影约定不一致")

    def census(self):
        i, c, _ = self.opportunities.T
        train = np.isin(i, self.train)
        eligible = dict(train=int((train & (c != self.blind)).sum()), fold=int(train.sum()), full=len(i))
        return dict(streams=self.names, blind_index=self.blind, blind_physical=self.names[self.blind],
                    visible_denominator_by_mode=eligible,
                    common_times=self.nt, frames_not_in_manifest=self.extra_truth_frames,
                    truth_ids=len(self.ids), visible_opportunities=len(i),
                    nonvisible_slots=self.visible.size-len(i),
                    association_times=self.assoc, other_train_times=self.train[1::2],
                    test_times=self.test, background_times=self.bg,
                    per_group={k: int(v.sum()) for k, v in group_masks(self.groups[i, c])},
                    per_camera={name: int(np.sum(c == k)) for k, name in enumerate(self.names)})


class Frozen:
    def __init__(self, path, truth, mode, report):
        with np.load(path, allow_pickle=False) as data:
            for key in FIELDS:
                a = data[key]
                check(a.dtype.kind in "fiu" and np.isfinite(a).all(), f"{key} 含非法数值")
                if key in ("times", "rows"):
                    check(a.dtype.kind in "iu", f"{key} 必须为整数")
                    a = a.astype(np.int64)
                else:
                    a = a.astype(float)
                setattr(self, key, a)
        self.nt, self.np, self.nr = len(self.times), len(self.xyz), len(self.rows)
        report["input_model"] = dict(points=self.np, rows=self.nr, solved_times=self.nt, cameras=len(self.K))
        nc = len(self.K)
        check(nc in (truth.nc, truth.nc-1), "相机个数与分区不一致")
        self.slots = np.arange(truth.nc) if nc == truth.nc else truth.active.copy()
        for k, shape in dict(K=(nc,3,3), dist=(nc,5), R=(nc,3,3), t=(nc,3),
                             rot=(self.nt,3,3), pos=(self.nt,3), xyz=(self.np,3),
                             rows=(self.nr,4), xy=(self.nr,2), times=(self.nt,)).items():
            check(getattr(self, k).shape == shape, f"模型字段 {k} 的维度错误")
        rotations(self.rot)
        rotations(self.R)
        check((self.K[:,0,0] > 0).all() and (self.K[:,1,1] > 0).all(), "非正焦距")
        check(np.allclose(self.K[:,2], [0.,0.,1.]) and (self.K[:,1,0] == 0.).all(), "非法相机矩阵")
        check(len(np.unique(self.times)) == self.nt and np.all((self.times >= 0) & (self.times < truth.nt)),
              "重复或非法时刻")
        # 行中相机号一律指清单下标；三个相机数组按非留机清单次序排列。
        self.camera = np.full(truth.nc, -1, int)
        self.camera[self.slots] = np.arange(nc)
        self.pose = np.full(truth.nt, -1, int)
        self.pose[self.times] = np.arange(self.nt)
        i, c, j, k = self.rows.T
        check((self.rows >= 0).all() and np.all(c < truth.nc) and np.all(j < self.np)
              and np.isin(i, self.times).all() and np.isin(c, self.slots).all(), "观测索引越界")
        used_blind = bool(np.any(c == truth.blind))
        used_other = not np.isin(self.times, truth.train).all()
        minimum = "full" if used_other else "fold" if used_blind else "train"
        self.mode = minimum if mode == "auto" else mode
        self.scope = dict(requested=mode, observed_minimum=minimum, mode=self.mode,
                          blind_rows=int((c == truth.blind).sum()), nontrain_poses=int((~np.isin(self.times, truth.train)).sum()),
                          note="按清单和实际观测检查。访问权限由外部隔离保证，单凭缺行不能证明封存。")
        report["scope"] = self.scope
        check(self.mode == "full" or not used_other, "声明的模式不允许使用训练外位姿")
        check(self.mode != "train" or not used_blind, "声明为留机训练却包含留机观测")
        check(self.mode == "train" or nc == truth.nc, "四机模式缺少相机")
        self.groups = truth.groups[i, c]
        self.eligible = np.ones_like(truth.groups, bool)
        if self.mode != "full":
            self.eligible[~np.isin(np.arange(truth.nt), truth.train)] = False
        if self.mode == "train":
            self.eligible[:, truth.blind] = False
        self.scope["eligible_slots"] = int(self.eligible.sum())
        self.scope["raw_rows"] = self.nr
        self.scope["expected_times"] = int(np.any(self.eligible, axis=1).sum())
