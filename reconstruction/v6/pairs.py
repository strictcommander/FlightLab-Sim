"""以不同相机对的动态几何支持选择互不重叠的独立子地图。"""
import itertools
import os
from pathlib import Path
import sys
import numpy as np

from clips import manifest, write_json
from movrig import cameras, select


def groups(root, rig_dir, output):
    meta = manifest()
    phase = os.environ["PHASE"]
    valid = set(range(meta["blind"] if phase == "train" else len(meta["streams"])))
    raw = np.load(Path(root) / "stereo.npy", allow_pickle=False)
    tracks = np.load(Path(root) / "temporal.npy", allow_pickle=False)
    if set(np.unique(tracks[:, 0])) != valid or set(np.unique(raw[:, :2])) != valid:
        raise ValueError("相机覆盖与阶段清单不符")
    if phase == "train" and not set(np.unique(tracks[:, 1:3])).issubset(meta["train"]):
        raise ValueError("时间隔离失败")
    scores, _ = select(raw, cameras(rig_dir))
    options = []
    for group in itertools.combinations(scores, len(valid)//2):
        pairs = [(v["first"], v["second"]) for v in group]
        if len(set(itertools.chain(*pairs))) != 2*len(group):
            continue
        if any(v["time_steps"] < 3 or v["support"] < 8 for v in group):
            continue
        # 先保证最弱的子图有足够依据，随后比较全部支持。机位编号不参加打分。
        options.append((sorted(v["support"] for v in group), pairs))
    if not options:
        raise ValueError("不存在有充分动态视差的独立分组")
    evidence, chosen = max(options, key=lambda z: z[0])
    write_json(output / "selection.json", dict(candidates=scores, groups=chosen, support=evidence))
    print("子图", chosen, "动态支持", evidence)
    for j, (a,b) in enumerate(chosen):
        directory = output / f"part{j}"
        directory.mkdir()
        np.save(directory / "stereo.npy", raw[(raw[:, 0] == a) & (raw[:, 1] == b)])
        np.save(directory / "temporal.npy", tracks[np.isin(tracks[:, 0], (a,b))])


if __name__ == "__main__":
    groups(*sys.argv[1:], Path(os.environ.get("OUTPUT", "/out")))
