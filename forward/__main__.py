"""按场景生成一个预览帧或完整采集。"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import cv2

from . import load_scene, render_dataset, render_frame
from .output import write_image


def notify(record):
    print(json.dumps(record, ensure_ascii=True, allow_nan=False), flush=True)


def main(argv=None):
    cmd = ArgumentParser(description=__doc__)
    sub = cmd.add_subparsers(dest="command",required=True)
    for key in ("render","preview"):
        item = sub.add_parser(key)
        item.add_argument("scene",type=Path)
        item.add_argument("--out",type=Path,required=True)
        if key == "preview":
            item.add_argument("--camera",required=True)
            item.add_argument("--time",type=float,required=True)
    args = cmd.parse_args(argv)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    with load_scene(args.scene) as scene:
        if args.command == "preview":
            frame = render_frame(scene,args.camera,args.time)
            write_image(args.out,frame)
            notify(dict(event="preview",camera=args.camera,time=args.time))
        else:
            report = render_dataset(scene,args.out,notify)
            notify(dict(event="complete",total=report["frame_count"]))


if __name__ == "__main__":
    if sys.stderr is not None and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    main()
