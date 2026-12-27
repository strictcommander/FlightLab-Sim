"""按平台构建成像库。只写新目标，不在运行时隐式编译。"""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys


def build(folder, compiler):
    if sys.platform not in ("linux", "win32"):
        raise OSError("本构建入口支持 64 位 Windows 和 Linux")
    src = Path(__file__).resolve().parent/"raycore.cpp"
    dll = folder/("raycore.dll" if os.name == "nt" else "raycore.so")
    if dll.exists() or dll.is_symlink() or not folder.is_dir():
        raise FileExistsError("请指定已存在且没有旧成像库的目录")
    options = ["-shared", "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off",
               "-Wall", "-Wextra", "-Werror", "-finput-charset=UTF-8", "-fexec-charset=UTF-8"]
    if os.name == "nt":
        options += ["-static", "-static-libgcc", "-static-libstdc++"]
    else:
        options += ["-fPIC", "-fvisibility=hidden"]
    subprocess.run([compiler, *options, str(src), "-o", str(dll)], check=True)
    if not dll.is_file() or dll.stat().st_size == 0:
        raise RuntimeError("成像库未生成")
    return dll


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args.add_argument("--compiler", default="g++")
    config = args.parse_args()
    print(build(config.output, config.compiler))
