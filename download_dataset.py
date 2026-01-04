#!/usr/bin/env python3

import os
import sys
import time

import main as backend


def _dir_size_bytes(path: str) -> int:
    try:
        total = 0
        for root, _, files in os.walk(path):
            for name in files:
                fp = os.path.join(root, name)
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
        return total
    except Exception:
        return 0


def _format_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    x = float(max(0, n))
    for u in units:
        if x < 1024.0 or u == units[-1]:
            if u == "B":
                return f"{int(x)}{u}"
            return f"{x:.2f}{u}"
        x /= 1024.0
    return f"{n}B"


def _download_cifar10():
    print("Dataset: cifar10")
    for split in ["train", "test"]:
        train = split == "train"
        print(f"  Split: {split} ...")
        ds = backend.DatasetLoader.load_cifar10(train=train)
        print(f"  Split: {split} ok, samples={len(ds)}")


def _download_fashion_mnist():
    print("Dataset: fashion_mnist")
    for split in ["train", "test"]:
        train = split == "train"
        print(f"  Split: {split} ...")
        ds = backend.DatasetLoader.load_fashion_mnist(train=train)
        print(f"  Split: {split} ok, samples={len(ds)}")


def main():
    data_dir = str(backend.Config.DATA_DIR.resolve())
    print(f"Data dir: {data_dir}")
    start = time.time()
    before = _dir_size_bytes(data_dir)

    try:
        _download_cifar10()
        _download_fashion_mnist()
    except Exception as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1

    after = _dir_size_bytes(data_dir)
    cost = time.time() - start
    print(f"Done in {cost:.1f}s, data dir size: {_format_bytes(after)} (+{_format_bytes(after - before)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

