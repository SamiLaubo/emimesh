"""
Check that parallel slabs (slab_workers > 1) give the same processed image as one
slab at a time, and optionally as the whole-volume process_image, on a real raw.
Prints wall time and peak memory per run; exits 1 on any difference.

usage (from the emimesh root):
    python benchmarks/compare_slab_workers.py \
        --infile results/_raw_cache/<key>/raw.vti --dx 400 --slab 128 \
        --workers 1 4 --nthreads 8 --whole --scratch results/_compare_slab_workers \
        -o removeislands minsize=1250 -o dilate radius=2 \
        -o smooth iterations=1 radius=2 -o erode radius=2

The first run is the reference (--whole puts the whole-volume run first). Each run
is a separate process with its log in <scratch>/<run>/log.txt; the outputs are
written as F-order .npy beside a json of the label maps and compared slab by slab,
so no comparison holds two images in memory.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def run_one(args, mode, workers, out):
    """One run in this process (called in the child): processed image to out/img.npy,
    labels and maps to out/meta.json."""
    import pyvista as pv

    from emimesh.process_image_data import process_image
    from emimesh.process_slabs import process_image_slabs

    out.mkdir(parents=True, exist_ok=True)
    if mode == "whole":
        g, combinedmap, cell_labels, counts = process_image(
            pv.read(args.infile), args.dx, args.operation, num_threads=args.nthreads
        )
    else:
        g, combinedmap, cell_labels, counts = process_image_slabs(
            args.infile,
            args.dx,
            args.operation,
            args.slab,
            num_threads=args.nthreads,
            scratch_dir=out,
            workers=workers,
        )
    shape = tuple(int(n) - 1 for n in g.dimensions)
    img = np.asarray(g["data"]).reshape(shape, order="F")
    # F order on disk: a z-slab is one contiguous range, as in the memmaps
    np.lib.format.open_memmap(out / "img.npy", mode="w+", dtype=img.dtype, shape=shape, fortran_order=True)[:] = img
    meta = {
        "combinedmap": {str(k): int(v) for k, v in combinedmap.items()},
        "cell_labels": [int(c) for c in cell_labels],
        "counts": [int(c) for c in counts],
    }
    (out / "meta.json").write_text(json.dumps(meta))


def compare(ref, other, slab):
    """List of differences between two run folders (empty if identical)."""
    diffs = []
    a = np.load(ref / "img.npy", mmap_mode="r")
    b = np.load(other / "img.npy", mmap_mode="r")
    if a.shape != b.shape or a.dtype != b.dtype:
        return [f"image {a.shape} {a.dtype} vs {b.shape} {b.dtype}"]
    n_diff = 0
    for k0 in range(0, a.shape[2], slab):
        n_diff += int(np.count_nonzero(a[:, :, k0 : k0 + slab] != b[:, :, k0 : k0 + slab]))
    if n_diff:
        diffs.append(f"image: {n_diff} voxels differ")
    ma, mb = (json.loads((d / "meta.json").read_text()) for d in (ref, other))
    for key in ma:
        if ma[key] != mb[key]:
            diffs.append(f"{key} differs")
    return diffs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--infile", required=True)
    p.add_argument("--dx", type=int, required=True)
    p.add_argument("--slab", type=int, default=128)
    p.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    p.add_argument("--nthreads", type=int, default=1)
    p.add_argument("--whole", action="store_true", help="also run the whole-volume path, as the reference")
    p.add_argument("--scratch", required=True, help="disk-backed folder for memmaps and outputs")
    p.add_argument("-o", "--operation", nargs="+", action="append", default=[])
    p.add_argument("--child", nargs=2, help=argparse.SUPPRESS)  # mode, workers: run one, in this process
    args = p.parse_args()
    scratch = Path(args.scratch)

    if args.child:
        mode, workers = args.child[0], int(args.child[1])
        run_one(args, mode, workers, scratch / (mode if mode == "whole" else f"slab_P{workers}"))
        return

    from emimesh.timing import parse_timings

    runs = ([("whole", 1)] if args.whole else []) + [("slab", w) for w in args.workers]
    rows, timings = [], {}
    for mode, w in runs:
        name = "whole" if mode == "whole" else f"slab_P{w}"
        print(f"=== {name}", flush=True)
        (scratch / name).mkdir(parents=True, exist_ok=True)
        log = scratch / name / "log.txt"
        t0 = time.perf_counter()
        with open(log, "w") as f:
            proc = subprocess.Popen(
                [sys.executable, __file__] + sys.argv[1:] + ["--child", mode, str(w)],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
            # wait4: this child's own rusage. ru_maxrss is the largest single process
            # (KiB on Linux): with P > 1 a worker's or the parent's peak, not their sum
            _, status, ru = os.wait4(proc.pid, 0)
        wall = time.perf_counter() - t0
        if os.waitstatus_to_exitcode(status) != 0:
            sys.exit(f"{name} failed, see {log}")
        rows.append((name, wall, ru.ru_maxrss / 2**20))
        timings[name] = parse_timings(log.read_text())

    ref = scratch / rows[0][0]
    ok = True
    print(f"\nreference: {rows[0][0]}")
    print(f"{'run':<10} {'wall s':>8} {'max RSS GiB':>12}  result")
    for name, wall, rss in rows:
        diffs = [] if name == rows[0][0] else compare(ref, scratch / name, args.slab)
        ok &= not diffs
        print(f"{name:<10} {wall:8.1f} {rss:12.2f}  {'; '.join(diffs) if diffs else 'identical'}")

    labels = list(dict.fromkeys(k for t in timings.values() for k in t))
    print(f"\n{'[timing] s':<20}" + "".join(f"{n:>10}" for n in timings))
    for label in labels:
        print(f"{label:<20}" + "".join(f"{t.get(label, float('nan')):10.1f}" for t in timings.values()))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
