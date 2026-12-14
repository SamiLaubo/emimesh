"""Slab mode of processImageData: process_image on a raw VTI that does not fit
in memory, in z-slabs, with output identical to the whole-volume run.

z-slabs, not 3D blocks: VTK cell data is x-fastest (Fortran order), so a
z-slab is one contiguous range both in the VTI (vtkXMLImageDataReader reads a
sub-extent without decoding the rest) and in an F-order memmap.

Parallel slabs (workers > 1): every stage maps its slabs over a pool of worker
processes. A slab writes only its own z range of the output and only reads the
source, so the result does not depend on the order the slabs finish in. The
workers start from a forkserver, not fork: a fork of a process that has run a
numba parallel kernel hangs under the GNU OpenMP threading layer, which a conda
numba may pick. So the workers cannot inherit the memmaps; they are named files
in the scratch dir, which the workers reopen by path.
"""

import math
import multiprocessing
import numbers
import os
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import cc3d
import fastremap
import numba
import numpy as np
import pyvista as pv
import vtk
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from vtk.util.numpy_support import vtk_to_numpy

from emimesh.process_image_data import (
    final_relabel,
    gather_nearest,
    opdict,
    parse_operations,
    resample_indices,
)
from emimesh.timing import report, timed

# The operations slab mode runs, and the kwargs each may take. Everything else
# (labels=..., keep_boundary, roi*, reconnect, remove_pinches, upsample, ...)
# has an unknown reach or needs the whole image's grid, and raises.
SLAB_OPS = {
    "removeislands": {"minsize"},
    "dilate": {"radius"},
    "erode": {"radius", "struct_sequence"},
    "smooth": {"iterations", "radius"},
}

# Rough multiples of a window's bytes that one slab holds at its peak, for the
# memory estimate only (slab_memory_estimate). Not measured per kernel: check
# max_rss of a run before trusting a budget close to the node's memory.
#   raw read: the read, the remap's copy and the refit's copy
#   local ops: the window copy, an op's output and nbmorph's temporaries
#   components: the slab, its out copy and cc3d's int64 labels (8 B per voxel)
RAW_WINDOW_FACTOR = 3
LOCAL_WINDOW_FACTOR = 4


def _reader(path):
    r = vtk.vtkXMLImageDataReader()
    r.SetFileName(str(path))
    r.UpdateInformation()
    names = [r.GetCellArrayName(i) for i in range(r.GetNumberOfCellArrays())]
    if "data" not in names:
        raise ValueError(
            f"{path} has no cell array 'data' (cell arrays: {names}); slab mode reads "
            "the label image the download writes (np2pv: cell data 'data')"
        )
    return r


def _whole_extent(r):
    return r.GetOutputInformation(0).Get(vtk.vtkStreamingDemandDrivenPipeline.WHOLE_EXTENT())


def read_vti_slab(path, z0, z1):
    """Cells z0 .. z1 - 1 (all x, y) of the VTI's cell array 'data', shape
    (nx, ny, z1 - z0), Fortran order."""
    r = _reader(path)
    we = _whole_extent(r)
    assert 0 <= z0 < z1 <= we[5] - we[4], (
        f"slab {z0}:{z1} outside the image's {we[5] - we[4]} cells in z"
    )
    # point extent [z0, z1] holds the cells z0 .. z1 - 1
    r.UpdateExtent((we[0], we[1], we[2], we[3], we[4] + z0, we[4] + z1))
    a = vtk_to_numpy(r.GetOutput().GetCellData().GetArray("data"))
    return a.reshape((we[1] - we[0], we[3] - we[2], z1 - z0), order="F")


def vti_info(path):
    """(dims in cells, spacing, dtype) of the VTI's cell array 'data', reading one slice."""
    r = _reader(path)
    we = _whole_extent(r)
    dims = (we[1] - we[0], we[3] - we[2], we[5] - we[4])
    spacing = tuple(r.GetOutputInformation(0).Get(vtk.vtkDataObject.SPACING()))
    return dims, spacing, read_vti_slab(path, 0, 1).dtype


def slab_ranges(n, slab):
    """[(k0, k1), ...] covering 0 .. n in steps of slab."""
    if slab < 1:
        raise ValueError(f"slab size must be >= 1, got {slab}")
    return [(k, min(n, k + slab)) for k in range(0, n, slab)]


def _fs_type(path, mounts="/proc/self/mounts"):
    """Filesystem type of the mount holding path (the longest mount point that is
    a whole-component prefix of it), or None where there is no mounts table
    (macOS, Windows)."""
    try:
        lines = open(mounts).read().splitlines()
    except OSError:
        return None
    path = os.path.realpath(path)
    best, fs = "", None
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        # /proc/self/mounts escapes a space in a mount point as \040
        mnt = parts[1].replace("\\040", " ")
        inside = path == mnt or path.startswith(mnt.rstrip("/") + "/")
        if inside and len(mnt) >= len(best):
            best, fs = mnt, parts[2]
    return fs


def scratch_memmap(shape, dtype, scratch_dir=None, named=False):
    """A zeroed F-order memmap over a temporary file in scratch_dir.

    named=False: an unnamed file, with no name to collide or to leave behind;
    the space is freed when the last reference goes.
    named=True: a file .emimesh_slab_*.raw that worker processes can reopen by
    path (m.filename). The caller removes it (os.unlink); the memmap stays valid
    after that, and the space is freed when the last mapping goes.

    Refuses tmpfs/ramfs: there the pages are RAM that cannot be reclaimed, so the
    memory bound slab mode exists for would be gone without a sign. The disk space
    is reserved up front (posix_fallocate), so a full disk fails here with ENOSPC
    instead of with SIGBUS in the middle of a stage.
    """
    where = scratch_dir if scratch_dir is not None else tempfile.gettempdir()
    fs = _fs_type(where)
    if fs in ("tmpfs", "ramfs"):
        raise ValueError(
            f"scratch dir {where} is on {fs}: slab mode's memmaps would be RAM. Write the "
            "output (--output) to a disk-backed directory, or pass scratch_dir."
        )
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if not named:
        with tempfile.TemporaryFile(dir=scratch_dir) as f:
            if hasattr(os, "posix_fallocate") and nbytes:
                os.posix_fallocate(f.fileno(), 0, nbytes)
            return np.memmap(f, mode="w+", shape=tuple(shape), dtype=dtype, order="F")
    fd, path = tempfile.mkstemp(prefix=".emimesh_slab_", suffix=".raw", dir=scratch_dir)
    try:
        if hasattr(os, "posix_fallocate") and nbytes:
            os.posix_fallocate(fd, 0, nbytes)
        return np.memmap(path, mode="w+", shape=tuple(shape), dtype=dtype, order="F")
    except BaseException:
        os.unlink(path)
        raise
    finally:
        os.close(fd)


############################################################################################
### Worker pool: memmaps passed by path, results consumed in slab order
############################################################################################


def _desc(m):
    """What a worker needs to reopen the memmap m: (path, shape, dtype)."""
    if not (isinstance(m, np.memmap) and m.filename):
        raise TypeError(
            "parallel slabs need src and dst as named memmaps (scratch_memmap(..., named=True)): "
            "worker processes reopen them by path"
        )
    return (m.filename, m.shape, m.dtype.str)


def _open(desc, mode):
    """mode "r" opens copy-on-write ("c"): cc3d takes only writable buffers, and a
    write stays private to the worker instead of reaching the source file."""
    path, shape, dtype = desc
    return np.memmap(path, dtype=dtype, mode="c" if mode == "r" else mode, shape=shape, order="F")


def _init_worker(num_threads):
    numba.set_num_threads(min(num_threads, numba.config.NUMBA_NUM_THREADS))


def slab_pool(workers, num_threads):
    """A pool of `workers` processes with num_threads numba threads each, or None
    for workers == 1 (the serial code path)."""
    if workers == 1:
        return None
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("forkserver"),
        initializer=_init_worker,
        initargs=(num_threads,),
    )


def _imap(pool, fn, args):
    """fn(*a) for a in args on the pool, yielded in order. At most 2 x workers
    tasks are submitted ahead of the one being consumed, so the results waiting
    in the parent (removeislands' faces: 2 slices per slab) stay bounded."""
    window = 2 * pool._max_workers
    pending = deque()
    for a in args:
        pending.append(pool.submit(fn, *a))
        if len(pending) >= window:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


############################################################################################
### Stages
############################################################################################


def _merge_counts(pairs):
    """fastremap.unique(whole, return_counts=True) from (labels, counts) of the
    slabs of the whole: labels ascending in the image's dtype, counts summed as uint64."""
    L, C = [], []
    for lab, cnt in pairs:
        L.append(lab)
        C.append(cnt.astype(np.uint64))
    L, C = np.concatenate(L), np.concatenate(C)
    labels = np.unique(L)
    counts = np.zeros(len(labels), np.uint64)
    np.add.at(counts, np.searchsorted(labels, L), C)
    return labels, counts


def _unique_over(slabs):
    return _merge_counts(fastremap.unique(s, return_counts=True) for s in slabs)


def _unique_vti_slab(path, z0, z1):
    return fastremap.unique(read_vti_slab(path, z0, z1), return_counts=True)


def _unique_memmap_slab(src, k0, k1):
    return fastremap.unique(np.asarray(_open(src, "r")[:, :, k0:k1]), return_counts=True)


def label_counts(path, slab, pool=None):
    """fastremap.unique(whole image, return_counts=True), streamed over z-slabs
    of `slab` raw cells. Counts are uint64, as fastremap returns them."""
    dims, _, _ = vti_info(path)
    ranges = slab_ranges(dims[2], slab)
    if pool is None:
        return _unique_over(read_vti_slab(path, z0, z1) for z0, z1 in ranges)
    return _merge_counts(_imap(pool, _unique_vti_slab, [(path, z0, z1) for z0, z1 in ranges]))


def _resample_one(path, remapping, n_labels, ix, iy, iz):
    """One output slab: the raw cells its voxels sample (the z indices of
    resample_indices are non-decreasing, so one contiguous range), remapped and
    refit before the gather, in the whole path's order, so the dtype quirks of
    fastremap.refit are the same."""
    z_lo = int(iz[0])
    s = read_vti_slab(path, z_lo, int(iz[-1]) + 1)
    s = fastremap.remap(s, remapping)
    s = fastremap.refit(s, value=n_labels)
    return gather_nearest(s, [ix, iy, iz - z_lo])


def _resample_slab(path, remapping, n_labels, ix, iy, iz, dst, k0, k1):
    _open(dst, "r+")[:, :, k0:k1] = _resample_one(path, remapping, n_labels, ix, iy, iz)


def resample_slabs(path, remapping, n_labels, dx, slab, dst_factory, pool=None):
    """process_image's remap, refit and resample_nearest, per z-slab of `slab`
    output voxels, into dst_factory(shape, dtype)."""
    dims, spacing, raw_dtype = vti_info(path)
    idx = resample_indices(dims, spacing, dx)
    shape = tuple(len(i) for i in idx)
    ranges = slab_ranges(shape[2], slab)
    if pool is None:
        dst = None
        for k0, k1 in ranges:
            out = _resample_one(path, remapping, n_labels, idx[0], idx[1], idx[2][k0:k1])
            if dst is None:
                dst = dst_factory(shape, out.dtype)
            dst[:, :, k0:k1] = out
        return dst
    # remap keeps the raw dtype and refit(value=n) depends only on the dtype's kind
    # and n, so every slab's dtype is known before the first is read
    dtype = fastremap.refit(np.zeros(1, raw_dtype), value=n_labels).dtype
    dst = dst_factory(shape, dtype)
    args = [
        (path, remapping, n_labels, idx[0], idx[1], idx[2][k0:k1], _desc(dst), k0, k1)
        for k0, k1 in ranges
    ]
    for _ in _imap(pool, _resample_slab, args):
        pass
    return dst


def _components(s):
    """Multilabel 6-connected components of a slab (as cc3d.dust finds them), their
    number and sizes (ids 1..N). A uint64 result is viewed as int64, which bincount
    and indexing take without a copy."""
    cc = cc3d.connected_components(s, connectivity=6)
    if cc.dtype == np.uint64:
        cc = cc.view(np.int64)
    N = int(cc.max()) if cc.size else 0
    return cc, N, np.bincount(cc.ravel(order="K"), minlength=N + 1)[1:]


def _faces_one(s):
    """Pass A of one slab: (N, sizes, first-face labels, first-face components,
    last-face labels, last-face components)."""
    cc, N, size = _components(s)
    return (
        N,
        size,
        np.array(s[:, :, 0]),
        np.array(cc[:, :, 0]),
        np.array(s[:, :, -1]),
        np.array(cc[:, :, -1]),
    )


def _faces_slab(src, k0, k1):
    return _faces_one(np.asarray(_open(src, "r")[:, :, k0:k1]))


def _dust_one(s, k0, k1, N, size, small_slab):
    """Pass B of one slab: its components again, checked against pass A, with the
    small pieces (small_slab[i - 1] for component i) zeroed."""
    cc, N2, size2 = _components(s)
    if N2 != N or not np.array_equal(size2, size):
        raise RuntimeError(
            f"removeislands: relabel mismatch in slab {k0}:{k1} "
            f"({N} components in pass A, {N2} in pass B, or different sizes)"
        )
    drop = np.concatenate([[False], small_slab])
    out = s.copy(order="F")
    out[drop[cc]] = 0
    return out


def _dust_slab(src, dst, k0, k1, N, size, small_slab):
    s = np.asarray(_open(src, "r")[:, :, k0:k1])
    _open(dst, "r+")[:, :, k0:k1] = _dust_one(s, k0, k1, N, size, small_slab)


def remove_islands_slabs(src, dst, minsize, slab, pool=None):
    """cc3d.dust(src, threshold=minsize, connectivity=6) into dst, per z-slab;
    src is never written.

    A piece can run through any number of slabs, so its size is global:
      pass A: per slab, the components and their sizes; slab s's component i is
              graph node off_s + i - 1. With 6-connectivity two slabs meet only
              through face pairs (x, y, k1 - 1) ~ (x, y, k1); the same nonzero
              label on both sides is the same piece: an edge. Each slab returns
              its two faces, so the slabs are independent and the edges are
              built in slab order as the results come in.
      join:   connected components of that graph; a piece's size is the sum of
              its nodes' sizes, and it is small if size < minsize (dust's strict
              <: a piece of exactly minsize stays).
      pass B: the components again, checked against pass A's count and sizes
              (storing pass A's would cost 4 B per voxel), small ones zeroed.
    """
    ranges = slab_ranges(src.shape[2], slab)
    if pool is None:
        faces = (_faces_one(np.asarray(src[:, :, k0:k1])) for k0, k1 in ranges)
    else:
        faces = _imap(pool, _faces_slab, [(_desc(src), k0, k1) for k0, k1 in ranges])

    offsets, Ns, sizes, edges = [], [], [], []
    off, prev = 0, None
    for N, size, first_lab, first_cc, last_lab, last_cc in faces:
        if prev is not None:
            prev_lab, prev_cc, prev_off = prev
            on = (prev_lab == first_lab) & (prev_lab != 0)
            pairs = np.stack(
                [
                    prev_cc[on].astype(np.int64) + prev_off - 1,
                    first_cc[on].astype(np.int64) + off - 1,
                ],
                1,
            )
            edges.append(np.unique(pairs, axis=0))
        prev = (last_lab, last_cc, off)
        offsets.append(off)
        Ns.append(N)
        sizes.append(size)
        off += N

    n_nodes = off
    small = np.zeros(n_nodes, bool)
    if n_nodes:
        E = np.concatenate(edges) if edges else np.zeros((0, 2), np.int64)
        G = coo_matrix((np.ones(len(E), np.int8), (E[:, 0], E[:, 1])), shape=(n_nodes, n_nodes))
        _, piece = connected_components(G, directed=False)
        # float64 sums are exact below 2**53 voxels
        piece_size = np.bincount(piece, weights=np.concatenate(sizes).astype(np.float64))
        small = piece_size[piece] < minsize

    if pool is None:
        for (k0, k1), off, N, size in zip(ranges, offsets, Ns, sizes):
            s = np.asarray(src[:, :, k0:k1])
            dst[:, :, k0:k1] = _dust_one(s, k0, k1, N, size, small[off : off + N])
        return dst
    args = [
        (_desc(src), _desc(dst), k0, k1, N, size, small[off : off + N])
        for (k0, k1), off, N, size in zip(ranges, offsets, Ns, sizes)
    ]
    for _ in _imap(pool, _dust_slab, args):
        pass
    return dst


def reach(op, kwargs):
    """How far (voxels, per axis) a change can travel through op. Every nbmorph
    kernel step (D: 6-neighbour diamond, B: 3x3x3 box) looks one voxel away, so an
    artificial window boundary moves the result by at most one voxel per step:
      dilate r = r steps; erode r = r steps (zero_label_edges + r - 1 minimum);
      smooth = per iteration open (erode r + dilate r) + close (dilate r + erode r)
               + dilate r, imagemesh passing dilate_radius=radius: 5 r steps.
    """
    if op in ("dilate", "erode"):
        return int(kwargs["radius"])
    if op == "smooth":
        return 5 * int(kwargs["radius"]) * int(kwargs["iterations"])
    raise NotImplementedError(f"slab mode: no known reach for the operation {op}")


def plan_stages(operations):
    """Split parsed operations [(op, kwargs)] into the stages slab mode runs:
      ("removeislands", minsize)       global: exact components across slabs
      ("local", [(op, kwargs), ...], halo)
                                       a maximal run of local operations, run per
                                       slab on a window with halo = their summed reach
    Raises NotImplementedError for an operation or kwarg outside SLAB_OPS.
    """
    stages = []
    for op, kwargs in operations:
        if op not in SLAB_OPS:
            raise NotImplementedError(
                f"slab mode does not support the operation {op} (supported: "
                f"{sorted(SLAB_OPS)}); run without --slab_size"
            )
        extra = set(kwargs) - SLAB_OPS[op]
        if extra:
            raise NotImplementedError(
                f"slab mode: {op} does not take {sorted(extra)}; run without --slab_size"
            )
        if op == "removeislands":
            # as given, like cc3d.dust (a piece is small if size < minsize, for any
            # number: 2.5 removes 2-voxel pieces); dust's [lo, hi) range form is not done
            minsize = kwargs["minsize"]
            if isinstance(minsize, bool) or not isinstance(minsize, numbers.Real):
                raise NotImplementedError(
                    f"slab mode: removeislands takes a number as minsize, not {minsize!r}; "
                    "run without --slab_size"
                )
            stages.append(("removeislands", minsize))
        elif stages and stages[-1][0] == "local":
            _, ops, halo = stages[-1]
            stages[-1] = ("local", ops + [(op, kwargs)], halo + reach(op, kwargs))
        else:
            stages.append(("local", [(op, kwargs)], reach(op, kwargs)))
    return stages


def _local_one(src, ops, halo, k0, k1, times):
    """One slab of a local stage: its window reaches halo voxels beyond it in z
    (clipped at the image's ends, where the whole run sees the same boundary);
    only the slab itself is returned. times[i] += op i's seconds."""
    nz = src.shape[2]
    w0, w1 = max(0, k0 - halo), min(nz, k1 + halo)
    w = np.array(src[:, :, w0:w1], order="F")
    for i, (op, kwargs) in enumerate(ops):
        t0 = time.perf_counter()
        w = opdict[op](w, **kwargs)
        times[i] += time.perf_counter() - t0
    return w[:, :, k0 - w0 : k1 - w0]


def _local_slab(src, dst, ops, halo, k0, k1):
    times = [0.0] * len(ops)
    _open(dst, "r+")[:, :, k0:k1] = _local_one(_open(src, "r"), ops, halo, k0, k1, times)
    return times


def local_stage_slabs(src, dst, ops, halo, slab, times=None, pool=None):
    """The operations ops on src, into dst, per z-slab (see _local_one). x and y
    are never cut.

    times: a list of len(ops) floats; each op's seconds over all slabs are added
    to it (the window copy and the write-back are not counted). With a pool,
    these are seconds summed over the workers, not wall time."""
    t = [0.0] * len(ops)
    ranges = slab_ranges(src.shape[2], slab)
    if pool is None:
        for k0, k1 in ranges:
            dst[:, :, k0:k1] = _local_one(src, ops, halo, k0, k1, t)
    else:
        args = [(_desc(src), _desc(dst), ops, halo, k0, k1) for k0, k1 in ranges]
        for ts in _imap(pool, _local_slab, args):
            t = [a + b for a, b in zip(t, ts)]
    if times is not None:
        for i, ti in enumerate(t):
            times[i] += ti
    return dst


def _final_one(s, remapping2):
    # process_image's order: remap in place, then refit
    s = fastremap.remap(s, remapping2, in_place=True)
    return fastremap.refit(s, value=max(remapping2.values()))


def _final_slab(src, dst, remapping2, k0, k1):
    s = np.array(_open(src, "r")[:, :, k0:k1], order="F")
    _open(dst, "r+")[:, :, k0:k1] = _final_one(s, remapping2)


############################################################################################
### Memory estimate and the whole run
############################################################################################


def slab_memory_estimate(path, dx, slab, stages):
    """Rough peak bytes one slab holds in any stage (the factors at the top of the
    module), from the VTI header and one slice. The processed image is taken at the
    raw dtype's itemsize, an upper bound: refit only narrows it."""
    dims, spacing, raw_dtype = vti_info(path)
    b = np.dtype(raw_dtype).itemsize
    shape = tuple(len(i) for i in resample_indices(dims, spacing, dx))
    # raw cells one output slab samples, + 1 for the rounding of the nearest index
    raw_slices = min(dims[2], math.ceil(slab * dx / spacing[2]) + 1)
    raw = RAW_WINDOW_FACTOR * dims[0] * dims[1] * raw_slices * b
    halo = max([s[2] for s in stages if s[0] == "local"], default=0)
    local = LOCAL_WINDOW_FACTOR * shape[0] * shape[1] * min(shape[2], slab + 2 * halo) * b
    components = shape[0] * shape[1] * min(shape[2], slab) * (2 * b + 8)
    return max(raw, local, components)


def choose_workers(workers, mem_per_slab, mem_gb=None):
    """workers, lowered (never raised) so that workers x mem_per_slab <= mem_gb GiB.
    A budget below one slab runs serially, with a warning: slab mode cannot use less."""
    if isinstance(workers, bool) or not isinstance(workers, numbers.Integral) or workers < 1:
        raise ValueError(f"slab_workers must be an integer >= 1, got {workers!r}")
    if mem_gb is None:
        return workers
    fit = int(mem_gb * 2**30 // mem_per_slab)
    if fit < 1:
        print(
            f"WARNING: slab_mem_gb {mem_gb} is below one slab's estimated "
            f"{mem_per_slab / 2**30:.2f} GiB; running 1 slab at a time (lower slab_size to fit)"
        )
        return 1
    if fit < workers:
        print(f"slab_workers lowered from {workers} to {fit} to fit slab_mem_gb {mem_gb}")
    return min(workers, fit)


def process_image_slabs(
    infile, dx, operations, slab, num_threads=1, scratch_dir=None, workers=1, mem_gb=None
):
    """process_image(pv.read(infile), dx, operations, num_threads=num_threads), in
    z-slabs of `slab` output voxels: the same (image, combinedmap, cell_labels,
    cell_counts), default labels only (2..M by voxel count; no keep_ids, ncells).

    Memory is a slab window per slab in flight, not the image: the raw is read slab
    by slab, and the image lives in F-order memmaps in scratch_dir, at most two at a
    time (each stage's source is dropped once its output is written). The returned
    grid's 'data' is a view of the last memmap, not a copy (3 GB at dx 200).

    workers:
        1   -> one slab at a time, numba kernels on num_threads threads
        P>1 -> P slabs at a time in worker processes with num_threads // P numba
               threads each; memmaps are named files in scratch_dir, removed when
               their stage is done or the run fails (a killed run leaves
               .emimesh_slab_*.raw behind)
    mem_gb: a budget in GiB that lowers workers to fit (choose_workers). ex3's Slurm
    enforces no memory limit, so this is the only bound on a shared node.
    """
    # first, so that a bad operation fails before any I/O
    stages = plan_stages(parse_operations(operations))
    numba.set_num_threads(min(num_threads, numba.config.NUMBA_NUM_THREADS))

    mem = slab_memory_estimate(infile, dx, slab, stages)
    workers = choose_workers(workers, mem, mem_gb)
    threads = max(1, num_threads // workers)
    print(
        f"slab workers: {workers} x {threads} numba threads; estimated memory "
        f"{mem / 2**30:.2f} GiB per slab, {workers * mem / 2**30:.2f} GiB in total"
    )

    named = []

    def scratch(shape, dtype):
        m = scratch_memmap(shape, dtype, scratch_dir, named=workers > 1)
        if m.filename:
            named.append(m.filename)
        return m

    def release(m):
        # workers open per task, so once a stage is done the file is only the
        # parent's mapping: unlinking frees the space when that goes too
        if m.filename and os.path.exists(m.filename):
            os.unlink(m.filename)

    pool = slab_pool(workers, threads)
    try:
        # the first remap of process_image: labels 1..N in ascending order
        with timed("count_labels"):
            labels, _ = label_counts(infile, slab, pool)
        cell_labels = [int(c) for c in labels if c != 0]
        remapping = {c: i for i, c in enumerate([0] + cell_labels)}
        with timed("resample"):
            img = resample_slabs(infile, remapping, len(cell_labels), dx, slab, scratch, pool)
        print(f"image size: {img.shape}")

        # [timing] labels op<i>_<name>, i the operation's place in `operations`: a
        # removeislands stage is one operation, a local stage one per operation
        i = 0
        for stage in stages:
            print(f"slab stage {stage[0]}: {stage[1:]}")
            out = scratch(img.shape, img.dtype)
            if stage[0] == "removeislands":
                with timed(f"op{i}_removeislands"):
                    remove_islands_slabs(img, out, stage[1], slab, pool)
                i += 1
            else:
                times = [0.0] * len(stage[1])
                t0 = time.perf_counter()
                local_stage_slabs(img, out, stage[1], stage[2], slab, times=times, pool=pool)
                if pool is not None:
                    # worker-seconds overlap: share the stage's wall time out in their
                    # proportion, so the op lines still add up to wall time
                    wall, total = time.perf_counter() - t0, sum(times)
                    times = [wall * t / total if total else 0.0 for t in times]
                for (op, _), t in zip(stage[1], times):
                    report(f"op{i}_{op}", t)
                    i += 1
            release(img)
            img = out
        print(f"processed! {img.shape}")

        t0 = time.perf_counter()
        ranges = slab_ranges(img.shape[2], slab)
        if pool is None:
            labels, counts = _unique_over(img[:, :, k0:k1] for k0, k1 in ranges)
        else:
            labels, counts = _merge_counts(
                _imap(pool, _unique_memmap_slab, [(_desc(img), k0, k1) for k0, k1 in ranges])
            )
        cell_labels, remapping2, combinedmap = final_relabel(labels, counts, remapping)
        if pool is None:
            final = None
            for k0, k1 in ranges:
                s = _final_one(np.array(img[:, :, k0:k1], order="F"), remapping2)
                if final is None:
                    final = scratch(img.shape, s.dtype)
                final[:, :, k0:k1] = s
        else:
            # remap in place keeps img's dtype; refit depends only on its kind and the value
            dtype = fastremap.refit(np.zeros(1, img.dtype), value=max(remapping2.values())).dtype
            final = scratch(img.shape, dtype)
            args = [(_desc(img), _desc(final), remapping2, k0, k1) for k0, k1 in ranges]
            for _ in _imap(pool, _final_slab, args):
                pass
        release(img)
        del img
        report("final_relabel", time.perf_counter() - t0)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        for p in named:
            if os.path.exists(p):
                os.unlink(p)

    # as imagemesh.image.np2pv, with a view instead of flatten's copy
    grid = pv.ImageData(dimensions=np.array(final.shape) + 1, spacing=(dx,) * 3, origin=(0, 0, 0))
    grid["data"] = final.ravel(order="F")
    return grid, combinedmap, cell_labels, counts
