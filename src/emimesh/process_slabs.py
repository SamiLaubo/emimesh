"""Slab mode of processImageData: process_image on a raw VTI that does not fit
in memory, in z-slabs, with output identical to the whole-volume run.

z-slabs, not 3D blocks: VTK cell data is x-fastest (Fortran order), so a
z-slab is one contiguous range both in the VTI (vtkXMLImageDataReader reads a
sub-extent without decoding the rest) and in an F-order memmap.
"""

import numbers
import os
import tempfile
import time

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
    assert 0 <= z0 < z1 <= we[5] - we[4], f"slab {z0}:{z1} outside the image's {we[5] - we[4]} cells in z"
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


def scratch_memmap(shape, dtype, scratch_dir=None):
    """A zeroed F-order memmap over an unnamed temporary file in scratch_dir: no
    name to collide or to leave behind, and the space is freed when the last
    reference goes.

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
    with tempfile.TemporaryFile(dir=scratch_dir) as f:
        if hasattr(os, "posix_fallocate") and nbytes:
            os.posix_fallocate(f.fileno(), 0, nbytes)
        return np.memmap(f, mode="w+", shape=tuple(shape), dtype=dtype, order="F")


def _unique_over(slabs):
    """fastremap.unique(whole, return_counts=True) from the slabs of the whole:
    labels ascending in the image's dtype, counts summed as uint64."""
    L, C = [], []
    for s in slabs:
        l, c = fastremap.unique(s, return_counts=True)
        L.append(l)
        C.append(c.astype(np.uint64))
    L, C = np.concatenate(L), np.concatenate(C)
    labels = np.unique(L)
    counts = np.zeros(len(labels), np.uint64)
    np.add.at(counts, np.searchsorted(labels, L), C)
    return labels, counts


def label_counts(path, slab):
    """fastremap.unique(whole image, return_counts=True), streamed over z-slabs
    of `slab` raw cells. Counts are uint64, as fastremap returns them."""
    dims, _, _ = vti_info(path)
    return _unique_over(read_vti_slab(path, z0, z1) for z0, z1 in slab_ranges(dims[2], slab))


def resample_slabs(path, remapping, n_labels, dx, slab, dst_factory):
    """process_image's remap, refit and resample_nearest, per z-slab of `slab`
    output voxels, into dst_factory(shape, dtype).

    Each slab reads only the raw cells its voxels sample: the z indices of
    resample_indices are non-decreasing, so that is one contiguous range. Remap
    and refit come before the gather, in the whole path's order, so the dtype
    quirks of fastremap.refit are the same.
    """
    dims, spacing, _ = vti_info(path)
    idx = resample_indices(dims, spacing, dx)
    shape = tuple(len(i) for i in idx)
    dst = None
    for k0, k1 in slab_ranges(shape[2], slab):
        iz = idx[2][k0:k1]
        z_lo = int(iz[0])
        s = read_vti_slab(path, z_lo, int(iz[-1]) + 1)
        s = fastremap.remap(s, remapping)
        s = fastremap.refit(s, value=n_labels)
        out = gather_nearest(s, [idx[0], idx[1], iz - z_lo])
        if dst is None:
            dst = dst_factory(shape, out.dtype)
        dst[:, :, k0:k1] = out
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


def remove_islands_slabs(src, dst, minsize, slab):
    """cc3d.dust(src, threshold=minsize, connectivity=6) into dst, per z-slab;
    src is never written.

    A piece can run through any number of slabs, so its size is global:
      pass A: per slab, the components and their sizes; slab s's component i is
              graph node off_s + i - 1. With 6-connectivity two slabs meet only
              through face pairs (x, y, k1 - 1) ~ (x, y, k1); the same nonzero
              label on both sides is the same piece: an edge.
      join:   connected components of that graph; a piece's size is the sum of
              its nodes' sizes, and it is small if size < minsize (dust's strict
              <: a piece of exactly minsize stays).
      pass B: the components again, checked against pass A's count and sizes
              (storing pass A's would cost 4 B per voxel), small ones zeroed.
    """
    ranges = slab_ranges(src.shape[2], slab)
    offsets, Ns, sizes, edges = [], [], [], []
    off, prev = 0, None
    for k0, k1 in ranges:
        s = np.asarray(src[:, :, k0:k1])
        cc, N, size = _components(s)
        if prev is not None:
            prev_lab, prev_cc, prev_off = prev
            on = (prev_lab == s[:, :, 0]) & (prev_lab != 0)
            pairs = np.stack(
                [prev_cc[on].astype(np.int64) + prev_off - 1, cc[:, :, 0][on].astype(np.int64) + off - 1], 1
            )
            edges.append(np.unique(pairs, axis=0))
        prev = (np.array(s[:, :, -1]), np.array(cc[:, :, -1]), off)
        offsets.append(off)
        Ns.append(N)
        sizes.append(size)
        off += N
        del s, cc

    n_nodes = off
    small = np.zeros(n_nodes, bool)
    if n_nodes:
        E = np.concatenate(edges) if edges else np.zeros((0, 2), np.int64)
        G = coo_matrix((np.ones(len(E), np.int8), (E[:, 0], E[:, 1])), shape=(n_nodes, n_nodes))
        _, piece = connected_components(G, directed=False)
        # float64 sums are exact below 2**53 voxels
        piece_size = np.bincount(piece, weights=np.concatenate(sizes).astype(np.float64))
        small = piece_size[piece] < minsize

    for (k0, k1), off, N, size in zip(ranges, offsets, Ns, sizes):
        s = np.asarray(src[:, :, k0:k1])
        cc, N2, size2 = _components(s)
        if N2 != N or not np.array_equal(size2, size):
            raise RuntimeError(
                f"removeislands: relabel mismatch in slab {k0}:{k1} "
                f"({N} components in pass A, {N2} in pass B, or different sizes)"
            )
        drop = np.concatenate([[False], small[off : off + N]])
        out = s.copy(order="F")
        out[drop[cc]] = 0
        dst[:, :, k0:k1] = out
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


def local_stage_slabs(src, dst, ops, halo, slab, times=None):
    """The operations ops on src, into dst, per z-slab: each slab's window reaches
    halo voxels beyond it in z (clipped at the image's ends, where the whole run
    sees the same boundary), and only the slab itself is written back. x and y
    are never cut.

    times: a list of len(ops) floats; each op's seconds over all slabs are added
    to it (the window copy and the write-back are not counted)."""
    nz = src.shape[2]
    for k0, k1 in slab_ranges(nz, slab):
        w0, w1 = max(0, k0 - halo), min(nz, k1 + halo)
        w = np.array(src[:, :, w0:w1], order="F")
        for i, (op, kwargs) in enumerate(ops):
            t0 = time.perf_counter()
            w = opdict[op](w, **kwargs)
            if times is not None:
                times[i] += time.perf_counter() - t0
        dst[:, :, k0:k1] = w[:, :, k0 - w0 : k1 - w0]
    return dst


def process_image_slabs(infile, dx, operations, slab, num_threads=1, scratch_dir=None):
    """process_image(pv.read(infile), dx, operations, num_threads=num_threads), in
    z-slabs of `slab` output voxels: the same (image, combinedmap, cell_labels,
    cell_counts), default labels only (2..M by voxel count; no keep_ids, ncells).

    Memory is a slab window, not the image: the raw is read slab by slab, and the
    image lives in F-order memmaps in scratch_dir, at most two at a time (each
    stage's source is dropped once its output is written). The returned grid's
    'data' is a view of the last memmap, not a copy (3 GB at dx 200).
    """
    # first, so that a bad operation fails before any I/O
    stages = plan_stages(parse_operations(operations))
    numba.set_num_threads(min(num_threads, numba.config.NUMBA_NUM_THREADS))

    def scratch(shape, dtype):
        return scratch_memmap(shape, dtype, scratch_dir)

    # the first remap of process_image: labels 1..N in ascending order
    with timed("count_labels"):
        labels, _ = label_counts(infile, slab)
    cell_labels = [int(c) for c in labels if c != 0]
    remapping = {c: i for i, c in enumerate([0] + cell_labels)}
    with timed("resample"):
        img = resample_slabs(infile, remapping, len(cell_labels), dx, slab, scratch)
    print(f"image size: {img.shape}")

    # [timing] labels op<i>_<name>, i the operation's place in `operations`: a
    # removeislands stage is one operation, a local stage one per operation
    i = 0
    for stage in stages:
        print(f"slab stage {stage[0]}: {stage[1:]}")
        out = scratch(img.shape, img.dtype)
        if stage[0] == "removeislands":
            with timed(f"op{i}_removeislands"):
                remove_islands_slabs(img, out, stage[1], slab)
            i += 1
        else:
            times = [0.0] * len(stage[1])
            local_stage_slabs(img, out, stage[1], stage[2], slab, times=times)
            for (op, _), t in zip(stage[1], times):
                report(f"op{i}_{op}", t)
                i += 1
        img = out
    print(f"processed! {img.shape}")

    t0 = time.perf_counter()
    ranges = slab_ranges(img.shape[2], slab)
    labels, counts = _unique_over(img[:, :, k0:k1] for k0, k1 in ranges)
    cell_labels, remapping2, combinedmap = final_relabel(labels, counts, remapping)
    final = None
    for k0, k1 in ranges:
        # process_image's order: remap in place, then refit
        s = np.array(img[:, :, k0:k1], order="F")
        s = fastremap.remap(s, remapping2, in_place=True)
        s = fastremap.refit(s, value=max(remapping2.values()))
        if final is None:
            final = scratch(img.shape, s.dtype)
        final[:, :, k0:k1] = s
    del img
    report("final_relabel", time.perf_counter() - t0)

    # as imagemesh.image.np2pv, with a view instead of flatten's copy
    grid = pv.ImageData(dimensions=np.array(final.shape) + 1, spacing=(dx,) * 3, origin=(0, 0, 0))
    grid["data"] = final.ravel(order="F")
    return grid, combinedmap, cell_labels, counts
