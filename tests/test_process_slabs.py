"""Slab mode of processImageData (emimesh.process_slabs): every stage, and the
whole run, against the whole-volume process_image, byte for byte."""

import os
import sys

import cc3d
import fastremap
import numpy as np
import pytest
import pyvista as pv
from imagemesh.image import np2pv

from emimesh import process_slabs
from emimesh.clients import process_image_data as cli
from emimesh.process_image_data import (
    _gather,
    opdict,
    parse_operations,
    process_image,
    resample_nearest,
)
from emimesh.process_slabs import (
    label_counts,
    local_stage_slabs,
    plan_stages,
    process_image_slabs,
    read_vti_slab,
    remove_islands_slabs,
    resample_slabs,
    scratch_memmap,
    slab_ranges,
    vti_info,
)
from emimesh.timing import parse_timings

BODY = 10**9
DIMS = (30, 28, 26)
SPACING = (16.0, 16.0, 20.0)
# the neuron pair's local operations (config_files/neuron_pair.yml)
PAIR_OPS = ["dilate radius=2", "smooth iterations=1 radius=2", "erode radius=2"]
PAIR_OPS_SPLIT = [o.split() for o in PAIR_OPS]


def cells(shape=(64, 60, 56), n=60, seed=3):
    """A dense, noisy segmentation: nearest of n seeds (anisotropic distance),
    with salt noise, holes and large body ids (copied from test_tiles.py)."""
    rng = np.random.default_rng(seed)
    x = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1)
    seeds = rng.uniform(0, 1, (n, 3)) * shape
    scale = rng.uniform(0.5, 2.0, (n, 3))
    d = np.stack([np.linalg.norm((x - s) * w, axis=-1) for s, w in zip(seeds, scale)])
    img = BODY + 2 + 7 * np.argmin(d, axis=0)
    img[np.sort(d, axis=0)[1] - np.min(d, axis=0) < 1.5] = 0  # gaps between cells
    salt = rng.random(shape) < 0.02
    img[salt] = BODY + 2 + 7 * rng.integers(0, n, salt.sum())
    img[rng.random(shape) < 0.02] = 0
    return img.astype(np.uint64)


def write_vti(a, path):
    """Written by np2pv(...).save, the writer the download uses, so the reader
    sees the download's VTI format."""
    g = np2pv(a, SPACING)
    g.origin = (512.0, 768.0, 1280.0)  # nonzero: both paths must ignore it
    g.save(path)
    return path


@pytest.fixture
def vti(tmp_path):
    """Small uint8 labels, like a downloaded raw."""
    return write_vti((cells(DIMS, n=10) % 6).astype(np.uint8), tmp_path / "raw.vti")


@pytest.fixture
def vti_body_ids(tmp_path):
    return write_vti(cells(DIMS, n=10), tmp_path / "raw.vti")


@pytest.fixture
def vti_300_labels(tmp_path):
    a = (np.arange(np.prod(DIMS)) % 301).reshape(DIMS, order="F").astype(np.uint16)
    return write_vti(a, tmp_path / "raw.vti")


REAL_FS_TYPE = process_slabs._fs_type


@pytest.fixture(autouse=True)
def scratch_on_any_fs(monkeypatch):
    """The tests' memmaps are a few kB, and pytest's tmp_path is tmpfs on some
    distros (Fedora, Arch): the tmpfs guard is off here and has its own tests."""
    monkeypatch.setattr(process_slabs, "_fs_type", lambda path, *a: None)


def whole_raw(path):
    g = pv.read(path)
    return np.asarray(g["data"]).reshape(np.array(g.dimensions) - 1, order="F")


def old_resample_nearest(img, resolution, dx):
    """resample_nearest as it was before the slab extraction (reference)."""
    scales = [dx / r for r in resolution]
    new_dims = [max(1, round(n * r / dx)) for n, r in zip(img.shape, resolution)]
    idx = [
        np.clip(np.floor(s * np.arange(n) + 0.5 * s), 0, m - 1).astype(np.intp)
        for s, n, m in zip(scales, new_dims, img.shape)
    ]
    if img.flags.f_contiguous and not img.flags.c_contiguous:
        return _gather(img.T, *idx[::-1]).T
    return _gather(img, *idx)


def in_ram(shape, dtype):
    return np.zeros(shape, dtype, order="F")


############################################################################################
### Task 1: streamed input
############################################################################################


@pytest.mark.parametrize("order", ["F", "C"])
@pytest.mark.parametrize("dx", [24, 12])
def test_resample_nearest_unchanged(order, dx):
    img = np.random.default_rng(0).integers(0, 5, DIMS).astype(np.uint8)
    img = np.asfortranarray(img) if order == "F" else np.ascontiguousarray(img)
    new, old = resample_nearest(img, SPACING, dx), old_resample_nearest(img, SPACING, dx)
    assert new.flags.f_contiguous == old.flags.f_contiguous
    assert np.array_equal(new, old)


@pytest.mark.parametrize("z0, z1", [(0, 1), (3, 11), (23, 26), (0, 26)])
def test_read_vti_slab_matches_pv_read(vti, z0, z1):
    whole = whole_raw(vti)
    s = read_vti_slab(vti, z0, z1)
    assert s.shape == whole[:, :, z0:z1].shape and s.dtype == whole.dtype
    assert np.array_equal(s, whole[:, :, z0:z1])


def test_vti_info(vti):
    dims, spacing, dtype = vti_info(vti)
    assert dims == DIMS and tuple(spacing) == SPACING and dtype == np.uint8


def test_read_vti_slab_rejects_point_data(tmp_path):
    g = np2pv(np.zeros((4, 4, 4), np.uint8), (1, 1, 1), as_point_data=True)
    g.save(tmp_path / "p.vti")
    with pytest.raises(ValueError, match="cell array 'data'"):
        vti_info(tmp_path / "p.vti")


def test_slab_ranges():
    assert slab_ranges(10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert slab_ranges(3, 7) == [(0, 3)]
    with pytest.raises(ValueError):
        slab_ranges(10, 0)


@pytest.mark.parametrize("slab", [1, 4, 100])
def test_label_counts_match_unique(vti_body_ids, slab):
    l, c = fastremap.unique(whole_raw(vti_body_ids), return_counts=True)
    L, C = label_counts(vti_body_ids, slab)
    assert np.array_equal(L, l) and L.dtype == l.dtype
    assert np.array_equal(C, c) and C.dtype == np.uint64


@pytest.mark.parametrize("fixture", ["vti", "vti_body_ids", "vti_300_labels"])
@pytest.mark.parametrize("dx", [24, 12])  # coarsen and refine
@pytest.mark.parametrize("slab", [1, 5, 100])
def test_resample_slabs_match_whole(fixture, dx, slab, request):
    path = request.getfixturevalue(fixture)
    whole = whole_raw(path)
    labels = [int(x) for x in np.unique(whole) if x != 0]
    remapping = {int(c): i for i, c in enumerate([0] + labels)}
    ref = fastremap.refit(fastremap.remap(whole, remapping), value=len(labels))
    ref = resample_nearest(ref, SPACING, dx)
    out = resample_slabs(path, remapping, len(labels), dx, slab, in_ram)
    assert out.dtype == ref.dtype and out.shape == ref.shape
    assert np.array_equal(out, ref)


def test_scratch_memmap_leaves_no_file(tmp_path):
    m = scratch_memmap((5, 4, 3), np.uint8, tmp_path)
    m[:] = 7
    assert list(tmp_path.iterdir()) == [] and m.flags.f_contiguous and (m == 7).all()


############################################################################################
### Task 2: exact slab-wise removeislands
############################################################################################


def dust(a, m):
    return cc3d.dust(a, threshold=m, connectivity=6)


def run_dust_slabs(a, m, slab):
    return remove_islands_slabs(a, np.zeros_like(a, order="F"), m, slab)


@pytest.mark.parametrize("slab", [1, 2, 3, 7, 1000])
@pytest.mark.parametrize("m", [1, 5, 40, 500])
def test_remove_islands_matches_dust(slab, m):
    # dense, with touching labels and pieces cut by every slab boundary
    a = np.asfortranarray(cells((24, 22, 20), n=12).astype(np.uint8) % 4)
    src = a.copy(order="F")
    out = run_dust_slabs(a, m, slab)
    assert np.array_equal(out, dust(a, m))
    assert np.array_equal(a, src)  # src is never written


def test_remove_islands_u_shape_joined_far_away():
    # one label-1 piece: two z-columns joined only in the top slab; each column
    # alone < m, together == m -> kept; with slab 2 the join is 9 slabs away
    a = np.zeros((5, 5, 20), np.uint8, order="F")
    a[1, 1, :] = 1
    a[3, 1, :] = 1
    a[1:4, 1, 19] = 1
    m = 41  # 20 + 20 + 1 voxels
    out = run_dust_slabs(a, m, 2)
    assert np.array_equal(out, dust(a, m)) and out.any()
    assert not run_dust_slabs(a, m + 1, 2).any()


def test_remove_islands_exact_threshold_across_boundary():
    a = np.zeros((4, 4, 10), np.uint8, order="F")
    a[1, 1, 3:9] = 2  # 6 voxels across the slab-5 boundary
    assert run_dust_slabs(a, 6, 5).sum() > 0 and run_dust_slabs(a, 7, 5).sum() == 0
    assert np.array_equal(run_dust_slabs(a, 6, 5), dust(a, 6))


def test_remove_islands_touching_labels_are_separate():
    a = np.zeros((4, 4, 10), np.uint8, order="F")
    a[1, 1, 0:5] = 1
    a[1, 1, 5:7] = 2  # 2 touches 1 across the boundary at z = 5
    assert np.array_equal(run_dust_slabs(a, 3, 5), dust(a, 3))
    assert (run_dust_slabs(a, 3, 5) == 2).sum() == 0


def test_remove_islands_empty():
    a = np.zeros((4, 4, 9), np.uint8, order="F")
    assert not run_dust_slabs(a, 3, 2).any()


def test_remove_islands_detects_relabel_mismatch(monkeypatch):
    # pass B must see pass A's components: a cc3d that numbers differently on
    # its second call must raise, not silently zero the wrong pieces
    a = np.zeros((4, 4, 6), np.uint8, order="F")
    a[1, 1, :] = 1
    a[3, 3, 0] = 2  # slab 0: sizes 2 and 1, so a swap shows
    real, calls = cc3d.connected_components, []

    def swapped_in_pass_b(x, **kw):
        cc = real(x, **kw)
        calls.append(1)
        if len(calls) > len(slab_ranges(6, 2)):
            cc = np.where(cc == 1, 2, np.where(cc == 2, 1, cc)).astype(cc.dtype)
        return cc

    monkeypatch.setattr(process_slabs.cc3d, "connected_components", swapped_in_pass_b)
    with pytest.raises(RuntimeError, match="relabel"):
        run_dust_slabs(a, 3, 2)


############################################################################################
### Task 3: local operations with a halo, and the stage planner
############################################################################################


def apply_whole(a, ops):
    for op, kw in ops:
        a = opdict[op](a, **kw)
    return a


@pytest.mark.parametrize(
    "ops",
    [
        PAIR_OPS,
        ["dilate radius=1"],
        ["erode radius=3"],
        ["erode radius=2 struct_sequence=D"],
        ["smooth iterations=2 radius=1"],
    ],
)
@pytest.mark.parametrize("slab", [1, 3, 8, 1000])  # slab 1: every core has exactly `halo` around it
def test_local_stage_matches_whole(ops, slab):
    a = np.asfortranarray(cells((26, 24, 30), n=14).astype(np.uint8) % 5)
    ((kind, run_ops, halo),) = plan_stages(parse_operations([o.split() for o in ops]))
    assert kind == "local"
    out = local_stage_slabs(a, np.zeros_like(a, order="F"), run_ops, halo, slab)
    assert np.array_equal(out, apply_whole(a.copy(order="F"), run_ops))


def test_plan_stages_pair():
    ops = parse_operations([o.split() for o in ["removeislands minsize=10000"] + PAIR_OPS])
    st = plan_stages(ops)
    assert st[0] == ("removeislands", 10000)
    assert st[1][0] == "local" and [op for op, _ in st[1][1]] == ["dilate", "smooth", "erode"]
    assert st[1][2] == 14  # dilate 2 + smooth 5 * 2 * 1 + erode 2
    assert len(st) == 2


def test_plan_stages_splits_runs():
    ops = parse_operations(
        [o.split() for o in ["dilate radius=1", "removeislands minsize=5", "erode radius=1"]]
    )
    assert [s[0] for s in plan_stages(ops)] == ["local", "removeislands", "local"]


@pytest.mark.parametrize(
    "bad",
    [
        "remove_pinches",
        "upsample factor=2",
        "dilate radius=1 labels=[3]",
        "removeislands minsize=5 keep_boundary=True",
        "roigenerate labels=[1]",
        "smooth iterations=1 radius=2 labels=[2]",
    ],
)
def test_plan_stages_rejects(bad):
    with pytest.raises(NotImplementedError, match=bad.split()[0]):
        plan_stages(parse_operations([bad.split()]))


############################################################################################
### Task 4: process_image_slabs and the --slab_size CLI
############################################################################################


def both(vti, ops, dx, slab, tmp_path):
    ops = [o.split() for o in ops]
    ref = process_image(pv.read(vti), dx, ops)
    out = process_image_slabs(vti, dx, ops, slab, scratch_dir=tmp_path)
    return ref, out


def assert_same(ref, out):
    (g0, m0, l0, c0), (g1, m1, l1, c1) = ref, out
    d0, d1 = np.asarray(g0["data"]), np.asarray(g1["data"])
    assert d0.dtype == d1.dtype and np.array_equal(d0, d1)
    assert g0.dimensions == g1.dimensions and g0.spacing == g1.spacing and g0.origin == g1.origin
    assert m0 == m1
    assert list(map(int, l0)) == list(map(int, l1))
    assert np.array_equal(np.asarray(c0), np.asarray(c1))


@pytest.mark.parametrize(
    "ops",
    [
        [],
        ["removeislands minsize=40"] + PAIR_OPS,
        PAIR_OPS + ["removeislands minsize=40", "dilate radius=1"],
    ],
)
@pytest.mark.parametrize("dx, slab", [(24, 1), (24, 4), (12, 7), (24, 1000)])
def test_slabs_match_whole(vti, ops, dx, slab, tmp_path):
    assert_same(*both(vti, ops, dx, slab, tmp_path))


def test_slabs_match_whole_body_ids(vti_body_ids, tmp_path):
    assert_same(*both(vti_body_ids, PAIR_OPS, 24, 3, tmp_path))


def test_slabs_match_whole_many_labels(vti_300_labels, tmp_path):
    ref, out = both(vti_300_labels, [], 24, 3, tmp_path)
    assert np.asarray(ref[0]["data"]).max() > 255  # the uint16 path is exercised
    assert_same(ref, out)


def test_slabs_match_whole_empty_after_removeislands(vti, tmp_path):
    ref, out = both(vti, ["removeislands minsize=1000000000"], 24, 3, tmp_path)
    assert not np.asarray(ref[0]["data"]).any()
    assert_same(ref, out)


def test_slabs_grid_is_a_view(vti, tmp_path, monkeypatch):
    # the grid must not hold a second full copy: at dx 200 that copy is 3 GB
    made, real = [], process_slabs.scratch_memmap
    monkeypatch.setattr(
        process_slabs, "scratch_memmap", lambda *a, **k: made.append(real(*a, **k)) or made[-1]
    )
    scratch = tmp_path / "scratch"  # not tmp_path: the vti fixture lives there
    scratch.mkdir()
    g, *_ = process_image_slabs(vti, 24, PAIR_OPS_SPLIT, 3, scratch_dir=scratch)
    assert np.shares_memory(np.asarray(g["data"]), made[-1])
    assert list(scratch.iterdir()) == []


def test_slabs_failure_leaves_no_file(vti, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(process_slabs, "remove_islands_slabs", boom)  # after the resample pass
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(RuntimeError, match="boom"):
        process_image_slabs(vti, 24, [["removeislands", "minsize=5"]], 3, scratch_dir=scratch)
    assert list(scratch.iterdir()) == []


def test_slabs_reject_a_bad_operation_before_reading(tmp_path):
    with pytest.raises(NotImplementedError, match="remove_pinches"):
        process_image_slabs(tmp_path / "missing.vti", 24, [["remove_pinches"]], 3)


def run_cli(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["emi-process-image-data"] + argv)
    cli.main()


CLI_OPS = ["-o", "removeislands", "minsize=40", "-o", "dilate", "radius=2",
           "-o", "smooth", "iterations=1", "radius=2", "-o", "erode", "radius=2"]  # fmt: skip


def test_cli_slab_size_matches_whole(vti, tmp_path, monkeypatch):
    base = ["--infile", str(vti), "--dx", "24"] + CLI_OPS
    run_cli(monkeypatch, base + ["--output", str(tmp_path / "w" / "processed.vti")])
    run_cli(
        monkeypatch, base + ["--slab_size", "3", "--output", str(tmp_path / "s" / "processed.vti")]
    )
    w, s = (pv.read(tmp_path / d / "processed.vti") for d in "ws")
    assert np.array_equal(np.asarray(w["data"]), np.asarray(s["data"]))
    stat = "imagestatistic.yml"
    assert (tmp_path / "w" / stat).read_text() == (tmp_path / "s" / stat).read_text()
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == [stat, "processed.vti"]


############################################################################################
### Final review fixes
############################################################################################


def test_fs_type_takes_the_longest_mount_prefix(tmp_path):
    mounts = tmp_path / "mounts"
    mounts.write_text(
        "rootfs / ext4 rw 0 0\nnone /tmp tmpfs rw 0 0\nnone /tmp/deep ext4 rw 0 0\n"
        "none /mnt/a\\040b ramfs rw 0 0\n"
    )
    assert REAL_FS_TYPE("/tmp/x/y", mounts) == "tmpfs"
    assert REAL_FS_TYPE("/tmp/deep/z", mounts) == "ext4"
    assert REAL_FS_TYPE("/tmpfoo/z", mounts) == "ext4"  # a component, not a string prefix
    assert REAL_FS_TYPE("/mnt/a b/c", mounts) == "ramfs"  # \040 is a space
    assert REAL_FS_TYPE("/home", tmp_path / "missing") is None  # no /proc: macOS, Windows


def test_scratch_memmap_rejects_tmpfs(tmp_path, monkeypatch):
    # memmaps on tmpfs are RAM: the bound slab mode exists for would be gone silently
    monkeypatch.setattr(process_slabs, "_fs_type", lambda path, *a: "tmpfs")
    with pytest.raises(ValueError, match="tmpfs"):
        scratch_memmap((4, 4, 4), np.uint8, tmp_path)


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="no posix_fallocate here")
def test_scratch_memmap_reserves_disk_up_front(tmp_path, monkeypatch):
    # a full disk must fail here with ENOSPC, not with SIGBUS halfway through a stage
    calls, real = [], os.posix_fallocate
    monkeypatch.setattr(
        process_slabs.os,
        "posix_fallocate",
        lambda fd, off, n: calls.append((off, n)) or real(fd, off, n),
    )
    m = scratch_memmap((5, 4, 3), np.uint16, tmp_path)
    assert calls == [(0, 120)] and not m.any()


def test_plan_stages_keeps_a_float_minsize():
    # cc3d.dust compares sizes with the threshold as given: 2.5 removes a 2-voxel piece
    assert plan_stages(parse_operations([["removeislands", "minsize=2.5"]])) == [
        ("removeislands", 2.5)
    ]


def test_plan_stages_rejects_a_minsize_range():
    with pytest.raises(NotImplementedError, match="removeislands"):
        plan_stages(parse_operations([["removeislands", "minsize=[10,100]"]]))


def test_slabs_float_minsize_matches_whole(tmp_path):
    a = np.zeros((6, 6, 9), np.uint8)
    # raw z 3, 4 -> output z 2, 3 at dx 16 (20 nm -> 16 nm): a 2-voxel piece across
    # the slab-3 boundary, removed by 2.5 and kept by int(2.5)
    a[1, 1, 3:5] = 1
    a[3:6, 3:6, :] = 2
    vti = write_vti(a, tmp_path / "raw.vti")
    ref, out = both(vti, ["removeislands minsize=2.5"], 16, 3, tmp_path)
    assert len(ref[2]) == 1  # only the big piece left
    assert_same(ref, out)


PAIR_LABELS = {
    "op0_removeislands",
    "op1_dilate",
    "op2_smooth",
    "op3_erode",
    "resample",
    "final_relabel",
}


def test_slab_path_reports_every_operation(vti, tmp_path, capsys):
    """One [timing] line per operation, numbered by its place in --operation, so
    the ex3 sweep can tell which step of processImageData carries the cost."""
    ops = [["removeislands", "minsize=5"]] + PAIR_OPS_SPLIT
    process_image_slabs(vti, 24, ops, 3, scratch_dir=tmp_path)
    labels = set(parse_timings(capsys.readouterr().out))
    assert labels >= PAIR_LABELS | {"count_labels"}


def test_whole_path_reports_every_operation(vti, capsys):
    process_image(pv.read(vti), 24, [["removeislands", "minsize=5"]] + PAIR_OPS_SPLIT)
    assert set(parse_timings(capsys.readouterr().out)) >= PAIR_LABELS


def test_slab_op_times_leave_output_unchanged():
    """times= only adds up seconds per op: the stage's output is the same array."""
    img = np.asfortranarray(cells((26, 24, 30), n=14).astype(np.uint8) % 5)
    ((_, ops, halo),) = plan_stages(parse_operations(PAIR_OPS_SPLIT))
    a = local_stage_slabs(img, np.zeros_like(img, order="F"), ops, halo, 4)
    times = [0.0] * len(ops)
    b = local_stage_slabs(img, np.zeros_like(img, order="F"), ops, halo, 4, times=times)
    assert np.array_equal(a, b)
    assert all(t > 0 for t in times)


@pytest.mark.parametrize("slab", [None, "3"])
def test_cli_reports_read_write_total(vti, tmp_path, monkeypatch, capsys, slab):
    out = str(tmp_path / "processed.vti")
    argv = ["--infile", str(vti), "--dx", "24", "--output", out] + CLI_OPS
    if slab is not None:
        argv += ["--slab_size", slab]
    run_cli(monkeypatch, argv)
    labels = set(parse_timings(capsys.readouterr().out))
    assert labels >= {"write", "total"}
    assert ("read" in labels) == (slab is None)  # slab mode reads per slab, inside resample


def test_cli_slab_size_with_ncells_raises(vti, tmp_path, monkeypatch):
    argv = ["--infile", str(vti), "--dx", "24", "--ncells", "2", "--slab_size", "3",
            "--output", str(tmp_path / "processed.vti")] + CLI_OPS  # fmt: skip
    with pytest.raises(NotImplementedError, match="ncells"):
        run_cli(monkeypatch, argv)


############################################################################################
### Parallel slabs (workers > 1)
############################################################################################


@pytest.fixture(scope="module")
def pool():
    """One forkserver pool for the stage tests: a worker's start imports emimesh."""
    p = process_slabs.slab_pool(2, 1)
    yield p
    p.shutdown()


def named(a, tmp_path):
    m = scratch_memmap(a.shape, a.dtype, tmp_path, named=True)
    m[:] = a
    return m


@pytest.mark.parametrize("slab", [1, 3, 7, 1000])
@pytest.mark.parametrize("m", [5, 40])
def test_remove_islands_parallel_matches_dust(pool, tmp_path, slab, m):
    a = np.asfortranarray(cells((24, 22, 20), n=12).astype(np.uint8) % 4)
    src, dst = named(a, tmp_path), scratch_memmap(a.shape, a.dtype, tmp_path, named=True)
    remove_islands_slabs(src, dst, m, slab, pool)
    assert np.array_equal(dst, dust(a, m))
    assert np.array_equal(src, a)


def test_remove_islands_parallel_u_shape_joined_far_away(pool, tmp_path):
    # the join of the two columns is 9 slabs from where most of them sit
    a = np.zeros((5, 5, 20), np.uint8, order="F")
    a[1, 1, :] = 1
    a[3, 1, :] = 1
    a[1:4, 1, 19] = 1
    for m, kept in [(41, True), (42, False)]:
        dst = scratch_memmap(a.shape, a.dtype, tmp_path, named=True)
        remove_islands_slabs(named(a, tmp_path), dst, m, 2, pool)
        assert np.array_equal(dst, dust(a, m)) and dst.any() == kept


@pytest.mark.parametrize("slab", [1, 4, 1000])
def test_local_stage_parallel_matches_whole(pool, tmp_path, slab):
    a = np.asfortranarray(cells((26, 24, 30), n=14).astype(np.uint8) % 5)
    ((_, ops, halo),) = plan_stages(parse_operations(PAIR_OPS_SPLIT))
    dst = scratch_memmap(a.shape, a.dtype, tmp_path, named=True)
    times = [0.0] * len(ops)
    local_stage_slabs(named(a, tmp_path), dst, ops, halo, slab, times=times, pool=pool)
    assert np.array_equal(dst, apply_whole(a.copy(order="F"), ops))
    assert all(t > 0 for t in times)


@pytest.mark.parametrize("fixture", ["vti", "vti_body_ids", "vti_300_labels"])
def test_label_counts_and_resample_parallel(pool, tmp_path, fixture, request):
    path = request.getfixturevalue(fixture)
    L0, C0 = label_counts(path, 4)
    L1, C1 = label_counts(path, 4, pool)
    assert L0.dtype == L1.dtype and np.array_equal(L0, L1) and np.array_equal(C0, C1)
    remapping = {int(c): i for i, c in enumerate(L0)}
    ref = resample_slabs(path, remapping, len(L0) - 1, 24, 3, in_ram)

    def factory(shape, dtype):
        return scratch_memmap(shape, dtype, tmp_path, named=True)

    out = resample_slabs(path, remapping, len(L0) - 1, 24, 3, factory, pool)
    assert ref.dtype == out.dtype and np.array_equal(ref, out)


def test_parallel_stage_rejects_in_ram_arrays(pool):
    a = np.zeros((4, 4, 6), np.uint8, order="F")
    with pytest.raises(TypeError, match="named memmaps"):
        remove_islands_slabs(a, np.zeros_like(a), 3, 2, pool)


def both_parallel(vti, ops, dx, slab, tmp_path, workers):
    ops = [o.split() for o in ops]
    ref = process_image(pv.read(vti), dx, ops)
    scratch = tmp_path / "scratch"  # not tmp_path: the vti fixture lives there
    scratch.mkdir()
    out = process_image_slabs(
        vti, dx, ops, slab, num_threads=2, scratch_dir=scratch, workers=workers
    )
    assert list(scratch.iterdir()) == []  # every named memmap removed
    return ref, out


@pytest.mark.parametrize("workers", [2, 4])
@pytest.mark.parametrize(
    "ops",
    [
        ["removeislands minsize=40"] + PAIR_OPS,
        PAIR_OPS + ["removeislands minsize=40", "dilate radius=1"],
    ],
)
def test_slabs_parallel_match_whole(vti, ops, tmp_path, workers):
    assert_same(*both_parallel(vti, ops, 24, 3, tmp_path, workers))


def test_slabs_parallel_match_whole_many_labels(vti_300_labels, tmp_path):
    assert_same(*both_parallel(vti_300_labels, PAIR_OPS, 24, 3, tmp_path, 2))


def test_slabs_parallel_failure_leaves_no_file(vti, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(process_slabs, "remove_islands_slabs", boom)  # after the resample pass
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(RuntimeError, match="boom"):
        process_image_slabs(
            vti, 24, [["removeislands", "minsize=5"]], 3, scratch_dir=scratch, workers=2
        )
    assert list(scratch.iterdir()) == []


def test_choose_workers():
    gib = 2**30
    assert process_slabs.choose_workers(4, gib) == 4  # no budget: as set
    assert process_slabs.choose_workers(4, gib, mem_gb=2.5) == 2  # lowered to fit
    assert process_slabs.choose_workers(2, gib, mem_gb=100) == 2  # never raised
    assert process_slabs.choose_workers(4, gib, mem_gb=0.5) == 1  # below one slab: serial
    for bad in [0, -1, 1.5, True]:
        with pytest.raises(ValueError, match="slab_workers"):
            process_slabs.choose_workers(bad, gib)


def test_slab_mem_gb_lowers_workers(vti, tmp_path, capsys):
    ((_, ops, halo),) = plan_stages(parse_operations(PAIR_OPS_SPLIT))
    mem = process_slabs.slab_memory_estimate(vti, 24, 3, [("local", ops, halo)])
    process_image_slabs(
        vti, 24, PAIR_OPS_SPLIT, 3, scratch_dir=tmp_path, workers=4, mem_gb=1.5 * mem / 2**30
    )
    assert "lowered from 4 to 1" in capsys.readouterr().out


def test_cli_slab_workers_matches_whole(vti, tmp_path, monkeypatch, capsys):
    base = ["--infile", str(vti), "--dx", "24"] + CLI_OPS
    run_cli(monkeypatch, base + ["--output", str(tmp_path / "w" / "processed.vti")])
    run_cli(monkeypatch, base + ["--slab_size", "3", "--slab_workers", "2",
                                 "--output", str(tmp_path / "s" / "processed.vti")])  # fmt: skip
    assert "slab workers: 2" in capsys.readouterr().out
    w, s = (pv.read(tmp_path / d / "processed.vti") for d in "ws")
    assert np.array_equal(np.asarray(w["data"]), np.asarray(s["data"]))
    stat = "imagestatistic.yml"
    assert (tmp_path / "w" / stat).read_text() == (tmp_path / "s" / stat).read_text()
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == [stat, "processed.vti"]


def test_cli_slab_workers_needs_slab_size(vti, tmp_path, monkeypatch):
    argv = ["--infile", str(vti), "--dx", "24", "--slab_workers", "2",
            "--output", str(tmp_path / "processed.vti")] + CLI_OPS  # fmt: skip
    with pytest.raises(ValueError, match="slab_size"):
        run_cli(monkeypatch, argv)
