"""Tests for emimesh.extract_surfaces and the meshing of its surfaces with imagemesh."""

import hashlib

import numpy as np
import pytest
import pyvista as pv
from imagemesh.image import np2pv
from imagemesh.surface import label_volumes as surface_volumes
from imagemesh.surface import surface_quads
from imagemesh.tetmesh import mesh_surface

from emimesh.extract_surfaces import ECS_LABEL, extract_surface, prepare_labels

DX = 10.0


def two_cells(roi=False):
    """Two touching boxes (labels 2 and 3) in a 20^3 voxel image; with roi, a
    roimask excluding the outer 2 voxel layers in x."""
    img = np.zeros((20, 20, 20), dtype=np.uint32)
    img[4:10, 5:15, 5:15] = 2
    img[10:16, 5:15, 5:15] = 3
    roimask = None
    if roi:
        roimask = np.zeros(img.shape, dtype=np.uint8)
        roimask[2:18] = 1
    return np2pv(img, (DX,) * 3, roimask=roimask)


def label_volumes(mesh):
    vol = mesh.compute_cell_sizes(length=False, area=False)["Volume"]
    return {int(k): vol[mesh["label"] == k].sum() for k in np.unique(mesh["label"])}


def test_prepare_labels():
    grid = prepare_labels(two_cells())
    assert set(np.unique(grid["data"])) == {ECS_LABEL, 2, 3}

    grid = prepare_labels(two_cells(roi=True))
    data = grid["data"].reshape(np.array(grid.dimensions) - 1, order="F")
    assert np.all(data[:2] == 0) and np.all(data[18:] == 0)
    assert np.all(data[2:4] == ECS_LABEL)


@pytest.mark.parametrize("roi", [False, True])
def test_extract_surface(roi):
    imggrid = two_cells(roi)
    surf = extract_surface(imggrid)
    assert surf.is_all_triangles
    assert surf.field_data["dx"][0] == DX

    labels = surf.cell_data["boundary_labels"]
    pairs = {tuple(sorted(p)) for p in labels}
    assert {(1, 2), (1, 3), (2, 3)} <= pairs
    # the outside (0) only borders the ECS
    assert all(p[1] == ECS_LABEL for p in pairs if p[0] == 0)

    # each label region is closed: every edge of its faces is used twice
    for label in (1, 2, 3):
        faces = surf.regular_faces[(labels == label).any(axis=1)]
        edges = np.sort(np.stack([faces, np.roll(faces, -1, axis=1)], -1).reshape(-1, 2), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        assert np.all(counts == 2)

    # points stay inside the image, the box faces are kept
    lo, hi = np.array(imggrid.bounds).reshape(3, 2).T
    if roi:
        lo[0], hi[0] = 2 * DX, 18 * DX
    assert np.allclose(surf.points.min(axis=0), lo)
    assert np.allclose(surf.points.max(axis=0), hi)


@pytest.mark.parametrize("roi", [False, True])
def test_mesh_surface(roi):
    imggrid = two_cells(roi)
    surf = extract_surface(imggrid)
    mesh, dec = mesh_surface(surf, envelopsize=0.5, simplify_eps=0.05 * DX)
    assert dec.n_points <= surf.n_points

    vols = label_volumes(mesh)
    assert set(vols) == {1, 2, 3}
    # simplification, meshing and labeling keep the volumes enclosed by the surface
    ref = surface_volumes(
        surf.points.astype(float), surf.regular_faces, surf["boundary_labels"].astype(int)
    )
    for k in (1, 2, 3):
        assert vols[k] == pytest.approx(ref[k], rel=1e-2)
    # smoothing rounds off the edges of the thin boxes
    cell = 6 * 10 * 10 * DX**3
    assert vols[2] == pytest.approx(cell, rel=0.25)
    assert vols[3] == pytest.approx(cell, rel=0.25)
    box = (16 if roi else 20) * 20 * 20 * DX**3
    assert sum(vols.values()) == pytest.approx(box, rel=1e-3)


def test_extract_surface_edge_pinch():
    """Two boxes of cell 2 that touch only along an edge: surface nets splits
    the points on the edge, so the surface stays closed and manifold (merged
    points would give non-manifold edges, locked in the smoothing)."""
    img = np.zeros((20, 20, 20), dtype=np.uint32)
    img[4:10, 4:10, 5:15] = 2
    img[10:16, 10:16, 5:15] = 2
    surf = extract_surface(np2pv(img, (DX,) * 3))
    F, L = surf.regular_faces, surf.cell_data["boundary_labels"]
    edges = np.sort(np.stack([F, np.roll(F, -1, axis=1)], axis=2), axis=2).reshape(-1, 2)
    for label in (ECS_LABEL, 2):
        side = np.repeat((L == label).any(axis=1), F.shape[1])
        _, count = np.unique(edges[side], axis=0, return_counts=True)
        assert np.all(count == 2)


@pytest.mark.parametrize("roi", [False, True])
def test_prepare_labels_inplace(roi):
    """inplace gives the same labels as the copy, in imggrid's own buffer."""
    ref = prepare_labels(two_cells(roi))
    imggrid = two_cells(roi)
    grid = prepare_labels(imggrid, inplace=True)
    assert np.array_equal(grid["data"], ref["data"])
    assert np.shares_memory(np.asarray(grid["data"]), np.asarray(imggrid["data"]))


def dense_labels(dtype=np.int64, seed=0):
    """Random labels 0, 2, 3, 4 at high density: full of checkerboards and
    edge and corner pinches, the cases _corner_copies decides on."""
    rng = np.random.default_rng(seed)
    d = rng.choice(4, size=(24, 21, 19), p=[0.5, 1 / 6, 1 / 6, 1 / 6])
    d[d > 0] += 1
    return d.astype(dtype)


def digest(surf):
    """Hash of points, faces and the values of boundary_labels; the labels are
    cast to int64, as their dtype follows the dtype of the image."""
    h = hashlib.sha256()
    h.update(np.asarray(surf.points, np.float64).tobytes())
    h.update(np.asarray(surf.regular_faces, np.int64).tobytes())
    h.update(np.asarray(surf.cell_data["boundary_labels"], np.int64).tobytes())
    return h.hexdigest()


def test_surface_quads_pinned():
    """The unsmoothed surface net of dense_labels() as imagemesh 415578b gives
    it (labels padded as int64). Its points are voxel corners, so the digest is
    exact on any machine; it guards the padding of the labels in their own dtype."""
    surf = surface_quads(np2pv(dense_labels(), (DX,) * 3))
    assert surf.n_cells == 19801
    assert digest(surf) == "24ad6e30b3cb6f432dee4094899b870a68b40c74cb890b9ff063758d5b2b33f5"


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.int32, np.uint64])
def test_extract_surface_independent_of_label_dtype(dtype):
    """The smoothed surface does not depend on the integer type of the labels
    (uint64 is cast to int64: numba compares uint64 with int64 via float64)."""
    ref = extract_surface(np2pv(dense_labels(np.int64), (DX,) * 3))
    surf = extract_surface(np2pv(dense_labels(dtype), (DX,) * 3))
    assert digest(surf) == digest(ref)


def test_surface_quads_background_outside_dtype():
    """A background_value the label dtype cannot hold (300 in uint8) must not
    wrap onto a real label (300 % 256 = 44) while the faces are found. Only the
    geometry is compared: boundary_labels is returned in the image's dtype, so
    300 reads 44 there in uint8 (as in imagemesh 415578b)."""
    rng = np.random.default_rng(2)
    d = rng.choice([7, 44, 9], size=(10, 10, 10))
    ref = surface_quads(np2pv(d.astype(np.int64), (DX,) * 3), background_value=300)
    surf = surface_quads(np2pv(d.astype(np.uint8), (DX,) * 3), background_value=300)
    assert np.array_equal(surf.points, ref.points)
    assert np.array_equal(surf.regular_faces, ref.regular_faces)


def test_extract_surface_fair_cli(tmp_path, monkeypatch):
    """The surface section of a config (method: fair, max_distance: ...) reaches
    the fairing through emi-extract-surfaces."""
    from emimesh.clients import extract_surfaces as cli

    infile, outfile = tmp_path / "img.vti", tmp_path / "surf.vtk"
    two_cells().save(infile)
    argv = ["emi-extract-surfaces", "--infile", str(infile), "--output", str(outfile)]
    argv += ["--method", "fair", "--max_distance", "0.5", "--smoothing_iterations", "10"]
    monkeypatch.setattr("sys.argv", argv)
    cli.main()

    surf = pv.read(outfile)
    assert surf.field_data["max_surface_distance"][0] <= 0.5 * DX * (1 + 1e-9)
    vol = surface_volumes(
        np.asarray(surf.points), surf.regular_faces, surf["boundary_labels"].astype(np.int64)
    )
    for k in (2, 3):
        assert vol[k] == pytest.approx(600 * DX**3, rel=0.02)
