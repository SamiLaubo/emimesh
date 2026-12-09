"""The ECS is label 1, and evaluate_mesh must find it.

Surface nets emit boundary_labels as PAIRS: on the two-cell pair mesh they are
[1,0] for the box exterior and [1,2]/[1,3] for the two membranes. So 0 means
"outside the meshed volume" and 1 is the extracellular space; a tet mesh built
this way carries no label 0 at all.

While ecs_id was 0, evaluate_mesh found no ECS, counted the extracellular bulk
as an extra cell, and reported nfacets_membrane 0 — so every mesh built since
the surface-nets migration looked membrane-less, which makes it useless for an
EMI run. Nothing in the pipeline complained; the only signal was a warning line.
These tests fail if the constant is moved back.
"""
import sys

import meshio
import numpy as np
import pytest
import yaml

from emimesh import evaluate_mesh
import emimesh.clients.evaluate_mesh as evaluate_mesh_client

ECS = 1
CELL = 2

# Two tetrahedra sharing the face (1,2,3). The shared face is the only membrane:
# every other face of either tet is on the outer boundary.
POINTS = np.array(
    [[0.0, 0.0, 0.0],   # 0, tet A only
     [1.0, 0.0, 0.0],   # 1 \
     [0.0, 1.0, 0.0],   # 2  > the shared face
     [0.0, 0.0, 1.0],   # 3 /
     [1.0, 1.0, 1.0]],  # 4, tet B only
)
TETS = np.array([[0, 1, 2, 3],    # labelled ECS
                 [1, 2, 3, 4]])   # labelled CELL


def _write_mesh(path, labels):
    meshio.write(
        path,
        meshio.Mesh(POINTS, [("tetra", TETS)],
                    cell_data={evaluate_mesh.lstr: [np.asarray(labels)]}),
    )


def _evaluate(tmp_path, labels):
    infile = tmp_path / "mesh.vtu"
    outfile = tmp_path / "meshstatistic.yml"
    _write_mesh(infile, labels)

    argv = ["emi-evaluate-mesh", "--infile", str(infile), "--output", str(outfile)]
    old = sys.argv
    sys.argv = argv
    try:
        evaluate_mesh_client.main()
    finally:
        sys.argv = old
    return yaml.safe_load(outfile.read_text())


def test_ecs_id_is_one():
    """Tripwire: surface nets put the ECS at 1. 0 is outside the volume."""
    assert evaluate_mesh.ecs_id == ECS


def test_label_one_is_measured_as_extracellular_space(tmp_path):
    stats = _evaluate(tmp_path, [ECS, CELL])

    assert stats["ecs_volume"] > 0, "label 1 was not recognised as ECS"
    assert stats["ntets_ecs"] == 1
    assert stats["ntets_ics"] == 1


def test_the_cell_is_not_counted_as_extracellular_space(tmp_path):
    stats = _evaluate(tmp_path, [ECS, CELL])

    # The bug counted the ECS as a third cell, so this was len 2 for one cell.
    assert len(stats["cell_volume"]) == 1, (
        f"expected one cell, got {len(stats['cell_volume'])} — "
        "the ECS is being counted as a cell"
    )
    assert stats["cell_volume"][0] > 0


def test_the_shared_face_is_reported_as_membrane(tmp_path):
    stats = _evaluate(tmp_path, [ECS, CELL])

    # The two tets share exactly one face, and it is the only ECS/cell interface.
    assert stats["nfacets_membrane"] == 1, (
        f"expected the one shared face as membrane, got {stats['nfacets_membrane']}"
    )
