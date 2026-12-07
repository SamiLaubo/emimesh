"""The bounding box of a neuron pair: the union of the two skeleton boxes,
capped by a cube centred on the pair and clipped to the segmentation bounds.
All boxes are in MICrONS viewer voxels, (4, 4, 40) nm, as get_valid_bbox uses.
"""

import numpy as np
import yaml
from cloudvolume import Bbox

from emimesh.cave_query import (
    neuroglancer_state,
    pair_valid_bbox,
    skeleton_inside_fraction,
    write_clipping_report,
)

SEG = Bbox([0, 0, 0], [100_000, 100_000, 10_000], unit="vx")

# two real minnie65 root ids, from results/cells_lowres/neurons/neuron_23P_{0,1}
PAIR = [864691135489403194, 864691136147292311]


def test_union_covers_both_cells():
    """The pair box contains both skeleton boxes when nothing clips."""
    a = Bbox([1000, 1000, 100], [1100, 1100, 110], unit="vx")
    b = Bbox([1200, 1000, 100], [1300, 1100, 110], unit="vx")
    center = np.array([1150, 1050, 105])
    bbox = pair_valid_bbox(a, b, center, 10_000_000, SEG)
    assert bbox.contains_bbox(a) and bbox.contains_bbox(b)


def test_max_size_cube_is_centred_on_the_pair():
    """The cap is a cube around the midpoint, not around either cell."""
    a = Bbox([1000, 1000, 100], [1100, 1100, 110], unit="vx")
    b = Bbox([1200, 1000, 100], [1300, 1100, 110], unit="vx")
    center = np.array([1150, 1050, 105])
    bbox = pair_valid_bbox(a, b, center, 400, SEG)  # 400 nm -> 100 voxels in x
    assert bbox.minpt[0] >= 1100 and bbox.maxpt[0] <= 1200


def test_clipped_to_segmentation_bounds():
    a = Bbox([-500, 1000, 100], [100, 1100, 110], unit="vx")
    b = Bbox([0, 1000, 100], [200, 1100, 110], unit="vx")
    bbox = pair_valid_bbox(a, b, np.array([0, 1050, 105]), 10_000_000, SEG)
    assert bbox.minpt[0] >= 0


def test_inside_fraction_counts_vertices():
    bbox = Bbox([0, 0, 0], [10, 10, 10], unit="vx")
    verts = np.array([[1, 1, 1], [5, 5, 5], [50, 50, 50], [-1, 0, 0]])
    assert skeleton_inside_fraction(verts, bbox) == 0.5


def test_disjoint_cell_has_zero_inside_fraction():
    bbox = Bbox([0, 0, 0], [10, 10, 10], unit="vx")
    verts = np.array([[100, 100, 100], [200, 200, 200]])
    assert skeleton_inside_fraction(verts, bbox) == 0.0


def test_small_cap_between_distant_cells_contains_neither():
    """Review Focus 3, through the real bbox: Bbox.expand is the box AROUND the
    two cells, not their union, so a max_size cap small against the separation
    carves a slab out of the empty space BETWEEN them. The box is non-degenerate
    and holds no cell at all."""
    a = Bbox([1000, 1000, 100], [1100, 1100, 110], unit="vx")
    b = Bbox([50_000, 1000, 100], [50_100, 1100, 110], unit="vx")
    center = np.array([25_550, 1050, 105])
    bbox = pair_valid_bbox(a, b, center, 4000, SEG)

    verts_a = np.array([[1050, 1050, 105]])
    verts_b = np.array([[50_050, 1050, 105]])
    assert skeleton_inside_fraction(verts_a, bbox) == 0.0
    assert skeleton_inside_fraction(verts_b, bbox) == 0.0


def test_state_lists_both_segments_exactly():
    """Review Focus 2: IDs are strings in the JSON, so no float round-trip."""
    state = neuroglancer_state([1, 2, 3], PAIR)
    seg = next(l for l in state["layers"] if l["type"] == "segmentation")
    assert seg["segments"] == [str(i) for i in PAIR]


def test_report_flags_the_clipped_cell(tmp_path, capsys):
    below = write_clipping_report(tmp_path, {PAIR[0]: 1.0, PAIR[1]: 0.42})
    assert below == [(PAIR[1], 0.42)]
    assert str(PAIR[1]) in capsys.readouterr().out
    written = yaml.safe_load((tmp_path / "clipping_report.yml").read_text())
    assert written[PAIR[0]] == 1.0


def test_report_silent_when_both_cells_survive(tmp_path):
    assert write_clipping_report(tmp_path, {PAIR[0]: 0.99, PAIR[1]: 1.0}) == []
