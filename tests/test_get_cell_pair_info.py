"""get_cell_pair_info with the three CAVE/CloudVolume calls stubbed out, so the
argument handling and the whole-cell check run without network.
"""

import numpy as np
import pandas as pd
import pytest
from cloudvolume import Bbox

from emimesh import cave_query

PAIR = [864691135489403194, 864691136147292311]
SEG = Bbox([0, 0, 0], [100_000, 100_000, 10_000], unit="vx")

# two somata 20 voxels apart in x, each with a 20-voxel skeleton around it
SOMA = {PAIR[0]: [1000, 1000, 100], PAIR[1]: [1020, 1000, 100]}
FAR_SOMA = {PAIR[0]: [1000, 1000, 100], PAIR[1]: [50_000, 1000, 100]}


def fake_table(soma):
    return pd.DataFrame(
        {
            "pt_root_id": [np.uint64(i) for i in PAIR],
            "pt_position": [soma[PAIR[0]], soma[PAIR[1]]],
            "cell_type": ["23P", "23P"],
            "cell_type_basic": ["neuron", "neuron"],
        }
    )


@pytest.fixture
def stub_cave(monkeypatch, tmp_path):
    """Stub the network: the table, the skeletons, the segmentation bounds and
    the neuroglancer shortener."""
    state = {"soma": SOMA, "urls": []}

    def vertices(cell_id, cloud_path="minnie65_public"):
        c = np.array(state["soma"][int(cell_id)], dtype=np.float64)
        return c + np.linspace(-10, 10, 20)[:, None] * np.array([1.0, 0, 0])

    monkeypatch.setattr(cave_query, "cached_cell_table",
                        lambda table_name, cloud_path: fake_table(state["soma"]))
    monkeypatch.setattr(cave_query, "skeleton_vertices_voxels", vertices)
    monkeypatch.setattr(cave_query, "segmentation_bbox", lambda cloud_path: SEG)
    monkeypatch.setattr(cave_query, "cell_url",
                        lambda x, y, z, ids, folder=None: state["urls"].append(list(ids)))
    return state


def test_returns_both_ids_and_a_box_holding_both(stub_cave, tmp_path):
    cell_ids, bbox = cave_query.get_cell_pair_info(
        cell_ids=PAIR, max_size_nm=1_000_000, output=str(tmp_path / "data.xdmf")
    )
    assert [int(i) for i in cell_ids] == PAIR
    assert bbox.contains_bbox(Bbox([990, 1000, 100], [1030, 1000, 100], unit="vx"))
    assert stub_cave["urls"] == [PAIR]  # one link, both cells


def test_box_that_holds_neither_cell_raises_before_downloading(stub_cave, tmp_path):
    """The expensive step is the download. A size cap that lands between two
    distant cells must stop here, naming size - not fail later in the download
    with a message about a wrong cell id."""
    stub_cave["soma"] = FAR_SOMA
    with pytest.raises(ValueError, match="size"):
        cave_query.get_cell_pair_info(
            cell_ids=PAIR, max_size_nm=4000, output=str(tmp_path / "data.xdmf")
        )


def test_unknown_cell_id_names_the_table(stub_cave, tmp_path):
    with pytest.raises(ValueError, match="not in table"):
        cave_query.get_cell_pair_info(
            cell_ids=[PAIR[0], 123], output=str(tmp_path / "data.xdmf")
        )


def test_needs_exactly_one_of_ids_and_idxs(stub_cave, tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        cave_query.get_cell_pair_info(cell_ids=PAIR, cell_idxs=[0, 1])
    with pytest.raises(ValueError, match="exactly one"):
        cave_query.get_cell_pair_info()


def test_idxs_resolve_against_the_type_filtered_table(stub_cave, tmp_path):
    cell_ids, _ = cave_query.get_cell_pair_info(
        cell_idxs=[0, 1], cell_type="neuron", cell_neuron_type="23P",
        max_size_nm=1_000_000, output=str(tmp_path / "data.xdmf"),
    )
    assert [int(i) for i in cell_ids] == PAIR


def test_a_cell_cannot_be_its_own_partner(stub_cave, tmp_path):
    """Review Focus 1 at the library entry point, not only at the CLI."""
    with pytest.raises(ValueError, match=str(PAIR[0])):
        cave_query.get_cell_pair_info(
            cell_ids=[PAIR[0], PAIR[0]], output=str(tmp_path / "data.xdmf")
        )
