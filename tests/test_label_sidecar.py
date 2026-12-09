"""The raw label image stops carrying root ids, so a sidecar carries them
instead. A pair box is ~6.6e9 voxels at mip 4; uint64 labels cost 52 GB of
that and are thrown away immediately, since process_image remaps to small
sequential ints anyway. What must NOT be thrown away is the root id:
post_process_labeling.build_label_mapping looks the mapping's keys up against
pt_root_id, so losing them turns every cell type into "unknown" silently.
"""

import numpy as np
import pytest
import yaml

from emimesh.download_data import combine_label_masks
from emimesh.label_map import (
    compose_label_map,
    load_label_map,
    translate_operation_labels,
)

# two real minnie65 root ids, both past 2**53
PAIR = [864691135489403194, 864691136147292311]


def masks():
    a = np.zeros((4, 4, 4), bool)
    a[0:1] = True
    b = np.zeros((4, 4, 4), bool)
    b[3:4] = True
    return a, b


def test_label_image_is_uint8_for_a_pair():
    """Two cells need 2 bits, not 64: this is the 8x on the dominant array."""
    a, b = masks()
    img, _ = combine_label_masks([a, b], PAIR)
    assert img.dtype == np.uint8
    assert set(np.unique(img).tolist()) == {0, 1, 2}


def test_label_map_carries_exact_root_ids():
    a, b = masks()
    _, label_map = combine_label_masks([a, b], PAIR)
    assert label_map == {1: PAIR[0], 2: PAIR[1]}


def test_root_ids_survive_yaml_round_trip():
    """8.6e17 > 2**53: a float round-trip would silently corrupt the id, and
    the sidecar is written and read as YAML."""
    a, b = masks()
    _, label_map = combine_label_masks([a, b], PAIR)
    loaded = yaml.safe_load(yaml.safe_dump(label_map))
    assert loaded == label_map
    assert all(isinstance(v, int) for v in loaded.values())


def test_single_cell_gets_a_sidecar_too():
    """The single-cell path runs this same function with a one-element list
    (clients/download_data.py sets cell_ids = [cell_id]). If it did not get a
    sidecar its cell types would silently become "unknown"."""
    a = np.ones((2, 2, 2), bool)
    img, label_map = combine_label_masks([a], [PAIR[0]])
    assert img.dtype == np.uint8
    assert label_map == {1: PAIR[0]}


def test_masks_may_be_a_generator():
    """The caller streams one masked download at a time; holding a list of
    them would keep every mask alive and cost the RAM this change saves."""
    a, b = masks()
    img, label_map = combine_label_masks((m for m in (a, b)), PAIR)
    assert label_map == {1: PAIR[0], 2: PAIR[1]}
    assert set(np.unique(img).tolist()) == {0, 1, 2}


def test_only_one_mask_is_alive_at_a_time():
    """The whole point of streaming. A full-box mask is 6.6 GB for a 300 um
    pair at mip 4, so one mask held a moment too long costs as much as the
    dtype change saves. Both `zip` and a loop variable that is rebound rather
    than deleted keep the previous mask alive across the next allocation.
    """
    import gc
    import weakref

    refs = []
    alive_at_each_allocation = []

    def make(i):
        m = np.zeros((3, 2, 2), bool)
        m[i] = True  # disjoint and non-empty, so neither guard fires
        refs.append(weakref.ref(m))
        return m

    def stream():
        for i in range(3):
            gc.collect()
            alive_at_each_allocation.append(sum(r() is not None for r in refs))
            yield make(i)  # not bound to a local: the frame must retain nothing

    combine_label_masks(stream(), [PAIR[0], PAIR[1], 1])
    assert alive_at_each_allocation == [0, 0, 0]


def test_mask_count_must_match_cell_ids():
    a = np.ones((2, 2, 2), bool)
    with pytest.raises(ValueError, match="2 cell_ids"):
        combine_label_masks([a], PAIR)


def test_empty_and_overlapping_masks_still_raise():
    """The two existing guards must survive the dtype change, and the
    empty-mask message must still name the root id, not the small label."""
    a = np.ones((2, 2, 2), bool)
    b = np.zeros((2, 2, 2), bool)
    with pytest.raises(ValueError, match=str(PAIR[1])):
        combine_label_masks([a, b], PAIR)
    with pytest.raises(ValueError, match="overlap"):
        combine_label_masks([a, a], PAIR)


def test_compose_gives_a_mapping_keyed_by_root_id():
    """process_image remapped 1->2 and 2->3; labelMesh must still see root
    ids, because it looks the keys up against pt_root_id."""
    assert compose_label_map({1: PAIR[0], 2: PAIR[1]}, {1: 2, 2: 3}) == {
        PAIR[0]: 2,
        PAIR[1]: 3,
    }


def test_compose_drops_labels_process_image_removed():
    """A cell wholly removed by removeislands is absent from combinedmap, so
    it must be absent from the composed mapping too."""
    assert compose_label_map({1: PAIR[0], 2: PAIR[1]}, {1: 2}) == {PAIR[0]: 2}


def test_empty_label_map_passes_combinedmap_through():
    """cell_keep_surrounding: true does no masking, so the image already holds
    root ids and the mapping is already correct."""
    assert compose_label_map({}, {PAIR[0]: 2, 999: 3}) == {PAIR[0]: 2, 999: 3}


def test_compose_keeps_the_background_entry():
    """process_image's combinedmap carries 0 -> 0; dropping it would change
    what imagestatistic.yml records."""
    assert compose_label_map({1: PAIR[0]}, {0: 0, 1: 2}) == {0: 0, PAIR[0]: 2}


# --- operations that name cells by root id -------------------------------
# process_image remaps any operation kwarg whose name contains "label" through
# its own label table. That table is now keyed by the small labels, so a root
# id written in a config is simply not found and is dropped SILENTLY:
# `dilate labels='[root]'` becomes a no-op, and `ncells keep_cell_labels=
# '[root]'` falls back to the largest label - the background - and zeroes the
# whole volume. Both worked before the image stopped carrying root ids.


def test_operation_label_arguments_are_translated_to_image_labels():
    ops = [["dilate", "radius=1", f"labels='[{PAIR[0]}]'"]]
    assert translate_operation_labels(ops, {1: PAIR[0], 2: PAIR[1]}) == [
        ["dilate", "radius=1", "labels=[1]"]
    ]


def test_translated_labels_survive_process_image_s_own_parser():
    """The end-to-end shape: what reaches opdict must be the image's labels."""
    from emimesh.process_image_data import parse_operations

    ops = translate_operation_labels(
        [["ncells", "ncells=1", f"keep_cell_labels='[{PAIR[1]}]'"]],
        {1: PAIR[0], 2: PAIR[1]},
    )
    name, kwargs = parse_operations(ops)[0]
    assert name == "ncells"
    assert kwargs["keep_cell_labels"] == [2]
    assert kwargs["ncells"] == 1


def test_operations_are_untouched_without_a_map():
    """cell_keep_surrounding: true and the --position path hold root ids
    already, so their configs must keep working verbatim."""
    ops = [["dilate", "radius=1", "labels='[5]'"]]
    assert translate_operation_labels(ops, {}) == ops


def test_non_label_arguments_are_left_alone():
    ops = [["removeislands", "minsize=10000"], ["smooth", "iterations=1", "radius=2"]]
    assert translate_operation_labels(ops, {1: PAIR[0]}) == ops


def test_unknown_ids_pass_through_untranslated():
    """A cell that is not in this box behaves as it did before: dropped by
    process_image's own remap, not turned into some other cell's label."""
    ops = [["dilate", "radius=1", "labels='[999]'"]]
    assert translate_operation_labels(ops, {1: PAIR[0]}) == [
        ["dilate", "radius=1", "labels=[999]"]
    ]


def test_no_operations_is_not_an_error():
    assert translate_operation_labels(None, {1: PAIR[0]}) is None


# --- finding the sidecar --------------------------------------------------
# Running emi-process-image-data by hand to iterate on `operation:` is the
# obvious workflow and takes no --label_map, which would silently produce
# "unknown" for every cell type. The sidecar sits beside the image, so find it.


def test_sidecar_is_found_beside_the_image(tmp_path):
    (tmp_path / "raw_label_map.yml").write_text(yaml.safe_dump({1: PAIR[0]}))
    assert load_label_map(tmp_path / "raw.vti") == {1: PAIR[0]}


def test_explicit_path_wins_over_the_neighbour(tmp_path):
    (tmp_path / "raw_label_map.yml").write_text(yaml.safe_dump({1: PAIR[0]}))
    other = tmp_path / "other.yml"
    other.write_text(yaml.safe_dump({1: PAIR[1]}))
    assert load_label_map(tmp_path / "raw.vti", other) == {1: PAIR[1]}


def test_absent_sidecar_is_an_empty_map(tmp_path):
    """Pre-branch images and the --position path have none, and must keep
    working: an empty map composes to a no-op."""
    assert load_label_map(tmp_path / "raw.vti") == {}


def test_sidecar_keys_come_back_as_ints(tmp_path):
    """YAML can hand back string keys; the labels are compared against voxel
    values, so they have to be ints."""
    (tmp_path / "raw_label_map.yml").write_text(f"'1': {PAIR[0]}\n")
    assert load_label_map(tmp_path / "raw.vti") == {1: PAIR[0]}
