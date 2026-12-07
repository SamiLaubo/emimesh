"""Combining per-cell binary masks into one label image. This is what makes a
pair download cost the two cells rather than the whole box: each cell comes
down as its own mask and is scaled back to its own root id.
"""

import numpy as np
import pytest

from emimesh.download_data import combine_label_masks, verify_cells_present

# two real minnie65 root ids, from results/cells_lowres/neurons/neuron_23P_{0,1}
PAIR = [864691135489403194, 864691136147292311]


def test_masks_become_their_own_ids():
    """Each mask gets its own id and the extracellular space stays 0, so the
    result is the label image the rest of the pipeline already reads."""
    a = np.zeros((4, 4, 4), bool)
    a[0:1] = True
    b = np.zeros((4, 4, 4), bool)
    b[3:4] = True
    img = combine_label_masks([a, b], PAIR)
    assert img.dtype == np.uint64
    assert set(np.unique(img).tolist()) == {0, *PAIR}


def test_ids_survive_exactly():
    """Review Focus 2: 8.6e17 must not drift through the dtype."""
    a = np.ones((2, 2, 2), bool)
    assert int(combine_label_masks([a], [PAIR[0]])[0, 0, 0]) == PAIR[0]


def test_overlapping_masks_raise():
    a = np.ones((2, 2, 2), bool)
    with pytest.raises(ValueError, match="overlap"):
        combine_label_masks([a, a], PAIR)


def test_empty_mask_names_the_cell():
    """Review Focus 4: the error says which of the two is missing."""
    a = np.ones((2, 2, 2), bool)
    b = np.zeros((2, 2, 2), bool)
    with pytest.raises(ValueError, match=str(PAIR[1])):
        combine_label_masks([a, b], PAIR)


def test_surrounding_download_still_checks_the_named_cells():
    """Review Focus 5 + 4 together: keeping the neighbouring cells must not
    lose the guarantee that both NAMED cells are actually in the box. A size
    cap that cropped one out would otherwise mesh the tissue with no error."""
    img = np.zeros((4, 4, 4), np.uint64)
    img[0:2] = PAIR[0]
    img[2:3] = 999  # a neighbouring cell, kept on purpose
    with pytest.raises(ValueError, match=str(PAIR[1])):
        verify_cells_present(img, PAIR)


def test_surrounding_download_passes_when_both_are_there():
    img = np.zeros((4, 4, 4), np.uint64)
    img[0:2] = PAIR[0]
    img[2:4] = PAIR[1]
    verify_cells_present(img, PAIR)  # does not raise
