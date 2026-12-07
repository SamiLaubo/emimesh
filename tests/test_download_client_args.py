"""Which cells a config asks for: one cell by index, or a pair by index or by
root id. The pair keys are mutually exclusive, and a cell cannot be its own
partner.
"""

import pytest

from emimesh.clients.download_data import build_parser, parse_cell_selection

# two real minnie65 root ids, from results/cells_lowres/neurons/neuron_23P_{0,1}
PAIR = [864691135489403194, 864691136147292311]


def test_single_index_is_the_default():
    assert parse_cell_selection(3, None, None) == ("single", 3)


def test_omitted_cell_idx_means_index_zero():
    """cell_idx defaults to None at the CLI so "given" is distinguishable from
    "not given", but an omitted cell_idx still selects the first cell."""
    assert parse_cell_selection(None, None, None) == ("single", 0)


def test_cell_idx_together_with_a_pair_key_raises():
    """Spec: a pair key replaces the single-cell selection, so carrying both is
    a config that does not say what it wants."""
    with pytest.raises(ValueError, match="cell_idx"):
        parse_cell_selection(5, None, PAIR)


def test_explicit_ids_win_as_a_pair():
    assert parse_cell_selection(None, None, PAIR) == ("pair_ids", PAIR)


def test_index_pair():
    assert parse_cell_selection(None, [3, 17], None) == ("pair_idxs", [3, 17])


def test_both_pair_forms_raise():
    with pytest.raises(ValueError, match="cell_idxs"):
        parse_cell_selection(None, [3, 17], PAIR)


def test_duplicate_id_raises():
    """Review Focus 1: a cell cannot be its own partner."""
    with pytest.raises(ValueError, match=str(PAIR[0])):
        parse_cell_selection(None, None, [PAIR[0], PAIR[0]])


def test_pair_must_have_exactly_two():
    with pytest.raises(ValueError, match="two"):
        parse_cell_selection(None, None, [PAIR[0]])


def test_repeated_flags_keep_root_ids_exact():
    """Review Focus 2: the Snakefile turns `cell_ids: [a, b]` into repeated
    flags, and a ~8.6e17 root id must come back as the same integer."""
    args = build_parser().parse_args(
        ["--cell_ids", str(PAIR[0]), "--cell_ids", str(PAIR[1])]
    )
    assert args.cell_ids == PAIR
