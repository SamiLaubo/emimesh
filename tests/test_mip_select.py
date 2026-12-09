"""Choosing the mip from dx.

process_image resamples to an isotropic dx with nearest-neighbour, so any mip
finer than dx is downloaded and immediately thrown away. At dx 200 mip 4 is
already the right choice; at dx 400 mip 4 costs 24x the output grid where mip 5
costs 3x. Since the large pairs are exactly the ones that need a coarse dx,
that 8x is available precisely where it is needed.
"""

import pytest

from emimesh.mip_select import coarsest_mip_for_dx

# minnie65 segmentation scales, mip 0 = (8, 8, 40) nm
SCALES = {
    0: [8, 8, 40],
    1: [16, 16, 40],
    2: [32, 32, 40],
    3: [64, 64, 80],
    4: [128, 128, 160],
    5: [256, 256, 320],
}


def test_dx_200_picks_mip_4():
    assert coarsest_mip_for_dx(SCALES, 200) == 4  # 160 <= 200 < 320


def test_dx_400_picks_mip_5():
    """The 8x saving, at the dx the big pairs need."""
    assert coarsest_mip_for_dx(SCALES, 400) == 5


def test_dx_finer_than_the_finest_mip_clamps():
    """Never a negative index, never a mip that is not there."""
    assert coarsest_mip_for_dx(SCALES, 20) == 0


def test_dx_coarser_than_every_scale_picks_the_coarsest():
    assert coarsest_mip_for_dx(SCALES, 10_000) == 5


def test_exact_boundary_is_inclusive():
    """A mip exactly at dx resamples 1:1 and is the cheapest correct choice."""
    assert coarsest_mip_for_dx(SCALES, 160) == 4


def test_returns_a_mip_number_not_an_index():
    """CloudVolume.available_mips need not start at 0 nor be contiguous, and
    the result is handed straight to CloudVolume(mip=...). Returning a list
    index here would silently download a different resolution."""
    sparse = {2: [32, 32, 40], 5: [256, 256, 320]}
    assert coarsest_mip_for_dx(sparse, 400) == 5
    assert coarsest_mip_for_dx(sparse, 20) == 2  # the finest present, not 0


def test_anisotropy_is_judged_on_the_coarsest_axis():
    """mip 3 is (64, 64, 80): at dx 64 its z is already coarser than dx, so
    taking it would make resample_nearest upsample z and invent structure."""
    assert coarsest_mip_for_dx(SCALES, 64) == 2  # not 3


def test_empty_scales_raise():
    with pytest.raises(ValueError, match="no mips"):
        coarsest_mip_for_dx({}, 200)
