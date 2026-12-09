"""Picking the download resolution from the target voxel size.

process_image resamples the raw block to an isotropic dx with
nearest-neighbour, so every mip finer than dx is bytes fetched, written to
disk, read back, and discarded. Choosing the mip by hand means that waste is
invisible: at dx 200 mip 4 happens to be right, but the same config at dx 400
fetches 8x more data than it can use, and dx 400 is exactly what the large
whole-cell pairs need.
"""

__all__ = ["coarsest_mip_for_dx"]


def coarsest_mip_for_dx(mip_resolutions, dx):
    """The cheapest mip that still resolves dx.

    mip_resolutions: {mip_number: [x, y, z] nm}, e.g.
        {m: vol.mip_resolution(m) for m in vol.available_mips}.
    dx: the isotropic target voxel size (nm) that processing will resample to.

    Returns a MIP NUMBER, not an index into anything: CloudVolume's available
    mips are not guaranteed to start at 0 or to be contiguous, and the result
    goes straight to CloudVolume(mip=...).

    The comparison is on the coarsest axis, not on x. The MICrONS scales are
    anisotropic (mip 3 is 64 x 64 x 80), and a mip whose z is coarser than dx
    would be upsampled by resample_nearest, inventing structure in z that the
    data does not have.

    When no mip is fine enough - dx below the finest scale - the finest
    available mip is returned rather than nothing: oversampling is wasteful
    but correct, while upsampling is not.
    """
    if not mip_resolutions:
        raise ValueError("no mips to choose from: mip_resolutions is empty")

    usable = [m for m, res in mip_resolutions.items() if max(res) <= dx]
    if not usable:
        return min(mip_resolutions)

    # Cheapest = fewest voxels = largest voxel volume, NOT largest coarsest
    # axis: mips 0, 1 and 2 all have a coarsest axis of 40 nm (z never halves
    # at the top of the pyramid), so ranking on that ties three ways and the
    # tie-break would pick the finest - 64x the voxels of mip 2 for nothing.
    def voxel_volume(m):
        res = mip_resolutions[m]
        return res[0] * res[1] * res[2]

    return max(usable, key=voxel_volume)
