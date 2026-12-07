import numpy as np

__all__ = [
    "download_webknossos",
    "download_cloudvolume",
    "remap_cloudvolume",
    "combine_label_masks",
    "verify_cells_present",
]


def verify_cells_present(img, cell_ids):
    """Raise unless every named cell has voxels in img.

    The masked download gets this for free - an empty mask is an empty mask.
    The surrounding=True download does not: it keeps whatever is in the box, so
    a size cap that cropped one of the named cells out would otherwise produce
    a mesh of the neighbouring tissue with nothing to say the pair is
    incomplete.
    """
    present = set(np.unique(img).tolist())
    missing = [cell_id for cell_id in cell_ids if int(cell_id) not in present]
    if missing:
        raise ValueError(
            f"Downloaded image does not contain cell_id {missing}! "
            f"The bounding box does not reach {'them' if len(missing) > 1 else 'it'}, "
            f"or the id is wrong."
        )


def combine_label_masks(masks, cell_ids):
    """One label image out of one binary mask per cell, each scaled to its id.

    Downstream code expects the usual label image (0 = background, cell ids
    elsewhere), so a pair looks exactly like a two-cell crop of the dense
    volume. An empty mask means the cell is not in the box at all, and masks
    that overlap mean the segmentation is inconsistent - both raise rather
    than quietly dropping or overwriting a cell.
    """
    img = np.zeros(masks[0].shape, dtype=np.uint64)
    for mask, cell_id in zip(masks, cell_ids):
        if not np.any(mask):
            raise ValueError(
                f"Downloaded image does not contain cell_id {cell_id}! "
                f"It is outside the bounding box, or the id is wrong."
            )
        if np.any(img[mask]):
            raise ValueError(
                f"Cell {cell_id} overlaps a cell already placed in the image. "
                f"Two labels cannot own the same voxel."
            )
        img[mask] = np.uint64(cell_id)
    return img


def remap_cloudvolume(arr, remapping=None, in_place=True):
    # moved here from emimesh.utils, which upstream dropped for imagemesh
    import fastremap

    if remapping is None:
        arr, remapping_dict = fastremap.renumber(arr, in_place=in_place)
        return arr, remapping_dict
    else:
        arr = fastremap.remap(arr, table=remapping, in_place=in_place)
        return arr, remapping


def download_webknossos(cloud_path, mip, pos, physical_size):
    import webknossos as wk
    target_mag=wk.Mag([2,2,1])
    voxel_size = np.array([11.24,11.24, 28])
    mag_voxel_size = (voxel_size * target_mag.to_np())
    mag = wk.Mag(1)
    size = [int(ps / vs) for ps, vs in zip(physical_size, voxel_size)]
    bbox = wk.BoundingBox(pos, size=size)
    bbox.align_with_mag(target_mag)
    ds = wk.Dataset.download(cloud_path, mags=[mag], path=f".cache/webknossos/{mip}_{physical_size}",
                             bbox=bbox, layers="segmentation")
    layer = ds.get_layer("segmentation")
    layer.downsample_mag(from_mag=mag, target_mag=target_mag, allow_overwrite=True)
    mag_view = layer.get_mag(target_mag)
    img = mag_view.read().squeeze()
    assert img.sum() > 0, "dataset empty!"
    return img, mag_voxel_size


MICRONS_POSITION_RESOLUTION = (4, 4, 40)


def download_cloudvolume(
    cloud_path,
    mip,
    pos,
    physical_size,
    position_resolution=MICRONS_POSITION_RESOLUTION,
    return_origin=False,
    cell_id_bbox_surrounding=None,
    cell_ids_bbox_surrounding=None,
):
    """
    Download the block of physical_size (nm) centered at pos, at mip.

    pos: center in voxels of size position_resolution (nm per axis), i.e. the
        coordinates neuroglancer shows for its `dimensions`. The default is that
        of the MICrONS explorer (4 x 4 x 40 nm; the minnie65 segmentation has
        8 x 8 x 40 nm at mip 0). The FlyEM male CNS uses (8, 8, 8).
    return_origin: also return the lower corner of the block (nm).
    cell_ids_bbox_surrounding:
        None -> download the block around pos, as described above
        (cell_ids, bbox, surrounding) -> download that explicit bbox instead,
        with bbox in voxels of position_resolution. cell_ids is a list: one
        cell for the single-cell path, two for a pair. surrounding keeps every
        cell in the box, so the named cells are then a subset of what comes
        back, not the whole of it - that combination is allowed on purpose, it
        is how you get a pair with its neighbouring tissue. Otherwise only the
        named cells are kept: one masked download each, each scaled back to its
        own id, so downstream code sees the usual label image and the cost
        scales with the cells rather than the box.
        pos and physical_size are unused on this path.
    cell_id_bbox_surrounding: the single-cell spelling of the same argument,
        taking (cell_id, bbox, surrounding) with one bare id. Kept so existing
        callers do not change.

    Returns (img, resolution), or (img, resolution, origin) with return_origin.
    """
    if cell_id_bbox_surrounding is not None:
        if cell_ids_bbox_surrounding is not None:
            raise ValueError(
                "pass either cell_id_bbox_surrounding or cell_ids_bbox_surrounding, not both"
            )
        cell_id, bbox, surrounding = cell_id_bbox_surrounding
        cell_ids_bbox_surrounding = ([cell_id], bbox, surrounding)
    from cloudvolume import Bbox, CloudVolume
    vol = CloudVolume(
        cloud_path, use_https=True, parallel=8, progress=False, mip=mip, cache=True, bounded=True, fill_missing=True
    )
    res = np.asarray(vol.resolution, dtype=np.float64)
    print(f"data resolution: {vol.resolution}")
    if cell_ids_bbox_surrounding is not None:
        cell_ids, bbox, surrounding = cell_ids_bbox_surrounding
        if surrounding:  # keep every cell that falls in the box
            print(f"Downloading surrounding cells in the bounding box {bbox} for cell_ids {cell_ids}")
            img = vol.download(bbox, mip=mip, coord_resolution=position_resolution).squeeze()
            verify_cells_present(img, cell_ids)
        else:  # keep the named cells alone, one masked download each
            masks = []
            for cell_id in cell_ids:
                print(f"Downloading binary for cell_id {cell_id} in the bounding box {bbox}")
                mask = vol.download(
                    bbox, mip=mip, label=cell_id, coord_resolution=position_resolution
                ).squeeze()
                masks.append(np.asarray(mask, dtype=bool))
            img = combine_label_masks(masks, cell_ids)
        if return_origin:
            origin = np.asarray(bbox.minpt, dtype=np.float64) * np.asarray(position_resolution, np.float64)
            return img, vol.resolution, origin
        return img, vol.resolution

    size = np.rint(np.array(physical_size) / res).astype(np.int64)

    # center in voxels of mip, floored as CloudVolume's point_to_mip
    center_nm = np.asarray(pos, dtype=np.float64) * np.asarray(position_resolution, np.float64)
    center = np.floor(center_nm / res).astype(np.int64)

    # download_point spans pt +- size//2 and so drops a voxel for odd sizes;
    # build the bbox ourselves to get exactly `size` voxels
    minpt = center - size // 2
    bbox = Bbox(minpt, minpt + size)
    img = vol.download(bbox, mip=mip).squeeze()
    if return_origin:
        return img, vol.resolution, minpt * res
    return img, vol.resolution
