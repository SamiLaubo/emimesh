import numpy as np

__all__ = ["download_webknossos", "download_cloudvolume", "remap_cloudvolume"]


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
):
    """
    Download the block of physical_size (nm) centered at pos, at mip.

    pos: center in voxels of size position_resolution (nm per axis), i.e. the
        coordinates neuroglancer shows for its `dimensions`. The default is that
        of the MICrONS explorer (4 x 4 x 40 nm; the minnie65 segmentation has
        8 x 8 x 40 nm at mip 0). The FlyEM male CNS uses (8, 8, 8).
    return_origin: also return the lower corner of the block (nm).
    cell_id_bbox_surrounding:
        None -> download the block around pos, as described above
        (cell_id, bbox, surrounding) -> download that explicit bbox instead,
        with bbox in voxels of position_resolution. surrounding keeps every
        cell in the box; otherwise only cell_id is kept, as a mask scaled
        back to cell_id so downstream code sees the usual label image.
        pos and physical_size are unused on this path.

    Returns (img, resolution), or (img, resolution, origin) with return_origin.
    """
    from cloudvolume import Bbox, CloudVolume
    vol = CloudVolume(
        cloud_path, use_https=True, parallel=8, progress=False, mip=mip, cache=True, bounded=True, fill_missing=True
    )
    res = np.asarray(vol.resolution, dtype=np.float64)
    print(f"data resolution: {vol.resolution}")
    if cell_id_bbox_surrounding is not None:
        cell_id, bbox, surrounding = cell_id_bbox_surrounding
        if surrounding:  # keep every cell that falls in the box
            print(f"Downloading surrounding cells in the bounding box {bbox} for cell_id {cell_id}")
            img = vol.download(bbox, mip=mip, coord_resolution=position_resolution).squeeze()
        else:  # keep cell_id alone
            print(f"Downloading binary for cell_id {cell_id} in the bounding box {bbox}")
            img = vol.download(bbox, mip=mip, label=cell_id, coord_resolution=position_resolution).squeeze()
            if np.sum(img) == 0:
                raise ValueError(f"Downloaded image does not contain cell_id {cell_id} and bbox {bbox}!")
            img = img.astype("uint64") * cell_id  # Maintain same setup as other code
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
