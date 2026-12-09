import numpy as np

from emimesh.mip_select import coarsest_mip_for_dx

__all__ = [
    "download_webknossos",
    "download_cloudvolume",
    "remap_cloudvolume",
    "combine_label_masks",
    "label_map_for",
    "verify_cells_present",
]


def label_map_for(cell_ids):
    """{label: root_id} for the labels combine_label_masks assigns: 1..N in
    the order of cell_ids.

    One definition, two readers: combine_label_masks returns it, and
    clients/download_data.py writes the same thing to the sidecar without
    having to reach into the image. Changing the labelling convention here
    changes both.
    """
    return {i: int(cell_id) for i, cell_id in enumerate(cell_ids, start=1)}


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
    """One label image out of one binary mask per cell, plus the id sidecar.

    The labels are small sequential ints (1..N, 0 = background), NOT the root
    ids: a pair box is ~6.6e9 voxels at mip 4, where uint64 labels cost 52 GB
    to carry two bits of information that process_image discards immediately
    anyway (it remaps to sequential ints as its first act). The root ids come
    back out of the returned label_map, which clients/download_data.py writes
    beside the image and clients/process_image_data.py composes back into
    imagestatistic.yml - see emimesh.label_map.

    masks: any iterable of boolean arrays, in the order of cell_ids, consumed
        ONE AT A TIME. The caller passes a generator that downloads lazily, so
        only one mask and the output are ever in memory; a list would hold
        every mask alive and give back most of what the dtype saves.
    cell_ids: the MICrONS root ids, in the same order.

    An empty mask means the cell is not in the box at all, and masks that
    overlap mean the segmentation is inconsistent - both raise rather than
    quietly dropping or overwriting a cell.

    Returns (img, {label: root_id}).
    """
    if not cell_ids:
        raise ValueError("no cell_ids: nothing to combine.")

    # NOT `for mask, cell_id in zip(masks, cell_ids)`. zip holds its previous
    # result while it calls next() for the following one, and so does any loop
    # variable that is rebound rather than deleted - either way the previous
    # full-box mask is still alive while the next one is being allocated, which
    # at 6.6 GB a mask gives back most of what the small dtype saves. The
    # explicit iterator plus `del mask` is what makes it one at a time.
    it = iter(masks)
    img = None
    n_masks = 0
    for label, cell_id in enumerate(cell_ids, start=1):
        mask = next(it, None)
        if mask is None:
            break
        n_masks += 1
        if img is None:  # allocated from the first mask: the shape is not known before
            img = np.zeros(mask.shape, dtype=np.min_scalar_type(len(cell_ids)))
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
        img[mask] = label
        del mask  # before the next next(), or it outlives the allocation

    if n_masks != len(cell_ids) or next(it, None) is not None:
        raise ValueError(
            f"got {n_masks} mask(s) for {len(cell_ids)} cell_ids: one mask per cell."
        )
    return img, label_map_for(cell_ids)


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


def download_masked_blocks(
    vol, mip, bbox, cell_ids, position_resolution, block_chunks, memmap_dir=None, keep_boxes_nm=None
):
    """The masked download of download_cloudvolume, one block at a time.

    The box is converted to mip voxels ONCE, with the operation CloudVolume
    applies to vol.download(bbox, coord_resolution=...) (mip_bbox), then
    tiled on the volume's storage-chunk grid and fetched in mip voxels with
    no coord_resolution - so its union is exactly the box the whole-box path
    downloads.

    keep_boxes_nm: {cell_id: (n, 2, 3) nm boxes of its L2 chunks}
        (cave_query.l2_chunk_boxes_nm), or None for the full sweep. Each cell
        is fetched only in the blocks meeting one of its boxes
        (download_blocks.blocks_meeting_boxes) - exactly the same image.

    Returns the label image: np.memmap over an unnamed file in memmap_dir, or
    in memory without one.
    """
    import tempfile

    from cloudvolume import Bbox

    from emimesh.download_blocks import (
        assemble,
        block_grid,
        blocks_meeting_boxes,
        mip_bbox,
    )

    lo, hi = mip_bbox(bbox, position_resolution, vol.meta.resolution(mip))
    edge = block_chunks * np.asarray(vol.meta.chunk_size(mip), dtype=np.int64)
    blocks = block_grid(lo, hi, edge, offset=vol.meta.voxel_offset(mip))
    shape = tuple(int(n) for n in hi - lo)
    dtype = np.min_scalar_type(len(cell_ids))  # as combine_label_masks
    if memmap_dir is None:
        img = np.zeros(shape, dtype=dtype)
    else:
        # An UNNAMED file (O_TMPFILE or unlinked at creation on POSIX,
        # delete-on-close on Windows), not a fixed <output>.mmap.tmp: every run
        # gets storage of its own, so two runs on one shared raw cache entry
        # cannot truncate each other's image, and nothing is left behind on any
        # exit - SIGKILL and the OOM killer included. The mapping holds the file
        # open after the handle closes. Mode w+ sizes it sparse; its pages are
        # file-backed, reclaimable page cache - on disk, if memmap_dir is.
        with tempfile.TemporaryFile(dir=memmap_dir) as f:
            img = np.memmap(f, mode="w+", shape=shape, dtype=dtype)
    print(
        f"Downloading {len(cell_ids)} cell(s) in {len(blocks)} block(s) of edge "
        f"{[int(n) for n in edge]} over mip-voxel box {[int(n) for n in lo]}-{[int(n) for n in hi]}"
    )

    def fetch(b_lo, b_hi, cell_id):
        # [..., 0] drops the channel axis and nothing else: .squeeze() would
        # also drop a 1-voxel-thick spatial axis of a clipped edge block
        cutout = vol.download(Bbox(b_lo, b_hi), mip=mip, label=cell_id)
        return np.asarray(cutout[..., 0], dtype=bool)

    keep = None
    if keep_boxes_nm is not None:
        # a cell without boxes gets no entry, and assemble raises for it rather
        # than guessing: the client passes boxes for every cell or none at all
        keep = {
            cell_id: blocks_meeting_boxes(
                blocks,
                keep_boxes_nm[cell_id],
                vol.meta.resolution(mip),
                edge,
                vol.meta.voxel_offset(mip),
            )
            for cell_id in cell_ids
            if cell_id in keep_boxes_nm
        }
    counts = assemble(blocks, cell_ids, fetch, img, origin=lo, keep=keep)
    print(f"voxels per label: {counts}")
    return img


def download_cloudvolume(
    cloud_path,
    mip,
    pos,
    physical_size,
    position_resolution=MICRONS_POSITION_RESOLUTION,
    return_origin=False,
    cell_id_bbox_surrounding=None,
    cell_ids_bbox_surrounding=None,
    dx=None,
    block_chunks=None,
    memmap_dir=None,
    keep_boxes_nm=None,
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
    block_chunks: masked download only.
        None -> one whole-box mask per cell, as always
        n    -> fetch each cell in blocks of n x n x n storage chunks (256^3 at
                n = 4 on minnie65's 64^3 chunks) and keep one block mask alive at
                a time. The same image, byte for byte; the peak drops from image +
                one whole-box mask (~18.4 GB for the default pair at mip 4) to
                image + one block.
    memmap_dir: with block_chunks, back the image by an unnamed temporary file
        in this directory (np.memmap) instead of anonymous memory, so it is
        reclaimable page cache. Put it on disk, beside the output - a tmpfs
        directory would hold the image in RAM after all. Nothing to clean up.
    keep_boxes_nm: with block_chunks only.
        None                       -> fetch every block for every cell
        {cell_id: (n, 2, 3) array} -> nm boxes of each cell's chunkedgraph L2
                                      chunks (cave_query.l2_chunk_boxes_nm).
                                      Each cell is fetched only in the blocks
                                      that meet one of them; the image is the
                                      same, byte for byte (download_blocks'
                                      docstring has the argument).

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

    if isinstance(mip, str) and mip.strip().lower() == "auto":
        if dx is None:
            raise ValueError(
                "mip='auto' needs dx: it picks the coarsest mip that still resolves the "
                "voxel size processing will resample to. Pass --dx, or name a mip."
            )
        probe = CloudVolume(cloud_path, use_https=True)
        mip_resolutions = {m: list(probe.mip_resolution(m)) for m in probe.available_mips}
        mip = coarsest_mip_for_dx(mip_resolutions, dx)
        # which mip served a run is provenance, not chatter
        print(f"mip auto -> {mip} ({mip_resolutions[mip]} nm) for dx {dx} nm")
    else:
        mip = int(mip)

    vol = CloudVolume(
        cloud_path, use_https=True, parallel=8, progress=False, mip=mip, cache=True, bounded=True, fill_missing=True
    )
    res = np.asarray(vol.resolution, dtype=np.float64)
    print(f"data resolution: {vol.resolution}")
    if cell_ids_bbox_surrounding is not None:
        cell_ids, bbox, surrounding = cell_ids_bbox_surrounding
        if surrounding and block_chunks is not None:
            raise ValueError(
                "block_chunks applies to the masked download only: surrounding=True keeps "
                "every cell in the box and downloads it whole. Drop one of the two."
            )
        if keep_boxes_nm is not None and block_chunks is None:
            raise ValueError(
                "keep_boxes_nm (skip_empty_blocks) needs block_chunks: skipping works on "
                "blocks, and without block_chunks the download is one whole box per cell."
            )
        if surrounding:  # keep every cell that falls in the box
            print(f"Downloading surrounding cells in the bounding box {bbox} for cell_ids {cell_ids}")
            img = vol.download(bbox, mip=mip, coord_resolution=position_resolution).squeeze()
            verify_cells_present(img, cell_ids)
        elif block_chunks is not None:  # the named cells alone, block by block
            img = download_masked_blocks(
                vol, mip, bbox, cell_ids, position_resolution, int(block_chunks), memmap_dir,
                keep_boxes_nm=keep_boxes_nm,
            )
        else:  # keep the named cells alone, one masked download each
            def masked_downloads():
                """Download lazily, so combine_label_masks holds one mask at a
                time. Collecting them in a list first would keep every
                full-box mask alive at once - 6.6 GB each for a 300 um pair at
                mip 4 - and give back most of what the small dtype saves."""
                for cell_id in cell_ids:
                    print(f"Downloading binary for cell_id {cell_id} in the bounding box {bbox}")
                    # yielded straight out, never bound to a local: a suspended
                    # generator frame keeps its locals alive, so a name here
                    # would hold the previous mask across the next download
                    yield np.asarray(
                        vol.download(
                            bbox, mip=mip, label=cell_id, coord_resolution=position_resolution
                        ).squeeze(),
                        dtype=bool,
                    )

            img, _ = combine_label_masks(masked_downloads(), cell_ids)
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
