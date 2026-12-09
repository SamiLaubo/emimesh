"""Block-wise masked download: geometry and assembly, with the download injected.

The masked pair download fetches one whole-box boolean mask per cell. At mip 4
the default 300 um pair box is 9.2e9 voxels, so the uint8 label image plus one
mask peak at ~18.4 GB - more than this workstation has free. Fetching the box
block by block keeps one block mask alive instead (16.8 MB at 256^3).

Skipping blocks, exactly. Most blocks hold none of a cell. The chunkedgraph
says where a cell can be: its level-2 (L2) nodes are its connected pieces per
graph chunk, and an L2 node id carries its chunk position in its bits. So each
cell is fetched only in the blocks that meet the conservative mip-voxel
footprint of one of its L2 chunks (floor the low corner, ceil the high one),
and the image equals the full sweep's, voxel for voxel, because
    1. every voxel of cell X at mip k has a mip-0 voxel of X under it: the
       pyramid is mode-downsampled, and a mode is one of the children
       [UNVERIFIED as a property of how the segmentation was built; it holds
       for every voxel of the default pair at mip 4 and mip 6];
    2. every mip-0 voxel of X lies in a supervoxel of X inside one graph chunk,
       and that chunk has an L2 node of X - the chunkedgraph's structure;
    3. a root id is immutable, so its L2 nodes never change.
By 1 and 2 a mip-k voxel of X overlaps an L2 chunk of X, so it lies in that
chunk's footprint, and its block meets the footprint.

No CloudVolume and no I/O here: the download is passed in as a function, so
every piece is testable offline. (Not blocks.py - that is block-wise MESHING.)
"""

import itertools

import numpy as np

__all__ = [
    "block_grid",
    "mip_bbox",
    "to_mip_voxels",
    "write_block",
    "assemble",
    "decode_chunk_positions",
    "chunk_boxes_nm",
    "blocks_meeting_boxes",
]


def to_mip_voxels(points, coord_resolution, mip_resolution):
    """Points in voxels of coord_resolution -> integer mip voxels, with the
    arithmetic mip_bbox applies to the box corners (float division by the
    same factor, then .astype(np.int64)), so a point and the box agree on
    which voxel it is in.

    points: (N, 3), N may be 0. Returns (N, 3) int64.
    """
    factor = np.asarray(mip_resolution) / np.asarray(coord_resolution)
    return (np.asarray(points, dtype=float).reshape(-1, 3) / factor).astype(np.int64)


def write_block(out, origin, lo, hi, mask, label, cell_id):
    """Write one cell's mask over block [lo, hi) into the label image out.

    out[0, 0, 0] is mip voxel origin, so the block lands at [lo, hi) - origin;
    out may be an np.memmap. The overlap check is pointwise: any voxel of this
    mask already owned by another label raises, wherever it is - a voxel lies
    in exactly one block, so there is no separate "across a boundary" case.
    A mask whose shape is not the block's (a .squeeze() that dropped a
    1-voxel-thick axis) raises rather than being broadcast into the image.

    Returns the number of voxels written. The one place a block mask touches
    the image, for both the full sweep and the kept blocks (assemble).
    """
    shape = tuple(int(b) - int(a) for a, b in zip(lo, hi))
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != shape:
        raise ValueError(
            f"mask for cell {cell_id} has shape {mask.shape}, but block {tuple(lo)}-{tuple(hi)} "
            f"needs {shape}"
        )
    region = out[tuple(slice(int(a) - int(o), int(b) - int(o)) for a, b, o in zip(lo, hi, origin))]
    if np.any(region[mask]):
        raise ValueError(
            f"Cell {cell_id} overlaps a cell already placed in the image. "
            f"Two labels cannot own the same voxel."
        )
    region[mask] = label
    return int(np.count_nonzero(mask))


def assemble(blocks, cell_ids, fetch, out, origin, keep=None):
    """Fill out with labels 1..N, one per cell, block by block.

    blocks: {key: (lo, hi)} from block_grid, in absolute mip voxels.
    fetch(lo, hi, cell_id) -> boolean mask of that cell over [lo, hi).
    out: the label image, zeroed, dtype as combine_label_masks would choose;
        out[0, 0, 0] is mip voxel origin.
    keep:
        None              -> every block, for every cell (the full sweep)
        {cell_id: {keys}} -> per cell, only those blocks, in sorted key order
                             (blocks_meeting_boxes of its L2 chunks); prints
                             "cell <id>: kept N of M blocks" per cell

    The same image and the same guards as combine_label_masks - a cell with
    no voxel anywhere and two cells sharing a voxel both raise - but with one
    block mask alive at a time instead of one whole-box mask. A block holding
    none of a cell is normal and silent.

    Returns {label: voxel_count}.
    """
    if not cell_ids:
        raise ValueError("no cell_ids: nothing to assemble.")
    counts = {}
    for label, cell_id in enumerate(cell_ids, start=1):
        if keep is None:
            keys = list(blocks)
        elif cell_id not in keep:
            raise ValueError(f"keep has no entry for cell {cell_id}: which blocks to fetch?")
        else:
            keys = sorted(k for k in keep[cell_id] if k in blocks)
        n = 0
        for key in keys:
            lo, hi = blocks[key]
            # the mask goes straight from fetch into write_block and is never
            # bound here, so it is freed when write_block returns - before the
            # next fetch allocates its successor
            n += write_block(out, origin, lo, hi, fetch(lo, hi, cell_id), label, cell_id)
        if keep is not None:
            print(f"cell {cell_id}: kept {len(keys)} of {len(blocks)} blocks")
        if n == 0:
            raise ValueError(
                f"Downloaded image does not contain cell_id {cell_id}! "
                f"It is outside the bounding box, or the id is wrong."
            )
        counts[label] = n
    return counts


def mip_bbox(bbox_viewer, coord_resolution, mip_resolution):
    """The mip-voxel box CloudVolume itself cuts for
    vol.download(bbox_viewer, mip=mip, coord_resolution=coord_resolution).

    Not a re-implementation of its rounding: the same Bbox operators, in the
    same order, as cloudvolume/frontends/precomputed.py download() -
    bbox / (resolution(mip) / coord_resolution), float, then
    .astype(np.int64), which floors both corners (truncation, and the
    coordinates are positive). Anything else - rint, ceil on maxpt - moves a
    face by a voxel and the block-wise image stops equalling the whole-box one.

    bbox_viewer: a cloudvolume Bbox in voxels of coord_resolution.
    Returns (minpt, maxpt) as int64 arrays.
    """
    factor = np.asarray(mip_resolution) / np.asarray(coord_resolution)
    b = (bbox_viewer / factor).astype(np.int64)
    return np.asarray(b.minpt, dtype=np.int64), np.asarray(b.maxpt, dtype=np.int64)


def block_grid(minpt, maxpt, edge, offset=(0, 0, 0)):
    """Tile the half-open mip-voxel box [minpt, maxpt) on the global grid
    offset + n * edge.

    edge: block edge in mip voxels, an int or one per axis. The caller passes a
        multiple of the storage chunk size and offset = the volume's
        voxel_offset, so every interior block face is a chunk face and no
        chunk is decoded twice for one cell.

    Returns {(i, j, k): (lo, hi)} with lo, hi int 3-tuples. The first and last
    block per axis are clipped to the box. Keys are GLOBAL grid indices, not
    positions within this box, so the neighbour of key along an axis is key +-
    a unit vector, whatever the box.
    """
    lo = np.asarray(minpt, dtype=np.int64)
    hi = np.asarray(maxpt, dtype=np.int64)
    e = np.broadcast_to(np.asarray(edge, dtype=np.int64), (3,))
    off = np.asarray(offset, dtype=np.int64)
    if (e <= 0).any():
        raise ValueError(f"block edge must be positive, got {edge}")
    if (hi <= lo).any():
        raise ValueError(f"empty bbox {tuple(lo)} - {tuple(hi)}: nothing to tile")

    # floor division, also right of a negative offset: index of the block
    # holding the first voxel, and of the block holding the last one
    first = (lo - off) // e
    last = (hi - 1 - off) // e

    blocks = {}
    for key in itertools.product(*(range(f, l + 1) for f, l in zip(first, last))):
        k = np.asarray(key, dtype=np.int64)
        b_lo = np.maximum(lo, off + k * e)
        b_hi = np.minimum(hi, off + (k + 1) * e)
        blocks[tuple(int(i) for i in key)] = (
            tuple(int(v) for v in b_lo),
            tuple(int(v) for v in b_hi),
        )
    return blocks


def decode_chunk_positions(node_ids, layer_bits, spatial_bits):
    """Graph chunk positions (x, y, z) of level-2 chunkedgraph node ids.

    A node id is, from the top bit down,
        layer (layer_bits) | x | y | z (spatial_bits each) | segment id
    with layer_bits = graph n_bits_for_layer_id and spatial_bits = graph
    spatial_bit_masks["2"] - the layout cloudvolume's graphene metadata
    decodes (decode_chunk_position).

    Any id whose layer is not 2 raises: another layer has another spatial bit
    count and chunks of another size, so read as an L2 chunk it would put the
    cell in the wrong place - and the caller then falls back to every block.

    Returns (n, 3) int64.
    """
    ids = np.asarray(node_ids, dtype=np.uint64).reshape(-1)
    layers = ids >> np.uint64(64 - layer_bits)
    bad = np.flatnonzero(layers != 2)
    if len(bad):
        raise ValueError(
            f"node id {int(ids[bad[0]])} is a layer {int(layers[bad[0]])} node, not an L2 "
            f"node: it has no graph chunk position of the L2 grid"
        )
    mask = np.uint64((1 << spatial_bits) - 1)
    shifts = [64 - layer_bits - (axis + 1) * spatial_bits for axis in range(3)]  # x, y, z
    return np.stack([(ids >> np.uint64(s)) & mask for s in shifts], axis=1).astype(np.int64)


def chunk_boxes_nm(positions, chunk_size, graph_offset, base_resolution):
    """The nm boxes [lo, hi) of graph chunks.

    positions: (n, 3) chunk positions (decode_chunk_positions).
    chunk_size: graph chunk in base voxels, (256, 256, 512) on minnie65.
    graph_offset: base voxel where chunk (0, 0, 0) starts - the base scale's
        voxel_offset when the graph's chunks_start_at_voxel_offset, else 0.
        The caller reads that flag; here it is only a number.
    base_resolution: nm per base voxel, the graph's watershed mip (8, 8, 40).

    Integer nm, so the box corners are exact. Returns (n, 2, 3) int64.
    """
    R = np.asarray(base_resolution, dtype=np.float64)
    if np.any(R != np.round(R)):
        raise ValueError(f"base resolution {list(R)} is not whole nm: the boxes would not be exact")
    R = R.astype(np.int64)
    P = np.asarray(positions, dtype=np.int64).reshape(-1, 3)
    C = np.asarray(chunk_size, dtype=np.int64)
    O = np.asarray(graph_offset, dtype=np.int64)
    return np.stack([(O + P * C) * R, (O + (P + 1) * C) * R], axis=1)


def blocks_meeting_boxes(blocks, boxes_nm, mip_resolution, edge, offset):
    """Keys of the blocks that meet the mip-voxel footprint of any nm box.

    blocks: {key: (lo, hi)} from block_grid(..., edge, offset).
    boxes_nm: (n, 2, 3) nm boxes [lo, hi) (chunk_boxes_nm).

    The footprint of a box is [floor(lo / r), ceil(hi / r)) in mip voxels:
    every mip voxel that overlaps the box, even by one nm. Conservative on
    purpose - a mip voxel can straddle two graph chunks (the minnie65 graph
    offset is not a multiple of the mip factor), and its cell may sit in
    either. Rounding the high corner down would drop such a voxel's block.

    The quotients are of integers below 2**53 by a resolution of at most a few
    thousand nm, so float64 floor/ceil is exact: a non-integer quotient is at
    least 1/r away from the nearest integer, far beyond its rounding error.

    Returns a set of keys of blocks; keys outside the grid are never added.
    """
    B = np.asarray(boxes_nm, dtype=np.float64).reshape(-1, 2, 3)
    r = np.asarray(mip_resolution, dtype=np.float64)
    e = np.broadcast_to(np.asarray(edge, dtype=np.int64), (3,))
    off = np.asarray(offset, dtype=np.int64)
    first = np.floor(B[:, 0] / r).astype(np.int64)
    last = np.ceil(B[:, 1] / r).astype(np.int64) - 1  # last mip voxel, inclusive
    # key ranges per box, clipped to the grid's own keys
    k_lo = np.maximum((first - off) // e, np.min(list(blocks), axis=0))
    k_hi = np.minimum((last - off) // e, np.max(list(blocks), axis=0))
    kept = set()
    for a, b in zip(k_lo, k_hi):
        if (b < a).any():
            continue
        for key in itertools.product(*(range(i, j + 1) for i, j in zip(a, b))):
            if key in blocks:
                kept.add(tuple(int(i) for i in key))
    return kept
