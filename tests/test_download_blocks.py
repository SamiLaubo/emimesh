"""Block-wise masked download: the pure geometry and assembly, no network.

The masked pair download used to hold one whole-box boolean mask next to the
label image - 9.2 GB each at mip 4 for the default 300 um pair, ~18.4 GB peak
on a 16 GB-available workstation. Downloading block by block keeps one block
mask alive instead. Everything here is exact or it is wrong: the block-wise
image must equal the whole-box image voxel for voxel.
"""

import itertools

import numpy as np
import pytest

from emimesh.download_blocks import (
    assemble,
    block_grid,
    blocks_meeting_boxes,
    chunk_boxes_nm,
    decode_chunk_positions,
    mip_bbox,
    to_mip_voxels,
)
from emimesh.download_data import combine_label_masks

# two real minnie65 root ids: the default pair of config_files/neuron_pair.yml
PAIR = [864691135725475243, 864691135976964931]


############################################################################################
### block_grid: tiling the mip-voxel bbox on the volume's storage-chunk grid
############################################################################################


def test_blocks_tile_the_bbox_exactly():
    """Review Focus 1: no gap, no overlap, partial first and last blocks kept."""
    blocks = block_grid((10, 0, 5), (200, 70, 130), edge=64)
    covered = np.zeros((200, 70, 130), bool)
    for lo, hi in blocks.values():
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        assert not covered[sl].any(), "blocks overlap"
        covered[sl] = True
    assert covered[10:, :, 5:].all() and not covered[:10].any() and not covered[:, :, :5].any()


def test_interior_edges_sit_on_the_global_grid():
    """Edges on the storage-chunk grid, so each block fetch is whole chunks
    except where the bbox itself cuts one."""
    for lo, hi in block_grid((10, 0, 5), (200, 70, 130), edge=64).values():
        assert all(a == lo0 or a % 64 == 0 for a, lo0 in zip(lo, (10, 0, 5)))
        assert all(b == hi0 or b % 64 == 0 for b, hi0 in zip(hi, (200, 70, 130)))


def test_the_grid_follows_the_volume_offset():
    """A volume whose voxel_offset is not a multiple of the chunk size has its
    chunk grid shifted by that offset; interior edges follow it."""
    for lo, hi in block_grid((0, 0, 0), (20, 20, 20), edge=8, offset=(3, 3, 3)).values():
        assert all(a == 0 or (a - 3) % 8 == 0 for a in lo)
        assert all(b == 20 or (b - 3) % 8 == 0 for b in hi)


def test_keys_are_global_indices_so_neighbours_are_unit_steps():
    """blocks_meeting_boxes computes keys from absolute mip voxels, so a key
    must name the block's place on the global grid, not its place in this
    bbox: a bbox starting at x = 130 starts at index 2, not 0."""
    blocks = block_grid((10, 0, 5), (200, 70, 130), edge=64)
    assert set(blocks) == set(itertools.product(range(4), range(2), range(3)))

    blocks = block_grid((130, 0, 0), (200, 64, 64), edge=64)
    assert set(blocks) == {(2, 0, 0), (3, 0, 0)}
    assert blocks[(2, 0, 0)] == ((130, 0, 0), (192, 64, 64))
    assert blocks[(3, 0, 0)] == ((192, 0, 0), (200, 64, 64))

    blocks = block_grid((10, 0, 5), (200, 70, 130), edge=64)
    for key, (lo, hi) in blocks.items():
        for axis in range(3):
            step = tuple(k + (d == axis) for d, k in enumerate(key))
            if step in blocks:
                assert blocks[step][0][axis] == hi[axis], "neighbour does not abut"


def test_a_bbox_inside_one_block_is_one_block():
    assert block_grid((65, 70, 80), (100, 110, 120), edge=64) == {
        (1, 1, 1): ((65, 70, 80), (100, 110, 120))
    }


def test_non_positive_edge_or_empty_bbox_raises():
    with pytest.raises(ValueError, match="edge"):
        block_grid((0, 0, 0), (10, 10, 10), edge=0)
    with pytest.raises(ValueError, match="empty"):
        block_grid((0, 0, 0), (10, 0, 10), edge=4)


############################################################################################
### mip_bbox: viewer voxels -> mip voxels, exactly as CloudVolume converts them
############################################################################################


def test_mip_bbox_floors_both_corners_like_cloudvolume():
    """The bbox of the ground-truth coarse download (mip 6). The whole-box path
    hands CloudVolume viewer voxels plus coord_resolution, and CloudVolume
    floors both corners; the block path must cut the same box, or the two
    images differ by a voxel layer and Step 10's md5 gate fails."""
    from cloudvolume import Bbox

    # viewer (4,4,40) -> mip 6 (512,512,640): factor (128,128,16)
    lo, hi = mip_bbox(
        Bbox((288100, 82384, 14830), (359506, 153572, 22240)), (4, 4, 40), (512, 512, 640)
    )
    assert tuple(lo) == (2250, 643, 926) and tuple(hi) == (2808, 1199, 1390)
    # = shape (558, 556, 464): the ground-truth raw.vti's array shape
    assert tuple(np.asarray(hi) - np.asarray(lo)) == (558, 556, 464)


def test_mip_bbox_floors_rather_than_rounds():
    """x: 255/128 = 1.99 -> 1, not 2. A round() would move the lower corner up
    a voxel and drop a layer of the box."""
    from cloudvolume import Bbox

    lo, hi = mip_bbox(Bbox((255, 0, 0), (1000, 128, 16)), (4, 4, 40), (512, 512, 640))
    assert tuple(lo) == (1, 0, 0) and tuple(hi) == (7, 1, 1)


############################################################################################
### assemble: per-block masks into one label image
############################################################################################

# The box [LO, HI) inside a larger synthetic segmentation. HI is one voxel past
# a multiple of EDGE in x and y, so the last block on those axes is 1 voxel
# thick - the case a stray .squeeze() would collapse.
LO = np.array((5, 3, 2))
HI = np.array((41, 33, 25))
EDGE = 8


def segmentation(seed=0):
    """A (50, 40, 30) volume of root ids: two blobs and some other cell. The
    blobs are cut by many block faces, so assembly crosses every kind of
    boundary."""
    rng = np.random.default_rng(seed)
    S = np.zeros((50, 40, 30), np.uint64)
    S[rng.random(S.shape) < 0.05] = 999  # a neighbouring cell, never asked for
    S[8:30, 6:20, 4:22] = PAIR[0]
    S[28:40, 22:33, 10:25] = PAIR[1]
    return S


def fetch_from(S):
    """What the real fetch returns: the block of the cell's binary mask, in
    absolute mip voxels."""

    def fetch(lo, hi, cell_id):
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        return S[sl] == cell_id

    return fetch


def wholebox(S, cell_ids):
    box = S[tuple(slice(a, b) for a, b in zip(LO, HI))]
    img, _ = combine_label_masks((box == c for c in cell_ids), cell_ids)
    return img


def new_out(cell_ids):
    return np.zeros(tuple(HI - LO), dtype=np.min_scalar_type(len(cell_ids)))


def test_blockwise_equals_wholebox():
    """The whole requirement: the same image as the one-mask-per-cell path,
    voxel for voxel, and the same dtype."""
    S = segmentation()
    out = new_out(PAIR)
    counts = assemble(block_grid(LO, HI, EDGE), PAIR, fetch_from(S), out, origin=LO)
    expected = wholebox(S, PAIR)
    assert out.dtype == expected.dtype
    np.testing.assert_array_equal(out, expected)
    assert counts == {1: int((expected == 1).sum()), 2: int((expected == 2).sum())}


def test_a_cell_absent_from_some_blocks_is_fine():
    """Review Focus 2: most blocks hold none of a cell. Emptiness is an error
    only for the whole volume."""
    S = np.zeros((50, 40, 30), np.uint64)
    S[10, 10, 10] = PAIR[0]  # one voxel, so one block of many holds it
    S[30, 30, 20] = PAIR[1]
    out = new_out(PAIR)
    counts = assemble(block_grid(LO, HI, EDGE), PAIR, fetch_from(S), out, origin=LO)
    assert counts == {1: 1, 2: 1}
    assert out[tuple(np.array((10, 10, 10)) - LO)] == 1


def test_a_cell_absent_from_every_block_raises():
    """Names the root id, not the small label, as combine_label_masks does."""
    S = segmentation()
    S[S == PAIR[1]] = 0
    with pytest.raises(ValueError, match=str(PAIR[1])):
        assemble(block_grid(LO, HI, EDGE), PAIR, fetch_from(S), new_out(PAIR), origin=LO)


def test_two_cells_claiming_one_voxel_raise():
    """Review Focus 3: a single shared voxel, anywhere, raises. A label
    volume cannot produce this, so the masks come from two volumes."""
    A = np.zeros((50, 40, 30), bool)
    A[10:20, 10:20, 10:20] = True
    B = np.zeros((50, 40, 30), bool)
    B[19, 19, 19] = True  # the one shared voxel, deep inside a block of A

    def fetch(lo, hi, cell_id):
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        return (A if cell_id == PAIR[0] else B)[sl]

    with pytest.raises(ValueError, match="overlap"):
        assemble(block_grid(LO, HI, EDGE), PAIR, fetch, new_out(PAIR), origin=LO)


def test_a_mask_of_the_wrong_shape_raises():
    """A fetch that dropped an axis (a .squeeze() on a 1-voxel-thick block)
    must not be broadcast into the image."""
    S = segmentation()
    fetch = fetch_from(S)

    def squeezing(lo, hi, cell_id):
        return fetch(lo, hi, cell_id).squeeze()

    with pytest.raises(ValueError, match="shape"):
        assemble(block_grid(LO, HI, EDGE), PAIR, squeezing, new_out(PAIR), origin=LO)


def test_only_one_block_mask_is_alive_at_a_time():
    """The point of the change. Same technique as
    test_label_sidecar.py::test_only_one_mask_is_alive_at_a_time: count the
    masks still alive at the moment each new one is fetched.

    No gc.collect() here, unlike there: 120 collections with cloudvolume
    imported take ~19 s, and an array is freed by refcount, not by the cycle
    collector. Without the collect the test is the stricter one - a mask kept
    alive only by a reference cycle is alive in a real run too, until the
    next collection."""
    import weakref

    S = segmentation()
    fetch = fetch_from(S)
    refs = []
    alive_at_each_fetch = []

    def tracking(lo, hi, cell_id):
        alive_at_each_fetch.append(sum(r() is not None for r in refs))
        mask = fetch(lo, hi, cell_id)
        refs.append(weakref.ref(mask))
        return mask

    blocks = block_grid(LO, HI, EDGE)
    assemble(blocks, PAIR, tracking, new_out(PAIR), origin=LO)
    assert len(alive_at_each_fetch) == 2 * len(blocks)
    assert set(alive_at_each_fetch) == {0}


def test_out_can_be_a_memmap(tmp_path):
    S = segmentation()
    expected = wholebox(S, PAIR)
    out = np.memmap(tmp_path / "img.mmap", mode="w+", shape=expected.shape, dtype=expected.dtype)
    assemble(block_grid(LO, HI, EDGE), PAIR, fetch_from(S), out, origin=LO)
    out.flush()
    np.testing.assert_array_equal(np.asarray(out), expected)


############################################################################################
### exact skipping: the blocks that meet the cell's chunkedgraph L2 chunks
############################################################################################


def encode(layer, xyz, layer_bits=8, spatial_bits=10):
    """An L2-style node id (test helper: the inverse of decode_chunk_positions)."""
    s = 64 - layer_bits
    v = layer << s
    for i, c in enumerate(xyz):
        v |= c << (s - (i + 1) * spatial_bits)
    return np.uint64(v)


def test_decode_round_trip():
    pos = [(0, 0, 0), (1023, 5, 17), (12, 800, 3)]
    ids = np.array([encode(2, p) | np.uint64(12345) for p in pos])  # low bits: the segment id
    assert decode_chunk_positions(ids, 8, 10).tolist() == [list(p) for p in pos]


def test_decode_rejects_other_layers():
    """Review Focus 2: a root of another datastack, or a node of another layer,
    must not be read as an L2 chunk position."""
    with pytest.raises(ValueError, match="layer 3"):
        decode_chunk_positions(np.array([encode(2, (1, 1, 1)), encode(3, (1, 1, 1))]), 8, 10)


def test_chunk_boxes_with_offset():
    b = chunk_boxes_nm(
        np.array([[0, 0, 0], [2, 1, 0]]), (256, 256, 512), (26385, 30308, 14850), (8, 8, 40)
    )
    assert b[0].tolist() == [
        [26385 * 8, 30308 * 8, 14850 * 40],
        [(26385 + 256) * 8, (30308 + 256) * 8, (14850 + 512) * 40],
    ]
    assert b[1, 0].tolist() == [(26385 + 512) * 8, (30308 + 256) * 8, 14850 * 40]


def test_chunk_boxes_without_offset():
    """Review Focus 5: chunks_start_at_voxel_offset False -> the caller passes 0."""
    b = chunk_boxes_nm(np.array([[1, 0, 0]]), (256, 256, 512), (0, 0, 0), (8, 8, 40))
    assert b[0].tolist() == [[2048, 0, 0], [4096, 2048, 20480]]


def test_footprint_straddling_a_chunk_boundary_keeps_both_blocks():
    """Review Focus 3. Mip voxels of 128 nm, blocks of 4 voxels (512 nm); a box
    ending at 520 nm ends inside voxel 4 (512..640 nm), which is in block 1:
    blocks 0 and 1 kept. A floor on the upper corner would drop block 1."""
    blocks = block_grid(np.array([0, 0, 0]), np.array([16, 4, 4]), np.array([4, 4, 4]))
    boxes = np.array([[[0, 0, 0], [520, 10, 10]]])
    assert blocks_meeting_boxes(
        blocks, boxes, (128, 128, 128), np.array([4, 4, 4]), (0, 0, 0)
    ) == {(0, 0, 0), (1, 0, 0)}


def test_footprint_starting_inside_a_mip_voxel_keeps_its_block():
    """The low corner mirrored: a box starting at 500 nm starts inside voxel 3
    (384..512 nm), which is in block 0: blocks 0 and 1 kept. A ceil on the low
    corner would start at voxel 4 and drop block 0."""
    blocks = block_grid(np.array([0, 0, 0]), np.array([16, 4, 4]), np.array([4, 4, 4]))
    boxes = np.array([[[500, 0, 0], [1000, 10, 10]]])
    assert blocks_meeting_boxes(
        blocks, boxes, (128, 128, 128), np.array([4, 4, 4]), (0, 0, 0)
    ) == {(0, 0, 0), (1, 0, 0)}


def test_boxes_outside_the_grid_keep_nothing():
    blocks = block_grid(np.array([0, 0, 0]), np.array([8, 8, 8]), np.array([4, 4, 4]))
    boxes = np.array([[[10**6] * 3, [10**6 + 10] * 3]])
    assert blocks_meeting_boxes(blocks, boxes, (128,) * 3, np.array([4] * 3), (0, 0, 0)) == set()


def mode_downsample_2x2x1(S):
    """2x2x1 mode, ties to the largest label: always one of the four children,
    which is the one property of the real pyramid the exactness argument needs
    (condition 1 of download_blocks' docstring)."""
    nx, ny, nz = S.shape[0] // 2, S.shape[1] // 2, S.shape[2]
    # groups[i, j, k] = the four mip-0 voxels under mip-1 voxel (i, j, k)
    groups = S[: 2 * nx, : 2 * ny].reshape(nx, 2, ny, 2, nz).transpose(0, 2, 4, 1, 3)
    groups = groups.reshape(nx, ny, nz, 4)
    best = np.zeros((nx, ny, nz), S.dtype)
    best_n = np.full((nx, ny, nz), -1)
    for L in np.unique(S):  # ascending, so >= hands a tie to the larger label
        n = (groups == L).sum(-1)
        take = n >= best_n
        best[take] = L
        best_n[take] = n[take]
    return best


@pytest.mark.parametrize("seed", range(8))
def test_l2_blocks_cover_every_voxel_of_a_mode_downsampled_cell(seed):
    """The exactness argument on synthetic data. A cell fragmented at mip 0;
    its "L2 chunks" are the graph chunks holding a mip-0 voxel of it (what
    get_leaves(stop_layer=2) reports); a 2x2x1 mode downsample gives mip 1; a
    block grid at mip 1 with an offset of its own. The graph offset is odd in
    x, so a mip-1 voxel can straddle two graph chunks. Every mip-1 block
    holding the cell must be kept."""
    rng = np.random.default_rng(seed)
    CELL, OTHER, THIRD = 7, 3, 5
    base_res, mip_res = (8, 8, 40), (16, 16, 40)
    graph_offset = np.array((3, 2, 1))  # base voxels, odd in x
    chunk = np.array((8, 8, 4))  # graph chunk, base voxels
    S = np.zeros((64, 48, 24), np.uint8)  # base voxel (i, j, k) = array index

    for label in (OTHER, CELL, OTHER, CELL):  # blobs
        lo = rng.integers((0, 0, 0), (52, 36, 18))
        size = rng.integers((2, 2, 1), (12, 12, 6))
        S[tuple(slice(a, a + w) for a, w in zip(lo, size))] = label
    # fragments: one cell voxel per 2x2x1 group, beside three other labels, so
    # the tie-breaking mode keeps it at mip 1 as an isolated voxel
    for _ in range(15):
        g = rng.integers((2, 1, 1), (32, 24, 24))
        S[2 * g[0] : 2 * g[0] + 2, 2 * g[1] : 2 * g[1] + 2, g[2]] = rng.permutation(
            [CELL, 0, OTHER, THIRD]
        ).reshape(2, 2)
    # the graph starts at its offset: no cell voxel below it
    below = np.zeros(S.shape, bool)
    below[: graph_offset[0]] = below[:, : graph_offset[1]] = below[:, :, : graph_offset[2]] = True
    S[below & (S == CELL)] = 0
    # one cell piece that is a single voxel alone in its graph chunk, base
    # (50, 36, 18), whose mip-1 voxel (25, 18, 18) straddles that chunk
    # (x 43..50) and the next (x 51..58)
    own = tuple(slice(o, o + c) for o, c in zip(graph_offset + (5, 4, 4) * chunk, chunk))
    S[own][S[own] == CELL] = 0
    S[50:52, 36:38, 18] = [[CELL, OTHER], [0, THIRD]]
    assert (S[own] == CELL).sum() == 1

    positions = np.unique((np.argwhere(S == CELL) - graph_offset) // chunk, axis=0)
    boxes = chunk_boxes_nm(positions, chunk, graph_offset, base_res)

    M = mode_downsample_2x2x1(S)
    assert M[25, 18, 18] == CELL  # the singleton survived the downsample
    edge, block_offset = np.array((4, 4, 4)), (1, 3, 2)
    blocks = block_grid((0, 0, 0), M.shape, edge, offset=block_offset)
    kept = blocks_meeting_boxes(blocks, boxes, mip_res, edge, block_offset)
    occupied = {tuple(int(i) for i in k) for k in (np.argwhere(M == CELL) - block_offset) // edge}
    assert occupied
    assert occupied <= kept


def test_assemble_with_keep_fetches_only_kept_blocks_and_equals_the_full_sweep(capsys):
    """keep = the occupied blocks of each cell: the same image as keep=None,
    and only the kept (cell, block) pairs are fetched, in sorted key order."""
    S = segmentation()
    blocks = block_grid(LO, HI, EDGE)
    keep = {
        c: {
            k
            for k, (lo, hi) in blocks.items()
            if (S[tuple(slice(a, b) for a, b in zip(lo, hi))] == c).any()
        }
        for c in PAIR
    }
    fetch = fetch_from(S)
    fetched = []

    def recording(lo, hi, cell_id):
        fetched.append((cell_id, next(k for k, b in blocks.items() if b == (lo, hi))))
        return fetch(lo, hi, cell_id)

    out = new_out(PAIR)
    counts = assemble(blocks, PAIR, recording, out, origin=LO, keep=keep)
    expected = wholebox(S, PAIR)
    np.testing.assert_array_equal(out, expected)
    assert counts == {1: int((expected == 1).sum()), 2: int((expected == 2).sum())}
    assert fetched == [(c, k) for c in PAIR for k in sorted(keep[c])]
    assert all(len(keep[c]) < len(blocks) for c in PAIR), "a saving, not the full sweep"
    printed = capsys.readouterr().out
    for c in PAIR:
        assert f"cell {c}: kept {len(keep[c])} of {len(blocks)} blocks" in printed


def test_assemble_with_keep_still_raises_for_an_absent_cell():
    """keep says where a cell CAN be. A cell in none of those blocks is not in
    the box at all: the full sweep's error, naming the root id."""
    S = segmentation()
    blocks = block_grid(LO, HI, EDGE)
    with pytest.raises(ValueError, match=str(PAIR[1])):
        assemble(
            blocks, PAIR, fetch_from(S), new_out(PAIR), origin=LO,
            keep={PAIR[0]: set(blocks), PAIR[1]: set()},
        )


def test_to_mip_voxels_floors_like_mip_bbox():
    """Vertices go through the same arithmetic as the bbox, so a vertex on
    the box's lower corner lands in the box's first voxel."""
    from cloudvolume import Bbox

    pts = np.array([(288100, 82384, 14830), (255, 0, 0)])
    lo, _ = mip_bbox(Bbox(pts[0], pts[0] + 1000), (4, 4, 40), (512, 512, 640))
    v = to_mip_voxels(pts, (4, 4, 40), (512, 512, 640))
    assert tuple(v[0]) == tuple(lo) == (2250, 643, 926)
    assert tuple(v[1]) == (1, 0, 0)
